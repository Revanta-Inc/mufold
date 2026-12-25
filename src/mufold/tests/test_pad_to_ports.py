from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Assembly, AtomArray, Ligand, PadTo, Protein
from mufold.design import PairContacts
from mufold.models.boltz2 import inference as b2_inf
from mufold.models.boltz2.data.features import ATOMS_PER_WINDOW as B2_WIN
from mufold.models.boltz2.sampler import sample as b2_sample
from mufold.models.boltz2.tests._tiny import tiny_model as b2_tiny
from mufold.models.esmfold2 import inference as ef_inf
from mufold.models.esmfold2.model.common import TrunkDraws as EsmDraws
from mufold.models.esmfold2.model.sampler import draw_sampler_noise
from mufold.models.esmfold2.tests._fixtures import CCD_STORE as EF_CCD
from mufold.models.esmfold2.tests._fixtures import random_lm_states
from mufold.models.esmfold2.tests._fixtures import tiny_model as ef_tiny
from mufold.models.opendde import data as od_data
from mufold.models.opendde import inference as od_inf
from mufold.models.opendde.tests._tiny import tiny_model as od_tiny
from mufold.models.promera import data as pm_data
from mufold.models.promera import inference as pm_inf
from mufold.models.promera.sampler import sample_diffusion as pm_sample
from mufold.models.promera.tests._tiny import tiny_model as pm_tiny
from mufold.models.promera2 import inference as pm2_inf
from mufold.models.promera2.sampler import sample_diffusion as pm2_sample
from mufold.models.promera2.tests._tiny import random_lm_states as pm2_lm_states
from mufold.models.promera2.tests._tiny import tiny_model as pm2_tiny
from mufold.models.protenix2 import data as px_data
from mufold.models.protenix2 import inference as px_inf
from mufold.models.protenix2.inputs import representative_atoms as px_rep_atoms
from mufold.models.protenix2.model.protenix import TrunkDraws as PxDraws
from mufold.models.protenix2.tests._tiny import tiny_model as _px_model
from mufold.nn.alphafold3.embedders import recycle_pair
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.nn.precision import autocast
from mufold.sampling import SamplerDraws
from mufold.steering import SteeringConfig
from mufold.tests._helpers import (
    ALL_ATOM_FEATURIZERS,
    randomize_tree,
    relative_deviation,
    sampler_draws,
    synthetic_backbone_template,
)
from mufold.tests.test_stages import patch_fake_stages

PORTS = ["boltz2", "esmfold2", "opendde", "promera", "promera2", "protenix2"]
XLA: dict[str, Any] = {"trimul_kernel": "xla", "triattn_kernel": "xla"}
A3M = ">query\nMKTAYIAK\n>a\nMKTAYLAK\n>b\nMRTAYIA-\n>c\nMKSAYIAK\n"
SMALL_AA = Assembly([Protein("ACDEF", ids="A")])
_CACHE: dict[str, Any] = {}


def _cached(key: str, build: Callable[[], Any], skip: str | None = None) -> Any:
    if key not in _CACHE:
        try:
            _CACHE[key] = (True, build())
        except Exception as exc:
            if skip is None:
                raise
            _CACHE[key] = (False, f"{skip} ({type(exc).__name__})")
    ok, val = _CACHE[key]
    if not ok:
        pytest.skip(val)
    return val


def _ef_model(kind: str = "experimental"):
    return randomize_tree(ef_tiny(kind), jax.random.key(100), 0.05, only_zeros=True)


def _alloc_atoms(job) -> int:
    return getattr(job, "n_allocated_atom", job.n_atom)


@dataclass(frozen=True)
class _Port:
    name: str
    inf: Any
    masks: tuple[str, str, str | None, str | None]  # (token, atom, msa, msa_row)
    model: Callable[[], Any]
    large_spec: Assembly
    small_spec: Assembly = SMALL_AA
    featurize: Callable[[Assembly], Any] | None = None
    shrink_match: str = "cannot pad"
    atom_mult: int | None = None
    rejects_unknown: bool = True
    tol: float = 1e-4
    unpad: Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]] | None = None

    def get(self, tag: str = "job"):
        spec = self.large_spec if tag == "job" else self.small_spec
        fn = self.featurize or ALL_ATOM_FEATURIZERS[self.name]
        return _cached(f"{tag}:{self.name}", lambda: fn(spec), f"no {self.name} conformer store")


PORT_MAP: dict[str, _Port] = {
    "boltz2": _Port(
        "boltz2",
        b2_inf,
        ("token_pad_mask", "atom_pad_mask", "msa_mask", None),
        lambda: _cached("model:boltz2", lambda: b2_tiny(seed=0)),
        Assembly([Protein("MKTAYIAK", ids=("A",), unpaired_msa=A3M), Protein("AEKLAQ", ids=("B",))]),
        shrink_match="does not fit",
        atom_mult=B2_WIN,
        rejects_unknown=False,
    ),
    "esmfold2": _Port(
        "esmfold2",
        ef_inf,
        ("token_attention_mask", "atom_attention_mask", "msa_attention_mask", None),
        lambda: _cached("model:esmfold2", _ef_model),
        Assembly([Protein("MKTAYIAKQRQISF"), Protein("GSHMKTAYIAK"), Ligand("ATP")]),
        Assembly([Protein("MKTAYIAKQR"), Ligand("ATP")]),
        featurize=lambda s: ef_inf.features_for_job(s, ccd=EF_CCD if EF_CCD.exists() else None),
        atom_mult=32,
    ),
    "opendde": _Port(
        "opendde",
        od_inf,
        ("token_mask", "atom_mask", "msa_mask", "msa_row_mask"),
        lambda: _cached("model:opendde", lambda: od_tiny(seed=11)),
        Assembly((Protein("MKTAYIAK", unpaired_msa=A3M), Protein("GSHM"), Ligand("EDO"))),
        unpad=od_data.unpad_features,
    ),
    "promera": _Port(
        "promera",
        pm_inf,
        ("token_pad_mask", "atom_pad_mask", "msa_mask", None),
        lambda: _cached("model:promera", lambda: pm_tiny(seed=7)),
        Assembly((Protein("MKTAYIAK", ids="A", unpaired_msa=A3M), Protein("GSHM", ids="B"), Ligand("ATP", ids="C"))),
        atom_mult=32,
    ),
    "promera2": _Port(
        "promera2",
        pm2_inf,
        ("token_pad_mask", "atom_pad_mask", "msa_mask", None),
        lambda: _cached("model:promera2", lambda: pm2_tiny(seed=7, esmc=False)),
        Assembly((Protein("MKTAYIAK", ids="A", unpaired_msa=A3M), Protein("GSHM", ids="B"), Ligand("ATP", ids="C"))),
        atom_mult=32,
    ),
    "protenix2": _Port(
        "protenix2",
        px_inf,
        ("token_mask", "atom_mask", None, "msa_row_mask"),
        _px_model,
        Assembly((Protein("MKTAYIAK", unpaired_msa=A3M), Protein("GSHMEELL"), Ligand("ATP"))),
        featurize=ALL_ATOM_FEATURIZERS["mol1"],  # Protenix2's own conformers are not hosted.
        tol=1e-5,
        unpad=px_data.unpad_features,
    ),
}


def _pad(name: str, f: dict, *, tokens: int, atoms: int, msa_rows: int | None = None, **extra: Any) -> dict:
    if name == "boltz2":
        return b2_inf.pad_features(f, max_tokens=tokens, max_atoms=atoms, max_msa_rows=msa_rows)
    if name == "opendde":
        return od_data.pad_features(f, tokens=tokens, atoms=atoms, msa_rows=msa_rows, **extra)
    return PORT_MAP[name].inf.pad_features(f, tokens=tokens, atoms=atoms, msa_rows=msa_rows)


def _opts(name: str, job, pad: PadTo | None, *, steer: bool = False) -> dict[str, Any]:
    s, base = 1 if steer else 2, {"precision": "fp32", "pad_to": pad}
    if name == "boltz2":
        cfg = b2_inf.InferenceConfig(recycling_steps=0, sampling_steps=2, diffusion_samples=s)
        return base | {"cfg": cfg, "kernel": "xla"}
    if name == "esmfold2":
        extra = {"lm_dropout": 0.0} if steer else {}
        return base | {
            "sampler": ef_inf.SamplerConfig(2 if steer else 3, s),
            "recycling_steps": 0 if steer else 1,
            "trimul_kernel": "xla",
            "lm_hidden_states": random_lm_states(job.n_token),
            **extra,
        }
    if name == "opendde":
        return base | {"sampler": SamplerConfig(2, s), "recycling_steps": 0, **XLA}
    if name == "promera":
        cfg = pm_inf.InferenceConfig(recycling_steps=0, diffusion_steps=2, diffusion_samples=s)
        return base | {"cfg": cfg, "kernel": "xla"}
    if name == "promera2":
        cfg = pm2_inf.InferenceConfig(recycling_steps=0, diffusion_steps=2, diffusion_samples=s)
        return base | {"cfg": cfg, "kernel": "xla", "lm_hidden_states": pm2_lm_states(job.n_token)}
    return base | {
        "sampler": SamplerConfig(2 if steer else 3, s),
        "recycling_steps": 0 if steer else 1,
        "msa_sampling": False,
        "mc_dropout": False,
        **XLA,
    }


def _ef_junk(features: dict[str, np.ndarray], tokens: int, atoms: int, rows: int) -> dict[str, np.ndarray]:
    padded = ef_inf.pad_features(features, tokens=tokens, atoms=atoms, msa_rows=rows)
    rng, n, a = np.random.default_rng(0), len(features["token_index"]), len(features["ref_pos"])
    skip = {
        "token_bonds",
        "token_attention_mask",
        "atom_attention_mask",
        "msa_attention_mask",
        "atom_to_token",
        "distogram_atom_idx",
    }
    for k, v in padded.items():
        if k not in skip:
            out = np.ones(v.shape, bool)
            if k in ("msa", "has_deletion", "deletion_value"):
                out[: features[k].shape[0], :n] = False
            else:
                out[: (n if v.shape[0] == tokens else a)] = False
            noise = rng.integers(1, 4, v.shape) if v.dtype.kind in "iu" else rng.normal(size=v.shape)
            padded[k] = np.where(out, noise.astype(v.dtype), v)
    return padded


def _run_boltz2(model, features: dict, draws: SamplerDraws, *, masked: bool = True, break_masks: bool = False):
    w = b2_inf.token_atom_features(features)["token_atom_index"].shape[1]
    extra = b2_inf.confidence_features(features, num_chains=2) | b2_inf.token_atom_features(features, width=w)
    feats = b2_inf._device_feats(features | extra)
    if break_masks:
        feats |= {k: jnp.ones_like(feats[k]) for k in ("token_pad_mask", "atom_pad_mask", "msa_mask")}
    diff = b2_inf.InferenceConfig(sampling_steps=3).diffusion

    @eqx.filter_jit
    def _step(m, f, d):
        t = m.trunk(f, recycling_steps=0, templates=False, kernel="xla")
        x = b2_sample(
            m.structure_module,
            m.score_context(f, t),
            diff,
            num_samples=2,
            num_steps=3,
            key=jax.random.key(7),
            draws=d,
            masked_centering=masked,
        )
        return {"s": t.s, "z": t.z, "coords": x, **m.confidence(f, t, x, kernel="xla")}

    return _step(model, feats, draws)


def _run_promera(model, features: dict, draws: SamplerDraws, *, masked: bool = True, break_masks: bool = False):
    feats = {k: jnp.asarray(v) for k, v in features.items()}
    if break_masks:
        feats |= {k: jnp.ones_like(feats[k]) for k in ("token_pad_mask", "atom_pad_mask", "msa_mask")}
    diff = pm_inf.InferenceConfig(diffusion_steps=3).diffusion

    @eqx.filter_jit
    def _step(m, f, d):
        t = m.pairformer_forward(f, 2, key=jax.random.key(0), kernel="xla")
        ctx = m.structure_module.score_model.context(f, t.s_inputs, t.s, t.z, t.relpos, 2)
        x = pm_sample(
            m.structure_module,
            f,
            ctx,
            diff,
            num_samples=2,
            num_steps=3,
            key=jax.random.key(0),
            masked_centering=masked,
            draws=d,
        )
        conf = jax.lax.map(lambda s: m.sm_confidence_module(f, t, s, kernel="xla"), x)
        cont = jax.lax.map(lambda s: m.contact_module(f, t, s, kernel="xla"), x)
        return {
            "s": t.s,
            "z": t.z,
            "distogram_logits": t.distogram_logits,
            "coords": x,
            **{k: conf[k] for k in ("plddt", "pae", "pde")},
            **{k: cont[k] for k in ("contact_logits", "pred_dist")},
        }

    return _step(model, feats, draws)


def _run_promera2(
    model,
    features: dict,
    lm: jax.Array,
    draws: SamplerDraws,
    *,
    masked: bool = True,
    break_masks: bool = False,
):
    feats = {k: jnp.asarray(v) for k, v in features.items()}
    if break_masks:
        feats |= {k: jnp.ones_like(feats[k]) for k in ("token_pad_mask", "atom_pad_mask", "msa_mask")}
    diff = pm2_inf.InferenceConfig(diffusion_steps=3).diffusion

    @eqx.filter_jit
    def _step(m, f, h, d):
        t = m.pairformer_forward(f, 2, key=jax.random.key(0), hidden_states=h, kernel="xla")
        ctx = m.structure_module.score_model.context(f, t.s_inputs, t.z, t.relpos, 2)
        x = pm2_sample(
            m.structure_module,
            f,
            ctx,
            diff,
            num_samples=2,
            num_steps=3,
            key=jax.random.key(0),
            masked_centering=masked,
            draws=d,
        )
        conf = jax.lax.map(lambda s: m.sm_confidence_module(f, t, s, kernel="xla"), x)
        trunk_conf = m.trunk_confidence_module(f, t, kernel="xla")
        return {
            "z": t.z,
            "distogram_logits": t.distogram_logits,
            "coords": x,
            "pae": conf["pae"],
            "trunk_pae": trunk_conf["pae"],
        }

    return _step(model, feats, lm, draws)


def _run_esmfold2(model, features: dict, lm: jax.Array, *, rows: int, break_masks: bool = False):
    f = {k: jnp.asarray(features[k]) for k in ef_inf._MODEL_KEYS if k in features}
    if break_masks:
        f |= {k: jnp.ones_like(f[k]) for k in ("token_attention_mask", "atom_attention_mask", "msa_attention_mask")}
    n, a, inputs = f["token_index"].shape[0], f["ref_pos"].shape[0], model.embed_inputs(f)
    init = model.draw_parcae_init(jax.random.key(7), n) if hasattr(model, "draw_parcae_init") else None
    draws = EsmDraws(parcae_init=init, msa_row_indices=jnp.tile(jnp.arange(rows), (3, 1)))
    z = model.trunk(f, inputs, lm, draws, num_loops=2, lm_dropout=0.0, kernel="xla")
    sched = model.structure_head.schedule(4)
    coords = model.sample_structures(f, inputs, z, sched, draw_sampler_noise(jax.random.key(3), sched.num_steps, a, 1))
    intra = jnp.asarray(ef_inf.intra_token_index(np.asarray(f["atom_to_token"])))
    scores = model.score(f, inputs, z, coords, intra, kernel="xla")
    return {"z": z, "distogram": model.distogram(z), "coords": coords, **scores}


def _run_port_stages(port_name: str, *, break_masks: bool = False):
    p = PORT_MAP[port_name]
    job, model = p.get(), p.model()
    n, a, m = job.n_token, _alloc_atoms(job), job.features["msa"].shape[0]
    if port_name == "boltz2":
        padded = _pad(port_name, job.features, tokens=n + 8, atoms=a + 64, msa_rows=m + 3)
        return (
            _run_boltz2(model, job.features, sampler_draws(a, seed=7)),
            _run_boltz2(model, padded, sampler_draws(a, 64, seed=7), break_masks=break_masks),
        )
    if port_name == "esmfold2":
        lm = random_lm_states(n)
        padded = (
            _pad(port_name, job.features, tokens=n + 9, atoms=a + 96, msa_rows=m + 4)
            if break_masks
            else _ef_junk(job.features, n + 9, a + 96, m + 4)
        )
        lm_p = jnp.zeros((n + 9, *lm.shape[1:])).at[:n].set(lm)
        return (
            _run_esmfold2(model, job.features, lm, rows=m),
            _run_esmfold2(model, padded, lm_p, rows=m, break_masks=break_masks),
        )
    if port_name == "opendde":

        def _od(pad_to, draws, bm):
            arrays, st = od_inf._prepare(
                model,
                job,
                jax.random.key(0),
                sampler=SamplerConfig(3, 2),
                recycling_steps=1,
                precision="fp32",
                pad_to=pad_to,
                **XLA,
            )
            rb, struct, sb, msa, tmpl, rep, tokatom, _ = arrays
            if bm:
                rb |= {"token_mask": jnp.ones_like(rb["token_mask"]), "atom_mask": jnp.ones_like(rb["atom_mask"])}
                struct |= {"token_mask": jnp.ones_like(struct["token_mask"])}
                sb |= {"atom_mask": jnp.ones_like(sb["atom_mask"])}
            tf, tm = (None, None) if tmpl is None else tmpl

            @eqx.filter_jit
            def _step(mod, r, s_, sb_, ms, f_, u_, rp, ta, d):
                t = mod.embed_trunk(
                    r,
                    n_token=st["n_token"],
                    n_cycle=st["n_cycle"],
                    template_features=f_,
                    template_multiplicity=u_,
                    msa=ms,
                    **XLA,
                )
                exp, bias = mod.expand_structural_tokens(t, s_, role_pairs=st["role_pairs"], **XLA)
                x = mod.sample_coordinates(
                    sb_, exp, key=jax.random.key(0), config=st["sampler"], extra_attn_bias=bias, draws=d
                )
                c = od_inf._confidence_stage(mod, t, x, rp, r["atom_to_token_idx"], ta, r.get("token_mask"), **XLA)
                return {
                    "z": t.z,
                    "s": t.s,
                    "distogram": mod.distogram_head(t.z.astype(jnp.float32)),
                    "s_exp": exp.s,
                    "z_exp": exp.z,
                    "coords": x,
                    "pae": c.pae,
                    "pde": c.pde,
                    "plddt": c.plddt,
                    "resolved": c.resolved,
                }

            out = _step(model, rb, struct, sb, msa, tf, tm, rep, tokatom, draws)
            assert all(out[k] is not None for k in ("pae", "pde", "plddt", "resolved"))
            return out

        pt = PadTo(n + 6, a + 27, m + (0 if break_masks else 4), structural_tokens=job.n_structural_token + 13)
        return _od(None, sampler_draws(a, seed=5), False), _od(pt, sampler_draws(a, 27, seed=5), break_masks)
    if port_name == "promera":
        padded = _pad(port_name, job.features, tokens=n + 9, atoms=a + 64, msa_rows=m + 5)
        return (
            _run_promera(model, job.features, sampler_draws(a, seed=9)),
            _run_promera(model, padded, sampler_draws(a, 64, seed=9), break_masks=break_masks),
        )
    if port_name == "promera2":
        lm = pm2_lm_states(n)
        lm_p = jnp.zeros((n + 9, *lm.shape[1:]), lm.dtype).at[:n].set(lm)
        padded = _pad(port_name, job.features, tokens=n + 9, atoms=a + 64, msa_rows=m + 5)
        return (
            _run_promera2(model, job.features, lm, sampler_draws(a, seed=9)),
            _run_promera2(model, padded, lm_p, sampler_draws(a, 64, seed=9), break_masks=break_masks),
        )
    pm = 0 if break_masks else 3
    padded, rows = _pad(port_name, job.features, tokens=n + 7, atoms=a + 41, msa_rows=m + pm), np.ones((2, m), bool)
    b0, b1 = px_inf.model_inputs(job.features), px_inf.model_inputs(padded)
    if break_masks:
        b1 |= {"token_mask": jnp.ones_like(b1["token_mask"]), "atom_mask": jnp.ones_like(b1["atom_mask"])}

    @eqx.filter_jit
    def _px(mod, b, r, d):
        t = mod.embed_trunk(b, PxDraws(r, jnp.asarray(False)), **XLA)
        x = mod.sample_coordinates(b, t, key=jax.random.key(0), config=SamplerConfig(4, 2), draws=d)
        c = mod.confidence(b, t, x, **XLA)
        return {"z": t.z, "s": t.s, "coords": x, "pae": c.pae, "plddt": c.plddt}

    r1 = jnp.asarray(np.pad(rows, ((0, 0), (0, pm))))
    return _px(model, b0, jnp.asarray(rows), sampler_draws(a, num_steps=4, seed=3)), _px(
        model, b1, r1, sampler_draws(a, 41, num_steps=4, seed=3)
    )


# ---------------------------------------------------------------------------
# Six shared cross-port padding invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("port_name", PORTS)
def test_pad_features_grows_axes_and_rejects_invalid(port_name: str) -> None:
    p, job = PORT_MAP[port_name], PORT_MAP[port_name].get()
    f, n, a, m = job.features, job.n_token, _alloc_atoms(job), job.features["msa"].shape[0]
    dt, da, dm = 7, (p.atom_mult or 19) * 2, 4
    extra = {"structural_tokens": job.n_structural_token + 11} if port_name == "opendde" else {}
    padded = _pad(port_name, f, tokens=n + dt, atoms=a + da, msa_rows=m + dm, **extra)
    assert (len(padded["ref_pos"]), padded["msa"].shape[:2]) == (a + da, (m + dm, n + dt))
    for k, orig in f.items():
        o, after = np.asarray(orig), np.asarray(padded[k])
        assert after.dtype == o.dtype, k
        if k not in ("d_lm", "v_lm"):
            np.testing.assert_array_equal(after[tuple(slice(0, s) for s in o.shape)], o, err_msg=k)
    tm_k, am_k, mm_k, rm_k = p.masks
    tm, am = np.asarray(padded[tm_k]), np.asarray(padded[am_k])
    assert (bool(tm[:n].all()), bool(tm[n:].any()), bool(am[a:].any())) == (True, False, False)
    if am_k in f:
        np.testing.assert_array_equal(am[:a], np.asarray(f[am_k]))
    else:
        assert am[:a].all()
    if rm_k:
        rm = np.asarray(padded[rm_k])
        assert (bool(rm[:m].all()), bool(rm[m:].any())) == (True, False)
    if mm_k:
        mm = np.asarray(padded[mm_k])
        assert (bool(mm[m:].any()), bool(mm[:, n:].any())) == (False, False)
    if p.unpad is not None:
        restored = p.unpad(padded)
        for k, orig in f.items():
            np.testing.assert_array_equal(restored[k], orig, err_msg=k)
    if port_name == "opendde":
        s, sm = job.n_structural_token, padded["structural_token_mask"]
        assert (len(padded["structural_token_index"]), bool(sm[:s].all()), bool(sm[s:].any())) == (s + 11, True, False)
        np.testing.assert_array_equal(od_data.unpad_features(f)["token_index"], f["token_index"])
        no_m = od_data.pad_features(
            {k: v for k, v in f.items() if k != "msa_mask"},
            tokens=n + 3,
            atoms=a + 5,
            structural_tokens=s + 6,
            msa_rows=m + 2,
        )
        assert (no_m["msa_mask"].shape, bool(no_m["msa_mask"][m:].any()), bool(no_m["msa_mask"][:, n:].any())) == (
            (m + 2, n + 3),
            False,
            False,
        )
    elif port_name == "boltz2":
        assert np.all(np.asarray(padded["msa"])[:, n:] == b2_inf.const.token_ids["-"])
        for k in ("asym_id", "res_type", "token_bonds", "profile", "frames_idx"):
            arr = np.asarray(padded[k])
            assert np.all(np.take(arr, range(n, n + dt), axis=arr.shape.index(n + dt)) == 0), k
        for k in ("ref_pos", "ref_element", "atom_to_token", "ref_space_uid"):
            assert np.all(np.asarray(padded[k])[a:] == 0), k
        same = b2_inf.pad_features(f)
        assert set(same) == set(f)
        assert all(np.array_equal(np.asarray(same[k]), np.asarray(v)) for k, v in f.items())
    elif port_name == "promera":
        cond_arg = pm_data.DistanceConditioning(np.zeros((5, 3), np.float32), np.ones(5, bool))
        cond = pm_inf.features_for_job(SMALL_AA, rng=np.random.RandomState(0), conditioning=cond_arg)
        cp = pm_inf.pad_features(cond.features, tokens=9, atoms=cond.n_allocated_atom + 32)
        assert (cp["distogram_emb"].shape, cp["distogram_mask"].shape) == ((9, 9), (9, 9))
        assert (bool(cp["distogram_mask"][5:].any()), bool(cp["distogram_mask"][:, 5:].any())) == (False, False)
    elif port_name == "promera2":
        assert np.all(np.asarray(padded["esmc_crop_to_input"])[n:] == -1)
        assert np.all(np.asarray(padded["is_anti_epitope"])[n:] == 0)
    for bad_t, bad_a in ((n - 1, a), (n, a - (p.atom_mult or 1))):
        with pytest.raises(ValueError, match=p.shrink_match):
            _pad(port_name, f, tokens=bad_t, atoms=bad_a)
    if p.atom_mult:
        with pytest.raises(ValueError, match=f"multiple of {p.atom_mult}"):
            _pad(port_name, f, tokens=n, atoms=a + 1)
    if p.rejects_unknown:
        with pytest.raises(ValueError, match="classify it"):
            _pad(port_name, f | {"unknown_feature": np.zeros(n)}, tokens=n, atoms=a)


@pytest.mark.parametrize("port_name", PORTS)
def test_padded_stages_match_unpadded(port_name: str, on_cpu) -> None:
    del on_cpu
    p, job = PORT_MAP[port_name], PORT_MAP[port_name].get()
    plain, grown = _run_port_stages(port_name)
    for k, want in plain.items():
        w, g = np.asarray(want), np.asarray(grown[k])
        sl = (slice(None), slice(0, job.n_atom)) if k == "coords" else tuple(slice(0, s) for s in w.shape)
        assert relative_deviation(g[sl], w[sl] if k == "coords" else w) < p.tol, k
    if port_name == "esmfold2":
        assert min(float(np.std(np.asarray(v))) for v in plain.values()) > 0


@pytest.mark.parametrize("port_name", PORTS)
def test_breaking_masks_changes_outputs(port_name: str, on_cpu) -> None:
    del on_cpu
    n = PORT_MAP[port_name].get().n_token
    plain, broken = _run_port_stages(port_name, break_masks=True)
    assert relative_deviation(broken["z"][:n, :n], plain["z"]) > 1e-3


@pytest.mark.parametrize("port_name", PORTS)
def test_precompile_and_predict_with_pad_to_fit(port_name: str, on_cpu) -> None:
    del on_cpu
    p = PORT_MAP[port_name]
    small, large, model = p.get("small"), p.get(), p.model()
    pad = PadTo.fit([small, large])
    assert pad.tokens == large.n_token
    if port_name == "opendde":
        assert (pad.atoms, pad.structural_tokens, pad.msa_rows) == (
            large.n_atom,
            large.n_structural_token,
            large.features["msa"].shape[0],
        )
    elif port_name in ("promera", "promera2"):
        pad = replace(pad, tokens=pad.tokens + 4, atoms=pad.atoms + 32)
    elif port_name == "protenix2":
        pad = replace(pad, tokens=pad.tokens + 5, atoms=pad.atoms + 20, msa_rows=max(pad.msa_rows or 0, 8))

    p.inf.compilation_cache.clear()
    p.inf.precompile(eqx.filter_eval_shape(lambda: model), small, **_opts(port_name, small, pad))
    assert len(p.inf.compilation_cache) == 1
    for item in (small, large):
        res = p.inf.predict(model, item, key=0, **_opts(port_name, item, pad))
        exp_a = item.n_allocated_atom if port_name == "esmfold2" else item.n_atom
        assert (res.coords.shape, res.distogram_logits.shape[:2], bool(np.isfinite(np.asarray(res.coords)).all())) == (
            (2, exp_a, 3),
            (item.n_token, item.n_token),
            True,
        )
        if res.confidence.pae is not None:
            assert res.confidence.pae.shape == (2, item.n_token, item.n_token)
        if port_name == "opendde":
            assert res.confidence.pae_logits is None
        elif port_name == "esmfold2":
            assert (len(res.summaries), res.confidence.plddt_atom.shape) == (2, (2, item.n_atom))
            assert np.isfinite([s.plddt for s in res.summaries]).all()
    assert len(p.inf.compilation_cache) == 1

    plain = p.inf.predict(model, large, key=0, **_opts(port_name, large, None))
    if port_name == "boltz2":
        p1 = p.inf.predict(model, large, key=0, **_opts(port_name, large, replace(pad, chains=2, token_atoms=14)))
        wider = PadTo(large.n_token + 20, _alloc_atoms(large) + 128, chains=2, token_atoms=14)
        p2 = p.inf.predict(model, large, key=0, **_opts(port_name, large, wider))
        assert relative_deviation(p1.distogram_logits, plain.distogram_logits) < p.tol
        assert (p1.coords.shape, relative_deviation(p1.coords, p2.coords) < p.tol) == (p2.coords.shape, True)
        for fld in ("plddt_token", "pae", "pde", "ptm", "iptm", "ranking_score", "chain_pair_iptm"):
            a, b = getattr(p1.confidence, fld), getattr(p2.confidence, fld)
            tol = 5e-3 if fld in ("pae", "pde") else p.tol
            assert (a.shape, relative_deviation(a, b) < tol) == (b.shape, True), fld
        for k, v in p1.confidence.extra.items():
            other = p2.confidence.extra[k]
            assert (v.shape, relative_deviation(v, other) < 5e-3) == (other.shape, True), k
    else:
        chk = (
            PadTo(large.n_token + 4, large.n_atom + 16, msa_rows=large.features["msa"].shape[0] + 2)
            if port_name == "opendde"
            else pad
        )
        padded = p.inf.predict(model, large, key=0, **_opts(port_name, large, chk))
        assert (padded.coords.shape, relative_deviation(padded.distogram_logits, plain.distogram_logits) < p.tol) == (
            plain.coords.shape,
            True,
        )


@pytest.mark.parametrize("port_name", PORTS)
def test_steered_predict_with_pad_to(port_name: str, on_cpu) -> None:
    del on_cpu
    p = PORT_MAP[port_name]
    job, model = p.get(), p.model()
    obj, cfg = PairContacts([[0, 5]], cutoff=6.0), SteeringConfig(steps=2, lr=0.05, release=1)
    kw: dict[str, Any] = {
        "tokens": job.n_token + 6,
        "atoms": _alloc_atoms(job) + (p.atom_mult * 2 if p.atom_mult else 20),
        "msa_rows": job.features["msa"].shape[0] + 3,
    }
    if port_name == "opendde":
        kw["structural_tokens"] = job.n_structural_token + 10
    elif port_name == "boltz2":
        kw["chains"] = 2
    plain, r0 = p.inf.steered_predict(
        model, job, objective=obj, config=cfg, key=0, **_opts(port_name, job, None, steer=True)
    )
    padded, r1 = p.inf.steered_predict(
        model, job, objective=obj, config=cfg, key=0, **_opts(port_name, job, PadTo(**kw), steer=True)
    )
    assert (padded.coords.shape, padded.distogram_logits.shape) == (plain.coords.shape, plain.distogram_logits.shape)
    for attr in ("loss_at_zero_offset", "loss_before_release", "loss_after_release"):
        assert getattr(r1, attr) == pytest.approx(getattr(r0, attr), abs=1e-4), attr


def _px_non_prefix_features() -> dict[str, Any]:
    nt, na = 4, 5
    a2t, idx = np.array([0, 1, 0, 2, 3], np.int32), np.arange(nt, dtype=np.int32)
    zeros: list[tuple[tuple[int, ...], Any, tuple[str, ...]]] = [
        ((nt,), np.int32, ("asym_id", "entity_id", "sym_id")),
        ((na,), np.int32, ("atom_to_tokatom_idx", "is_ligand")),
        ((nt, 32), np.float32, ("restype", "profile")),
        ((2, nt), np.float32, ("has_deletion", "deletion_value")),
        ((1, nt, nt), np.float32, ("template_pseudo_beta_mask", "template_backbone_frame_mask")),
    ]
    return {k: np.zeros(sh, dt) for sh, dt, ks in zeros for k in ks} | {
        "token_index": idx,
        "residue_index": idx,
        "has_frame": np.ones(nt, np.int32),
        "deletion_mean": np.zeros(nt, np.float32),
        "token_bonds": np.zeros((nt, nt), np.float32),
        "token_mask": np.array([True, False, True, False]),
        "msa": np.zeros((2, nt), np.int8),
        "msa_row_mask": np.ones(2, bool),
        "template_aatype": np.zeros((1, nt), np.int32),
        "template_unit_vector": np.zeros((1, nt, nt, 3), np.float32),
        "template_distogram": np.zeros((1, nt, nt, 39), np.uint8),
        "ref_charge": np.zeros(na, np.float32),
        "ref_pos": np.zeros((na, 3), np.float32),
        "ref_element": np.zeros((na, 128), np.float32),
        "ref_atom_name_chars": np.zeros((na, 256), np.float32),
        "ref_space_uid": a2t,
        "atom_to_token_idx": a2t,
        "ref_mask": np.ones(na, np.float32),
        "distogram_rep_atom_mask": np.array([1, 1, 0, 1, 1], np.int32),
        "atom_mask": np.array([True, False, True, True, False]),
    }


def _gap_2res(feats: dict, n_atom: int, tok_k: str, atm_k: str, a2t_k: str) -> tuple[dict, np.ndarray, np.ndarray]:
    am, a2t = feats[atm_k].copy(), np.where(feats[a2t_k] == 1, 2, feats[a2t_k])
    am[[1, n_atom]], a2t[n_atom] = [False, True], 0
    return dict(feats) | {tok_k: np.array([True, False, True, False]), atm_k: am, a2t_k: a2t}, am, a2t


@pytest.mark.parametrize("port_name", ["opendde", "promera", "promera2", "protenix2"])
def test_non_prefix_masks_compact_outputs_and_metadata(port_name: str, monkeypatch, on_cpu) -> None:
    del on_cpu
    if port_name in ("promera", "promera2"):
        PORT_MAP[port_name].get()
        model = PORT_MAP[port_name].model()
        inf = pm_inf if port_name == "promera" else pm2_inf
        base = inf.features_for_job(Assembly((Protein("AA", ids="A"),)), rng=np.random.RandomState(2))
        pad_f = inf.pad_features(base.features, tokens=4, atoms=base.n_allocated_atom + 32)
        feats, _, a2t = _gap_2res(pad_f, base.n_atom, "token_pad_mask", "atom_pad_mask", "atom_to_token")
        feats |= {
            "frames_mask": np.array([1, 0, 1, 0], np.int32),
            "token_to_rep_atom": np.array([0, 0, int(np.flatnonzero(a2t == 2)[0]), 0], np.int32),
        }
        gapped = inf.JobFeatures(feats, base.atom_array, base.structure, base.host, components=base.components)
        stats = patch_fake_stages(monkeypatch, inf, "_compiled", pos=1)
        cfg = inf.InferenceConfig(recycling_steps=0, diffusion_steps=2, diffusion_samples=2)
        extra_kw: dict[str, Any] = {"lm_hidden_states": pm2_lm_states(4)} if port_name == "promera2" else {}
        out = inf.predict(
            model,
            gapped,
            cfg=cfg,
            kernel="xla",
            precision="fp32",
            keep_confidence_logits=True,
            pad_to=PadTo(6, gapped.n_allocated_atom + 32),
            **extra_kw,
        )
        if port_name == "promera":
            assert out.confidence.plddt_logits is not None
            assert out.confidence.plddt_logits.shape[:2] == (2, 2)
        else:
            assert out.confidence.plddt_logits is None
        assert out.distogram_distribution.token_mask.tolist() == [True, True]
        assert (len(out.samples()), out.samples()[0].n_atom) == (2, base.n_atom)
        n_atom = base.n_atom
    else:
        monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "1")
        monkeypatch.setenv("MUFOLD_STREAM_CONFIDENCE_ABOVE", "0")
        if port_name == "opendde":
            PORT_MAP["opendde"].get()
            model = PORT_MAP["opendde"].model()
            base = od_data.features_for_job(Assembly((Protein("AA"),)), rng=np.random.default_rng(0))
            pad_f = od_data.pad_features(
                base.features, tokens=4, atoms=base.n_atom + 2, structural_tokens=base.n_structural_token + 2
            )
            feats, am, a2t = _gap_2res(pad_f, base.n_atom, "token_mask", "atom_mask", "atom_to_token_idx")
            rm = feats["distogram_rep_atom_mask"].copy()
            rm[1], a2t[1] = 1, 1
            feats |= {"distogram_rep_atom_mask": rm, "atom_to_token_idx": a2t}
            gapped = od_data.JobFeatures(feats, base.atom_array)
            rep = np.asarray(od_inf._prepare(model, gapped, 0, precision="fp32", **XLA)[0][5])
            assert (rep[0] != 1, bool(am[rep[0]]), bool(am[rep[2]])) == (True, True, True)
            inf_mod, target, expected_calls, n_atom = od_inf, od_inf, [1, 1, 1, 1, 2], base.n_atom
        else:
            feats, model = _px_non_prefix_features(), _px_model()
            assert px_rep_atoms(feats).tolist() == [0, 0, 3, 0]
            gapped = px_inf.JobFeatures(feats, AtomArray(3))
            inf_mod, target, expected_calls, n_atom = px_inf, px_inf.predict, [1, 1, 2], 3
        stats = patch_fake_stages(monkeypatch, target, "_executables")
        out = inf_mod.predict(
            model, gapped, precision="fp32", keep_confidence_logits=True, sampler=SamplerConfig(1, 2), **XLA
        )
        assert stats["calls"] == expected_calls
        if port_name == "protenix2":
            np.testing.assert_array_equal(out.distogram_distribution.atom_token, [0, 0, 1])

    assert stats["slice_views"] > 0
    assert (isinstance(out.coords, np.ndarray), out.coords.shape) == (True, (2, n_atom, 3))
    assert (isinstance(out.distogram_logits, np.ndarray), out.distogram_logits.shape[:2]) == (True, (2, 2))
    assert (isinstance(out.confidence.pae_logits, np.ndarray), out.confidence.pae_logits.shape[:3]) == (True, (2, 2, 2))
    atom_token = out.distogram_distribution.atom_token
    assert (isinstance(atom_token, np.ndarray), int(atom_token.max())) == (True, 1)


# ---------------------------------------------------------------------------
# Model-specific edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("port_name", ["boltz2", "promera", "promera2"])
def test_masked_centering_keeps_rollout_invariant_to_atom_padding(port_name: str) -> None:
    p = PORT_MAP[port_name]
    job, model = p.get(), p.model()
    n, a_alloc, a_real = job.n_token, _alloc_atoms(job), job.n_atom
    padded, base = _pad(port_name, job.features, tokens=n, atoms=a_alloc + 64), sampler_draws(a_alloc, seed=9)
    noisy = SamplerDraws(
        jnp.concatenate([base.init_noise, jax.random.normal(jax.random.key(42), (2, 64, 3))], axis=1),
        jnp.concatenate([base.noise, jax.random.normal(jax.random.key(43), (2, 3, 64, 3))], axis=2),
        base.rotation,
        base.translation,
    )
    if port_name == "promera2":
        lm = pm2_lm_states(n)

        def run(m_, f_, d_, *, masked):
            return _run_promera2(m_, f_, lm, d_, masked=masked)
    else:
        run = _run_boltz2 if port_name == "boltz2" else _run_promera
    m0 = run(model, job.features, base, masked=True)["coords"][:, :a_real]
    m1 = run(model, padded, noisy, masked=True)["coords"][:, :a_real]
    u0 = run(model, job.features, base, masked=False)["coords"][:, :a_real]
    u1 = run(model, padded, noisy, masked=False)["coords"][:, :a_real]
    assert relative_deviation(m1, m0) < 1e-4
    assert relative_deviation(u1, u0) > 1e-2


def test_boltz2_token_atom_width_fit_and_abstract_device_feats() -> None:
    job = PORT_MAP["boltz2"].get()
    base = job.features
    nat_tok = b2_inf.token_atom_features(base)
    nat = nat_tok["token_atom_index"].shape[1]
    wider = b2_inf.token_atom_features(base, width=nat + 5)
    assert (wider["token_atom_index"].shape[1], bool(np.all(wider["token_atom_mask"][:, nat:] == 0))) == (nat + 5, True)
    np.testing.assert_array_equal(wider["token_atom_mask"][:, :nat], nat_tok["token_atom_mask"])
    with pytest.raises(ValueError, match="below the largest"):
        b2_inf.token_atom_features(base, width=nat - 1)

    padded = b2_inf.pad_features(base, max_tokens=job.n_token + 16, max_atoms=job.n_allocated_atom + 64)
    merged = padded | b2_inf.confidence_features(padded, num_chains=2) | b2_inf.token_atom_features(padded, width=14)
    c, a = b2_inf._device_feats(merged), b2_inf._device_feats(merged, abstract=True)
    assert set(a) == set(c)
    assert all((a[k].shape, a[k].dtype) == (c[k].shape, c[k].dtype) for k in c)
    assert (c["atom_to_token"].ndim, c["token_to_rep_atom"].ndim, c["msa"].dtype, c["msa_mask"].dtype) == (
        1,
        1,
        jnp.int8,
        jnp.uint8,
    )

    specs = [
        Assembly([Protein("MKTAYIAKQR", ids=("A",))]),
        Assembly([Protein("MKTAYIAKQRQISFVK", ids=("A",)), Protein("AEKLAQEAIRLVKE", ids=("B",))]),
    ]
    fit = PadTo.fit(specs, featurize=b2_inf.features_for_job)
    assert (fit.atoms % B2_WIN, fit.chains, fit.tokens) == (0, 2, b2_inf.features_for_job(specs[1]).n_token)
    for spec in specs:
        feats = b2_inf.features_for_job(spec, max_tokens=fit.tokens, max_atoms=fit.atoms).features
        assert (len(feats["token_pad_mask"]), len(feats["atom_pad_mask"])) == (fit.tokens, fit.atoms)


def test_esmfold2_release_junk_lm_length_and_deep_msa() -> None:
    small = PORT_MAP["esmfold2"].get("small")
    n, a, rows = small.n_token, small.n_allocated_atom, small.features["msa"].shape[0]
    lm = random_lm_states(n)
    junk = _ef_junk(small.features, n + 9, a + 96, rows + 4)
    lm_pad = jnp.zeros((n + 9, *lm.shape[1:])).at[:n].set(lm)
    rel = _ef_model("release")
    want, got = _run_esmfold2(rel, small.features, lm, rows=rows), _run_esmfold2(rel, junk, lm_pad, rows=rows)
    assert all(
        relative_deviation(np.asarray(got[k])[tuple(slice(0, s) for s in np.asarray(w).shape)], w) < 1e-4
        for k, w in want.items()
    )
    assert min(float(np.std(np.asarray(v))) for v in want.values()) > 0

    release, opts = ef_tiny("release"), _opts("esmfold2", small, None)
    plain = ef_inf.predict(release, small, key=1, **opts)
    padded = ef_inf.predict(release, small, key=1, **(opts | {"pad_to": PadTo(n + 7, a + 64, 1)}))
    assert (padded.coords.shape, padded.distogram_logits.shape, padded.confidence.plddt_atom.shape) == (
        plain.coords.shape,
        plain.distogram_logits.shape,
        (2, small.n_atom),
    )

    quick = {"sampler": ef_inf.SamplerConfig(3, 1), "recycling_steps": 1, "precision": "fp32", "trimul_kernel": "xla"}
    esmc = ef_tiny("experimental", esmc=True)
    res = ef_inf.predict(esmc, small, key=1, pad_to=PadTo(n + 5, a + 32, 1, lm_length=128), **quick)
    assert (res.coords.shape, bool(np.isfinite(np.asarray(res.coords)).all())) == ((1, a, 3), True)
    with pytest.raises(ValueError, match="cannot pad"):
        ef_inf.predict(esmc, small, key=1, pad_to=PadTo(n, a, 1, lm_length=8), **quick)
    exp = ef_tiny("experimental")
    for bad_pad, msg in ((PadTo(n - 1, a), "cannot pad"), (PadTo(n, 100), "multiple of 32")):
        with pytest.raises(ValueError, match=msg):
            ef_inf.predict(exp, small, key=1, lm_hidden_states=lm, pad_to=bad_pad, **quick)
    deep = ef_inf.predict(exp, small, key=1, lm_hidden_states=lm, pad_to=PadTo(n, a, msa_rows=32), **quick)
    assert (deep.coords.shape, bool(np.isfinite(np.asarray(deep.coords)).all())) == ((1, a, 3), True)


def test_opendde_templates_and_pre_padded_features() -> None:
    job, model = PORT_MAP["opendde"].get(), PORT_MAP["opendde"].model()
    opts = _opts("opendde", job, None, steer=True)
    tmpl = synthetic_backbone_template("ACDEF", chain_id="A")
    templated = od_data.features_for_job(Assembly((Protein("ACDEF", templates=[tmpl]),)), rng=np.random.default_rng(2))
    assert templated.has_templates
    t_pad = PadTo(templated.n_token + 5, templated.n_atom + 16, structural_tokens=templated.n_structural_token + 10)
    t_got = od_inf.predict(model, templated, key=0, **(opts | {"pad_to": t_pad})).distogram_logits
    assert relative_deviation(t_got, od_inf.predict(model, templated, key=0, **opts).distogram_logits) < 1e-4

    pre_padded = replace(
        job,
        features=od_data.pad_features(
            job.features,
            tokens=job.n_token + 4,
            atoms=job.n_atom + 15,
            structural_tokens=job.n_structural_token + 8,
            msa_rows=job.features["msa"].shape[0] + 2,
        ),
    )
    plain, res = od_inf.predict(model, job, key=0, **opts), od_inf.predict(model, pre_padded, key=0, **opts)
    assert (res.coords.shape, res.distogram_logits.shape, res.distogram_distribution.logits.shape) == (
        plain.coords.shape,
        plain.distogram_logits.shape,
        plain.distogram_distribution.logits.shape,
    )
    assert relative_deviation(res.distogram_logits, plain.distogram_logits) < 1e-4


def test_protenix2_msa_draws_template_folding_and_abstract_inputs(on_cpu) -> None:
    del on_cpu
    from mufold.nn.alphafold3.template import fold_template_slots

    job, model = PORT_MAP["protenix2"].get(), _px_model()
    m = job.features["msa"].shape[0]
    padded = px_inf.pad_features(job.features, tokens=job.n_token, atoms=job.n_atom, msa_rows=m + 20)
    rows = px_inf.draw_trunk(jax.random.key(0), model.config, jnp.asarray(padded["msa_row_mask"]), n_cycle=64).msa_rows
    assert (bool(rows[:, m:].any()), bool(rows[:, :m].any(axis=1).all())) == (False, True)

    folded, mult = fold_template_slots(job.features)
    assert (mult.tolist(), folded["template_aatype"].shape[0]) == ([1.0, 3.0], 2)
    draws = PxDraws(jnp.ones((2, m), bool), jnp.asarray(False))
    trunk = eqx.filter_jit(lambda mod, b: mod.embed_trunk(b, draws, **XLA))
    plain = trunk(model, px_inf.model_inputs(job.features))
    fewer = trunk(model, px_inf.model_inputs(job.features, fold_templates=True))
    assert (relative_deviation(fewer.z, plain.z) < 1e-5, relative_deviation(fewer.s, plain.s) < 1e-5) == (True, True)
    for fold in (False, True):
        c = px_inf.model_inputs(job.features, fold_templates=fold)
        a = px_inf.model_inputs(job.features, fold_templates=fold, abstract=True)
        assert set(a) == set(c)
        assert all((a[k].shape, a[k].dtype) == (c[k].shape, c[k].dtype) for k in c)
        assert (c["msa"].dtype, c["template_distogram"].dtype) == (jnp.int8, jnp.uint8)


def test_protenix2_9k_pair_and_recycle_scaling(monkeypatch, on_cpu) -> None:
    del on_cpu
    model, batch = _px_model(), px_inf.model_inputs(_px_non_prefix_features())
    nt, na = 4, 5
    s_in = jax.random.normal(jax.random.key(1), (nt, model.config.c_s))
    init_ref = model.initial_pair(s_in, batch)
    z0 = jnp.ones((nt, nt, model.config.c_z), jnp.bfloat16)
    z1 = jax.random.normal(jax.random.key(3), (nt, nt, model.config.c_z), jnp.bfloat16)
    drop_mask = jax.random.bernoulli(jax.random.key(4), 0.6, z0.shape)
    ln, lin, k5 = model.layernorm_z_cycle, model.linear_no_bias_z_cycle, jax.random.key(5)
    with autocast(jnp.bfloat16):
        rec_ref = recycle_pair(z0, z1, ln, lin, dropout_mask=drop_mask, mc_dropout=True, dropout_rate=0.4)
        rect_ref = recycle_pair(z0[:3].astype(jnp.float32), z1[:3], ln, lin)
        rect_got = recycle_pair(z0[:3].astype(jnp.float32), z1[:3], ln, lin, row_chunk=2)
    assert rect_got.dtype == rect_ref.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(rect_got, np.float32), np.asarray(rect_ref, np.float32), atol=1e-5)

    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "1")
    monkeypatch.setenv("MUFOLD_STREAM_CONFIDENCE_ABOVE", "0")
    np.testing.assert_allclose(model.initial_pair(s_in, batch, row_chunk=2), init_ref, atol=1e-5)
    draws = px_inf.draw_trunk(
        jax.random.key(0), model.config, batch["msa_row_mask"], n_cycle=1, mc_dropout=True, msa_sampling=False
    )

    def _forbid(name: str):
        def _fail(*_a, **_kw):
            raise AssertionError(name)

        return _fail

    with autocast(jnp.bfloat16):
        got = recycle_pair(z0, z1, ln, lin, dropout_mask=drop_mask, mc_dropout=True, dropout_rate=0.4, row_chunk=2)
        key_drop = recycle_pair(z0, z1, ln, lin, dropout_key=k5, mc_dropout=True, dropout_rate=0.4, row_chunk=2)
        no_drop = recycle_pair(z0, z1, ln, lin, dropout_key=k5, mc_dropout=False, dropout_rate=0.4, row_chunk=2)
        z_bf = jax.eval_shape(lambda: model.embed_trunk(batch, draws, n_cycle=1, **XLA)).z
        trunk = px_inf.TrunkOutputs(jnp.zeros((nt, model.config.c_s_inputs)), jnp.zeros((nt, model.config.c_s)), z0)
        monkeypatch.setattr(jax.lax, "map", _forbid("lax.map"))
        jax.eval_shape(lambda: model.confidence(batch, trunk, jnp.zeros((1, na, 3)), keep_logits=False, **XLA))
    assert got.dtype == key_drop.dtype == z_bf.dtype == jnp.bfloat16
    assert jnp.isfinite(key_drop).all()
    assert not np.array_equal(np.asarray(key_drop), np.asarray(no_drop))
    np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(rec_ref, np.float32), atol=1e-3)
    monkeypatch.setattr(jax.random, "bernoulli", _forbid("bernoulli"))
    np.testing.assert_array_equal(
        np.asarray(recycle_pair(z0, z1, ln, lin, dropout_key=k5, mc_dropout=None, dropout_rate=0.4)),
        np.asarray(recycle_pair(z0, z1, ln, lin, dropout_key=k5, mc_dropout=True, dropout_rate=0.0)),
    )
