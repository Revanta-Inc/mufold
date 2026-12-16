from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from biotite.structure import Atom, array

import mufold.models.opendde.inference as predict_module
from mufold import Assembly, Ligand, PadTo, Protein, Template
from mufold.design import PairContacts
from mufold.models.opendde.config import ModelConfig, StageConfig
from mufold.models.opendde.data import JobFeatures, features_for_job, pad_features, unpad_features
from mufold.models.opendde.data.ccd import get_component
from mufold.models.opendde.inference import FoldOptions, precompile, predict, steered_predict
from mufold.models.opendde.model.opendde import OpenDDE
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.sampling import SamplerDraws
from mufold.steering import SteeringConfig
from mufold.tests.test_stages import patch_fake_stages


def _store_available() -> bool:
    try:
        return get_component("ALA") is not None
    except FileNotFoundError:
        return False


pytestmark = pytest.mark.skipif(not _store_available(), reason="no converted conformer store")

KERNELS: dict[str, Any] = {"trimul_kernel": "xla", "triattn_kernel": "xla"}
A3M = ">query\nMKTAYIAKQR\n>a\nMKTAYLAKQR\n>b\nMRTAYIAK-R\n"
TOLERANCE = 1e-4


@pytest.fixture(scope="module")
def tiny_model() -> OpenDDE:
    config = ModelConfig(
        c_s=32,
        c_z=32,
        c_s_inputs=73,
        c_atom=8,
        c_atompair=4,
        c_token=8,
        n_blocks=2,
        n_heads=4,
        c_m=8,
        msa_n_blocks=1,
        template_c=32,
        template_n_blocks=1,
        refiner_n_blocks=1,
        confidence_n_blocks=1,
        diffusion_c_token=32,
        c_z_pair_diffusion=8,
        atom_encoder=StageConfig(2, 2),
        atom_decoder=StageConfig(1, 2),
        diffusion_transformer=StageConfig(1, 4),
    )
    shape = eqx.filter_eval_shape(OpenDDE, config, key=jax.random.key(0))
    rng = np.random.default_rng(11)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x, shape
    )


@pytest.fixture(scope="module")
def job():
    spec = Assembly((Protein("MKTAYIAKQR", unpaired_msa=A3M), Protein("GSHM"), Ligand("EDO")), name="padded")
    return features_for_job(spec, rng=np.random.default_rng(0))


def _relative(a: jax.Array | np.ndarray, b: jax.Array | np.ndarray) -> float:
    a_np, b_np = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a_np - b_np).max() / max(float(np.abs(b_np).max()), 1e-6))


def _draws_for(n_atom: int, pad_atoms: int = 0) -> SamplerDraws:
    keys = jax.random.split(jax.random.key(5), 4)
    init = jax.random.normal(keys[0], (2, n_atom, 3))
    noise = jax.random.normal(keys[1], (2, 3, n_atom, 3))
    rotation = jnp.broadcast_to(jnp.eye(3), (2, 3, 3, 3))
    translation = jax.random.normal(keys[2], (2, 3, 3))
    pad = ((0, 0), (0, pad_atoms), (0, 0))
    return SamplerDraws(
        jnp.pad(init, pad),
        jnp.pad(noise, ((0, 0), *pad)),
        rotation,
        translation,
    )


def _run_stages(
    model: OpenDDE,
    job_features,
    draws: SamplerDraws,
    *,
    pad_to: PadTo | None = None,
    break_masks: bool = False,
) -> dict[str, jax.Array]:
    arrays, statics = predict_module._prepare(
        model,
        job_features,
        jax.random.key(0),
        sampler=SamplerConfig(num_steps=3, num_samples=2),
        recycling_steps=1,
        precision="fp32",
        pad_to=pad_to,
        **KERNELS,
    )
    residue_batch, structural, structural_batch, msa, templates, rep_atoms, tokatom, _ = arrays
    if break_masks:
        residue_batch = residue_batch | {
            "token_mask": jnp.ones_like(residue_batch["token_mask"]),
            "atom_mask": jnp.ones_like(residue_batch["atom_mask"]),
        }
        structural = structural | {"token_mask": jnp.ones_like(structural["token_mask"])}
        structural_batch = structural_batch | {"atom_mask": jnp.ones_like(structural_batch["atom_mask"])}

    t_feat, t_mult = (None, None) if templates is None else templates
    trunk = eqx.filter_jit(
        lambda m, rb, ms, tf, tm: m.embed_trunk(
            rb,
            n_token=statics["n_token"],
            n_cycle=statics["n_cycle"],
            template_features=tf,
            template_multiplicity=tm,
            msa=ms,
            **KERNELS,
        )
    )(model, residue_batch, msa, t_feat, t_mult)
    distogram = model.distogram_head(trunk.z.astype(jnp.float32))
    expanded, attn_bias = eqx.filter_jit(
        lambda m, t, st: m.expand_structural_tokens(t, st, role_pairs=statics["role_pairs"], **KERNELS)
    )(model, trunk, structural)
    coords = eqx.filter_jit(
        lambda m, sb, ex, ab: m.sample_coordinates(
            sb,
            ex,
            key=jax.random.key(0),
            config=statics["sampler"],
            extra_attn_bias=ab,
            draws=draws,
        )
    )(model, structural_batch, expanded, attn_bias)
    conf = eqx.filter_jit(
        lambda m, t, x, r, a2t, a2ta, tm: predict_module._confidence_stage(m, t, x, r, a2t, a2ta, tm, **KERNELS)
    )(model, trunk, coords, rep_atoms, residue_batch["atom_to_token_idx"], tokatom, residue_batch.get("token_mask"))
    assert conf.pae is not None
    assert conf.plddt is not None
    assert conf.pde is not None
    assert conf.resolved is not None
    return {
        "z": trunk.z,
        "s": trunk.s,
        "distogram": distogram,
        "s_exp": expanded.s,
        "z_exp": expanded.z,
        "coords": coords,
        "pae": conf.pae,
        "pde": conf.pde,
        "plddt": conf.plddt,
        "resolved": conf.resolved,
    }


def test_pad_features_grows_every_axis_and_round_trips(job) -> None:
    n, s, a, m = job.n_token, job.n_structural_token, job.n_atom, job.features["msa"].shape[0]
    padded = pad_features(job.features, tokens=n + 5, atoms=a + 19, structural_tokens=s + 11, msa_rows=m + 4)
    assert len(padded["token_index"]) == n + 5
    assert len(padded["structural_token_index"]) == s + 11
    assert len(padded["ref_pos"]) == a + 19
    assert padded["msa"].shape == (m + 4, n + 5, 32)
    assert padded["token_mask"][:n].all()
    assert not padded["token_mask"][n:].any()
    assert padded["structural_token_mask"][:s].all()
    assert not padded["structural_token_mask"][s:].any()
    assert padded["atom_mask"][:a].all()
    assert not padded["atom_mask"][a:].any()
    assert padded["msa_row_mask"][:m].all()
    assert not padded["msa_row_mask"][m:].any()
    assert not padded["msa_mask"][m:].any()
    assert not padded["msa_mask"][:, n:].any()

    restored = unpad_features(padded)
    for key, value in job.features.items():
        np.testing.assert_array_equal(restored[key], value, err_msg=key)
    unpadded_noop = unpad_features(job.features)
    np.testing.assert_array_equal(unpadded_noop["token_index"], job.features["token_index"])
    no_msa_mask = {k: v for k, v in job.features.items() if k != "msa_mask"}
    padded_no_mask = pad_features(no_msa_mask, tokens=n + 3, atoms=a + 5, structural_tokens=s + 6, msa_rows=m + 2)
    assert padded_no_mask["msa_mask"].shape == (m + 2, n + 3)
    assert not padded_no_mask["msa_mask"][m:].any()
    assert not padded_no_mask["msa_mask"][:, n:].any()

    with pytest.raises(ValueError, match="cannot pad"):
        pad_features(job.features, tokens=n - 1, atoms=a)
    with pytest.raises(ValueError, match="classify it"):
        pad_features(job.features | {"unknown_feature": np.zeros(n)}, tokens=n, atoms=a)


def test_padded_job_gives_the_unpadded_outputs(tiny_model, job) -> None:
    n, s, a, m = job.n_token, job.n_structural_token, job.n_atom, job.features["msa"].shape[0]
    pt, ps, pa, pm = 6, 13, 27, 4
    pad = PadTo(tokens=n + pt, atoms=a + pa, msa_rows=m + pm, structural_tokens=s + ps)
    plain = _run_stages(tiny_model, job, _draws_for(a))
    grown = _run_stages(tiny_model, job, _draws_for(a, pa), pad_to=pad)

    assert _relative(grown["z"][:n, :n], plain["z"]) < TOLERANCE
    assert _relative(grown["s"][:n], plain["s"]) < TOLERANCE
    assert _relative(grown["distogram"][:n, :n], plain["distogram"]) < TOLERANCE
    assert _relative(grown["s_exp"][:s], plain["s_exp"]) < TOLERANCE
    assert _relative(grown["z_exp"][:s, :s], plain["z_exp"]) < TOLERANCE
    assert _relative(grown["coords"][:, :a], plain["coords"]) < TOLERANCE
    assert _relative(grown["pae"][:, :n, :n], plain["pae"]) < TOLERANCE
    assert _relative(grown["pde"][:, :n, :n], plain["pde"]) < TOLERANCE
    assert _relative(grown["plddt"][:, :a], plain["plddt"]) < TOLERANCE
    assert _relative(grown["resolved"][:, :a], plain["resolved"]) < TOLERANCE


def test_breaking_the_masks_changes_the_outputs(tiny_model, job) -> None:
    n, s, a, m = job.n_token, job.n_structural_token, job.n_atom, job.features["msa"].shape[0]
    pad = PadTo(tokens=n + 6, atoms=a + 27, msa_rows=m, structural_tokens=s + 13)
    plain = _run_stages(tiny_model, job, _draws_for(a))
    broken = _run_stages(tiny_model, job, _draws_for(a, 27), pad_to=pad, break_masks=True)
    assert _relative(broken["z"][:n, :n], plain["z"]) > 1e-3


def test_predict_with_pad_to_cuts_back_and_shares_compiled_stages(tiny_model, job) -> None:
    small = features_for_job(Assembly((Protein("ACDEF"),), name="small"), rng=np.random.default_rng(1))
    pad = PadTo.fit([small, job])
    assert pad.tokens == job.n_token
    assert pad.atoms == job.n_atom
    assert pad.structural_tokens == job.n_structural_token
    assert pad.msa_rows == job.features["msa"].shape[0]

    def _opts(pad_to: PadTo | None) -> FoldOptions:
        return {
            "precision": "fp32",
            "sampler": SamplerConfig(num_steps=2, num_samples=2),
            "recycling_steps": 0,
            "trimul_kernel": "xla",
            "triattn_kernel": "xla",
            "pad_to": pad_to,
        }

    predict_module.compilation_cache.clear()
    precompile(eqx.filter_eval_shape(lambda: tiny_model), small, **_opts(pad))
    before = len(predict_module.compilation_cache)
    assert before == 1

    for item in (small, job):
        result = predict(tiny_model, item, key=0, **_opts(pad))
        assert result.coords.shape == (2, item.n_atom, 3)
        assert result.distogram_logits.shape[:2] == (item.n_token, item.n_token)
        assert result.confidence.pae is not None
        assert result.confidence.pae.shape == (2, item.n_token, item.n_token)
        assert result.confidence.pae_logits is None
        assert np.isfinite(np.asarray(result.coords)).all()
    assert len(predict_module.compilation_cache) == before

    auto_pad = PadTo(tokens=job.n_token + 4, atoms=job.n_atom + 16, msa_rows=job.features["msa"].shape[0] + 2)
    auto_result = predict(tiny_model, job, key=0, **_opts(auto_pad))
    assert auto_result.coords.shape == (2, job.n_atom, 3)
    plain_result = predict(tiny_model, job, key=0, **_opts(None))
    assert _relative(auto_result.distogram_logits, plain_result.distogram_logits) < TOLERANCE


def test_steered_predict_with_pad_to_matches_unpadded_steering(tiny_model, job) -> None:
    objective = PairContacts([[0, 5]], cutoff=6.0)
    cfg = SteeringConfig(steps=2, lr=0.05, release=1)
    pad = PadTo(
        tokens=job.n_token + 6,
        atoms=job.n_atom + 20,
        msa_rows=job.features["msa"].shape[0] + 3,
        structural_tokens=job.n_structural_token + 10,
    )
    plain, plain_report = steered_predict(
        tiny_model,
        job,
        objective=objective,
        config=cfg,
        key=0,
        precision="fp32",
        sampler=SamplerConfig(num_steps=2, num_samples=1),
        recycling_steps=0,
        trimul_kernel="xla",
        triattn_kernel="xla",
    )
    padded, padded_report = steered_predict(
        tiny_model,
        job,
        objective=objective,
        config=cfg,
        key=0,
        precision="fp32",
        sampler=SamplerConfig(num_steps=2, num_samples=1),
        recycling_steps=0,
        trimul_kernel="xla",
        triattn_kernel="xla",
        pad_to=pad,
    )
    assert padded.coords.shape == plain.coords.shape
    assert padded.distogram_logits.shape == plain.distogram_logits.shape
    assert padded_report.loss_at_zero_offset == pytest.approx(plain_report.loss_at_zero_offset, abs=1e-4)
    assert padded_report.loss_before_release == pytest.approx(plain_report.loss_before_release, abs=1e-4)
    assert padded_report.loss_after_release == pytest.approx(plain_report.loss_after_release, abs=1e-4)


def test_pad_to_with_templates_preserves_trunk(tiny_model) -> None:
    residues = [("ALA", "A"), ("CYS", "C"), ("ASP", "D"), ("GLU", "E"), ("PHE", "F")]
    atoms = []
    for idx, (res_name, _) in enumerate(residues, start=1):
        base = np.array([idx * 3.8, 0.0, 0.0], np.float32)
        for atom_name, offset, elem in (
            ("N", (-1.2, 0.0, 0.0), "N"),
            ("CA", (0.0, 0.0, 0.0), "C"),
            ("C", (1.2, 0.5, 0.0), "C"),
            ("O", (1.8, 1.4, 0.0), "O"),
        ):
            atoms.append(
                Atom(
                    base + np.array(offset, np.float32),
                    chain_id="A",
                    res_id=idx,
                    res_name=res_name,
                    atom_name=atom_name,
                    element=elem,
                )
            )
    tmpl = Template(array(atoms), chain_id="A")
    templated = features_for_job(
        Assembly((Protein("ACDEF", templates=[tmpl]),), name="templated"), rng=np.random.default_rng(2)
    )
    assert templated.has_templates
    pad = PadTo(
        tokens=templated.n_token + 5,
        atoms=templated.n_atom + 16,
        structural_tokens=templated.n_structural_token + 10,
    )
    plain = predict(
        tiny_model,
        templated,
        key=0,
        precision="fp32",
        sampler=SamplerConfig(num_steps=2, num_samples=1),
        recycling_steps=0,
        trimul_kernel="xla",
        triattn_kernel="xla",
    )
    padded = predict(
        tiny_model,
        templated,
        key=0,
        precision="fp32",
        sampler=SamplerConfig(num_steps=2, num_samples=1),
        recycling_steps=0,
        trimul_kernel="xla",
        triattn_kernel="xla",
        pad_to=pad,
    )
    assert _relative(padded.distogram_logits, plain.distogram_logits) < TOLERANCE


def test_pre_padded_job_features_work_with_pad_to_none(tiny_model, job, monkeypatch) -> None:
    from dataclasses import replace

    padded_feats = pad_features(
        job.features,
        tokens=job.n_token + 4,
        atoms=job.n_atom + 15,
        structural_tokens=job.n_structural_token + 8,
        msa_rows=job.features["msa"].shape[0] + 2,
    )
    pre_padded = replace(job, features=padded_feats)
    plain = predict(
        tiny_model,
        job,
        key=0,
        precision="fp32",
        sampler=SamplerConfig(num_steps=2, num_samples=1),
        recycling_steps=0,
        trimul_kernel="xla",
        triattn_kernel="xla",
    )
    res = predict(
        tiny_model,
        pre_padded,
        key=0,
        precision="fp32",
        sampler=SamplerConfig(num_steps=2, num_samples=1),
        recycling_steps=0,
        trimul_kernel="xla",
        triattn_kernel="xla",
    )
    assert res.coords.shape == plain.coords.shape
    assert res.distogram_logits.shape == plain.distogram_logits.shape
    assert res.distogram_distribution.logits.shape == plain.distogram_distribution.logits.shape
    assert _relative(res.distogram_logits, plain.distogram_logits) < TOLERANCE
    base = features_for_job(Assembly((Protein("AA"),), name="g"), rng=np.random.default_rng(0))
    feats = dict(
        pad_features(base.features, tokens=4, atoms=base.n_atom + 2, structural_tokens=base.n_structural_token + 2)
    )
    atom_mask = feats["atom_mask"].copy()
    rep_mask = feats["distogram_rep_atom_mask"].copy()
    atom_to_token = np.where(feats["atom_to_token_idx"] == 1, 2, feats["atom_to_token_idx"])
    atom_mask[[1, base.n_atom]] = [False, True]
    rep_mask[1] = 1
    atom_to_token[[1, base.n_atom]] = [1, 0]
    feats["token_mask"] = np.array([True, False, True, False])
    feats["atom_mask"] = atom_mask
    feats["atom_to_token_idx"] = atom_to_token
    feats["distogram_rep_atom_mask"] = rep_mask

    gapped = JobFeatures("g", feats, base.atom_array)
    rep = np.asarray(predict_module._prepare(tiny_model, gapped, 0, precision="fp32", **KERNELS)[0][5])
    assert rep[0] != 1
    assert atom_mask[rep[0]]
    assert atom_mask[rep[2]]

    stats = patch_fake_stages(monkeypatch, predict_module, "_executables")
    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "1")
    monkeypatch.setenv("MUFOLD_STREAM_CONFIDENCE_ABOVE", "0")
    out = predict(
        tiny_model, gapped, precision="fp32", keep_confidence_logits=True, sampler=SamplerConfig(1, 2), **KERNELS
    )
    assert stats["calls"] == [1, 1, 1, 1, 2]
    assert stats["slice_views"] > 0
    atom_token = out.distogram_distribution.atom_token
    assert isinstance(atom_token, np.ndarray)
    assert isinstance(out.coords, np.ndarray)
    assert isinstance(out.distogram_logits, np.ndarray)
    assert isinstance(out.confidence.pae_logits, np.ndarray)
    assert out.coords.shape == (2, base.n_atom, 3)
    assert out.distogram_logits.shape[:2] == (2, 2)
    assert int(atom_token.max()) == 1
