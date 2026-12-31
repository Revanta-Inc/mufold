import functools
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold import DNA, Assembly, Bond, Ligand, Modification, Protein
from mufold.alphabet import AMINO_ACIDS
from mufold.convert import load_weights
from mufold.design import (
    ActualRadiusOfGyration,
    BinderTargetContact,
    BinderTargetIPSAE,
    BinderTargetPAE,
    EvaluationOptions,
    GradientPolicy,
    HelixLoss,
    InterfacePDE,
    IPTMLoss,
    LigandContext,
    OutputLoss,
    OutputRequirements,
    PLDDTLoss,
    ResidueProximityBias,
    SampledBinderTargetContact,
    TargetBinderIPSAE,
    WithinBinderContact,
    batch_value_and_grad,
    batched_simplex_APGM,
    validate_output,
)
from mufold.design.validation import (
    check_batch_independence,
    check_directional_derivatives,
    check_gradient_boundary,
    check_native_parity,
    tangent_direction,
)
from mufold.models import bioemu2, boltz2, esmfold2, opendde, promera, promera2, protenix2, simplefold2
from mufold.models.bioemu2 import config as b2_cfg
from mufold.models.bioemu2 import data as b2_data
from mufold.models.bioemu2 import design as b2_des
from mufold.models.bioemu2 import design_features as b2_df
from mufold.models.bioemu2 import sampler as b2_samp
from mufold.models.boltz2 import design as bz_des
from mufold.models.boltz2.tests import _tiny as bz_tiny
from mufold.models.boltz2.tests.test_design import TinyModel as TinyBoltz
from mufold.models.boltz2.tests.test_design import prepared_synthetic as bz_synth
from mufold.models.esmc.config import EsmcConfig
from mufold.models.esmc.model import EsmcModel
from mufold.models.esmfold2 import design as ef_des
from mufold.models.esmfold2 import design_features as ef_df
from mufold.models.esmfold2.data import lm as ef_lm_data
from mufold.models.esmfold2.model import experimental as ef_exp
from mufold.models.esmfold2.model import heads as ef_heads
from mufold.models.esmfold2.model import lm as ef_lm
from mufold.models.esmfold2.tests import _fixtures as ef_fx
from mufold.models.mpnn import design as mpnn_des
from mufold.models.mpnn.model import MPNN
from mufold.models.opendde import design as od_des
from mufold.models.opendde import design_features as od_df
from mufold.models.opendde import inference as od_inf
from mufold.models.opendde.data import ccd as od_ccd
from mufold.models.opendde.tests import _tiny as od_tiny
from mufold.models.promera import config as pm_cfg
from mufold.models.promera import design as pm_des
from mufold.models.promera import design_features as pm_df
from mufold.models.promera import inference as pm_inf
from mufold.models.promera.data import ccd as pm_ccd
from mufold.models.promera.tests import _tiny as pm_tiny
from mufold.models.promera2 import design as pm2_des
from mufold.models.promera2 import design_features as pm2_df
from mufold.models.promera2 import inference as pm2_inf
from mufold.models.promera2.tests import _tiny as pm2_tiny
from mufold.models.protenix2 import design as px_des
from mufold.models.protenix2 import design_features as px_df
from mufold.models.protenix2 import inputs as px_in
from mufold.models.protenix2.model import protenix as px_mod
from mufold.models.protenix2.tests import _tiny as px_tiny
from mufold.models.simplefold2 import design as sf_des
from mufold.models.simplefold2 import design_features as sf_df
from mufold.models.simplefold2 import inference as sf_inf
from mufold.models.simplefold2.tests import _tiny as sf_tiny
from mufold.soft import rounded
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.tests._helpers import (
    BackboneLoss,
    one_hot_sequence,
    randomize_tree,
    record_token_shapes,
    soft_probabilities,
    synthetic_backbone_atoms,
)
from mufold.weights import path as weights_path

MSA_DC, MSA_PX, K0 = (
    ">query\nDC\n>h1\nAC\n>h2\nDA\n",
    ">q\nMKTAYIAKQ\n>a\nMKTAYLAKQ\n>b\nMRTAYIAK-\n",
    jax.random.key(0),
)


def _oh(s: str) -> jax.Array:
    return jnp.asarray(one_hot_sequence(s), dtype=jnp.float32)


def _soft(s: str) -> jax.Array:
    return soft_probabilities(s, sharpness=0.8)


def _assert_fields(a: dict, b: dict, keys: tuple[str, ...], *, n=None, mask=None, atol=1e-6):
    for k in keys:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        x, y = (x[mask[0]], y[mask[1]]) if mask is not None else ((x[:n], y[:n]) if n is not None else (x, y))
        np.testing.assert_allclose(x, y, atol=atol, err_msg=k)


def _assert_grad(g: jax.Array, *, per_row: bool = False, min_norm: float = 0.0) -> None:
    assert np.isfinite(g).all()
    assert np.all(np.linalg.norm(g, axis=-1) > min_norm) if per_row else float(jnp.linalg.norm(g)) > min_norm


class _StoppedBB(BackboneLoss):
    coordinate_gradients: bool = eqx.field(static=True, default=False)


class _CALoss(OutputLoss):
    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(plddt_ca=True)


class _BBSeqLoss(OutputLoss):
    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(backbone=True, coordinates=True, ligand_context=True, sidechain_context=True)

    def __call__(self, seq, out, *, key):
        del key
        v = jnp.sum(seq * jnp.arange(20)[None] * out.backbone_coordinates[out.binder_rows, 1, :1]) / len(seq)
        return v, {"score": v}


class _CenteredRNG:
    def randn(self, *s):
        return np.zeros(s)

    def normal(self, *, size):
        return np.array([0.0, 0.0, 0.0, 1.0])


# ---------------------------------------------------------------------------
# Lazy per-port builders & registry
# ---------------------------------------------------------------------------


def _ef_ccd() -> Path | None:
    return ef_fx.CCD_STORE if ef_fx.CCD_STORE.exists() else None


def _ef_store_ok() -> bool:
    import os

    if ef_fx.CCD_STORE.exists():
        return True
    env = os.environ.get("ESMFOLD2_CCD_STORE")
    try:
        return bool(exists(env)) if env else bool(exists(weights_path("esmfold2", "ccd.npz")))
    except Exception:
        return False


@functools.cache
def _store_ok(port: str) -> bool:
    if port in ("boltz2", "bioemu2", "simplefold2"):
        return True
    return bool(
        {
            "boltz2_store": bz_tiny.store_available,
            "opendde": od_tiny.store_available,
            "protenix2": px_tiny.store_available,
            "promera": pm_tiny.store_available,
            "promera2": pm2_tiny.store_available,
            "esmfold2": _ef_store_ok,
        }[port]()
    )


def _require(port: str) -> None:
    if not _store_ok(port):
        pytest.skip(f"no {port} conformer store")


@functools.cache
def _model(port: str, variant: str = "default") -> Any:
    _require(port)
    if port == "boltz2":
        return bz_synth()[0]
    if port == "protenix2":
        from mufold.models.protenix2.tests._tiny import tiny_model as px_tiny

        return px_tiny()
    if port == "opendde":
        return od_tiny.tiny_model(seed=10)
    if port == "promera":
        return pm_inf.prepare(pm_tiny.tiny_model(seed=10, contact_pairformer=pm_cfg.PairformerConfig(num_blocks=0)))
    if port == "promera2":
        return pm2_inf.prepare(pm2_tiny.tiny_model(seed=10, esmc=True))
    if port == "esmfold2":
        kind = "release" if variant == "release" else "experimental"
        return randomize_tree(ef_fx.tiny_model(kind, esmc=True), jax.random.key(3), scale=0.1, only_zeros=True)
    if port == "bioemu2":
        arr = dict(np.load(Path(bioemu2.__file__).parent / "tests/fixtures/model.npz"))
        w = {k.removeprefix("weight."): v for k, v in arr.items() if k.startswith("weight.")}
        return load_weights(eqx.filter_eval_shape(bioemu2.BioEmu2, b2_cfg.tiny_config(), key=K0), w)
    e1 = sf_tiny.tiny_e1_model(seed=4).prestacked()
    esmc = sf_tiny.spread_tree(
        EsmcModel(EsmcConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=3), key=jax.random.key(5)),
        seed=5,
        std=0.1,
    ).prestacked()
    fold = sf_inf.prepare(sf_tiny.tiny_model(seed=3))
    return eqx.tree_at(
        lambda x: (x.esmc, x.e1), fold, (esmc, e1), is_leaf=lambda x: x is None
    ), sf_tiny.tiny_confidence_model(6)


@functools.cache
def _tmpl(port: str) -> Any:
    _require(port)
    return {
        "protenix2": px_df.build_atom_templates,
        "opendde": od_df.build_atom_templates,
        "promera": pm_df.build_atom_templates,
        "promera2": pm2_df.build_atom_templates,
        "esmfold2": lambda: ef_df.build_atom_templates(_ef_ccd()),
        "simplefold2": sf_df.build_atom_templates,
    }[port]()


def _job(port: str, binder: str | None = None, **kw):
    if port == "protenix2":
        msa = MSA_PX if kw.get("msa", True) else None
        return protenix2.features_for_job(
            Assembly((Protein("MKTAYIAKQ", unpaired_msa=msa), Protein(binder or "WWWG"), Ligand("ATP"))),
            ref_pos_augment=False,
        )
    if port == "opendde":
        return opendde.features_for_job(Assembly((Protein("DC", unpaired_msa=kw.get("msa")), Protein(binder or "WWW"))))
    if port in ("promera", "promera2"):
        asm = Assembly((Protein("DC", ids="T", unpaired_msa=""), Protein(binder or "WWW", ids="B", unpaired_msa="")))
        fn = promera.features_for_job if port == "promera" else promera2.features_for_job
        b = fn(asm, rng=_CenteredRNG())  # ty: ignore[invalid-argument-type]
        return b.features, b.host
    if port == "bioemu2":
        pair = Assembly((Protein(kw.get("target", "DC"), ids="T"), Protein(binder or "GW", ids="B")))
        return b2_data.features_for_job(pair, window_size=4)
    pair = [Protein(binder or "WARCK", ids="B"), Protein("DCEN", ids="T")]
    pair = pair if kw.get("bf", False) else pair[::-1]
    lig = (Ligand("EDO" if port == "esmfold2" else "ATP", ids="L"),) if kw.get("lig", True) else ()
    asm = Assembly((*pair, *lig))
    return esmfold2.features_for_job(asm, ccd=_ef_ccd()) if port == "esmfold2" else simplefold2.features_for_job(asm)


def _df(port: str, binder: str | None = None, *, st: tuple[str, ...] = (), **kw):
    if port in ("promera", "promera2"):
        f, h = _job(port, binder)
        cls = pm_df.PromeraDesignFeatures
        if port == "promera2":
            cls = functools.partial(pm2_df.Promera2DesignFeatures, detached=())
        return cls(
            f,
            np.arange(2, len(f["restype"])),
            atom_names=h["ref_atom_name"],
            templates=_tmpl(port),
            straight_through=st,
        )
    base = _job(port, binder or ("GGGGG" if port in ("esmfold2", "simplefold2") else None), **kw)
    if port == "protenix2":
        return px_df.ProtenixDesignFeatures(
            base, np.flatnonzero(np.asarray(base.features["asym_id"]) == 1), templates=_tmpl(port), straight_through=st
        )
    if port == "opendde":
        return od_df.OpenDDEDesignFeatures(base, np.arange(2, base.n_token), templates=_tmpl(port), straight_through=st)
    if port == "esmfold2":
        return ef_df.ESMFold2DesignFeatures(
            base, ef_df.binder_rows_of_chain(base, "B"), templates=_tmpl(port), straight_through=st
        )
    if port == "bioemu2":
        return b2_df.BioEmu2DesignFeatures(
            base, b2_df.binder_rows_of_chain(base, "B"), window_size=4, straight_through=frozenset(st)
        )
    return sf_df.SimpleFold2DesignFeatures(
        base, sf_df.binder_rows_of_chain(base, "B"), templates=_tmpl(port), straight_through=st
    )


def _mix() -> OutputLoss:
    return BinderTargetContact() + 0.2 * WithinBinderContact()


def _sf2_obj() -> OutputLoss:
    return BinderTargetContact(contact_distance=20.0) + WithinBinderContact() + PLDDTLoss()


@dataclass(frozen=True)
class _Port:
    seq_a: str
    seq_b: str
    contact: Callable[[], OutputLoss]
    fd_eps: float = 0.003
    fd_rtol: float = 0.03
    fd_atol: float = 3e-4
    b_rtol: float = 1e-5
    b_atol: float = 1e-6


PORTS: dict[str, _Port] = {
    "boltz2": _Port("AG", "GW", BinderTargetContact),
    "protenix2": _Port("AGWD", "GWAK", _mix, fd_eps=0.03, fd_rtol=0.01),
    "opendde": _Port("AGW", "GWA", _mix, fd_eps=0.03, fd_rtol=0.01),
    "promera": _Port("AGW", "GWA", _mix),
    "promera2": _Port("AGW", "GWA", _mix),
    "esmfold2": _Port("WARCK", "GKWAR", _mix, b_rtol=1e-4, b_atol=5e-6),
    "bioemu2": _Port("GW", "WA", BinderTargetContact, b_rtol=3e-5, b_atol=2e-6, fd_atol=2e-5),
    "simplefold2": _Port("WARCK", "KLMNP", _sf2_obj, fd_eps=1e-3, fd_rtol=0.02, fd_atol=1e-3),
}
ALL_PORTS = tuple(PORTS)


def _loss(port: str, obj: OutputLoss, **o):
    _require(port)
    ev = EvaluationOptions(
        sampling_steps=o.get("steps", 2),
        num_samples=o.get("ns", 1),
        recycling_steps=o.get("rec", 0),
        remat=o.get("remat", False),
        batch_size=o.get("bs", 1),
    )
    gp = GradientPolicy(stop_recycling_gradient=o.get("stop_rec", True), coordinate_gradients=o.get("cg", False))
    st, tr, lc, ex = o.get("st", ()), o.get("tr"), o.get("lc"), o.get("ex", {})
    prec = o.get("prec", "fp32")
    c: dict[str, Any] = {"output_loss": obj, "evaluation": ev, "gradients": gp, **ex}
    if port == "boltz2":
        m, f = bz_synth()
        return bz_des.BoltzDesignLoss(
            m,
            f,
            np.array([2, 0]),
            target_rows=None if tr is None else np.asarray(tr, int),
            straight_through=st,
            trunk_precision=prec,
            **c,
        )
    if port == "protenix2":
        return px_des.ProtenixDesignLoss(
            _model(port),
            _df(port, st=st),
            augment_geometry=False,
            kernel="xla",
            trunk_precision=prec,
            **c,
        )
    if port == "opendde":
        return od_des.OpenDDEDesignLoss(
            _model(port), _df(port, st=st), augment_geometry=False, ligand_context=lc, trunk_precision=prec, **c
        )
    if port == "promera":
        return pm_des.PromeraDesignLoss(
            _model(port),
            _df(port, st=st),
            target_rows=tr,
            ligand_context=lc,
            augment_geometry=False,
            trunk_precision=prec,
            **c,
        )
    if port == "promera2":
        return pm2_des.Promera2DesignLoss(
            _model(port),
            _df(port, st=st),
            target_rows=tr,
            ligand_context=lc,
            augment_geometry=False,
            kernel="xla",
            trunk_precision=prec,
            **({"lm_input": "soft"} | c),
        )
    if port == "esmfold2":
        return ef_des.ESMFold2DesignLoss(
            _model(port, o.get("variant", "default")),
            _df(port, st=st),
            target_rows=tr,
            lm_dropout=0.3,
            kernel="xla",
            trunk_precision=prec,
            **c,
        )
    if port == "bioemu2":
        return b2_des.BioEmu2DesignLoss(_model(port), _df(port, st=st), kernel="xla", **c)
    m, conf = _model(port)
    wc = o.get("wc", True)
    return sf_des.SimpleFold2DesignLoss(
        m,
        _df(port, st=st, lig=wc),
        confidence_model=conf if wc else None,
        kernel="xla",
        trunk_precision="fp32",
        **({"lm_input": "soft"} | c),
    )


# ---------------------------------------------------------------------------
# 1. Straight-through rounded sequence + soft gradient parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("port", "msa"),
    [
        ("boltz2", False),
        ("protenix2", True),
        ("opendde", False),
        ("opendde", True),
        ("promera", False),
        ("promera2", False),
    ],
)
def test_straight_through_reads_rounded_sequence_with_soft_gradient(port, msa):
    _require(port)
    if port == "boltz2":
        ids = jnp.array([[2, 3, 4, 5, 6, 7], [1, 1, 1, 8, 9, 10]])
        base = {"msa": ids, "res_type": jax.nn.one_hot(ids[0], 33), "profile": jax.nn.one_hot(ids, 33).mean(0)}
        keys, n = {"residues": "res_type", "alignment": "msa_probabilities", "profile": "profile"}, 3

        def build(names):
            return lambda q: bz_des.sequence_features(base, q, jnp.arange(3), names)

    else:
        keys = (
            {"residues": "restype_probabilities", "alignment": "msa_probabilities", "profile": "profile"}
            if port in ("promera", "promera2")
            else {"residues": "restype", "alignment": "msa", "profile": "profile"}
        )
        kw, n = ({"msa": MSA_DC if msa else None} if port == "opendde" else {}), (4 if port == "protenix2" else 3)

        def build(names):
            df = _df(port, st=names, **kw)
            return df if port in ("promera", "promera2") else df.sequence_features

    p = jax.nn.softmax(jax.random.normal(K0, (n, 20)), -1)
    plain = build(())
    soft, hard = plain(p), plain(rounded(p))
    present = {name: k for name, k in keys.items() if k in soft}
    for names in (("profile",), ("residues", "alignment"), ("residues", "alignment", "profile")):
        mixed = build(names)
        found = mixed(p)
        for name, k in present.items():
            np.testing.assert_allclose(found[k], (hard if name in names else soft)[k], atol=1e-6)
            w = jax.random.normal(jax.random.key(1), soft[k].shape)
            g_mix = jax.grad(lambda q, fn=mixed, key=k, wt=w: (fn(q)[key] * wt).sum())(p)
            g_ref = jax.grad(lambda q, key=k, wt=w: (plain(q)[key] * wt).sum())(p)
            np.testing.assert_allclose(g_mix, g_ref, atol=1e-5)
    with pytest.raises(ValueError, match="unknown sequence inputs"):
        build(("atoms",))(p)


# ---------------------------------------------------------------------------
# 2. All-residue atom refresh + native trunk parity + MSA homolog invariance
# ---------------------------------------------------------------------------


_ATOM_COLS = {
    "protenix2": ("ref_pos", "ref_mask", "ref_element", "ref_charge", "atom_to_token_idx", "atom_to_tokatom_idx"),
    "opendde": (
        "ref_pos",
        "ref_mask",
        "ref_element",
        "ref_charge",
        "ref_atom_name_chars",
        "atom_to_token_idx",
        "atom_to_tokatom_idx",
        "distogram_rep_atom_mask",
        "pae_rep_atom_mask",
    ),
    "promera": (
        "ref_pos",
        "ref_element",
        "ref_charge",
        "ref_hydrogens",
        "ref_atom_name_chars",
        "atom_to_token",
        "ref_space_uid",
    ),
    "esmfold2": ("ref_pos", "ref_element", "ref_charge", "ref_atom_name_chars", "ref_space_uid", "atom_to_token"),
    "bioemu2": ("template_coords", "element", "charge", "name_encoding", "token_idx_at_atom", "ref_space_uid"),
    "simplefold2": (
        "ref_pos",
        "ref_element",
        "ref_charge",
        "ref_atom_name_chars",
        "ref_space_uid",
        "atom_to_token_map",
        "atom_to_tokatom_idx",
    ),
}
_ATOM_COLS["promera2"] = _ATOM_COLS["promera"]


@pytest.mark.parametrize(
    ("port", "extra"),
    [
        ("protenix2", None),
        ("opendde", None),
        ("opendde", MSA_DC),
        ("promera", None),
        ("promera2", None),
        ("esmfold2", False),
        ("esmfold2", True),
        ("bioemu2", "AGW"),
        ("bioemu2", "G"),
        ("bioemu2", "WRA"),
        ("simplefold2", False),
        ("simplefold2", True),
    ],
)
def test_atom_refresh_and_native_trunk_parity(port, extra):
    _require(port)
    cols = _ATOM_COLS[port]
    if port == "protenix2":
        nat = _job(port, "AGCW")
        f, ref = _df(port, "WWWG")(_oh("AGCW")), px_in.model_inputs(nat.features)
        _assert_fields(f, ref, cols, n=nat.n_atom)
        np.testing.assert_array_equal(np.asarray(f["msa"].argmax(-1)), np.asarray(ref["msa"]))
        np.testing.assert_allclose(np.asarray(f["profile"]), np.asarray(ref["profile"]), atol=1e-6)
        loss = _loss(port, BinderTargetContact())
        act, exp = eqx.filter_jit(
            lambda m, r: (
                m.trunk(_oh("AGCW"), key=K0)[1],
                m.model.embed_trunk(
                    r,
                    px_mod.draw_trunk(
                        K0, m.model.config, r["msa_row_mask"], n_cycle=1, mc_dropout=False, msa_sampling=False
                    ),
                    n_cycle=1,
                    trimul_kernel="xla",
                    triattn_kernel="xla",
                ),
            )
        )(loss, ref)
        check_native_parity(act, exp)
    elif port == "opendde":
        seq = "AGW" if extra else AMINO_ACIDS + "W"
        df, nat = _df(port, "W" * len(seq), msa=extra), _job(port, seq, msa=extra)
        f = eqx.filter_jit(lambda d, p: d(p))(df, _oh(seq))
        assert int(f["atom_mask"].sum()) == nat.n_atom
        _assert_fields(f, nat.features, cols, n=nat.n_atom)
        np.testing.assert_array_equal(f["frame_atom_index"], nat.features["frame_atom_index"])
        loss = od_des.OpenDDEDesignLoss(
            _model(port),
            _df(port, msa=extra),
            output_loss=BinderTargetContact(),
            recycling_steps=0,
            augment_geometry=False,
            trunk_precision="fp32",
        )
        nf = jax.tree.map(jnp.asarray, _job(port, "AGW", msa=extra).features)

        @eqx.filter_jit
        def od_cmp(m, inp):
            inp = inp | {"relp": m.relp}
            msa = {k: inp[k] for k in ("msa", "has_deletion", "deletion_value")}
            return m.trunk(_oh("AGW"), key=K0)[1], m.model.embed_trunk(
                inp,
                5,
                n_cycle=1,
                msa=msa,
                template_features=od_inf._template_block(inp),
                trimul_kernel="xla",
                triattn_kernel="xla",
            )

        check_native_parity(*od_cmp(loss, nf))
    elif port in ("promera", "promera2"):
        df, (nat, exp) = _df(port, "W" * 20), _job(port, AMINO_ACIDS)
        f, n = eqx.filter_jit(lambda d, p: d(p))(df, _oh(AMINO_ACIDS)), len(exp["ref_pos"])
        assert f["atom_pad_mask"].sum() == n
        _assert_fields(f, nat, cols, n=n)
        _assert_fields(f, nat, ("token_to_rep_atom", "restype", "profile", "msa", "msa_mask"), atol=0)
        np.testing.assert_array_equal(
            exp["ref_atom_name"][f["backbone_indices"]], np.broadcast_to(["N", "CA", "C", "O"], (22, 4))
        )
        nf = jax.tree.map(jnp.asarray, _job(port, "AGW")[0])
        act, ref = eqx.filter_jit(
            lambda m, i: (m.trunk(_oh("AGW"), key=K0)[1], m.model.pairformer_forward(i, 1, key=K0, kernel="xla"))
        )(_loss(port, BinderTargetContact()), nf)
        check_native_parity(act, ref, **({"rtol": 1e-4, "atol": 5e-5} if port == "promera2" else {}))
    elif port == "esmfold2":
        seq = AMINO_ACIDS + "W"
        df, nat = _df(port, "G" * len(seq), bf=extra), _job(port, seq, bf=extra)
        f = eqx.filter_jit(lambda d, p: d(p))(df, _oh(seq))
        real, nreal = np.asarray(f["atom_attention_mask"]), np.asarray(nat.features["atom_attention_mask"])
        assert real.sum() == nreal.sum() == nat.n_atom
        _assert_fields(f, nat.features, cols, mask=(real, nreal), atol=0)
        np.testing.assert_array_equal(np.flatnonzero(real)[nat.features["distogram_atom_idx"]], f["distogram_atom_idx"])
        np.testing.assert_array_equal(
            np.asarray(f["intra_token_idx"])[real], ef_heads.intra_token_index(nat.features["atom_to_token"])[nreal]
        )
        np.testing.assert_array_equal(np.asarray(f["res_type"]).argmax(-1), nat.features["res_type"])
        assert not np.asarray(f["ref_pos"])[~real].any()
        loss = _loss(port, BinderTargetContact(), rec=1, variant="release" if extra else "experimental")
        nat5, fkey = _job(port, "WARCK"), loss.evaluation.keys(jax.random.key(11))[0]

        @eqx.filter_jit
        def ef_cmp(m):
            _, inp, z = m.trunk(_oh("WARCK"), key=fkey)
            nf, lm = {k: jnp.asarray(v) for k, v in nat5.features.items()}, ef_lm_data.lm_inputs(nat5.features)
            st = ef_lm.lm_hidden_states(
                m.model.esmc,
                jnp.asarray(lm.lm_input_ids),
                jnp.asarray(lm.lm_sequence_id),
                jnp.asarray(lm.token_lm_index),
            )
            ninp, ex = (
                m.model.embed_inputs(nf),
                ({"lm_dropout": 0.3} if isinstance(m.model, ef_exp.ESMFold2Experimental) else {}),
            )
            nz = m.model.trunk(
                nf,
                ninp,
                st,
                m.model.draw_trunk(fkey, nat5.n_token, msa_depth=1, num_loops=1, **ex),
                num_loops=1,
                lm_dropout=0.3,
                kernel="xla",
            )
            return (inp.s_inputs, inp.z_init, z), (ninp.s_inputs, ninp.z_init, nz)

        check_native_parity(*ef_cmp(loss), rtol=1e-4, atol=5e-5)
    elif port == "bioemu2":
        df, nat, hard = _df(port, "G" * len(extra), target="DCH"), _job(port, extra, target="DCH"), _oh(extra)
        f, full, bb = df(hard)
        _assert_fields(f, nat.features, cols, n=nat.n_atom, atol=0)
        np.testing.assert_array_equal(f["res_type"].argmax(-1), nat.features["res_type"])
        np.testing.assert_allclose(f["profile"], nat.features["profile"])
        assert int(f["atom_pad_mask"].sum()) == nat.n_atom
        assert np.all(f["atom_pad_mask"][bb])
        np.testing.assert_array_equal(full[df.binder_rows], hard)
        ev = eqx.filter_jit(lambda m, inp: m.trunk(inp, kernel="xla"))
        a, b = ev(_model(port), f), ev(_model(port), jax.tree.map(jnp.asarray, nat.features))
        for field in ("s_inputs", "single", "pair", "distogram"):
            np.testing.assert_allclose(getattr(a, field), getattr(b, field), atol=2e-6, rtol=2e-5, err_msg=field)
    else:
        seq = AMINO_ACIDS + "W"
        df, nat = _df(port, "G" * len(seq), bf=extra), _job(port, seq, bf=extra)
        f = eqx.filter_jit(lambda d, p: d(p))(df, _oh(seq))
        real = np.asarray(f["atom_pad_mask"][0], bool)
        assert real.sum() == nat.n_atom
        _assert_fields({k: v[0] for k, v in f.items()}, nat.features, cols, mask=(real, slice(None)), atol=0)
        np.testing.assert_array_equal(
            np.flatnonzero(real)[nat.features["token_rep_atom_idxs"]], np.asarray(f["token_rep_atom_idxs"][0])
        )
        np.testing.assert_array_equal(np.asarray(f["restype"][0]), nat.features["restype"])
        assert not np.asarray(f["ref_pos"][0])[~real].any()


@pytest.mark.parametrize("port", ["protenix2", "opendde", "promera"])
def test_query_rows_update_without_changing_target_homologs(port):
    _require(port)
    if port == "protenix2":
        df = _df(port)
        rows, f = np.asarray(df.binder_rows), df.sequence_features(_oh("ACDE"))
        msa, q = np.asarray(f["msa"]), np.asarray(df.query_entries)[:, 0]
        np.testing.assert_allclose(
            msa[q][:, rows].argmax(-1), np.tile([AMINO_ACIDS.index(a) for a in "ACDE"], (q.sum(), 1))
        )
        tgt = np.setdiff1d(np.arange(len(f["restype"])), rows)
        np.testing.assert_array_equal(msa[:, tgt], np.asarray(df.features["msa"])[:, tgt])
    elif port == "opendde":
        df, p = _df(port, msa=MSA_DC), _soft("AGW")
        f = df.sequence_features(p)
        np.testing.assert_array_equal(f["msa"][:, :2], df.features["msa"][:, :2])
        np.testing.assert_array_equal(f["profile"][:2], df.features["profile"][:2])
        for k in ("restype", "profile", "msa"):
            g = jax.grad(lambda x, name=k: df.sequence_features(x)[name][..., od_df.AA_COLUMNS[0]].sum())(p)
            np.testing.assert_array_equal(g[:, 0], int(df.query_entries[:, 0].sum()) if k == "msa" else 1)
            np.testing.assert_array_equal(g[:, 1:], 0)
    else:
        feats, host = _job(port)
        feats["msa"] = np.vstack([feats["msa"][0], feats["msa"][0], np.array([2, 3, 0, 0, 0])])
        feats["msa"][1, :2] = [4, 5]
        for k in ("msa_mask", "msa_paired", "has_deletion", "deletion_value"):
            feats[k] = np.repeat(feats[k][:1], 3, axis=0)
        df, p = (
            pm_df.PromeraDesignFeatures(
                feats, np.arange(2, 5), atom_names=host["ref_atom_name"], templates=_tmpl(port)
            ),
            _soft("AGW"),
        )
        f = df(p)
        np.testing.assert_array_equal(f["msa_probabilities"][:, :2], jax.nn.one_hot(feats["msa"][:, :2], 34))
        np.testing.assert_array_equal(f["msa_probabilities"][2, 2:], jax.nn.one_hot(jnp.zeros(3, int), 34))
        for k, sc in (("restype_probabilities", 1), ("profile", 1), ("msa_probabilities", 2)):
            g = jax.grad(lambda q, name=k: df(q)[name][..., pm_df.AA_COLUMNS[0]].sum())(p)
            np.testing.assert_array_equal(g[:, 0], sc)
            np.testing.assert_array_equal(g[:, 1:], 0)


# ---------------------------------------------------------------------------
# 3. Batch independence, directional FD, stage skipping, requested heads
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("port", ALL_PORTS)
def test_batch_independence_and_directional_gradient(port, monkeypatch):
    spec = PORTS[port]
    if port == "boltz2":
        monkeypatch.setattr(bz_des, "sample", lambda *a, **kw: pytest.fail("contact-only must not sample"))
    loss, alt = _loss(port, spec.contact(), bs=1), _loss(port, spec.contact(), bs=None)
    x, keys = jnp.stack([_soft(spec.seq_a), _soft(spec.seq_b)]), jax.random.split(jax.random.key(1), 2)
    check_batch_independence(loss, x, keys, alternative=alt, rtol=spec.b_rtol, atol=spec.b_atol)
    grad = batch_value_and_grad(loss, x, keys)[1]
    _assert_grad(grad, per_row=True)
    fwd = eqx.filter_jit(lambda f, p, k: f(p, key=k)[0].sum())
    check_directional_derivatives(
        lambda p: fwd(loss, p, keys),
        x,
        grad,
        tangent_direction(grad),
        epsilons=(spec.fd_eps,),
        preserve_argmax=True,
        rtol=spec.fd_rtol,
        atol=spec.fd_atol,
    )
    if port in ("promera", "promera2", "simplefold2"):
        for out in batched_simplex_APGM(loss_function=loss, x=x, n_steps=2, stepsize=0.1, key=jax.random.key(9))[:2]:
            assert np.isfinite(np.asarray(out)).all()
            np.testing.assert_allclose(np.asarray(out.sum(-1)), 1.0, atol=1e-5)


_NO_SAMPLE = {
    "boltz2": ((bz_des, "sample"), (TinyBoltz, "confidence")),
    "opendde": ((od_des.OpenDDEDesignLoss, "sample_coordinates"),),
    "promera": ((pm_des.PromeraDesignLoss, "sample"),),
    "promera2": ((pm2_des.Promera2DesignLoss, "sample"),),
    "esmfold2": (
        (ef_des.ESMFold2DesignLoss, "sample"),
        (ef_exp.ESMFold2Experimental, "score"),
        (ef_exp.ESMFold2Experimental, "sample_structures"),
    ),
}


@pytest.mark.parametrize("port", tuple(_NO_SAMPLE))
def test_contact_only_skips_sampling_and_confidence(port, monkeypatch):
    _require(port)
    for target, attr in _NO_SAMPLE[port]:
        monkeypatch.setattr(target, attr, lambda *a, _a=attr, **kw: pytest.fail(f"{port}: called {_a}"))
    vals, _ = eqx.filter_jit(lambda f, p: f(p, key=jax.random.split(K0, 1)))(
        _loss(port, BinderTargetContact()), _soft(PORTS[port].seq_a)[None]
    )
    assert np.isfinite(vals).all()


@pytest.mark.parametrize(
    ("port", "term"),
    [
        ("opendde", PLDDTLoss()),
        ("opendde", BinderTargetPAE()),
        ("opendde", InterfacePDE()),
        ("opendde", BinderTargetIPSAE()),
        ("opendde", TargetBinderIPSAE()),
        ("esmfold2", PLDDTLoss()),
        ("esmfold2", IPTMLoss()),
    ],
)
def test_only_requested_outputs_run(port, term):
    loss = _loss(port, term)
    xyz = 5.0 * jax.random.normal(jax.random.key(42), (loss.features.atom_capacity, 3))
    out = eqx.filter_jit(lambda m, p: m.output(m.trunk(p, key=K0), xyz, requirements=term.requirements))(
        loss, _soft(PORTS[port].seq_a)
    )
    validate_output(out, term.requirements, check_values=True)
    assert out.distogram_logits is None
    assert (out.plddt_token is not None) == term.requirements.plddt_token
    assert (out.pae is not None) == term.requirements.pae
    assert (out.pde is not None) == term.requirements.pde
    if port == "esmfold2":
        assert out.plddt_ca is None
        assert (out.pae_logits is not None) == term.requirements.pae_logits
        assert (out.pae_bins is not None) == term.requirements.pae_logits
        assert out.ligand_context is None


# ---------------------------------------------------------------------------
# 4. Confidence objectives, sampling & coordinate gradients, recycles & remat
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("port", ["boltz2", "protenix2", "opendde", "promera", "promera2", "esmfold2", "simplefold2"])
def test_confidence_objectives_and_frozen_coordinate_gradients(port, monkeypatch):
    _require(port)
    if port == "boltz2":
        monkeypatch.setattr(bz_des, "sample", lambda *a, **kw: jnp.zeros((1, 24, 3)))
        loss, p = _loss("boltz2", PLDDTLoss() + BinderTargetPAE() + InterfacePDE()), jnp.full((1, 2, 20), 0.05)
        _assert_grad(batch_value_and_grad(loss, p, jax.random.split(jax.random.key(1), 1))[1])
        out = loss.output(
            loss.trunk(p[0], key=K0),
            jnp.zeros((24, 3)),
            requirements=OutputRequirements(plddt_token=True, pae_logits=True, pde=True),
        )
        validate_output(out, OutputRequirements(plddt_token=True, pae_logits=True, pde=True), check_values=True)
        np.testing.assert_array_equal(out.pae_bins, jnp.arange(0.25, 32, 0.5))
        return
    if port == "protenix2":
        (vals, _), grad = batch_value_and_grad(
            _loss(port, PLDDTLoss() + IPTMLoss() + InterfacePDE()),
            jnp.stack([_soft("AGWD"), _soft("GWAK")]),
            jax.random.split(jax.random.key(1), 2),
        )
        assert np.isfinite(np.asarray(vals)).all()
        _assert_grad(grad, per_row=True)
        return
    if port == "simplefold2":
        obj, p = _sf2_obj() + BinderTargetPAE() + IPTMLoss() + InterfacePDE(), _soft("WARCK")
        v1, g1 = jax.value_and_grad(lambda q: _loss(port, obj, remat=False).evaluate_one(q, key=K0)[0])(p)
        v2, g2 = jax.value_and_grad(lambda q: _loss(port, obj, remat=True).evaluate_one(q, key=K0)[0])(p)
        np.testing.assert_allclose(float(v1), float(v2), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(g1), np.asarray(g2), atol=1e-4, rtol=1e-4)
        return

    terms = (
        *((PLDDTLoss(),) if port != "promera2" else ()),
        BinderTargetPAE(),
        IPTMLoss(),
        *((InterfacePDE(),) if port in ("opendde", "promera") else ()),
        *((BinderTargetIPSAE(32), TargetBinderIPSAE(32)) if port == "opendde" else ()),
    )
    obj = functools.reduce(lambda a, b: a + b, terms)
    extra = {"confidence_source": "sample"} if port == "promera2" else {}
    loss, p = _loss(port, obj, ex=extra), _soft(PORTS[port].seq_a)
    xyz = 5.0 * jax.random.normal(jax.random.key(42), (loss.features.atom_capacity, 3))

    def score(m, q, c):
        out = m.output(m.trunk(q, key=K0), c, requirements=m.terms.requirements)
        return jnp.stack([t(q, out, key=K0)[0] for t in terms]), out

    fwd = eqx.filter_jit(score)
    jac, out = eqx.filter_jit(lambda m, q, c: jax.jacrev(lambda u: score(m, u, c), has_aux=True)(q))(loss, p, xyz)
    validate_output(out, loss.terms.requirements, check_values=True)
    for i in range(len(terms)):
        _assert_grad(jac[i])
        check_directional_derivatives(
            lambda q, i=i: fwd(loss, q, xyz)[0][i],
            p,
            jac[i],
            tangent_direction(jac[i]),
            epsilons=(0.01 if port == "opendde" else 0.003,),
            preserve_argmax=True,
            rtol=0.05,
            atol=1e-3,
        )
    live = _loss(port, obj, cg=True, ex=extra)
    if port == "opendde":
        check_gradient_boundary(
            eqx.Partial(lambda m, q, c: score(m, q, c)[0].sum(), loss, p),
            eqx.Partial(lambda m, q, c: score(m, q, c)[0].sum(), live, p),
            xyz,
        )
        np.testing.assert_array_equal(out.plddt_token, out.plddt_ca)
        assert not np.allclose(out.plddt_ca, out.plddt_contact_rep)
    else:
        np.testing.assert_array_equal(
            eqx.filter_jit(lambda m, q, c: jax.grad(lambda u: score(m, q, u)[0].sum())(c))(live, p, xyz), 0
        )
    if port in ("opendde", "esmfold2"):
        reqs = OutputRequirements(plddt_token=True, plddt_ca=True, plddt_contact_rep=True)
        c_out = eqx.filter_jit(lambda m, q, c: m.output(m.trunk(q, key=K0), c, requirements=reqs))(
            _loss(port, PLDDTLoss(), ex={"plddt_token_atom": "contact"}), p, xyz
        )
        np.testing.assert_array_equal(c_out.plddt_token, c_out.plddt_contact_rep)


@pytest.mark.parametrize("port", ["boltz2", "opendde", "promera", "promera2", "esmfold2", "bioemu2", "simplefold2"])
def test_sampling_masks_multi_sample_and_coordinate_gradients(port, monkeypatch):
    _require(port)
    if port == "boltz2":
        calls = []
        monkeypatch.setattr(
            bz_des,
            "sample",
            lambda m, ctx, cfg, *, num_samples, **kw: (
                calls.append(num_samples),
                jnp.broadcast_to(jnp.arange(num_samples)[:, None, None] + ctx, (num_samples, 24, 3)),
            )[1],
        )
        (vals, aux), grad = batch_value_and_grad(
            _loss("boltz2", _StoppedBB(), ns=3), jnp.full((2, 2, 20), 0.05), jax.random.split(K0, 2)
        )
        assert calls == [3]
        assert aux["samples"]["backbone"].shape == (2, 3)
        np.testing.assert_allclose(vals, aux["samples"]["backbone"].mean(-1), atol=1e-6)
        np.testing.assert_array_equal(grad, 0)
        return
    if port == "bioemu2":
        loss, x, k = _loss("bioemu2", _BBSeqLoss(), ns=2), _soft("GW"), jax.random.key(11)
        coords = (
            jnp.arange(2 * loss.features.capacity * 3, dtype=jnp.float32).reshape(2, loss.features.capacity, 3) / 20
        )
        val, m = eqx.filter_jit(lambda f, p, c: f.evaluate_one(p, key=k, coordinates=c))(loss, x, coords)
        assert m["samples"]["score"].shape == (2,)
        np.testing.assert_allclose(val, m["samples"]["score"].mean(), atol=1e-5)
        cfg = b2_samp.SamplerConfig(alignment_reverse_diff=True, step_scale=1.5)
        live = _loss("bioemu2", SampledBinderTargetContact(), cg=True, remat=True, ex={"sampler": cfg})
        ev = eqx.filter_jit(lambda f, p: f.evaluate_one(p, key=jax.random.key(15))[0])
        grad = eqx.filter_jit(jax.grad(lambda p: ev(live, p)))(x)
        _assert_grad(grad, min_norm=1e-6)
        check_directional_derivatives(
            lambda p: ev(live, p),
            x,
            grad,
            tangent_direction(jax.random.normal(jax.random.key(15), x.shape)),
            preserve_argmax=True,
            atol=3e-3,
            rtol=0.05,
        )
        return
    if port == "simplefold2":
        live, x, k = (
            _loss("simplefold2", BackboneLoss(scale=1e-3), cg=True, remat=True, wc=False),
            _soft("WARCK"),
            jax.random.key(2),
        )
        val, grad = jax.value_and_grad(lambda p: live.evaluate_one(p, key=k)[0])(x)
        assert np.isfinite(float(val))
        _assert_grad(grad, min_norm=1e-6)
        check_directional_derivatives(
            lambda p: live.evaluate_one(p, key=k)[0],
            x,
            grad,
            tangent_direction(jax.random.normal(jax.random.key(13), x.shape)),
            epsilons=(5e-3, 2e-3),
            rtol=2e-2,
            atol=1e-3,
        )
        return

    x, keys = _soft(PORTS[port].seq_a)[None], jax.random.split(jax.random.key(7), 1)
    stopped = _loss(port, _StoppedBB(), ns=2, cg=False)
    (vals, aux), grad = batch_value_and_grad(stopped, x, keys)
    assert np.isfinite(vals).all()
    assert aux["samples"]["backbone"].shape == (1, 2)
    assert not np.isclose(aux["samples"]["backbone"][0, 0], aux["samples"]["backbone"][0, 1])
    np.testing.assert_allclose(vals, aux["samples"]["backbone"].mean(-1), atol=1e-6)
    np.testing.assert_array_equal(grad, 0)
    grad_live = batch_value_and_grad(_loss(port, BackboneLoss(), cg=True, remat=True), x, keys)[1]
    _assert_grad(grad_live)
    if port in ("promera", "promera2", "esmfold2"):
        grad_plain = batch_value_and_grad(_loss(port, BackboneLoss(), cg=True, remat=False), x, keys)[1]
        # Promera-2's high-frequency 3D RoPE amplifies FP32 ULP drift across the 2-step sigma=2560 alignment to ~1e-3.
        tol = 5e-3 if port == "promera2" else 1e-3
        assert np.linalg.norm(grad_live - grad_plain) < tol * np.linalg.norm(grad_plain)
    reqs = stopped.terms.requirements | OutputRequirements(coordinates=True)
    out = eqx.filter_jit(
        lambda m, p: m.output((st := m.trunk(p, key=keys[0])), m.sample(st, key=keys[0])[0], requirements=reqs)
    )(stopped, x[0])
    validate_output(out, stopped.terms.requirements, check_values=True)
    np.testing.assert_array_equal(out.structure_coordinates[~out.structure_mask], 0)
    assert out.plddt_token is None


@pytest.mark.parametrize("port", ["opendde", "promera", "promera2", "esmfold2"])
def test_stopped_recycles_and_checkpointing(port):
    x, keys = _soft(PORTS[port].seq_a)[None], jax.random.split(K0, 1)
    steps = 2 if port == "esmfold2" else 1
    res = {
        (s, r): batch_value_and_grad(_loss(port, PORTS[port].contact(), rec=steps, stop_rec=s, remat=r), x, keys)
        for s in (False, True)
        for r in (False, True)
    }
    for s in (False, True):
        jax.tree.map(functools.partial(np.testing.assert_allclose, rtol=1e-4, atol=2e-5), res[s, False], res[s, True])
    np.testing.assert_allclose(res[True, True][0][0], res[False, True][0][0], rtol=1e-6, atol=1e-6)
    assert not np.allclose(res[True, True][1], res[False, True][1], rtol=1e-3, atol=1e-6)
    _assert_grad(res[True, True][1])


# ---------------------------------------------------------------------------
# 5. Unbound target_rows, early validation, contexts, proximity recovery, masks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("port", ALL_PORTS)
def test_unbound_target_rows_and_early_validation(port):
    _require(port)
    if port == "boltz2":
        m, f = bz_synth()
        empty = np.array([], dtype=int)
        assert bz_des.BoltzDesignLoss(
            m, f, np.array([2, 0]), output_loss=WithinBinderContact(), target_rows=empty
        ).target_rows.shape == (0,)
        for r, o, msg in (
            (empty, WithinBinderContact(), "nonempty"),
            (np.array([5]), BinderTargetContact(), "padding"),
            (np.array([2, 0]), _CALoss(), "plddt_ca"),
        ):
            with pytest.raises(ValueError, match=msg):
                bz_des.BoltzDesignLoss(m, f, r, output_loss=o)
    elif port == "protenix2":
        base = protenix2.features_for_job(
            Assembly((Protein("MKTAYIAKQ"), Protein("WWWGKL", unpaired_msa=">q\nWWWGKL\n>h\nWWWAKL\n"))),
        )
        with pytest.raises(ValueError, match="query copies and gaps"):
            px_df.ProtenixDesignFeatures(
                base, np.flatnonzero(np.asarray(base.features["asym_id"]) == 1), templates=_tmpl(port)
            )
    elif port == "opendde":
        base = _job(port)
        bad = {**base.features, "profile": base.features["profile"].copy()}
        bad["profile"][2] = 1 / 32
        for j, rows, msg in (
            (base, np.array([2, 3]), "complete chain"),
            (replace(base, features=bad), np.arange(2, 5), "profile"),
        ):
            with pytest.raises(ValueError, match=msg):
                od_df.OpenDDEDesignFeatures(j, rows, templates=_tmpl(port))
    elif port in ("promera", "promera2"):
        for empty in ([], np.array([], dtype=int)):
            assert _loss(port, WithinBinderContact(), tr=empty).target_rows.shape == (0,)
        bad_cases: tuple[tuple[dict[str, Any], OutputLoss, str], ...] = (
            ({"tr": np.array([999])}, WithinBinderContact(), "unique and in range"),
            ({}, _CALoss(), "plddt_ca"),
            *((({}, PLDDTLoss(), "plddt"),) if port == "promera2" else ()),
        )
        for kw, obj, msg in bad_cases:
            with pytest.raises(ValueError, match=msg):
                _loss(port, obj, **kw)
        f, h = _job(port)
        kw = {"atom_names": h["ref_atom_name"], "templates": _tmpl(port)}
        bp, bm = f | {"profile": f["profile"].copy()}, f | {"msa": f["msa"].copy()}
        bp["profile"][2], bm["msa"][0, 2] = 1 / 34, 2
        df_cls = pm_df.PromeraDesignFeatures if port == "promera" else pm2_df.Promera2DesignFeatures
        for inp, rows, msg in (
            (f, np.array([2, 4]), "complete"),
            (bp, np.arange(2, 5), "query-only"),
            (bm, np.arange(2, 5), "binder MSA"),
        ):
            with pytest.raises(ValueError, match=msg):
                df_cls(inp, rows, **kw)
    elif port == "esmfold2":
        for empty in ([], np.array([], dtype=int)):
            assert _loss(port, PLDDTLoss(), tr=empty, variant="release").target_rows.shape == (0,)
        with pytest.raises(ValueError, match="unique and in range"):
            _loss(port, PLDDTLoss(), tr=np.array([99]), variant="release")
        with pytest.raises(ValueError, match="coordinate_gradients"):
            _loss(port, BackboneLoss(), cg=False)
    elif port == "bioemu2":
        for o, msg in ((PLDDTLoss(), "plddt"), (ActualRadiusOfGyration(5), "coordinate_gradients")):
            with pytest.raises(ValueError, match=msg):
                _loss(port, o)
    else:
        for o in (PLDDTLoss(), HelixLoss()):
            with pytest.raises(ValueError, match="does not support required outputs"):
                _loss(port, o, wc=False)
        with pytest.raises(ValueError, match="coordinate_gradients=True"):
            _loss(port, BackboneLoss(), cg=False, wc=False)


@pytest.mark.parametrize("port", ["opendde", "promera", "promera2"])
@pytest.mark.parametrize("sugars", [True, False])
def test_fixed_sugar_context_survives_rounded_atom_refresh(port, sugars):
    ctx = (
        LigandContext(jnp.array([[1.0, 2, 3], [4.0, 5, 6]]), jnp.array([6, 8]), jnp.array([True, False]))
        if sugars
        else None
    )
    rec = mpnn_des.InverseFoldingSequenceRecovery(MPNN("ligand_mpnn", {}), num_samples=1, jacobi_iterations=1)
    loss = _loss(port, rec, lc=ctx)
    xyz = jnp.arange(loss.features.atom_capacity * 3, dtype=jnp.float32).reshape(-1, 3)
    ev = eqx.filter_jit(lambda m, p: m.output(m.trunk(p, key=K0), xyz, requirements=rec.requirements))
    for seq in ("AGW", "WGA"):
        out = ev(loss, _oh(seq))
        validate_output(out, rec.requirements, check_values=True)
        for a, b in zip(jax.tree.leaves(out.ligand_context), jax.tree.leaves(loss.ligand_context), strict=True):
            np.testing.assert_array_equal(a, b)
    if sugars:
        assert ctx is not None
        moved = eqx.tree_at(lambda m: m.ligand_context.coordinates, loss, ctx.coordinates + 10)
        np.testing.assert_array_equal(ev(moved, _oh("AGW")).ligand_context.coordinates, ctx.coordinates + 10)


@pytest.mark.parametrize("port", ["opendde", "promera", "promera2", "esmfold2", "bioemu2"])
def test_sidechain_context_tracks_atom_templates_and_coordinates(port):
    _require(port)
    if port == "bioemu2":
        loss = _loss(port, _BBSeqLoss())
        xyz = jnp.arange(loss.features.capacity * 3, dtype=jnp.float32).reshape(-1, 3) / 20
        out = loss.output(loss.trunk(_soft("GW"), key=K0), xyz, requirements=loss.terms.requirements)
        validate_output(out, loss.terms.requirements, check_values=True)
        assert out.sidechain_context is not None
        assert int(out.sidechain_context.mask.sum()) > 0
        return
    rec = mpnn_des.InverseFoldingSequenceRecovery(MPNN("ligand_mpnn", {}), use_sidechain_context=True)
    loss = _loss(port, rec)
    base_xyz = jnp.arange(loss.features.atom_capacity * 3, dtype=jnp.float32).reshape(-1, 3)
    ev = eqx.filter_jit(lambda m, p, s: m.output(m.trunk(p, key=K0), base_xyz + s, requirements=rec.requirements))
    if port == "esmfold2":
        out = ev(loss, _soft("WARCK"), 0.0)
        validate_output(out, rec.requirements, check_values=True)
        assert out.sidechain_context is not None
        kept = np.flatnonzero(np.asarray(out.sidechain_context.mask))
        rows = np.asarray(out.sidechain_context.residue_rows)[kept]
        np.testing.assert_array_equal(
            [np.sum(rows == r) for r in np.asarray(loss.features.binder_rows)], [9, 0, 6, 1, 4]
        )
        assert not np.isin(kept, np.asarray(loss.features.ligand_atoms)).any()
        return
    counts = []
    for seq in ("WWW", "GGG"):
        a, b = ev(loss, _oh(seq), 0.0), ev(loss, _oh(seq), 10.0)
        validate_output(a, rec.requirements, check_values=True)
        counts.append(int(a.sidechain_context.mask.sum()))
        np.testing.assert_array_equal(b.sidechain_context.coordinates, a.sidechain_context.coordinates + 10)
        np.testing.assert_array_equal(a.sidechain_context.mask, b.sidechain_context.mask)
    assert counts == ([33, 6] if port == "opendde" else [31, 4])


@pytest.mark.parametrize("port", ["boltz2", "opendde", "promera", "promera2"])
@pytest.mark.parametrize("aas", ["DE", "KR"])
def test_proximity_recovery_changes_per_sample_and_reuses_gradient(port, aas, monkeypatch):
    _require(port)
    n, trow = (2, 1) if port == "boltz2" else (3, 0)
    bias = ResidueProximityBias(target_row=trow, amino_acids=aas, beta=4.0, width=1.0)
    ala = jnp.zeros((n, 20)).at[:, AMINO_ACIDS.index("A")].set(1.0)
    rec = mpnn_des.InverseFoldingSequenceRecovery(
        MPNN("protein_mpnn", {}), bias=ala, structure_bias=bias, temp=0, num_samples=2, jacobi_iterations=2
    )
    loss = _loss(port, rec, ns=2)
    monkeypatch.setattr(mpnn_des, "_encode", lambda *a: ())
    monkeypatch.setattr(mpnn_des, "decode_parallel", lambda p, e, seq, *a: jnp.zeros_like(seq))
    if port == "boltz2":
        ca = loss.backbone_indices[np.array([2, 0]), 1]
        c = jnp.zeros((2, 24, 3)).at[0, ca, 0].set(jnp.array([2.0, 30.0])).at[1, ca, 0].set(jnp.array([30.0, 2.0]))
        monkeypatch.setattr(bz_des, "sample", lambda *a, **kw: c)
    else:

        def samples(self, first, *rest, **kw):
            ca = (first[0] if isinstance(first, tuple) else first)["backbone_indices"][self.features.binder_rows, 1]
            xyz = jnp.zeros((2, self.features.atom_capacity, 3))
            return xyz.at[0, ca, 0].set(jnp.array([2.0, 30.0, 30.0])).at[1, ca, 0].set(jnp.array([30.0, 2.0, 30.0]))

        cls, attr = (
            (od_des.OpenDDEDesignLoss, "sample_coordinates")
            if port == "opendde"
            else (pm_des.PromeraDesignLoss, "sample")
        )
        monkeypatch.setattr(cls, attr, samples)
    pref, a_idx = min(AMINO_ACIDS.index(a) for a in aas), AMINO_ACIDS.index("A")
    p = _oh(AMINO_ACIDS[pref] + "A" * (n - 1))[None]
    (vals, aux), grad = batch_value_and_grad(loss, p, jax.random.split(K0, 1))
    exp_rec, exp_val = ([[1.0, 0.0]], [-0.5]) if n == 2 else ([[1.0, 1 / 3]], [-2 / 3])
    np.testing.assert_allclose(aux["samples"]["sequence_recovery"], exp_rec)
    np.testing.assert_allclose(vals, exp_val)
    exp = (
        jnp.zeros_like(p).at[:, :, pref].set(-0.25).at[:, :, a_idx].set(-0.25)
        if n == 2
        else jnp.zeros_like(p).at[:, :2, pref].set(-1 / 6).at[:, :2, a_idx].set(-1 / 6).at[:, 2, a_idx].set(-1 / 3)
    )
    np.testing.assert_allclose(grad, exp)


@pytest.mark.parametrize("port", ["opendde", "promera"])
def test_design_rejects_nucleic_acids_modified_residues_and_binder_bonds(port):
    _require(port)
    t, is_od = _tmpl(port), port == "opendde"
    zn = str(od_ccd.get_component("ZN").atom_name[0] if is_od else pm_ccd.residue_template("ZN", True).atom_name[0])
    p_kw: dict[str, Any] = {} if is_od else {"unpaired_msa": ""}

    def build_df(entries, bonds=(), *, rows_fn=None):
        asm = Assembly(entries, bonds)
        if is_od:
            j = opendde.features_for_job(asm)
            rows = rows_fn(j.features) if rows_fn else np.flatnonzero(j.features["asym_id"] == 1)
            return od_df.OpenDDEDesignFeatures(j, rows, templates=t), j.features
        b = promera.features_for_job(asm, rng=_CenteredRNG())  # ty: ignore[invalid-argument-type]
        return pm_df.PromeraDesignFeatures(
            b.features, np.flatnonzero(b.host["asym_id_"] == "B"), atom_names=b.host["ref_atom_name"], templates=t
        ), b.features

    sep, bp = ("CCD_SEP" if is_od else "SEP"), Protein("WWW", ids="B", **p_kw)
    cases = (
        ((DNA("A", ids="T"), bp), (), lambda f: np.flatnonzero(f["asym_id"] == 1), "nucleic-acid"),
        (
            (Protein("A" if is_od else "X", ids="T", modifications=[Modification(1, sep)], **p_kw), bp),
            (),
            lambda f: np.flatnonzero(f["entity_id"] == 1),
            "canonical amino acids or ligand atoms",
        ),
        (
            (Protein("C", ids="T", **p_kw), Protein("C", ids="B", **p_kw), Ligand("ZN", ids="L")),
            (Bond(("B", 1, "SG"), ("L", 1, zn)),),
            None,
            "mutable chain",
        ),
    )
    for entries, bonds, rfn, msg in cases:
        with pytest.raises(ValueError, match=msg):
            build_df(entries, bonds, rows_fn=rfn)
    acc, raw = build_df(
        (Protein("C", ids="T", **p_kw), Protein("A", ids="B", **p_kw), Ligand("ZN", ids="L")),
        (Bond(("T", 1, "SG"), ("L", 1, zn)),),
    )
    np.testing.assert_array_equal(acc(_oh("A"))["token_bonds"], raw["token_bonds"])
    assert int(acc.ligand_tokens.sum()) == 1
    if is_od:
        assert np.all(np.asarray(acc(_oh("A"))["frame_atom_index"][-1]) == -1)


@pytest.mark.parametrize("port", ["boltz2", "promera", "promera2"])
def test_unpadded_job_skips_pair_masks_exactly(port):
    if port == "boltz2":
        _require("boltz2_store")
        from mufold.models.boltz2.data.templates import Template as BoltzTmpl
        from mufold.models.boltz2.model.encoders import token_atom_features

        tseq = "MKTAYIAKQRQ"
        tmpl = (BoltzTmpl(synthetic_backbone_atoms(tseq, chain_id="T"), chain_id="T", template_id="T"),)
        feats = boltz2.features_for_job(
            Assembly((Protein("XXXX", ids="B"), Protein(tseq, ids="T"))), templates=tmpl
        ).features
        feats |= token_atom_features(feats)
        m = bz_tiny.tiny_model(seed=10, use_templates=True)
        loss = bz_des.BoltzDesignLoss(
            m, feats, np.flatnonzero(feats["asym_id"] == 0), output_loss=BinderTargetContact()
        )
        assert not loss.padded
        f, coords = (
            loss.features,
            4.0 * jax.random.normal(jax.random.key(1), (1, loss.features["atom_pad_mask"].shape[0], 3)),
        )

        def run(padded: bool):
            return eqx.filter_jit(
                lambda mod, inp: (
                    (t := mod.trunk(inp, recycling_steps=1, templates=True, kernel="xla", padded=padded)),
                    mod.confidence(inp, t, coords, kernel="xla", padded=padded),
                )
            )(m, f)

        keys = ("s", "z", "pdistogram")
        conf_keys: tuple[str, ...] = ("plddt", "pae")
    else:
        _require(port)
        m, f = _model(port), jax.tree.map(jnp.asarray, _job(port)[0])
        x = 4.0 * jax.random.normal(jax.random.key(1), (f["atom_pad_mask"].shape[0], 3))

        def run(padded: bool):
            return eqx.filter_jit(
                lambda mod, inp: (
                    (t := mod.pairformer_forward(inp, 2, key=K0, kernel="xla", padded=padded)),
                    mod.sm_confidence_module(inp, t, x, kernel="xla", padded=padded),
                )
            )(m, f)

        keys = ("s", "z", "distogram_logits") if port == "promera" else ("z", "distogram_logits")
        conf_keys = ("plddt", "pae") if port == "promera" else ("pae",)

    (m_t, m_c), (u_t, u_c) = run(True), run(False)
    for k in keys:
        np.testing.assert_allclose(getattr(u_t, k), getattr(m_t, k), rtol=1e-6, atol=1e-6, err_msg=k)
    for k in conf_keys:
        np.testing.assert_allclose(u_c[k], m_c[k], rtol=1e-6, atol=1e-6, err_msg=k)


@pytest.mark.parametrize("port", ["opendde", "boltz2", "protenix2", "promera", "promera2", "esmfold2"])
def test_sampling_stage_matches_precision_autocast(port, monkeypatch):
    from mufold.models.opendde.model.opendde import OpenDDE
    from mufold.models.protenix2.model.protenix import Protenix
    from mufold.nn.precision import compute_dtype

    _require(port)
    seen: list[tuple[str, Any]] = []
    rec = lambda tag, val: (seen.append((tag, compute_dtype())), val)[1]  # noqa: E731
    zeros = lambda n: jnp.zeros((1, n, 3), dtype=jnp.float32)  # noqa: E731

    loss = _loss(port, BinderTargetContact(), prec="bf16")
    seq = _soft(PORTS[port].seq_a)
    if port == "opendde":
        n = loss.features.atom_capacity
        monkeypatch.setattr(
            OpenDDE, "expand_structural_tokens", lambda *a, **kw: (rec("expand", a[1]), jnp.zeros((1, 1)))
        )
        monkeypatch.setattr(OpenDDE, "sample_coordinates", lambda *a, **kw: rec("sample", zeros(n)))
        loss.sample((loss.features(seq), None), key=K0)
        assert seen == [("expand", jnp.bfloat16), ("sample", jnp.bfloat16)]
    elif port == "boltz2":
        n = loss.features["atom_pad_mask"].shape[0]
        monkeypatch.setattr(TinyBoltz, "score_context", lambda *a, **kw: rec("context", None))
        monkeypatch.setattr(bz_des, "sample", lambda *a, **kw: rec("sample", zeros(n)))
        loss.sample((loss.features, None), key=K0)
        assert seen == [("context", jnp.bfloat16), ("sample", jnp.bfloat16)]
    elif port == "protenix2":
        n = loss.features.atom_capacity
        padded_flags: list[bool] = []

        def fake_px(*a, padded=True, **kw):
            padded_flags.append(padded)
            return rec("sample", zeros(n))

        monkeypatch.setattr(Protenix, "sample_coordinates", fake_px)
        loss.sample((loss.features(seq), None), key=K0)
        assert seen == [("sample", jnp.bfloat16)]
        assert padded_flags == [False]
    elif port in ("promera", "promera2"):
        f = loss.features(seq)
        n = f["atom_pad_mask"].shape[0]
        monkeypatch.setattr(type(loss), "_score_context", lambda *a, **kw: rec("context", None))
        monkeypatch.setattr(pm_des, "sample_diffusion", lambda *a, **kw: rec("sample", zeros(n)))
        expected = ("fp32", None) if port == "promera2" else ("bf16", jnp.bfloat16)
        assert loss.sampler_precision == expected[0]
        loss.sample((f, None), key=K0)
        assert seen == [("context", expected[1]), ("sample", expected[1])]
        if port == "promera2":
            seen.clear()
            loss_bf16 = _loss(port, BinderTargetContact(), prec="bf16", ex={"sampler_precision": "bf16"})
            assert loss_bf16.sampler_precision == "bf16"
            loss_bf16.sample((f, None), key=K0)
            assert seen == [("context", jnp.bfloat16), ("sample", jnp.bfloat16)]
    else:
        n = loss.features.atom_capacity
        monkeypatch.setattr(ef_exp.ESMFold2Experimental, "sample_structures", lambda *a, **kw: rec("sample", zeros(n)))
        loss.sample((loss.sequence_inputs(seq), None, None), key=K0)
        assert seen == [("sample", jnp.bfloat16)]


@pytest.mark.parametrize("port", ["opendde", "protenix2", "promera", "promera2"])
def test_confidence_preparation_hoisted_across_samples(port, monkeypatch):
    from jax.core import Tracer

    from mufold.models.promera.model.trunk import PairformerModule
    from mufold.nn.alphafold3.heads import ConfidenceHead
    from mufold.nn.alphafold3.pairformer import PairformerStack

    _require(port)
    extra = {"confidence_source": "sample"} if port == "promera2" else {}
    loss = _loss(port, BinderTargetPAE(), ns=3, remat=False, ex=extra)
    cond_eager, prep_eager, got_prepared = [], [], []

    if port in ("opendde", "protenix2"):
        stack = loss.model.confidence_head.pairformer_stack
        orig_cond, orig_prep, orig_score = ConfidenceHead.condition, PairformerStack.prepare_pair, ConfidenceHead.score
        monkeypatch.setattr(
            ConfidenceHead,
            "condition",
            lambda s, si, st, z, *a, **kw: (
                cond_eager.append(not isinstance(z, Tracer)),
                orig_cond(s, si, st, z, *a, **kw),
            )[1],
        )
        monkeypatch.setattr(
            PairformerStack,
            "prepare_pair",
            lambda s, z, *a, **kw: (
                prep_eager.append(not isinstance(z, Tracer)) if s is stack else None,
                orig_prep(s, z, *a, **kw),
            )[1],
        )
        monkeypatch.setattr(
            ConfidenceHead,
            "score",
            lambda s, *a, **kw: (got_prepared.append(kw.get("prepared_groups") is not None), orig_score(s, *a, **kw))[
                1
            ],
        )
        n_atom = loss.features.atom_capacity
    else:
        conf_mod = loss.model.sm_confidence_module
        stack, conf_cls = conf_mod.pairformer_stack, type(conf_mod)
        orig_prep, orig_call = PairformerModule.prepare_pair, conf_cls.__call__
        monkeypatch.setattr(
            PairformerModule,
            "prepare_pair",
            lambda s, z, *a, **kw: (
                prep_eager.append(not isinstance(z, Tracer)) if s is stack else None,
                orig_prep(s, z, *a, **kw),
            )[1],
        )
        monkeypatch.setattr(
            conf_cls,
            "__call__",
            lambda s, *a, **kw: (
                got_prepared.append(kw.get("prepared_stack") is not None) if s is conf_mod else None,
                orig_call(s, *a, **kw),
            )[1],
        )
        n_atom = loss.features(_soft(PORTS[port].seq_a))["atom_pad_mask"].shape[0]

    coords = 2.0 * jax.random.normal(jax.random.key(7), (3, n_atom, 3))
    val, aux = loss.evaluate_one(_soft(PORTS[port].seq_a), key=K0, coordinates=coords)
    assert np.isfinite(float(val))
    assert aux["samples"]["bt_pae"].shape == (3,)
    if port in ("opendde", "protenix2"):
        assert cond_eager == [True]
    assert prep_eager == [True]
    assert got_prepared == [True]


@pytest.mark.parametrize("port", ["opendde", "protenix2"])
def test_trunk_keeps_bf16_z_when_remat_active(port, monkeypatch):
    from mufold.models.opendde.model.opendde import OpenDDE
    from mufold.models.opendde.model.opendde import TrunkOutputs as OdTrunk
    from mufold.models.protenix2.model.protenix import Protenix
    from mufold.models.protenix2.model.protenix import TrunkOutputs as PxTrunk

    _require(port)
    cls, trunk_cls = (OpenDDE, OdTrunk) if port == "opendde" else (Protenix, PxTrunk)

    def fake_embed(self, f, *a, **kw):
        n = int(f["asym_id"].shape[0])
        return trunk_cls(
            jnp.zeros((n, 4), jnp.float32), jnp.zeros((n, 4), jnp.float32), jnp.zeros((n, n, 4), jnp.bfloat16)
        )

    monkeypatch.setattr(cls, "embed_trunk", fake_embed)
    seq = _soft(PORTS[port].seq_a)
    _, t_remat = _loss(port, BinderTargetContact(), prec="bf16", remat=True).trunk(seq, key=K0)
    _, t_noremat = _loss(port, BinderTargetContact(), prec="bf16", remat=False).trunk(seq, key=K0)
    assert t_remat.z.dtype == jnp.bfloat16
    assert t_remat.s.dtype == t_remat.s_inputs.dtype == jnp.float32
    assert t_noremat.z.dtype == jnp.float32


@pytest.mark.parametrize(
    ("port", "fixed_len", "binder_len"),
    [("esmfold2", 6, 7), ("promera2", 4, 5), ("simplefold2", 6, 7)],
)
def test_fixed_chain_plms_are_cached_during_design(port, fixed_len, binder_len, monkeypatch):
    from mufold.models.simplefold2.model.e1 import E1Model
    from mufold.models.simplefold2.model.plm import e1_layers_from_plan, esmc_layers_from_plan

    _require(port)
    esmc_calls = record_token_shapes(monkeypatch, EsmcModel)
    e1_calls = record_token_shapes(monkeypatch, E1Model) if port == "simplefold2" else []
    seq = _soft(PORTS[port].seq_a)

    for lm_input in ("hard", "soft"):
        esmc_calls.clear()
        e1_calls.clear()
        loss = _loss(port, BinderTargetContact(), ex={"lm_input": lm_input})
        assert esmc_calls == [(1, fixed_len)]
        if port == "simplefold2":
            assert e1_calls == [(1, fixed_len + 2)]

        esmc_calls.clear()
        e1_calls.clear()
        got = loss.language_model_states(seq)
        assert esmc_calls == [(1, binder_len)]
        if port == "simplefold2":
            assert e1_calls == [(1, binder_len + 2)]

        soft = lm_input == "soft"
        if port == "simplefold2":
            feats = loss.features

            def ref_fn(q, *, _m=loss.model, _f=feats, _s=soft):
                e1_t, esmc_t = _f.e1_tokens(q, soft=_s), _f.esmc_tokens(q, soft=_s)
                return (
                    e1_layers_from_plan(
                        _m.e1, _f.e1_plan, n_tokens=_f.n_tokens, input_ids=None if _s else e1_t,
                        soft_tokens=e1_t if _s else None, precision="fp32",
                    ),
                    esmc_layers_from_plan(
                        _m.esmc, _f.esmc_plan, n_tokens=_f.n_tokens, input_ids=None if _s else esmc_t,
                        soft_tokens=esmc_t if _s else None, precision="fp32",
                    ),
                )
        else:
            feats = loss.features

            def ref_fn(q, *, _m=loss.model, _f=feats, _s=soft):
                toks = _f.lm_tokens(q, soft=_s)
                return ef_lm.lm_hidden_states(
                    _m.esmc,
                    _f.lm_input_ids if _s else toks,
                    _f.lm_sequence_id,
                    _f.token_lm_index,
                    soft_tokens=toks if _s else None,
                    precision="fp32",
                )

        ref = ref_fn(seq)
        for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(ref), strict=True):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-5, rtol=1e-5)
        if soft:
            weights = [jax.random.normal(jax.random.key(30 + i), x.shape) for i, x in enumerate(jax.tree.leaves(got))]
            g_got = jax.grad(
                lambda q, fn=loss.language_model_states, ws=weights: sum(
                    (x * w).mean() for x, w in zip(jax.tree.leaves(fn(q)), ws, strict=True)
                )
            )(seq)
            g_ref = jax.grad(
                lambda q, fn=ref_fn, ws=weights: sum(
                    (x * w).mean() for x, w in zip(jax.tree.leaves(fn(q)), ws, strict=True)
                )
            )(seq)
            np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), atol=1e-5, rtol=1e-5)


def test_pde_capabilities_across_release_and_no_pde_ports():
    for port in ("promera2", "esmfold2", "bioemu2"):
        _require(port)
        with pytest.raises(ValueError, match="pde"):
            _loss(port, InterfacePDE())
    loss = _loss("esmfold2", InterfacePDE(), variant="release")
    p = _soft(PORTS["esmfold2"].seq_a)
    xyz = 5.0 * jax.random.normal(jax.random.key(42), (loss.features.atom_capacity, 3))
    out = eqx.filter_jit(lambda m, q: m.output(m.trunk(q, key=K0), xyz, requirements=m.terms.requirements))(loss, p)
    validate_output(out, OutputRequirements(pde=True), check_values=True)
    _assert_grad(batch_value_and_grad(loss, p[None], jax.random.split(K0, 1))[1])
