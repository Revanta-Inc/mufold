from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Assembly, Ligand, Protein, Template
from mufold.alphabet import AMINO_ACIDS
from mufold.design import BinderTargetContact, batch_value_and_grad
from mufold.design.outputs import OutputRequirements
from mufold.design.validation import check_directional_derivatives, check_native_parity, tangent_direction
from mufold.models.mpnn.design import InverseFoldingSequenceRecovery, SidechainProximityBias
from mufold.models.mpnn.model import MPNN
from mufold.models.opendde.data.ccd import get_component
from mufold.models.opendde.data.constants import RESTYPE_INDEX
from mufold.models.opendde.data.pipeline import features_for_job
from mufold.models.opendde.design import OpenDDEDesignLoss
from mufold.models.opendde.design_features import OpenDDEDesignFeatures, build_atom_templates
from mufold.models.opendde.inference import _prepare, _template_block
from mufold.models.opendde.tests._tiny import needs_store, tiny_model
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.tests._helpers import BackboneLoss, one_hot_sequence, soft_probabilities, synthetic_backbone_atoms

pytestmark = needs_store
SCAFFOLD_TARGET = "DCAAA"


def _oh(seq: str) -> jax.Array:
    return jnp.asarray(one_hot_sequence(seq), dtype=jnp.float32)


def _job(binder="WWW", target="DC", *, target_templates=(), binder_templates=(), sanitize_unknown=True):
    spec = Assembly((Protein(target, templates=target_templates), Protein(binder, templates=binder_templates)))
    return features_for_job(spec, sanitize_unknown=sanitize_unknown)


@pytest.fixture(scope="module")
def templates():
    return build_atom_templates()


@pytest.fixture(scope="module")
def model():
    return tiny_model(seed=10)


@pytest.mark.parametrize("last", list(AMINO_ACIDS))
def test_refresh_matches_native_c_terminal_atoms_for_all_residues(templates, last):
    seq = "AG" + last
    base, native = _job("W" * len(seq)), _job(seq)
    df = OpenDDEDesignFeatures(base, np.arange(2, 2 + len(seq)), templates=templates)
    ref = eqx.filter_jit(lambda f, p: f(p))(df, _oh(seq))
    assert int(ref["atom_mask"].sum()) == native.n_atom
    for k in ("ref_pos", "ref_mask", "ref_element", "ref_atom_name_chars", "atom_to_token_idx"):
        np.testing.assert_allclose(ref[k][: native.n_atom], native.features[k], atol=1e-6, err_msg=k)
    np.testing.assert_array_equal(ref["frame_atom_index"], native.features["frame_atom_index"])


def test_unused_atom_slots_index_a_token(templates):
    features = OpenDDEDesignFeatures(_job(), np.arange(2, 5), templates=templates)(_oh("AGG"))
    assert not features["atom_mask"].all()
    assert features["atom_to_token_idx"].max() < len(features["residue_index"])
    assert features["atom_to_structural_token_idx"].max() < len(features["structural_token_mask"])


@pytest.mark.parametrize("scope", ["binder", "complex"])
def test_fixed_binder_template_native_parity_and_gradients(model, templates, scope):
    t_atoms = synthetic_backbone_atoms(SCAFFOLD_TARGET, chain_id="T", include_o=False)
    b_atoms = synthetic_backbone_atoms("DCAA" + "G", chain_id="B", include_o=False)
    b_atoms.coord[:, 0] += 19.0
    scaffold: dict[str, Any] = {
        "target_templates": [Template(t_atoms, "T")] if scope == "complex" else [],
        "binder_templates": [Template(b_atoms, "B")],
    }
    base = _job("XXXXX", SCAFFOLD_TARGET, sanitize_unknown=False, **scaffold)
    native = _job("AGWAG", SCAFFOLD_TARGET, **scaffold)
    df = OpenDDEDesignFeatures(base, np.arange(5, 10), templates=templates, straight_through=())
    fixed = {k: v for k, v in base.features.items() if k.startswith("template_")}
    assert fixed["template_pseudo_beta_mask"][0, 5, 6] == 1
    assert fixed["template_pseudo_beta_mask"][0, 0, 5] == (scope == "complex")
    for seq in ("AGWAG", "WGAGA"):
        ref = df(_oh(seq), key=jax.random.key(5))
        for k, exp in fixed.items():
            np.testing.assert_array_equal(ref[k], exp, err_msg=k)

    loss = OpenDDEDesignLoss(
        model,
        df,
        output_loss=BinderTargetContact(),
        recycling_steps=0,
        augment_geometry=False,
        trunk_precision="fp32",
    )

    @eqx.filter_jit
    def compare(m, f, p):
        _, actual = m.trunk(p, key=jax.random.key(0))
        msa = {k: f[k] for k in ("msa", "has_deletion", "deletion_value")}
        exp = m.model.embed_trunk(
            f | {"relp": m.relp},
            native.n_token,
            n_cycle=1,
            msa=msa,
            template_features=_template_block(f),
            trimul_kernel="xla",
            triattn_kernel="xla",
        )
        return actual, exp

    actual, expected = compare(loss, jax.tree.map(jnp.asarray, native.features), _oh("AGWAG"))
    check_native_parity(actual, expected)
    _, uncond = compare(loss, jax.tree.map(jnp.asarray, _job("AGWAG", SCAFFOLD_TARGET).features), _oh("AGWAG"))
    assert not np.allclose(actual.z, uncond.z)
    x, keys = soft_probabilities("AGWAG")[None], jax.random.split(jax.random.key(1), 1)
    (_, _), grad = batch_value_and_grad(loss, x, keys)
    fwd = eqx.filter_jit(lambda m, p, k: m(p, key=k)[0].sum())
    check_directional_derivatives(lambda p: fwd(loss, p, keys), x, grad, tangent_direction(grad), preserve_argmax=True)


def test_ligand_and_multipart_structural_tokens_match_native(model, templates):
    base = features_for_job(Assembly((Protein("C"), Protein("A"), Ligand("ATP"))))
    native = features_for_job(Assembly((Protein("C"), Protein("W"), Ligand("ATP"))))
    df = OpenDDEDesignFeatures(base, np.flatnonzero(base.features["asym_id"] == 1), templates=templates)
    ref = eqx.filter_jit(lambda f, p: f(p))(df, _oh("W"))
    ligand = native.features["is_ligand"].astype(bool)
    for k in (
        "ref_pos",
        "ref_mask",
        "ref_element",
        "ref_charge",
        "ref_atom_name_chars",
        "atom_to_token_idx",
        "ref_space_uid",
        "distogram_rep_atom_mask",
        "pae_rep_atom_mask",
        "plddt_m_rep_atom_mask",
        "token_bonds",
    ):
        act = ref[k][: native.n_atom] if ref[k].shape[0] != native.n_token else ref[k]
        np.testing.assert_array_equal(act, native.features[k], err_msg=k)
    assert len(np.unique(native.features["ref_space_uid"][ligand])) == 1
    assert not np.any(ref["plddt_m_rep_atom_mask"][: native.n_atom][ligand])
    assert np.all(ref["restype"][np.asarray(df.ligand_tokens)].argmax(-1) == RESTYPE_INDEX["UNK"])

    loss = OpenDDEDesignLoss(
        model,
        df,
        output_loss=BinderTargetContact(),
        recycling_steps=0,
        augment_geometry=False,
        trunk_precision="fp32",
    )
    f, trunk = eqx.filter_jit(lambda m, p: m.trunk(p, key=jax.random.key(0)))(loss, _oh("W"))
    structural, _ = loss.structural_features(f)
    for k in (
        "parent_residue_idx",
        "subtoken_role_id",
        "structural_polymer_type",
        "prev_parent_residue_idx",
        "next_parent_residue_idx",
    ):
        np.testing.assert_array_equal(structural[k], native.features[k], err_msg=k)
    out = loss.model_output(
        f,
        trunk,
        coordinates=jax.random.normal(jax.random.key(3), (df.atom_capacity, 3)),
        requirements=OutputRequirements(backbone=True),
    )
    lt = np.asarray(df.ligand_tokens)
    assert out.backbone_mask is not None
    assert not out.backbone_mask[lt].any()
    assert out.backbone_mask[~lt].all()
    np.testing.assert_array_equal(out.backbone_coordinates[lt], 0)

    if get_component("NAG") is not None and get_component("BMA") is not None:
        mp = features_for_job(Assembly((Protein("C"), Protein("A"), Ligand("CCD_NAG_BMA"))))
        mdf = OpenDDEDesignFeatures(mp, np.flatnonzero(mp.features["asym_id"] == 1), templates=templates)
        mloss = OpenDDEDesignLoss(model, mdf, output_loss=BinderTargetContact(), augment_geometry=False)
        ms, _ = mloss.structural_features(mdf(_oh("A")))
        for k in ("prev_parent_residue_idx", "next_parent_residue_idx"):
            np.testing.assert_array_equal(ms[k], mp.features[k], err_msg=k)
        ml = np.asarray(mdf.ligand_tokens)
        first_nag = np.flatnonzero(ml & (mp.features["residue_index"] == 1))[0]
        bma = (ml & (mp.features["residue_index"] == 2))[np.asarray(ms["parent_residue_idx"])]
        assert bma.any()
        assert np.all(np.asarray(ms["prev_parent_residue_idx"])[bma] == first_nag)


def test_expansion_and_denoiser_match_native_without_phantom_glycine(model, templates):
    df = OpenDDEDesignFeatures(_job(), np.arange(2, 5), templates=templates, straight_through=())
    loss = OpenDDEDesignLoss(
        model,
        df,
        output_loss=BackboneLoss(coordinate_gradients=False),
        recycling_steps=0,
        augment_geometry=False,
        sampling_steps=2,
        trunk_precision="fp32",
    )
    p, native = _oh("AGW"), _job("AGW")
    args, static = _prepare(
        model,
        native,
        jax.random.key(0),
        sampler=SamplerConfig(),
        recycling_steps=0,
        trimul_kernel="xla",
        triattn_kernel="xla",
    )
    f, _ = loss.trunk(p, key=jax.random.key(0))
    valid, n_atom = np.flatnonzero(np.asarray(f["structural_token_mask"])), native.n_atom

    @eqx.filter_jit
    def compare(m, a, q):
        rb, st, sb, msa, tmpl = a
        f_, trunk = m.trunk(q, key=jax.random.key(0))
        meta, batch = m.structural_features(f_)
        actual, bias = m.model.expand_structural_tokens(
            trunk, meta, role_pairs=static["role_pairs"], trimul_kernel="xla", triattn_kernel="xla"
        )
        nt = m.model.embed_trunk(
            rb,
            native.n_token,
            n_cycle=1,
            msa=msa,
            template_features=None if tmpl is None else tmpl[0],
            template_multiplicity=None if tmpl is None else tmpl[1],
            trimul_kernel="xla",
            triattn_kernel="xla",
        )
        expected, nbias = m.model.expand_structural_tokens(
            nt, st, role_pairs=static["role_pairs"], trimul_kernel="xla", triattn_kernel="xla"
        )
        xyz = jax.random.normal(jax.random.key(4), (1, m.features.atom_capacity, 3)).at[:, n_atom:].set(10000)
        return (
            actual,
            expected,
            m.model.denoiser(batch, actual, extra_attn_bias=bias)(xyz, jnp.array([1.0]))[:, :n_atom],
            m.model.denoiser(sb, expected, extra_attn_bias=nbias)(xyz[:, :n_atom], jnp.array([1.0])),
        )

    actual, expected, denoised, reference = compare(loss, args[:5], p)
    np.testing.assert_allclose(actual.s_inputs[valid], expected.s_inputs, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(actual.s[valid], expected.s, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(actual.z[valid[:, None], valid], expected.z, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(denoised, reference, rtol=2e-5, atol=2e-6)


def test_sidechain_context_uses_atomic_numbers_not_opendde_element_indices(model, templates):
    recovery = InverseFoldingSequenceRecovery(MPNN("ligand_mpnn", {}), use_sidechain_context=True)
    df = OpenDDEDesignFeatures(_job(), np.arange(2, 5), templates=templates, straight_through=())
    loss = OpenDDEDesignLoss(model, df, output_loss=recovery, augment_geometry=False, trunk_precision="fp32")
    res = eqx.filter_jit(
        lambda m, p: m.model_output(m.features(p), None, coordinates=jnp.zeros((m.features.atom_capacity, 3)))
    )(loss, _oh("HDE"))
    owners, numbers, mask = map(
        np.asarray,
        (res.sidechain_context.residue_rows, res.sidechain_context.atomic_numbers, res.sidechain_context.mask),
    )
    # OpenDDE's zero-based element channel 6 corresponds to nitrogen Z=7.
    assert sorted(numbers[(owners == 2) & mask].tolist()) == [6, 6, 6, 7, 7]
    assert 8 in numbers[(owners == 3) & mask]
    assert 16 in numbers[(owners == 1) & mask]
    selected = eqx.tree_at(lambda o: (o.binder_rows, o.target_rows), res, (jnp.array([3, 4]), jnp.array([2])))
    bias = SidechainProximityBias(2, 1.0)(selected)
    assert np.asarray(bias[:, [AMINO_ACIDS.index("D"), AMINO_ACIDS.index("E")]]).min() > 0.9


def test_design_loss_msa_sampling_and_depth(model, templates):
    a3m = "".join(f">s{i}\nDCAA{c}\n" for i, c in enumerate("AGHIKLMNP"))
    base = features_for_job(Assembly((Protein("DCAAA", unpaired_msa=a3m), Protein("WWW"))))
    assert base.features["msa"].shape[0] == 9
    df = OpenDDEDesignFeatures(base, np.arange(5, 8), templates=templates, straight_through=())

    for bad in (0, -2, True, 1.5):
        with pytest.raises(ValueError, match="msa_depth"):
            OpenDDEDesignLoss(model, df, output_loss=BinderTargetContact(), msa_depth=bad)  # type: ignore[arg-type]

    kw: dict[str, Any] = {
        "output_loss": BinderTargetContact(),
        "augment_geometry": False,
        "recycling_steps": 1,
        "msa_depth": 3,
        "trunk_precision": "fp32",
        "kernel": "xla",
    }
    sub, full = (
        OpenDDEDesignLoss(model, df, msa_sampling=True, **kw),
        OpenDDEDesignLoss(model, df, msa_sampling=False, **kw),
    )
    run = eqx.filter_jit(lambda m, q, k: m.trunk(q, key=k)[1].z)
    p = _oh("AGW")
    z_sub0, z_sub1 = run(sub, p, jax.random.key(0)), run(sub, p, jax.random.key(1))
    z_full0, z_full1 = run(full, p, jax.random.key(0)), run(full, p, jax.random.key(1))
    np.testing.assert_allclose(np.asarray(z_full0), np.asarray(z_full1), atol=1e-6)
    assert np.abs(np.asarray(z_sub0) - np.asarray(z_sub1)).max() > 1e-5
    assert np.abs(np.asarray(z_sub0) - np.asarray(z_full0)).max() > 1e-5

    (vals, _), grad = batch_value_and_grad(sub, soft_probabilities("AGW")[None], jax.random.split(jax.random.key(2), 1))
    assert np.isfinite(np.asarray(vals)).all()
    assert float(jnp.linalg.norm(grad)) > 0.0
