from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from biotite.structure import Atom, array

from mufold import DNA, Assembly, Bond, Ligand, Modification, Protein, Template
from mufold.design import (
    AMINO_ACIDS,
    BinderTargetContact,
    WithinBinderContact,
    batch_value_and_grad,
)
from mufold.design.outputs import OutputRequirements
from mufold.design.validation import (
    check_batch_independence,
    check_directional_derivatives,
    check_native_parity,
    tangent_direction,
)
from mufold.models.opendde.config import ModelConfig, StageConfig
from mufold.models.opendde.data.ccd import get_component
from mufold.models.opendde.data.constants import RESTYPE_INDEX
from mufold.models.opendde.data.pipeline import features_for_job
from mufold.models.opendde.design import OpenDDEDesignLoss
from mufold.models.opendde.design_features import AA_COLUMNS, OpenDDEDesignFeatures, build_atom_templates
from mufold.models.opendde.inference import _template_block
from mufold.models.opendde.model.opendde import OpenDDE

TARGET_HOMOLOGS = ">query\nDC\n>homolog1\nAC\n>homolog2\nDA\n"
SCAFFOLD_TARGET = "DCAAA"


def job(
    binder="WWW",
    target="DC",
    *,
    target_msa=None,
    target_templates=(),
    binder_templates=(),
    sanitize_unknown=True,
):
    spec = Assembly(
        (
            Protein(target, unpaired_msa=target_msa, templates=target_templates),
            Protein(binder, templates=binder_templates),
        ),
        name="design",
    )
    return features_for_job(spec, sanitize_unknown=sanitize_unknown)


def probabilities(sequence):
    return jax.nn.one_hot(jnp.asarray([AMINO_ACIDS.index(a) for a in sequence]), 20)


@pytest.fixture(scope="module")
def templates():
    try:
        return build_atom_templates()
    except FileNotFoundError:
        pytest.skip("no converted OpenDDE conformer store")


@pytest.fixture(scope="module")
def model():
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
        refiner_n_blocks=0,
        confidence_n_blocks=0,
        diffusion_c_token=32,
        c_z_pair_diffusion=8,
        atom_encoder=StageConfig(2, 2),
        atom_decoder=StageConfig(0, 2),
        diffusion_transformer=StageConfig(0, 4),
    )
    shape = eqx.filter_eval_shape(OpenDDE, config, key=jax.random.key(0))
    rng = np.random.default_rng(10)
    # Randomize zero residual projections to expose disconnected paths.
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x, shape
    )


@pytest.mark.parametrize("last", list(AMINO_ACIDS))
def test_refresh_matches_native_atoms_for_all_residues(templates, last):
    sequence = AMINO_ACIDS + last
    base, native = job("W" * len(sequence)), job(sequence)
    rows = np.arange(2, 2 + len(sequence))
    features = OpenDDEDesignFeatures(base, rows, templates=templates)
    refreshed = eqx.filter_jit(lambda f, p: f(p))(features, probabilities(sequence))
    count = native.n_atom
    assert int(refreshed["atom_mask"].sum()) == count
    for name in (
        "ref_pos",
        "ref_mask",
        "ref_element",
        "ref_charge",
        "ref_atom_name_chars",
        "atom_to_token_idx",
        "atom_to_tokatom_idx",
        "distogram_rep_atom_mask",
        "pae_rep_atom_mask",
    ):
        np.testing.assert_allclose(refreshed[name][:count], native.features[name], atol=1e-6, err_msg=name)
    np.testing.assert_array_equal(refreshed["frame_atom_index"], native.features["frame_atom_index"])
    assert np.all(np.asarray(refreshed["atom_to_token_idx"])[count:] == native.n_token)
    assert not np.any(np.asarray(refreshed["ref_mask"])[count:])


def test_sequence_updates_query_copies_not_target_homologs(templates):
    base = job(target_msa=TARGET_HOMOLOGS)
    features = OpenDDEDesignFeatures(base, np.arange(2, 5), templates=templates, straight_through=())
    assert features.query_entries is not None
    p = 0.8 * probabilities("AGW") + 0.01
    f = features.sequence_features(p)
    np.testing.assert_array_equal(f["msa"][:, :2], base.features["msa"][:, :2])
    np.testing.assert_array_equal(f["profile"][:2], base.features["profile"][:2])
    np.testing.assert_allclose(f["restype"][2:, jnp.asarray(AA_COLUMNS)], p)
    np.testing.assert_allclose(f["profile"][2:, jnp.asarray(AA_COLUMNS)], p)
    for row, is_query in enumerate(np.asarray(features.query_entries)[:, 0]):
        expected = np.asarray(f["restype"][2:]) if is_query else base.features["msa"][row, 2:]
        np.testing.assert_allclose(f["msa"][row, 2:], expected)
    for field in ("restype", "profile", "msa"):
        grad = jax.grad(lambda x, name=field: features.sequence_features(x)[name][..., AA_COLUMNS[0]].sum())(p)
        expected = int(features.query_entries[:, 0].sum()) if field == "msa" else 1
        np.testing.assert_array_equal(grad[:, 0], expected)
        np.testing.assert_array_equal(grad[:, 1:], 0)


@pytest.mark.parametrize("target_msa", [None, TARGET_HOMOLOGS])
def test_onehot_trunk_matches_native_with_padding(model, templates, target_msa):
    base, native = job(target_msa=target_msa), job("AGW", target_msa=target_msa)
    features = OpenDDEDesignFeatures(base, np.arange(2, 5), templates=templates)
    loss = OpenDDEDesignLoss(
        model, features, output_loss=BinderTargetContact(), augment_geometry=False, trunk_precision="fp32"
    )

    @eqx.filter_jit
    def evaluate(loss, f, p):
        _, actual = loss.trunk(p, key=jax.random.key(0))
        f = f | {"relp": loss.relp}
        msa = {k: f[k] for k in ("msa", "has_deletion", "deletion_value")}
        expected = loss.model.embed_trunk(
            f,
            native.n_token,
            n_cycle=1,
            msa=msa,
            template_features=_template_block(f),
            trimul_kernel="xla",
            triattn_kernel="xla",
        )
        return actual, expected

    actual, expected = evaluate(loss, jax.tree.map(jnp.asarray, native.features), probabilities("AGW"))
    check_native_parity(actual, expected)


def _design_batch(model, templates):
    features = OpenDDEDesignFeatures(job(), np.arange(2, 5), templates=templates, straight_through=())
    loss = OpenDDEDesignLoss(
        model,
        features,
        output_loss=BinderTargetContact() + 0.2 * WithinBinderContact(),
        augment_geometry=False,
        trunk_precision="fp32",
    )
    x = jnp.stack([0.8 * probabilities("AGW") + 0.01, 0.8 * probabilities("GWA") + 0.01])
    return features, loss, x, jax.random.split(jax.random.key(1), 2)


def test_batch_gradients_match_single_and_microbatched(model, templates, on_cpu):
    features, loss, x, keys = _design_batch(model, templates)
    (_, _), grad = batch_value_and_grad(loss, x, keys)
    assert np.isfinite(grad).all()
    assert np.all(np.linalg.norm(grad, axis=-1) > 0)
    parallel = OpenDDEDesignLoss(
        model,
        features,
        output_loss=loss.output_loss,
        augment_geometry=False,
        batch_size=None,
        trunk_precision="fp32",
    )
    check_batch_independence(loss, x, keys, alternative=parallel)


def test_gradient_matches_a_directional_difference(model, templates):
    _, loss, x, keys = _design_batch(model, templates)
    (_, _), grad = batch_value_and_grad(loss, x, keys)
    evaluate = eqx.filter_jit(lambda loss, x, keys: loss(x, key=keys)[0].sum())
    check_directional_derivatives(
        lambda p: evaluate(loss, p, keys),
        x,
        grad,
        tangent_direction(grad),
        epsilons=(0.03,),
        preserve_argmax=True,
        rtol=0.01,
        atol=1e-4,
    )


@pytest.mark.parametrize("scope", ["binder", "complex"])
def test_fixed_binder_template_native_parity_and_gradients(model, templates, scope):
    names = ["ASP", "CYS", "ALA", "ALA", "ALA"] * 2
    offsets = {"N": [-1.2, 0.8, 0], "CA": [0, 0, 0], "C": [1.3, 0.4, 0], "CB": [0, -1, 1]}
    atoms = []
    for row, name in enumerate(names):
        chain_id, res_id = ("T", row + 1) if row < 5 else ("B", row - 4)
        for atom_name, offset in offsets.items():
            if row == 9 and atom_name == "CB":
                continue
            atoms.append(
                Atom(
                    np.array([3.8 * row, row % 2, 0], np.float32) + np.array(offset, np.float32),
                    chain_id=chain_id,
                    res_id=res_id,
                    res_name=name,
                    atom_name=atom_name,
                    element=atom_name[0],
                )
            )
    structure = array(atoms)
    target_part = Template(structure, "T")
    binder_part = Template(structure, "B")
    scaffold: dict[str, Any] = {
        "target_templates": [target_part] if scope == "complex" else [],
        "binder_templates": [binder_part],
    }
    base = job("XXXXX", SCAFFOLD_TARGET, sanitize_unknown=False, **scaffold)
    native = job("AGWAG", SCAFFOLD_TARGET, **scaffold)
    features = OpenDDEDesignFeatures(base, np.arange(5, 10), templates=templates, straight_through=())
    fixed = {name: value for name, value in base.features.items() if name.startswith("template_")}
    assert fixed["template_pseudo_beta_mask"][0, 5, 6] == 1
    assert fixed["template_pseudo_beta_mask"][0, 0, 5] == (scope == "complex")
    assert not fixed["template_pseudo_beta_mask"][0, 9].any()
    for sequence in ("AGWAG", "WGAGA"):
        refreshed = features(probabilities(sequence), key=jax.random.key(5))
        for name, expected in fixed.items():
            np.testing.assert_array_equal(refreshed[name], expected, err_msg=name)
    loss = OpenDDEDesignLoss(
        model, features, output_loss=BinderTargetContact(), augment_geometry=False, trunk_precision="fp32"
    )

    @eqx.filter_jit
    def compare(loss, f, p):
        _, actual = loss.trunk(p, key=jax.random.key(0))
        expected = loss.model.embed_trunk(
            f | {"relp": loss.relp},
            native.n_token,
            n_cycle=1,
            msa={k: f[k] for k in ("msa", "has_deletion", "deletion_value")},
            template_features=_template_block(f),
            trimul_kernel="xla",
            triattn_kernel="xla",
        )
        return actual, expected

    native_features = jax.tree.map(jnp.asarray, native.features)
    actual, expected = compare(loss, native_features, probabilities("AGWAG"))
    check_native_parity(actual, expected)
    unconditioned_features = jax.tree.map(jnp.asarray, job("AGWAG", SCAFFOLD_TARGET).features)
    _, unconditioned = compare(loss, unconditioned_features, probabilities("AGWAG"))
    assert not np.allclose(actual.z, unconditioned.z)
    x = (0.8 * probabilities("AGWAG") + 0.01)[None]
    keys = jax.random.split(jax.random.key(1), 1)
    (_, _), gradient = batch_value_and_grad(loss, x, keys)
    forward = eqx.filter_jit(lambda loss, x, keys: loss(x, key=keys)[0].sum())
    check_directional_derivatives(
        lambda p: forward(loss, p, keys), x, gradient, tangent_direction(gradient), preserve_argmax=True
    )


def test_stopped_recycles_and_checkpointing(model, templates):
    features = OpenDDEDesignFeatures(job(), np.arange(2, 5), templates=templates)
    x = (0.8 * probabilities("AGW") + 0.01)[None]
    key = jax.random.split(jax.random.key(0), 1)
    vg = batch_value_and_grad
    results = {}
    for stopped in (False, True):
        for remat in (False, True):
            loss = OpenDDEDesignLoss(
                model,
                features,
                output_loss=BinderTargetContact(),
                recycling_steps=1,
                stop_recycling_gradient=stopped,
                remat=remat,
                augment_geometry=False,
                trunk_precision="fp32",
            )
            (value, _), grad = vg(loss, x, key)
            results[stopped, remat] = (value, grad)
    for stopped in (False, True):
        for a, b in zip(results[stopped, False], results[stopped, True], strict=True):
            np.testing.assert_allclose(a, b, rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose(results[True, True][0], results[False, True][0], rtol=1e-6)
    assert not np.allclose(results[True, True][1], results[False, True][1], rtol=1e-3, atol=1e-6)


def test_invalid_rows_and_binder_homologs(templates):
    base = job()
    with pytest.raises(ValueError, match="complete chain"):
        OpenDDEDesignFeatures(base, np.array([2, 3]), templates=templates)
    f = {**base.features, "profile": base.features["profile"].copy()}
    f["profile"][2] = 1 / 32
    from dataclasses import replace

    with pytest.raises(ValueError, match="profile"):
        OpenDDEDesignFeatures(replace(base, features=f), np.arange(2, 5), templates=templates)


def _prepared(sequence, *extra, bonds=()):
    spec = Assembly((Protein("C"), Protein(sequence), *extra), name="ligand", bonds=bonds)
    return features_for_job(spec)


def _zinc_name():
    component = get_component("ZN")
    assert component is not None
    return str(component.atom_name[0])


def test_ligand_atoms_match_native_and_stay_fixed(model, templates):
    base, native = _prepared("A", Ligand("ATP")), _prepared("W", Ligand("ATP"))
    rows = np.flatnonzero(base.features["asym_id"] == 1)
    features = OpenDDEDesignFeatures(base, rows, templates=templates)
    refreshed = eqx.filter_jit(lambda f, p: f(p))(features, probabilities("W"))
    count = native.n_atom
    ligand = native.features["is_ligand"].astype(bool)
    for name in (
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
        actual = refreshed[name][:count] if refreshed[name].shape[0] != native.n_token else refreshed[name]
        np.testing.assert_array_equal(actual, native.features[name], err_msg=name)
    np.testing.assert_array_equal(refreshed["frame_atom_index"], native.features["frame_atom_index"])
    assert len(np.unique(native.features["ref_space_uid"][ligand])) == 1
    assert not np.any(refreshed["plddt_m_rep_atom_mask"][:count][ligand])
    assert np.all(refreshed["restype"][np.asarray(features.ligand_tokens)].argmax(-1) == RESTYPE_INDEX["UNK"])

    loss = OpenDDEDesignLoss(
        model, features, output_loss=BinderTargetContact(), augment_geometry=False, trunk_precision="fp32"
    )

    @eqx.filter_jit
    def evaluate(loss, f, p):
        features_out, trunk = loss.trunk(p, key=jax.random.key(0))
        msa = {k: f[k] for k in ("msa", "has_deletion", "deletion_value")}
        expected = loss.model.embed_trunk(
            f | {"relp": loss.relp},
            native.n_token,
            n_cycle=1,
            msa=msa,
            template_features=_template_block(f),
            trimul_kernel="xla",
            triattn_kernel="xla",
        )
        return features_out, trunk, expected

    f, trunk, expected = evaluate(loss, jax.tree.map(jnp.asarray, native.features), probabilities("W"))
    check_native_parity(trunk, expected)
    structural, _ = loss.structural_features(f)
    for name in (
        "parent_residue_idx",
        "subtoken_role_id",
        "structural_polymer_type",
        "prev_parent_residue_idx",
        "next_parent_residue_idx",
    ):
        np.testing.assert_array_equal(structural[name], native.features[name], err_msg=name)
    xyz = jax.random.normal(jax.random.key(3), (features.atom_capacity, 3))
    output = loss.model_output(f, trunk, coordinates=xyz, requirements=OutputRequirements(backbone=True))
    ligand_tokens = np.asarray(features.ligand_tokens)
    assert output.backbone_mask is not None
    assert not output.backbone_mask[ligand_tokens].any()
    assert output.backbone_coordinates is not None
    np.testing.assert_array_equal(output.backbone_coordinates[ligand_tokens], 0)
    assert output.backbone_mask[~ligand_tokens].all()

    x = (0.8 * probabilities("W") + 0.01)[None]
    keys = jax.random.split(jax.random.key(1), 1)
    (_, _), grad = batch_value_and_grad(loss, x, keys)
    assert np.isfinite(grad).all()
    assert np.linalg.norm(grad) > 0


def test_multipart_ligand_has_no_polymer_neighbors(model, templates):
    if get_component("NAG") is None or get_component("BMA") is None:
        pytest.skip("NAG/BMA absent from the conformer store")
    native = _prepared("A", Ligand("CCD_NAG_BMA"))
    rows = np.flatnonzero(native.features["asym_id"] == 1)
    features = OpenDDEDesignFeatures(native, rows, templates=templates)
    loss = OpenDDEDesignLoss(model, features, output_loss=BinderTargetContact(), augment_geometry=False)
    structural, _ = loss.structural_features(features(probabilities("A")))
    for name in ("prev_parent_residue_idx", "next_parent_residue_idx"):
        np.testing.assert_array_equal(structural[name], native.features[name], err_msg=name)
    ligand = np.asarray(features.ligand_tokens)
    residue = native.features["residue_index"]
    parent = np.asarray(structural["parent_residue_idx"])
    first_nag = np.flatnonzero(ligand & (residue == 1))[0]
    bma_slots = (ligand & (residue == 2))[parent]
    assert bma_slots.any()
    assert np.all(np.asarray(structural["prev_parent_residue_idx"])[bma_slots] == first_nag)


def test_design_rejects_nucleic_acids_modified_residues_and_binder_bonds(templates):
    nucleic = features_for_job(Assembly((Protein("A"), DNA("A")), name="x"))
    with pytest.raises(ValueError, match="nucleic-acid"):
        OpenDDEDesignFeatures(nucleic, np.array([0]), templates=templates)
    modified = features_for_job(
        Assembly((Protein("A", modifications=(Modification(1, "CCD_SEP"),)), Protein("G")), name="x"),
    )
    glycine = np.flatnonzero(modified.features["entity_id"] == 1)
    with pytest.raises(ValueError, match="canonical amino acids or ligand atoms"):
        OpenDDEDesignFeatures(modified, glycine, templates=templates)
    name = _zinc_name()
    touched = _prepared("C", Ligand("ZN"), bonds=(Bond(("B", 1, "SG"), ("C", 1, name)),))
    with pytest.raises(ValueError, match="mutable chain"):
        OpenDDEDesignFeatures(touched, np.flatnonzero(touched.features["asym_id"] == 1), templates=templates)
    fixed = _prepared("A", Ligand("ZN"), bonds=(Bond(("A", 1, "SG"), ("C", 1, name)),))
    rows = np.flatnonzero(fixed.features["asym_id"] == 1)
    accepted = OpenDDEDesignFeatures(fixed, rows, templates=templates)
    assert np.asarray(accepted.features["token_bonds"])[0, -1] == 1
    assert not np.asarray(accepted.features["token_bonds"])[rows].any()
    assert np.all(np.asarray(accepted(probabilities("A"))["frame_atom_index"][-1]) == -1)


@pytest.mark.parametrize("target_msa", [None, TARGET_HOMOLOGS])
def test_straight_through_inputs_read_the_rounded_sequence_with_the_soft_gradient(templates, target_msa):
    from mufold.soft import rounded

    base = job(target_msa=target_msa)
    p = jax.nn.softmax(jax.random.normal(jax.random.key(0), (3, 20)), -1)
    plain = OpenDDEDesignFeatures(base, np.arange(2, 5), templates=templates, straight_through=())
    soft, hard = plain.sequence_features(p), plain.sequence_features(rounded(p))
    keys = {"residues": "restype", "alignment": "msa", "profile": "profile"}
    keys = {name: key for name, key in keys.items() if key in soft}
    for names in (("profile",), ("residues", "alignment"), ("residues", "alignment", "profile")):
        mixed = OpenDDEDesignFeatures(base, np.arange(2, 5), templates=templates, straight_through=names)
        found = mixed.sequence_features(p)
        for name, key in keys.items():
            np.testing.assert_allclose(found[key], (hard if name in names else soft)[key], atol=1e-6)
            weights = jax.random.normal(jax.random.key(1), soft[key].shape)

            def linear(q, features=mixed, key=key, weights=weights):
                return (features.sequence_features(q)[key] * weights).sum()

            def reference(q, key=key, weights=weights):
                return (plain.sequence_features(q)[key] * weights).sum()

            np.testing.assert_allclose(jax.grad(linear)(p), jax.grad(reference)(p), atol=1e-5)
    with pytest.raises(ValueError, match="unknown sequence inputs"):
        OpenDDEDesignFeatures(base, np.arange(2, 5), templates=templates, straight_through=("atoms",))
