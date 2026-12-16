from dataclasses import replace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import DNA, Assembly, Bond, Ligand, Modification, Protein
from mufold.design import (
    AMINO_ACIDS,
    BinderTargetContact,
    BinderTargetPAE,
    EvaluationOptions,
    GradientPolicy,
    IPTMLoss,
    LigandContext,
    OutputLoss,
    OutputRequirements,
    PLDDTLoss,
    WithinBinderContact,
    batch_value_and_grad,
    batched_simplex_APGM,
    optimize_then_sharpen,
    validate_output,
)
from mufold.design.validation import (
    check_batch_independence,
    check_directional_derivatives,
    check_native_parity,
    tangent_direction,
)
from mufold.models.mpnn.design import InverseFoldingSequenceRecovery
from mufold.models.mpnn.model import MPNN
from mufold.models.promera.config import Dims, MSAConfig, PairformerConfig, PromeraConfig, ScoreModelConfig
from mufold.models.promera.data import features_for_job
from mufold.models.promera.data.ccd import component_store, residue_template
from mufold.models.promera.data.conditioning import DistanceConditioning
from mufold.models.promera.design import PromeraDesignLoss, ResidueProximityBias
from mufold.models.promera.design_features import AA_COLUMNS, PromeraDesignFeatures, build_atom_templates
from mufold.models.promera.inference import prepare
from mufold.models.promera.model.promera import PromeraModel, TrunkOutputs, subsample_msa
from mufold.weights import repo_path


def _dummy_trunk(n_tokens: int) -> TrunkOutputs:
    return TrunkOutputs(
        s_inputs=jnp.zeros((n_tokens, 1)),
        s_init=jnp.zeros((n_tokens, 1)),
        z_init=jnp.zeros((n_tokens, n_tokens, 1)),
        relpos=jnp.zeros((n_tokens, n_tokens, 1)),
        s=jnp.zeros((n_tokens, 1)),
        z=jnp.zeros((n_tokens, n_tokens, 1)),
        distogram_logits=jnp.zeros((n_tokens, n_tokens, 64)),
    )


class CenteredRNG:
    def randn(self, *shape):
        return np.zeros(shape)

    def normal(self, *, size):
        assert size == 4
        return np.array([0.0, 0.0, 0.0, 1.0])


def query_only(ids, sequence, **kwargs):
    return Protein(sequence, ids=ids, unpaired_msa="", **kwargs)


def featurize(*entries, bonds=(), epitopes=None, rng=None):
    built = features_for_job(
        Assembly(entries, bonds, name="test"),
        epitopes=epitopes,
        rng=rng or CenteredRNG(),  # ty: ignore[invalid-argument-type]
    )
    return built.features, built.structure, built.host


def job(sequence="WWW"):
    return featurize(query_only("T", "DC"), query_only("B", sequence))


def probabilities(sequence):
    return jax.nn.one_hot(jnp.asarray([AMINO_ACIDS.index(a) for a in sequence]), 20)


@pytest.fixture(scope="module")
def templates():
    try:
        component_store()
    except FileNotFoundError:
        pytest.skip("Promera's converted reference CCD store is required")
    return build_atom_templates()


@pytest.fixture(scope="module")
def model():
    config = PromeraConfig(
        dims=Dims(atom_s=8, atom_z=4, token_s=32, token_z=16),
        msa=MSAConfig(msa_s=8, msa_blocks=1, pairwise_head_width=4, pairwise_num_heads=2),
        pairformer=PairformerConfig(num_blocks=2, num_heads=4, pairwise_head_width=4, pairwise_num_heads=2),
        score_model=ScoreModelConfig(
            dim_fourier=8,
            atom_encoder_depth=1,
            atom_encoder_heads=2,
            token_transformer_depth=1,
            token_transformer_heads=4,
            atom_decoder_depth=1,
            atom_decoder_heads=2,
        ),
        confidence_pairformer=PairformerConfig(num_blocks=1, num_heads=4, pairwise_head_width=4, pairwise_num_heads=2),
        contact_pairformer=PairformerConfig(num_blocks=0),
    )
    shape = eqx.filter_eval_shape(PromeraModel, config, key=jax.random.key(0))
    rng = np.random.default_rng(10)
    return prepare(
        jax.tree.map(
            lambda x: jnp.asarray(rng.normal(0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x,
            shape,
        )
    )


def adapter(model, templates, term, *, evaluation=None, gradients=None, ligand_context=None, target_rows=None):
    feats, _, host = job()
    features = PromeraDesignFeatures(
        feats, np.arange(2, 5), atom_names=host["ref_atom_name"], templates=templates, straight_through=()
    )
    return PromeraDesignLoss(
        model,
        features,
        output_loss=term,
        target_rows=target_rows,
        ligand_context=ligand_context,
        augment_geometry=False,
        evaluation=EvaluationOptions(sampling_steps=2) if evaluation is None else evaluation,
        gradients=gradients,
    )


def test_an_unbound_binder_has_empty_target_rows(model, templates):
    for empty in ([], np.array([], dtype=int)):
        assert adapter(model, templates, WithinBinderContact(), target_rows=empty).target_rows.shape == (0,)
    with pytest.raises(ValueError, match="unique and in range"):
        adapter(model, templates, WithinBinderContact(), target_rows=np.array([999]))


def test_geometry_matches_native_for_every_amino_acid(templates):
    feats, _, host = job("W" * 20)
    features = PromeraDesignFeatures(feats, np.arange(2, 22), atom_names=host["ref_atom_name"], templates=templates)
    native, _, expected = job(AMINO_ACIDS)
    f = eqx.filter_jit(lambda features, p: features(p))(features, probabilities(AMINO_ACIDS))
    n = len(expected["ref_pos"])
    assert f["atom_pad_mask"].sum() == n
    for name in (
        "ref_pos",
        "ref_element",
        "ref_charge",
        "ref_hydrogens",
        "ref_atom_name_chars",
        "atom_to_token",
        "ref_space_uid",
    ):
        np.testing.assert_allclose(f[name][:n], native[name][:n], atol=1e-6, err_msg=name)
    for name in ("token_to_rep_atom", "restype", "profile", "msa", "msa_mask"):
        np.testing.assert_array_equal(f[name], native[name])
    for name in ("ref_pos", "ref_element", "atom_pad_mask"):
        np.testing.assert_array_equal(f[name][n:], 0)
    np.testing.assert_array_equal(
        expected["ref_atom_name"][f["backbone_indices"]], np.broadcast_to(["N", "CA", "C", "O"], (22, 4))
    )


def _ligand_job(binder, ligand="ATP", bonds=(), rng=None):
    return featurize(query_only("T", "C"), Ligand(ligand, ids="L"), query_only("B", binder), bonds=bonds, rng=rng)


def _zinc_name():
    return str(residue_template("ZN", True).atom_name[0])


def test_ligand_atoms_match_native_and_condition_the_trunk(model, templates):
    feats, _, host = _ligand_job("XXX")
    binder = np.flatnonzero(host["asym_id_"] == "B")
    features = PromeraDesignFeatures(feats, binder, atom_names=host["ref_atom_name"], templates=templates)
    native, _, expected = _ligand_job("AGW")
    f = features(probabilities("AGW"))
    n = len(expected["ref_pos"])
    ligand_atoms = expected["atom_is_ligand"].astype(bool)
    assert ligand_atoms.any()
    assert np.unique(expected["ref_space_uid"][ligand_atoms]).size == 1
    for name in (
        "ref_pos",
        "ref_element",
        "ref_charge",
        "ref_hydrogens",
        "ref_atom_name_chars",
        "atom_to_token",
        "ref_space_uid",
    ):
        np.testing.assert_allclose(f[name][:n], native[name][:n], atol=1e-6, err_msg=name)
    for name in ("token_to_rep_atom", "restype", "profile", "msa", "token_bonds", "is_std", "frames_mask"):
        np.testing.assert_array_equal(f[name], native[name], err_msg=name)
    for name in ("atom_is_ligand", "atom_is_std", "atom_is_protein"):
        np.testing.assert_array_equal(f[name][:n], native[name][:n].astype(bool), err_msg=name)
    assert not f["frames_mask"][features.ligand_tokens].any()

    loss = PromeraDesignLoss(model, features, output_loss=BinderTargetContact(), augment_geometry=False)

    @eqx.filter_jit
    def compare(loss, p, native):
        actual_features, actual = loss.trunk(p, key=jax.random.key(0))
        expected_trunk = loss.model.pairformer_forward(native, 1, key=jax.random.key(0), kernel="xla")
        return actual_features, actual, expected_trunk

    refreshed, actual, expected_trunk = compare(loss, probabilities("AGW"), jax.tree.map(jnp.asarray, native))
    check_native_parity(actual, expected_trunk)
    out = loss.output(
        (refreshed, actual),
        jnp.ones((loss.features.atom_capacity, 3)),
        requirements=OutputRequirements(distogram=True, backbone=True, coordinates=True),
    )
    assert out.backbone_mask is not None
    expected_mask = jnp.broadcast_to(~features.ligand_tokens[:, None], out.backbone_mask.shape)
    np.testing.assert_array_equal(out.backbone_mask, expected_mask)
    assert np.all(np.asarray(out.backbone_coordinates)[np.asarray(features.ligand_tokens)] == 0)
    grad = jax.grad(lambda p: loss.trunk(p, key=jax.random.key(0))[1].distogram_logits.sum())(probabilities("AGW"))
    assert np.isfinite(grad).all()
    assert np.any(grad)


def test_design_rejects_nucleic_acids_modified_residues_and_binder_bonds(templates):
    def rows(host):
        return np.flatnonzero(host["asym_id_"] == "B")

    dna, _, host = featurize(DNA("A", ids="T"), query_only("B", "WWW"))
    with pytest.raises(ValueError, match="nucleic-acid"):
        PromeraDesignFeatures(dna, rows(host), atom_names=host["ref_atom_name"], templates=templates)

    modified, _, host = featurize(query_only("T", "X", modifications=[Modification(1, "SEP")]), query_only("B", "WWW"))
    with pytest.raises(ValueError, match="canonical amino acids or ligand atoms"):
        PromeraDesignFeatures(modified, rows(host), atom_names=host["ref_atom_name"], templates=templates)

    zinc = _zinc_name()
    bond = Bond(("B", 1, "SG"), ("L", 1, zinc))
    linked, _, host = _ligand_job("C", ligand="ZN", bonds=(bond,))
    assert linked["token_bonds"].sum() > 0
    with pytest.raises(ValueError, match="must not touch the mutable chain"):
        PromeraDesignFeatures(linked, rows(host), atom_names=host["ref_atom_name"], templates=templates)

    fixed_bond = Bond(("T", 1, "SG"), ("L", 1, zinc))
    accepted, _, host = _ligand_job("WWW", ligand="ZN", bonds=(fixed_bond,))
    features = PromeraDesignFeatures(accepted, rows(host), atom_names=host["ref_atom_name"], templates=templates)
    refreshed = features(probabilities("WWW"))
    np.testing.assert_array_equal(refreshed["token_bonds"], accepted["token_bonds"])
    assert int(features.ligand_tokens.sum()) == 1


def test_query_copies_and_profile_preserve_fixed_alignments(templates):
    feats, _, host = job()
    feats["msa"] = np.vstack([feats["msa"][0], feats["msa"][0], np.array([2, 3, 0, 0, 0])])
    feats["msa"][1, :2] = [4, 5]
    for name in ("msa_mask", "msa_paired", "has_deletion", "deletion_value"):
        feats[name] = np.repeat(feats[name][:1], 3, axis=0)
    features = PromeraDesignFeatures(feats, np.arange(2, 5), atom_names=host["ref_atom_name"], templates=templates)
    p = 0.8 * probabilities("AGW") + 0.01
    f = features(p)
    np.testing.assert_array_equal(f["msa_probabilities"][:, :2], jax.nn.one_hot(feats["msa"][:, :2], 34))
    np.testing.assert_array_equal(f["msa_probabilities"][2, 2:], jax.nn.one_hot(jnp.zeros(3, int), 34))
    np.testing.assert_array_equal(f["profile"][:2], feats["profile"][:2])
    for name, scale in (("restype_probabilities", 1), ("profile", 1), ("msa_probabilities", 2)):
        grad = jax.grad(lambda p, name=name: features(p)[name][..., AA_COLUMNS[0]].sum())(p)
        np.testing.assert_array_equal(grad[:, 0], scale)
        np.testing.assert_array_equal(grad[:, 1:], 0)
    subset = subsample_msa(f, 2, jax.random.key(2))
    np.testing.assert_array_equal(subset["msa_probabilities"].argmax(-1), subset["msa"])


def test_onehot_native_trunk_and_soft_gradient(model, templates, monkeypatch):
    loss = adapter(model, templates, BinderTargetContact() + 0.2 * WithinBinderContact())
    native, _, _ = job("AGW")

    @eqx.filter_jit
    def compare(loss, p, native):
        _, actual = loss.trunk(p, key=jax.random.key(0))
        expected = loss.model.pairformer_forward(native, 1, key=jax.random.key(0), kernel="xla")
        return actual, expected

    actual, expected = compare(loss, probabilities("AGW"), jax.tree.map(jnp.asarray, native))
    check_native_parity(actual, expected)
    x = jnp.stack([0.8 * probabilities("AGW") + 0.01, 0.8 * probabilities("GWA") + 0.01])
    keys = jax.random.split(jax.random.key(1), 2)
    parallel = adapter(model, templates, loss.output_loss, evaluation=EvaluationOptions(batch_size=None))
    check_batch_independence(loss, x, keys, alternative=parallel, atol=1e-6)
    (_, _), grad = batch_value_and_grad(loss, x, keys)
    assert np.all(np.linalg.norm(grad, axis=-1) > 0)
    forward = eqx.filter_jit(lambda f, x, k: f(x, key=k)[0].sum())
    check_directional_derivatives(
        lambda p: forward(loss, p, keys), x, grad, tangent_direction(grad), preserve_argmax=True
    )

    def forbidden(*args, **kwargs):
        pytest.fail("contact-only loss must skip sampling")

    monkeypatch.setattr(PromeraDesignLoss, "sample", forbidden)
    final, best = batched_simplex_APGM(loss_function=loss, x=x, key=jax.random.key(8), n_steps=2, stepsize=0.1)
    for p in (final, best):
        assert np.isfinite(p).all()
        np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)


def test_recycling_and_remat_policies(model, templates):
    p = (0.8 * probabilities("AGW") + 0.01)[None]
    keys = jax.random.split(jax.random.key(0), 1)
    evaluate = batch_value_and_grad
    results = {}
    for stopped in (True, False):
        for remat in (True, False):
            loss = adapter(
                model,
                templates,
                BinderTargetContact(),
                evaluation=EvaluationOptions(recycling_steps=1, remat=remat),
                gradients=GradientPolicy(stop_recycling_gradient=stopped),
            )
            results[stopped, remat] = evaluate(loss, p, keys)
    for stopped in (True, False):
        check_native_parity(results[stopped, True], results[stopped, False], atol=1e-6)
    np.testing.assert_allclose(results[True, True][0][0], results[False, True][0][0], atol=1e-6)
    assert not np.allclose(results[True, True][1], results[False, True][1])


class BackboneLoss(OutputLoss):
    @property
    def requirements(self):
        return OutputRequirements(backbone=True)

    def __call__(self, sequence, output, *, key):
        value = jnp.square(output.backbone_coordinates).mean()
        return value, {"backbone": value}


@pytest.mark.parametrize("with_sugars", [True, False])
def test_fixed_sugar_context_survives_rounded_atom_refresh(model, templates, with_sugars):
    context = (
        LigandContext(jnp.array([[1.0, 2, 3], [4.0, 5, 6]]), jnp.array([6, 8]), jnp.array([True, False]))
        if with_sugars
        else None
    )
    recovery = InverseFoldingSequenceRecovery(MPNN("ligand_mpnn", {}), num_samples=1, jacobi_iterations=1)
    loss = adapter(model, templates, recovery, ligand_context=context)

    @eqx.filter_jit
    def output(loss, p):
        f = loss.features(p)
        xyz = jnp.arange(loss.features.atom_capacity * 3, dtype=jnp.float32).reshape(-1, 3)
        trunk = _dummy_trunk(len(f["restype"]))
        return loss.output((f, trunk), xyz, requirements=loss.terms.requirements)

    for sequence in ("AGW", "WGA"):
        out = output(loss, probabilities(sequence))
        validate_output(out, recovery.requirements, check_values=True)
        for actual, expected in zip(
            jax.tree.leaves(out.ligand_context), jax.tree.leaves(loss.ligand_context), strict=True
        ):
            np.testing.assert_array_equal(actual, expected)
    if with_sugars:
        assert context is not None
        moved = eqx.tree_at(lambda loss: loss.ligand_context.coordinates, loss, context.coordinates + 10)
        np.testing.assert_array_equal(
            output(moved, probabilities("AGW")).ligand_context.coordinates, context.coordinates + 10
        )


def test_sampling_masks_multiple_samples_and_gradients(model, templates):
    options = EvaluationOptions(sampling_steps=2, num_samples=2)
    loss = adapter(model, templates, BackboneLoss(), evaluation=options)
    p = (0.8 * probabilities("AGW") + 0.01)[None]
    keys = jax.random.split(jax.random.key(7), 1)
    (v, aux), grad = batch_value_and_grad(loss, p, keys)
    assert aux["samples"]["backbone"].shape == (1, 2)
    assert not np.isclose(*aux["samples"]["backbone"][0])
    np.testing.assert_allclose(v, aux["samples"]["backbone"].mean(-1))
    np.testing.assert_array_equal(grad, 0)
    full = adapter(
        model,
        templates,
        BackboneLoss(),
        evaluation=replace(options, num_samples=1),
        gradients=GradientPolicy(coordinate_gradients=True),
    )
    (_, _), grad = batch_value_and_grad(full, p, keys)
    assert np.isfinite(grad).all()
    assert np.linalg.norm(grad) > 0
    unchecked = adapter(
        model,
        templates,
        BackboneLoss(),
        evaluation=replace(options, num_samples=1, remat=False),
        gradients=GradientPolicy(coordinate_gradients=True),
    )
    (_, _), plain = batch_value_and_grad(unchecked, p, keys)
    assert np.linalg.norm(grad - plain) < 1e-4 * np.linalg.norm(plain)

    @eqx.filter_jit
    def output(loss, p):
        state = loss.trunk(p, key=keys[0])
        coords = loss.sample(state, key=keys[0])
        return loss.output(state, coords[0], requirements=loss.terms.requirements)

    out = output(loss, p[0])
    validate_output(out, loss.terms.requirements, check_values=True)
    np.testing.assert_array_equal(out.structure_coordinates[~out.structure_mask], 0)


def test_confidence_direct_gradients_with_frozen_coordinates(model, templates):
    terms = (PLDDTLoss(), BinderTargetPAE(), IPTMLoss())
    loss = adapter(model, templates, terms[0] + terms[1] + terms[2])
    p = 0.8 * probabilities("AGW") + 0.01
    xyz = jax.random.normal(jax.random.key(42), (loss.features.atom_capacity, 3))

    def score(loss, p, xyz):
        state = loss.trunk(p, key=jax.random.key(0))
        out = loss.output(state, xyz, requirements=loss.terms.requirements)
        return jnp.stack([term(p, out, key=jax.random.key(0))[0] for term in terms]), out

    forward = eqx.filter_jit(score)
    jac, out = eqx.filter_jit(lambda loss, p, xyz: jax.jacrev(lambda p: score(loss, p, xyz), has_aux=True)(p))(
        loss, p, xyz
    )
    validate_output(out, loss.terms.requirements, check_values=True)
    for i in range(3):
        assert np.isfinite(jac[i]).all()
        check_directional_derivatives(
            lambda p, i=i: forward(loss, p, xyz)[0][i], p, jac[i], tangent_direction(jac[i]), preserve_argmax=True
        )
    dx = eqx.filter_jit(lambda loss, p, xyz: jax.grad(lambda xyz: score(loss, p, xyz)[0].sum())(xyz))(loss, p, xyz)
    np.testing.assert_array_equal(dx, 0)


def test_rejects_invalid_features_and_unsupported_outputs(model, templates):
    feats, _, host = job()
    kwargs: dict[str, Any] = {"atom_names": host["ref_atom_name"], "templates": templates}
    with pytest.raises(ValueError, match="complete"):
        PromeraDesignFeatures(feats, np.array([2, 4]), **kwargs)
    bad = feats | {"profile": feats["profile"].copy()}
    bad["profile"][2] = 1 / 34
    with pytest.raises(ValueError, match="query-only"):
        PromeraDesignFeatures(bad, np.arange(2, 5), **kwargs)
    bad = feats | {"msa": feats["msa"].copy()}
    bad["msa"][0, 2] = 2
    with pytest.raises(ValueError, match="binder MSA"):
        PromeraDesignFeatures(bad, np.arange(2, 5), **kwargs)

    class CALoss(OutputLoss):
        @property
        def requirements(self):
            return OutputRequirements(plddt_ca=True)

    with pytest.raises(ValueError, match="plddt_ca"):
        adapter(model, templates, CALoss())


@pytest.mark.parametrize("amino_acids", ["DE", "KR"])
def test_proximity_recovery_uses_each_sample_and_native_atom_mapping(model, templates, monkeypatch, amino_acids):
    import mufold.models.mpnn.design as mpnn_design

    recovery = InverseFoldingSequenceRecovery(
        MPNN("protein_mpnn", {}),
        bias=jnp.zeros((3, 20)).at[:, AMINO_ACIDS.index("A")].set(1.0),
        structure_bias=ResidueProximityBias(target_row=0, amino_acids=amino_acids, beta=4.0, width=1.0),
        temp=0,
        num_samples=2,
        jacobi_iterations=2,
    )
    loss = adapter(model, templates, recovery, evaluation=EvaluationOptions(num_samples=2))

    def samples(self, state, *, key):
        f, _ = state
        ca_atoms = f["backbone_indices"][self.features.binder_rows, 1]
        xyz = jnp.zeros((2, self.features.atom_capacity, 3))
        xyz = xyz.at[0, ca_atoms, 0].set(jnp.array([2.0, 30.0, 30.0]))
        return xyz.at[1, ca_atoms, 0].set(jnp.array([30.0, 2.0, 30.0]))

    monkeypatch.setattr(PromeraDesignLoss, "sample", samples)
    monkeypatch.setattr(mpnn_design, "_encode", lambda *args: ())
    monkeypatch.setattr(
        mpnn_design, "decode_parallel", lambda params, encoded, sequence, *args: jnp.zeros_like(sequence)
    )
    preferred = min(AMINO_ACIDS.index(a) for a in amino_acids)
    p = probabilities(AMINO_ACIDS[preferred] + "AA")[None]
    (value, aux), grad = batch_value_and_grad(loss, p, jax.random.split(jax.random.key(0), 1))
    np.testing.assert_allclose(aux["samples"]["sequence_recovery"], [[1.0, 1 / 3]])
    np.testing.assert_allclose(value, [-2 / 3])
    expected = jnp.zeros_like(p).at[:, :2, preferred].set(-1 / 6)
    expected = expected.at[:, :2, AMINO_ACIDS.index("A")].set(-1 / 6)
    expected = expected.at[:, 2, AMINO_ACIDS.index("A")].set(-1 / 3)
    np.testing.assert_allclose(grad, expected)


def test_mpnn_recovery_and_sharpening(model, templates):
    from tensorferry import exists

    from mufold.models.mpnn.model import DEFAULT_WEIGHTS

    if not exists(repo_path("mpnn", DEFAULT_WEIGHTS["protein_mpnn"])):
        pytest.skip("converted ProteinMPNN checkpoint required for recovery integration")
    recovery = InverseFoldingSequenceRecovery(MPNN.from_checkpoint("protein_mpnn"), num_samples=2, jacobi_iterations=2)
    loss = adapter(model, templates, recovery)
    p = (0.8 * probabilities("AGW") + 0.01)[None]
    key = jax.random.key(2)
    keys = jax.random.split(key, 1)
    (value, _), gradient = batch_value_and_grad(loss, p, keys)

    @eqx.filter_jit
    def target(loss, p, key):
        feature_key, sample_key, loss_key = loss.evaluation.keys(key)
        state = loss.trunk(p, key=feature_key)
        xyz = loss.sample(state, key=sample_key)[0]
        output = loss.output(state, xyz, requirements=recovery.requirements)
        return loss.terms.recovery_target(output, key=loss.evaluation.loss_keys(loss_key)[0])

    recovered = target(loss, p[0], keys[0])
    np.testing.assert_allclose(recovered.sum(-1), 1)
    np.testing.assert_allclose(value[0], -(recovered * p[0]).sum(-1).mean())
    np.testing.assert_allclose(gradient[0], -recovered / 3)
    combined = adapter(model, templates, 2 * BinderTargetContact() + WithinBinderContact() + 5 * recovery)
    result = optimize_then_sharpen(combined, p, key=key, soft_steps=1, sharpen_steps=1)
    for array in result:
        assert np.isfinite(array).all()
        assert np.all(array >= 0)
        np.testing.assert_allclose(array.sum(-1), 1, atol=1e-6)


@pytest.mark.parametrize("scope", ["target", "binder", "chains", "complex"])
def test_native_conditioned_prediction(model, templates, scope):
    from mufold.models.promera.config import InferenceConfig
    from mufold.models.promera.inference import predict

    feats, _, host = job("XXX")
    binder = np.arange(5) >= 2
    valid = ~binder if scope == "target" else binder if scope == "binder" else np.ones(5, bool)
    pairs = binder[:, None] == binder[None, :] if scope == "chains" else None
    condition = DistanceConditioning(
        np.array([[0, 0, 0], [9, 0, 0], [0, 4, 0], [4, 4, 0], [8, 4, 0]]), valid, pair_mask=pairs
    )
    feats |= condition.features(5)
    features = PromeraDesignFeatures(
        feats, np.arange(2, 5), atom_names=host["ref_atom_name"], templates=templates, straight_through=()
    )
    for sequence in ("AGW", "WGA"):
        refreshed = features(probabilities(sequence), key=jax.random.key(5))
        for name in ("distogram_emb", "distogram_mask"):
            np.testing.assert_array_equal(refreshed[name], feats[name])
    loss = PromeraDesignLoss(model, features, output_loss=BinderTargetContact(), augment_geometry=False)
    _, trunk = eqx.filter_jit(lambda loss: loss.trunk(probabilities("AGW"), key=jax.random.key(0)))(loss)
    result = predict(
        model,
        Assembly((query_only("T", "DC"), query_only("B", "AGW")), name="test"),
        key=jax.random.key(0),
        conditioning=condition,
        cfg=InferenceConfig(recycling_steps=0, diffusion_steps=2, diffusion_samples=1),
        kernel="xla",
        precision="fp32",
    )
    np.testing.assert_allclose(result.distogram_logits, trunk.distogram_logits, atol=1e-6)
    assert np.isfinite(result.coords).all()
    plain = eqx.tree_at(lambda f: f.features.features["distogram_mask"], loss, jnp.zeros((5, 5), bool))
    _, unconditioned = eqx.filter_jit(lambda loss: loss.trunk(probabilities("AGW"), key=jax.random.key(0)))(plain)
    assert not np.allclose(trunk.z, unconditioned.z)
    x = (0.8 * probabilities("AGW") + 0.01)[None]
    keys = jax.random.split(jax.random.key(1), 1)
    (_, _), gradient = batch_value_and_grad(loss, x, keys)
    forward = eqx.filter_jit(lambda loss, x, keys: loss(x, key=keys)[0].sum())
    check_directional_derivatives(
        lambda p: forward(loss, p, keys), x, gradient, tangent_direction(gradient), preserve_argmax=True
    )


@pytest.mark.usefixtures("templates")
def test_samples_expose_native_coordinates_and_confidences(model):
    from mufold.models.promera.config import InferenceConfig
    from mufold.models.promera.inference import predict

    sequences = (
        query_only("P", "GXW", modifications=(Modification(2, "SEP"),)),
        DNA("AC", ids="D"),
        Ligand("ZN", ids="L"),
    )
    result = predict(
        model,
        Assembly(sequences, name="samples"),
        key=jax.random.key(3),
        cfg=InferenceConfig(recycling_steps=0, diffusion_steps=3, diffusion_samples=2),
        kernel="xla",
        precision="fp32",
    )
    samples = result.samples()
    assert [s.index for s in samples] == [0, 1]
    for s, summary in zip(samples, result.summaries, strict=True):
        np.testing.assert_array_equal(s.atoms.coord, result.coords[s.index])
        np.testing.assert_allclose(
            s.atoms.b_factor,
            100 * result.confidence.plddt_token[s.index, s.atom_token],
            rtol=1e-6,
        )
        np.testing.assert_array_equal(s.atom_token, result.job.atom_token[result.job.atom_mask])
        assert s.plddt_token is not None
        np.testing.assert_allclose(s.plddt_token, result.confidence.plddt_token[s.index], rtol=1e-6)
        np.testing.assert_array_equal(s.pae, result.confidence.pae[s.index])
        assert s.iptm is not None
        assert (s.ptm, s.iptm) == (summary.ptm, summary.iptm)
    tokens = samples[0]
    assert tokens.chain_ids == ("P", "D", "L")
    assert tokens.token_mol_type.tolist() == ["protein"] * 12 + ["dna"] * 2 + ["ligand"]
    assert tokens.token_res_id.tolist() == [1] + [2] * 10 + [3, 1, 2, 1]


def test_sidechain_context_uses_current_atom_templates_and_sample(model, templates):
    recovery = InverseFoldingSequenceRecovery(MPNN("ligand_mpnn", {}), use_sidechain_context=True)
    loss = adapter(model, templates, recovery)

    @eqx.filter_jit
    def output(loss, p, shift):
        f = loss.features(p)
        xyz = jnp.arange(loss.features.atom_capacity * 3, dtype=jnp.float32).reshape(-1, 3) + shift
        trunk = _dummy_trunk(len(f["restype"]))
        return loss.output((f, trunk), xyz, requirements=loss.terms.requirements)

    counts = []
    for sequence in ("WWW", "GGG"):
        first = output(loss, probabilities(sequence), 0.0)
        second = output(loss, probabilities(sequence), 10.0)
        validate_output(first, recovery.requirements, check_values=True)
        counts.append(int(first.sidechain_context.mask.sum()))
        np.testing.assert_array_equal(second.sidechain_context.coordinates, first.sidechain_context.coordinates + 10)
        np.testing.assert_array_equal(first.sidechain_context.mask, second.sidechain_context.mask)
    assert counts == [31, 4]


def test_straight_through_inputs_read_the_rounded_sequence_with_the_soft_gradient(templates):
    from mufold.soft import rounded

    feats, _, host = job()
    rows = np.arange(2, 5)
    p = jax.nn.softmax(jax.random.normal(jax.random.key(0), (len(rows), 20)), -1)
    plain = PromeraDesignFeatures(
        feats, rows, atom_names=host["ref_atom_name"], templates=templates, straight_through=()
    )
    soft, hard = plain(p), plain(rounded(p))
    keys = {"residues": "restype_probabilities", "alignment": "msa_probabilities", "profile": "profile"}
    for names in (("profile",), ("residues", "alignment"), ("residues", "alignment", "profile")):
        mixed = PromeraDesignFeatures(
            feats, rows, atom_names=host["ref_atom_name"], templates=templates, straight_through=names
        )
        found = mixed(p)
        for name, key in keys.items():
            np.testing.assert_allclose(found[key], (hard if name in names else soft)[key], atol=1e-6)
            weights = jax.random.normal(jax.random.key(1), soft[key].shape)

            def linear(q, features=mixed, key=key, weights=weights):
                return (features(q)[key] * weights).sum()

            def reference(q, key=key, weights=weights):
                return (plain(q)[key] * weights).sum()

            np.testing.assert_allclose(jax.grad(linear)(p), jax.grad(reference)(p), atol=1e-5)
    with pytest.raises(ValueError, match="unknown sequence inputs"):
        PromeraDesignFeatures(
            feats, rows, atom_names=host["ref_atom_name"], templates=templates, straight_through=("x",)
        )


def test_an_unpadded_job_skips_the_pair_masks_exactly(model):
    feats = jax.tree.map(jnp.asarray, job()[0])
    x = 4.0 * jax.random.normal(jax.random.key(1), (feats["atom_pad_mask"].shape[0], 3))

    def run(padded: bool) -> tuple:
        def fold(m, f):
            trunk = m.pairformer_forward(f, 2, key=jax.random.key(0), kernel="xla", padded=padded)
            return trunk, m.sm_confidence_module(f, trunk, x, kernel="xla", padded=padded)

        return eqx.filter_jit(fold)(model, feats)

    (masked, masked_conf), (unmasked, unmasked_conf) = run(True), run(False)
    for name in ("s", "z", "distogram_logits"):
        np.testing.assert_allclose(getattr(unmasked, name), getattr(masked, name), rtol=1e-6, atol=1e-6, err_msg=name)
    for name in ("plddt", "pae"):
        np.testing.assert_allclose(unmasked_conf[name], masked_conf[name], rtol=1e-6, atol=1e-6, err_msg=name)
