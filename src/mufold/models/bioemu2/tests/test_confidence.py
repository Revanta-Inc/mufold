from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Assembly, Protein
from mufold.alphabet import AMINO_ACIDS
from mufold.design import (
    BinderTargetContact,
    BinderTargetPAE,
    ConfidenceScoredDesignLoss,
    EvaluationOptions,
    GradientPolicy,
    InterfacePDE,
    IPTMLoss,
    PLDDTLoss,
    ProteinAtomMapping,
    SampledBinderTargetContact,
    StructureAtomLayout,
    TargetBinderPAE,
    batch_value_and_grad,
)
from mufold.design.outputs import OutputRequirements, validate_output
from mufold.design.validation import check_batch_independence, check_directional_derivatives, tangent_direction
from mufold.models.bioemu2.data import features_for_job
from mufold.models.bioemu2.design import BioEmu2DesignLoss
from mufold.models.bioemu2.design_features import BioEmu2DesignFeatures, binder_rows_of_chain
from mufold.models.esmfold2.data import features_for_job as esm_features_for_job
from mufold.models.esmfold2.design import ESMFold2DesignLoss
from mufold.models.esmfold2.design_features import ESMFold2DesignFeatures, build_atom_templates
from mufold.models.esmfold2.design_features import binder_rows_of_chain as esm_binder_rows
from mufold.models.esmfold2.tests._fixtures import CCD_STORE, needs_ccd_store
from mufold.models.esmfold2.tests.test_design import design_model
from mufold.tests._fixtures import highest_precision as highest_precision

pytestmark = needs_ccd_store


@pytest.fixture(scope="module")
def models(model):
    return model, design_model("release")


def jobs(binder="GW", target="DC"):
    source = features_for_job(Assembly([Protein(target, ids="T"), Protein(binder, ids="B")]), window_size=4)
    destination = esm_features_for_job(Assembly([Protein(binder, ids="B"), Protein(target, ids="T")]), ccd=CCD_STORE)
    return source, destination


def transfer(
    models,
    objective,
    *,
    num_samples=2,
    coordinate_gradients=False,
    stop_recycling_gradient=True,
    batch_size=1,
    straight_through=frozenset(),
):
    source_job, destination_job = jobs()
    source_features = BioEmu2DesignFeatures(
        source_job, binder_rows_of_chain(source_job, "B"), window_size=4, straight_through=frozenset()
    )
    destination_features = ESMFold2DesignFeatures(
        destination_job,
        esm_binder_rows(destination_job, "B"),
        templates=build_atom_templates(CCD_STORE),
        straight_through=straight_through,
    )
    options = EvaluationOptions(
        num_samples=num_samples, sampling_steps=2, batch_size=batch_size, remat=False, matmul_precision="highest"
    )
    source = BioEmu2DesignLoss(
        models[0],
        source_features,
        output_loss=BinderTargetContact(),
        evaluation=options,
        gradients=GradientPolicy(
            coordinate_gradients=coordinate_gradients, stop_recycling_gradient=stop_recycling_gradient
        ),
        kernel="xla",
    )
    confidence = ESMFold2DesignLoss(
        models[1],
        destination_features,
        output_loss=BinderTargetPAE(),
        evaluation=options,
        gradients=GradientPolicy(stop_recycling_gradient=stop_recycling_gradient),
        lm_dropout=0.0,
        trunk_precision="fp32",
        kernel="xla",
    )
    return ConfidenceScoredDesignLoss(
        source, confidence, ProteinAtomMapping(source_job, destination_job), output_loss=objective
    )


def soft_binder(loss):
    features = loss.source.features
    return features.full_sequence[features.binder_rows] * 0.8 + 0.01


def test_mapping_handles_reordered_chains_padding_and_every_rounded_residue():
    source_job, destination_job = jobs("G" * 20)
    source = BioEmu2DesignFeatures(source_job, binder_rows_of_chain(source_job, "B"), window_size=4)
    destination = ESMFold2DesignFeatures(
        destination_job, esm_binder_rows(destination_job, "B"), templates=build_atom_templates(CCD_STORE)
    )
    mapping = ProteinAtomMapping(source_job, destination_job)

    def mapped(p):
        sf, _, _ = source(p)
        df = destination(p)
        sl = StructureAtomLayout.from_features(
            sf["token_idx_at_atom"], sf["name_encoding"], sf["atom_pad_mask"], sf["token_pad_mask"]
        )
        dl = StructureAtomLayout.from_features(
            df["atom_to_token"], df["ref_atom_name_chars"], df["atom_attention_mask"], df["token_attention_mask"]
        )
        xyz = jnp.stack([sl.atom_token, sl.atom_name_ids, sl.atom_token + sl.atom_name_ids], -1).astype(jnp.float32)
        xyz = jnp.where(sl.atom_mask[:, None], xyz, jnp.nan)
        return mapping.coordinates(xyz, sl, dl), dl

    run = eqx.filter_jit(mapped)
    for sequence in (AMINO_ACIDS, AMINO_ACIDS[::-1], "G" * 20, "W" * 20):
        p = jax.nn.one_hot(jnp.asarray([AMINO_ACIDS.index(letter) for letter in sequence]), 20)
        xyz, layout = run(p)
        owner = np.asarray(mapping.destination_to_source)[np.asarray(layout.atom_token)]
        names, mask = np.asarray(layout.atom_name_ids), np.asarray(layout.atom_mask)
        expected = np.stack([owner, names, owner + names], -1)
        np.testing.assert_array_equal(np.asarray(xyz)[mask], expected[mask])
        np.testing.assert_array_equal(np.asarray(xyz)[~mask], 0)


def test_missing_real_atoms_raise_on_host_and_under_jit():
    source, destination = jobs()
    mapping = ProteinAtomMapping(source, destination)

    def layout(job, *names):
        return StructureAtomLayout.from_features(*(jnp.asarray(job.features[name]) for name in names))

    sl = layout(source, "token_idx_at_atom", "name_encoding", "atom_pad_mask", "token_pad_mask")
    dl = layout(destination, "atom_to_token", "ref_atom_name_chars", "atom_attention_mask", "token_attention_mask")
    incomplete = eqx.tree_at(lambda x: x.atom_mask, sl, sl.atom_mask.at[0].set(False))
    xyz = jnp.zeros((source.n_allocated_atom, 3))
    with pytest.raises(ValueError, match="missing"):
        mapping.coordinates(xyz, incomplete, dl)
    with pytest.raises(eqx.EquinoxRuntimeError, match="missing"):
        eqx.filter_jit(lambda m, x, a, b: m.coordinates(x, a, b))(mapping, xyz, incomplete, dl).block_until_ready()


@pytest.fixture
def no_confidence_sampling(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the confidence evaluator's sampler must not run")

    monkeypatch.setattr(ESMFold2DesignLoss, "sample", forbidden)


def test_scores_and_both_pae_axes_match_direct_evaluation(models, no_confidence_sampling):
    objective = (
        BinderTargetContact() + BinderTargetPAE() + TargetBinderPAE() + InterfacePDE() + PLDDTLoss() + IPTMLoss()
    )
    loss = transfer(models, objective)
    source, confidence, mapping, required = loss.source, loss.confidence, loss.mapping, objective.requirements
    x = soft_binder(loss)
    state = eqx.filter_jit(lambda f, p: f.trunk(p, key=jax.random.key(3)))(loss, x)
    xyz = jax.random.normal(jax.random.key(4), (source.features.capacity, 3)) * 6
    output = loss.output(state, xyz, requirements=required)
    validate_output(output, required, check_values=True)
    mapped = mapping.coordinates(xyz, source.atom_layout(state[0]), confidence.atom_layout(state[1]))
    direct = confidence.output(state[1], mapped, requirements=required)
    order = np.asarray(mapping.source_to_destination)
    np.testing.assert_allclose(output.pae, np.asarray(direct.pae)[order][:, order], atol=1e-6)
    np.testing.assert_allclose(output.pae_logits, np.asarray(direct.pae_logits)[order][:, order], atol=1e-6)
    np.testing.assert_allclose(output.pde, np.asarray(direct.pde)[order][:, order], atol=1e-6)
    np.testing.assert_allclose(output.plddt_token, np.asarray(direct.plddt_token)[order], atol=1e-6)
    native = source.output(state[0], xyz, requirements=required)
    np.testing.assert_array_equal(output.distogram_logits, native.distogram_logits)
    np.testing.assert_array_equal(output.structure_coordinates, xyz)

    supplied = jnp.stack([xyz, xyz * 1.3])
    value, _ = eqx.filter_jit(lambda f, p, xyz: f.evaluate_one(p, key=jax.random.key(5), coordinates=xyz))(
        loss, x, supplied
    )
    feature_key, _, loss_key = loss.evaluation.keys(jax.random.key(5))
    reference_state = loss.trunk(x, key=feature_key)
    expected = [
        objective(x, loss.output(reference_state, coords, requirements=required), key=k)[0]
        for coords, k in zip(supplied, loss.evaluation.loss_keys(loss_key), strict=True)
    ]
    np.testing.assert_allclose(value, jnp.mean(jnp.stack(expected)), rtol=2e-5)


@pytest.mark.parametrize("straight_through", [frozenset(), frozenset({"residues"})])
def test_frozen_samples_have_live_sequence_gradients_and_zero_confidence_coordinate_gradient(models, straight_through):
    objective = BinderTargetPAE() + TargetBinderPAE() + PLDDTLoss()
    loss = transfer(
        models, objective, coordinate_gradients=True, stop_recycling_gradient=False, straight_through=straight_through
    )
    x, key = soft_binder(loss), jax.random.key(7)
    xyz = jax.random.normal(jax.random.key(6), (2, loss.source.features.capacity, 3)) * 6
    fn = eqx.filter_jit(lambda f, p, coords: f.evaluate_one(p, key=key, coordinates=coords)[0])
    sequence_gradient, coordinate_gradient = eqx.filter_jit(
        jax.grad(lambda p, coords: fn(loss, p, coords), argnums=(0, 1))
    )(x, xyz)
    assert np.isfinite(sequence_gradient).all()
    assert float(jnp.linalg.norm(sequence_gradient)) > 1e-6
    np.testing.assert_array_equal(coordinate_gradient, 0)
    if straight_through:
        return
    check_directional_derivatives(
        lambda p: fn(loss, p, xyz),
        x,
        sequence_gradient,
        tangent_direction(jax.random.normal(key, x.shape)),
        preserve_argmax=True,
        epsilons=(0.003,),
        atol=3e-3,
        rtol=0.02,
    )


def test_native_geometry_and_confidence_can_share_a_live_source_sampler(models, no_confidence_sampling):
    objective = SampledBinderTargetContact() + 0.1 * BinderTargetPAE()
    loss = transfer(models, objective, num_samples=1, coordinate_gradients=True)
    (value, _), gradient = batch_value_and_grad(loss, soft_binder(loss)[None], jax.random.split(jax.random.key(8), 1))
    assert np.isfinite(value).all()
    assert np.isfinite(gradient).all()
    assert float(jnp.linalg.norm(gradient)) > 1e-6


def test_transfer_preserves_independent_design_batches_and_microbatching(models):
    loss, alternative = (
        transfer(models, BinderTargetPAE(), num_samples=1, batch_size=batch_size) for batch_size in (1, None)
    )
    x = soft_binder(loss)
    batch = jnp.stack([x, x.at[0].set(jnp.roll(x[0], 1))])
    check_batch_independence(
        loss, batch, jax.random.split(jax.random.key(9), 2), alternative=alternative, rtol=3e-5, atol=3e-5
    )


def test_transfer_keeps_native_cutoff_and_gradient_policy_checks(models):
    for objective, match in (
        (SampledBinderTargetContact(), "coordinate_gradients"),
        (BinderTargetContact(contact_distance=23) + BinderTargetPAE(), "last finite boundary"),
    ):
        with pytest.raises(ValueError, match=match):
            transfer(models, objective)
    loss = transfer(models, BinderTargetPAE())
    missing_head = eqx.tree_at(lambda f: f.model.confidence_head, loss.confidence, None)
    with pytest.raises(ValueError, match="pae"):
        ConfidenceScoredDesignLoss(loss.source, missing_head, loss.mapping, output_loss=BinderTargetPAE())


def test_true_sequence_mismatch_raises_on_host_and_under_jit(models):
    loss = transfer(models, BinderTargetPAE())
    x = loss.source.features.full_sequence[loss.source.features.binder_rows]
    native, scored = (
        adapter.output(adapter.trunk(x, key=jax.random.key(13)), None, requirements=OutputRequirements())
        for adapter in (loss.source, loss.confidence)
    )
    row = loss.confidence.features.binder_rows[0]
    wrong = replace(scored, full_sequence=scored.full_sequence.at[row].set(jnp.roll(scored.full_sequence[row], 1)))
    with pytest.raises(ValueError, match="matching rounded sequences"):
        loss.mapping.matching_outputs(native, wrong)
    check = eqx.filter_jit(lambda m, a, b: m.matching_outputs(a, b))
    with pytest.raises(eqx.EquinoxRuntimeError, match="matching rounded sequences"):
        check(loss.mapping, native, wrong).block_until_ready()
