from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Assembly as EsmAssembly
from mufold import Protein as EsmProtein
from mufold.alphabet import AMINO_ACIDS
from mufold.convert import load_weights
from mufold.design import (
    BinderTargetContact,
    BinderTargetPAE,
    ConfidenceScoredDesignLoss,
    EvaluationOptions,
    GradientPolicy,
    IPTMLoss,
    PLDDTLoss,
    ProteinAtomMapping,
    SampledBinderTargetContact,
    StructureAtomLayout,
    TargetBinderPAE,
)
from mufold.design.outputs import OutputRequirements, validate_output
from mufold.design.validation import check_batch_independence, check_directional_derivatives, tangent_direction
from mufold.models.bioemu2 import BioEmu2
from mufold.models.bioemu2.config import tiny_config
from mufold.models.bioemu2.data import Assembly, Protein, features_for_job
from mufold.models.bioemu2.design import BioEmu2DesignLoss
from mufold.models.bioemu2.design_features import BioEmu2DesignFeatures, binder_rows_of_chain
from mufold.models.esmfold2.data import features_for_job as esm_features_for_job
from mufold.models.esmfold2.design import ESMFold2DesignLoss
from mufold.models.esmfold2.design_features import ESMFold2DesignFeatures, build_atom_templates
from mufold.models.esmfold2.design_features import binder_rows_of_chain as esm_binder_rows
from mufold.models.esmfold2.tests._fixtures import CCD_STORE, needs_ccd_store
from mufold.models.esmfold2.tests.test_design import design_model

pytestmark = needs_ccd_store


@pytest.fixture(scope="module", autouse=True)
def precision():
    with jax.default_matmul_precision("highest"):
        yield


@pytest.fixture(scope="module")
def models():
    with np.load(Path(__file__).parent / "fixtures/model.npz") as arrays:
        weights = {k.removeprefix("weight."): arrays[k] for k in arrays.files if k.startswith("weight.")}
    source = load_weights(eqx.filter_eval_shape(BioEmu2, tiny_config(), key=jax.random.key(0)), weights)
    return source, design_model("release")


def jobs(binder="GW", target="DC"):
    source = features_for_job(
        Assembly([Protein(target, ids="T"), Protein(binder, ids="B")], name="transfer"), window_size=4
    )
    destination = esm_features_for_job(
        EsmAssembly([EsmProtein(binder, ids="B"), EsmProtein(target, ids="T")], name="transfer"), ccd=CCD_STORE
    )
    return source, destination


def adapters(models, *, num_samples=2, coordinate_gradients=False, batch_size=1, confidence_st=frozenset()):
    source_job, destination_job = jobs()
    source_features = BioEmu2DesignFeatures(
        source_job, binder_rows_of_chain(source_job, "B"), window_size=4, straight_through=frozenset()
    )
    destination_features = ESMFold2DesignFeatures(
        destination_job,
        esm_binder_rows(destination_job, "B"),
        templates=build_atom_templates(CCD_STORE),
        straight_through=confidence_st,
    )
    options = EvaluationOptions(
        num_samples=num_samples, sampling_steps=2, batch_size=batch_size, remat=False, matmul_precision="highest"
    )
    source = BioEmu2DesignLoss(
        models[0],
        source_features,
        output_loss=BinderTargetContact(),
        evaluation=options,
        gradients=GradientPolicy(coordinate_gradients=coordinate_gradients),
        kernel="xla",
    )
    confidence = ESMFold2DesignLoss(
        models[1],
        destination_features,
        output_loss=BinderTargetPAE(),
        evaluation=options,
        lm_dropout=0.0,
        trunk_precision="fp32",
        kernel="xla",
    )
    mapping = ProteinAtomMapping(source_job, destination_job)
    return source, confidence, mapping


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
    sf, df = source.features, destination.features
    sl = StructureAtomLayout.from_features(
        jnp.asarray(sf["token_idx_at_atom"]),
        jnp.asarray(sf["name_encoding"]),
        jnp.asarray(sf["atom_pad_mask"]),
        jnp.asarray(sf["token_pad_mask"]),
    )
    dl = StructureAtomLayout.from_features(
        jnp.asarray(df["atom_to_token"]),
        jnp.asarray(df["ref_atom_name_chars"]),
        jnp.asarray(df["atom_attention_mask"]),
        jnp.asarray(df["token_attention_mask"]),
    )
    incomplete = eqx.tree_at(lambda x: x.atom_mask, sl, sl.atom_mask.at[0].set(False))
    xyz = jnp.zeros((source.n_allocated_atom, 3))
    with pytest.raises(ValueError, match="missing"):
        mapping.coordinates(xyz, incomplete, dl)
    with pytest.raises(eqx.EquinoxRuntimeError, match="missing"):
        eqx.filter_jit(lambda m, x, a, b: m.coordinates(x, a, b))(mapping, xyz, incomplete, dl).block_until_ready()


def test_scores_and_both_pae_axes_match_direct_evaluation_without_confidence_sampling(models, monkeypatch):
    source, confidence, mapping = adapters(models)
    objective = BinderTargetContact() + BinderTargetPAE() + TargetBinderPAE() + PLDDTLoss() + IPTMLoss()
    loss = ConfidenceScoredDesignLoss(source, confidence, mapping, output_loss=objective)
    x = source.features.full_sequence[source.features.binder_rows] * 0.8 + 0.01
    calls = []
    original_source, original_confidence = BioEmu2DesignLoss.trunk, ESMFold2DesignLoss.trunk

    def source_trunk(self, *args, **kwargs):
        calls.append("source")
        return original_source(self, *args, **kwargs)

    def confidence_trunk(self, *args, **kwargs):
        calls.append("confidence")
        return original_confidence(self, *args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("the confidence evaluator's sampler must not run")

    monkeypatch.setattr(BioEmu2DesignLoss, "trunk", source_trunk)
    monkeypatch.setattr(ESMFold2DesignLoss, "trunk", confidence_trunk)
    monkeypatch.setattr(ESMFold2DesignLoss, "sample", forbidden)
    state = eqx.filter_jit(lambda f, p: f.trunk(p, key=jax.random.key(3)))(loss, x)
    assert calls == ["source", "confidence"]
    xyz = jax.random.normal(jax.random.key(4), (source.features.capacity, 3)) * 6
    output = loss.output(state, xyz, requirements=objective.requirements)
    validate_output(output, objective.requirements, check_values=True)
    mapped = mapping.coordinates(xyz, source.atom_layout(state[0]), confidence.atom_layout(state[1]))
    direct = confidence.output(state[1], mapped, requirements=objective.requirements)
    order = np.asarray(mapping.source_to_destination)
    np.testing.assert_allclose(output.pae, np.asarray(direct.pae)[order][:, order], atol=1e-6)
    np.testing.assert_allclose(output.pae_logits, np.asarray(direct.pae_logits)[order][:, order], atol=1e-6)
    np.testing.assert_allclose(output.plddt_token, np.asarray(direct.plddt_token)[order], atol=1e-6)
    native = source.output(state[0], xyz, requirements=objective.requirements)
    np.testing.assert_array_equal(output.distogram_logits, native.distogram_logits)
    np.testing.assert_array_equal(output.structure_coordinates, xyz)
    supplied = jnp.stack([xyz, xyz * 1.3])
    value, _ = eqx.filter_jit(lambda f, p, xyz: f.evaluate_one(p, key=jax.random.key(5), coordinates=xyz))(
        loss, x, supplied
    )
    assert np.isfinite(value)
    feature_key, _, loss_key = loss.evaluation.keys(jax.random.key(5))
    reference_state = loss.trunk(x, key=feature_key)
    expected = [
        objective(x, loss.output(reference_state, coords, requirements=objective.requirements), key=k)[0]
        for coords, k in zip(supplied, loss.evaluation.loss_keys(loss_key), strict=True)
    ]
    np.testing.assert_allclose(value, jnp.mean(jnp.stack(expected)), rtol=2e-5)


def test_frozen_samples_have_live_sequence_gradients_and_zero_confidence_coordinate_gradient(models):
    source, confidence, mapping = adapters(models, coordinate_gradients=True)
    objective = BinderTargetPAE() + TargetBinderPAE()
    loss = ConfidenceScoredDesignLoss(source, confidence, mapping, output_loss=objective)
    x = source.features.full_sequence[source.features.binder_rows] * 0.8 + 0.01
    xyz = jax.random.normal(jax.random.key(6), (2, source.features.capacity, 3)) * 6
    key = jax.random.key(7)
    fn = eqx.filter_jit(lambda f, p, coords: f.evaluate_one(p, key=key, coordinates=coords)[0])
    sequence_gradient, coordinate_gradient = eqx.filter_jit(
        jax.grad(lambda p, coords: fn(loss, p, coords), argnums=(0, 1))
    )(x, xyz)
    assert np.isfinite(sequence_gradient).all()
    assert float(jnp.linalg.norm(sequence_gradient)) > 1e-6
    np.testing.assert_array_equal(coordinate_gradient, 0)
    direction = tangent_direction(jax.random.normal(key, x.shape))
    check_directional_derivatives(
        lambda p: fn(loss, p, xyz),
        x,
        sequence_gradient,
        direction,
        preserve_argmax=True,
        epsilons=(0.003,),
        atol=3e-3,
        rtol=0.02,
    )


def test_native_geometry_and_confidence_can_share_a_live_source_sampler(models, monkeypatch):
    source, confidence, mapping = adapters(models, num_samples=1, coordinate_gradients=True)
    objective = SampledBinderTargetContact() + 0.1 * BinderTargetPAE()
    loss = ConfidenceScoredDesignLoss(source, confidence, mapping, output_loss=objective)

    def forbidden(*args, **kwargs):
        raise AssertionError("confidence sampling is unnecessary")

    monkeypatch.setattr(ESMFold2DesignLoss, "sample", forbidden)
    x = (source.features.full_sequence[source.features.binder_rows] * 0.8 + 0.01)[None]
    keys = jax.random.split(jax.random.key(8), 1)
    (_, metrics), gradient = eqx.filter_jit(lambda f, p, k: f.value_and_grad(p, key=k))(loss, x, keys)
    assert np.isfinite(jax.tree.leaves(metrics)[0]).all()
    assert np.isfinite(gradient).all()
    assert float(jnp.linalg.norm(gradient)) > 1e-6


def test_transfer_preserves_independent_design_batches_and_microbatching(models):
    source, confidence, mapping = adapters(models, num_samples=1)
    loss = ConfidenceScoredDesignLoss(source, confidence, mapping, output_loss=BinderTargetPAE())
    x = source.features.full_sequence[source.features.binder_rows] * 0.8 + 0.01
    batch = jnp.stack([x, x.at[0].set(jnp.roll(x[0], 1))])
    other_source, other_confidence, other_mapping = adapters(models, num_samples=1, batch_size=None)
    alternative = ConfidenceScoredDesignLoss(
        other_source, other_confidence, other_mapping, output_loss=BinderTargetPAE()
    )
    check_batch_independence(
        loss, batch, jax.random.split(jax.random.key(9), 2), alternative=alternative, rtol=3e-5, atol=3e-5
    )


def test_transfer_keeps_native_cutoff_and_gradient_policy_checks(models):
    source, confidence, mapping = adapters(models)
    with pytest.raises(ValueError, match="coordinate_gradients"):
        ConfidenceScoredDesignLoss(source, confidence, mapping, output_loss=SampledBinderTargetContact())
    with pytest.raises(ValueError, match="last finite boundary"):
        ConfidenceScoredDesignLoss(
            source, confidence, mapping, output_loss=BinderTargetContact(contact_distance=23) + BinderTargetPAE()
        )
    missing_head = eqx.tree_at(lambda f: f.model.confidence_head, confidence, None)
    with pytest.raises(ValueError, match="pae"):
        ConfidenceScoredDesignLoss(source, missing_head, mapping, output_loss=BinderTargetPAE())


def test_jitted_transfer_accepts_straight_through_residues_and_preserves_gradients(models):
    source, confidence, mapping = adapters(
        models,
        num_samples=1,
        confidence_st=frozenset({"residues"}),
    )
    objective = BinderTargetPAE() + PLDDTLoss()
    loss = ConfidenceScoredDesignLoss(source, confidence, mapping, output_loss=objective)
    x = source.features.full_sequence[source.features.binder_rows] * 0.8 + 0.01
    xyz = jax.random.normal(jax.random.key(11), (1, source.features.capacity, 3)) * 6
    forward = eqx.filter_jit(lambda f, p: f.evaluate_one(p, key=jax.random.key(12), coordinates=xyz)[0])
    value, gradient = eqx.filter_jit(jax.value_and_grad(lambda p, f: forward(f, p)))(x, loss)
    assert np.isfinite(value)
    assert np.isfinite(gradient).all()
    assert float(jnp.linalg.norm(gradient)) > 1e-6


def test_true_sequence_mismatch_raises_on_host_and_under_jit(models):
    source, confidence, mapping = adapters(models)
    x = source.features.full_sequence[source.features.binder_rows]
    source_state = source.trunk(x, key=jax.random.key(13))
    confidence_state = confidence.trunk(x, key=jax.random.key(14))
    required = OutputRequirements()
    native = source.output(source_state, None, requirements=required)
    scored = confidence.output(confidence_state, None, requirements=required)
    row = confidence.features.binder_rows[0]
    wrong = replace(scored, full_sequence=scored.full_sequence.at[row].set(jnp.roll(scored.full_sequence[row], 1)))
    with pytest.raises(ValueError, match="matching rounded sequences"):
        mapping.matching_outputs(native, wrong)
    check = eqx.filter_jit(lambda m, a, b: m.matching_outputs(a, b))
    with pytest.raises(eqx.EquinoxRuntimeError, match="matching rounded sequences"):
        check(mapping, native, wrong).block_until_ready()
