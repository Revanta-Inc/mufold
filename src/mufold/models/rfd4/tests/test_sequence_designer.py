import os
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.design import BatchLoss, InverseFolding, Refolded, UnigramExcess, beam_search
from mufold.design.conditions import BinderDesign, Range
from mufold.models.rfd4 import (
    Guidance,
    RFD4SequenceSampler,
    SamplerConfig,
    features_from_backbone,
    load_model,
    to_atom_array,
    trajectory,
)
from mufold.models.rfd4.constants import C_CENTROID, C_CRD, C_CRDGRP, C_SEQ, RESIDUE_INDEX
from mufold.models.rfd4.data import features_from_condition
from mufold.models.rfd4.search import _inverse_backbone
from mufold.models.rfd4.tests.test_data import protein
from mufold.models.rfd4.tests.test_molecules import component
from mufold.models.rfd4.tests.test_search import advance, output

CFG = SamplerConfig(num_steps=2, tail_steps=0, recycling_steps=0)
KEY = jax.random.key(50)


@pytest.fixture(scope="module")
def design_case(tiny_model):
    with jax.default_device(jax.devices("cpu")[0]):
        target = protein() + component("EDO", "L", 21)
        features = features_from_condition(BinderDesign(target, Range(3, 3)), rng=np.random.default_rng(0))
        features[C_SEQ][1] = RESIDUE_INDEX["VAL"]
        run = trajectory(tiny_model, features, key=KEY, cfg=CFG, pad_to=12)
        sample = output(run, advance(run, run.init(key=KEY), 0, 2, jax.random.key(51)))
        return run, sample


@pytest.mark.parametrize("include_original", [True, False])
def test_native_designer_pool_matches_exportable_structures(tiny_model, design_case, include_original, on_cpu):
    run, sample = design_case
    sampler = RFD4SequenceSampler(tiny_model, run)
    designer = InverseFolding(sampler, num_sequences=2, include_original=include_original)
    original = np.asarray(sample.coordinates).copy()
    pool = eqx.filter_jit(lambda d: d(sample, key=KEY))(designer)
    draws = eqx.filter_jit(lambda backend, s: backend.sample_structures(s, key=KEY, num_sequences=2))(sampler, sample)
    offset = int(include_original)
    assert pool.sequence.shape == (2 + offset, 3, 20)
    np.testing.assert_array_equal(pool.sequence[offset:], draws.sequence)
    if include_original:
        np.testing.assert_array_equal(pool.sequence[0], sample.sequence)
    assert all(np.isnan(metric).all() for metric in pool.aux.values())
    present = np.asarray(sample.atom_mask[:, 1])
    np.testing.assert_array_equal(
        draws.coordinates[:, present, 1], np.broadcast_to(original[present, 1], (2, present.sum(), 3))
    )
    assert np.isfinite(draws.coordinates).all()
    np.testing.assert_array_equal(draws.residue_type[:, 1], RESIDUE_INDEX["VAL"])
    np.testing.assert_array_equal(draws.residue_type[:, 3:6], np.broadcast_to(sample.residue_type[3:6], (2, 3)))
    np.testing.assert_array_equal(draws.coordinates[:, ~np.asarray(run.features["padding_mask"])], 0)
    np.testing.assert_array_equal(sample.coordinates, original)
    for i in range(2):
        atoms = to_atom_array(jax.tree.map(lambda x, index=i: x[index], draws))
        assert "EDO" in atoms.res_name
    assert not np.array_equal(draws.coordinates[0], draws.coordinates[1])


def test_native_settings_are_independent_of_generation(tiny_model, design_case, on_cpu):
    run, sample = design_case
    parent = replace(run, guidance=Guidance(UnigramExcess()))
    sampler = RFD4SequenceSampler(tiny_model, parent)
    assert not parent.cfg.inverse_folding
    assert sampler.trajectory.cfg.inverse_folding
    assert sampler.trajectory.guidance is None
    assert sampler.trajectory.num_steps == run.num_steps
    assert parent.guidance is not None
    guide = Guidance(UnigramExcess(), bb_ca=0, local_latents=0.01)
    guided = RFD4SequenceSampler(tiny_model, run, cfg=replace(CFG, num_steps=3), guidance=guide)
    assert guided.trajectory.num_steps == 3
    assert guided.trajectory.guidance is guide
    with pytest.raises(ValueError, match=r"set guidance\.bb_ca=0"):
        RFD4SequenceSampler(tiny_model, run, guidance=Guidance(UnigramExcess()))
    missing_ca = eqx.tree_at(lambda s: s.atom_mask, sample, sample.atom_mask.at[0, 1].set(False))
    with pytest.raises(ValueError, match="resolved finite CA"):
        sampler.sample_structures(missing_ca, key=KEY)


def test_native_adapter_keeps_conditions_and_prevents_discarded_sequence_relationships(tiny_model, design_case, on_cpu):
    run, sample = design_case
    parent = replace(run, features={**run.features, "molecule_entity_id": jnp.zeros_like(run.features["chain_iid"])})
    sampler = RFD4SequenceSampler(tiny_model, parent)
    f = _inverse_backbone(sampler.trajectory, sample).features
    np.testing.assert_array_equal(f[C_SEQ][:6], [0, RESIDUE_INDEX["VAL"], 0, 1, 1, 1])
    assert (f[C_SEQ][6:] >= 0).all()
    assert f["molecule_entity_id"][0] != f["molecule_entity_id"][3]
    np.testing.assert_array_equal(f["molecule_entity_id"][:3], f["molecule_entity_id"][0])


def test_native_designer_restores_conditions_from_an_inverse_folding_parent(tiny_model, on_cpu):
    atoms = protein()
    atoms.coord += [50, -17, 23]
    features = features_from_backbone(atoms)
    features[C_CRD][0, 1] = features["coords"][0, 1]
    features[C_CRDGRP][0, 1] = 0
    features[C_CENTROID][1] = [7, 8, 9]
    run = trajectory(tiny_model, features, key=KEY, cfg=replace(CFG, inverse_folding=True), pad_to=5)
    sample = output(run, advance(run, run.init(key=KEY), 0, 2, jax.random.key(54)))
    sampler = RFD4SequenceSampler(tiny_model, run)
    first = _inverse_backbone(sampler.trajectory, sample)
    assert first.inverse_center is not None
    assert np.linalg.norm(first.inverse_center) > 0
    np.testing.assert_allclose(
        first.features[C_CRD][0, 1] + first.inverse_center, atoms.coord[atoms.atom_name == "CA"][0]
    )
    np.testing.assert_allclose(first.features[C_CENTROID][1] + first.inverse_center, [7, 8, 9])
    sampler = RFD4SequenceSampler(tiny_model, first)
    second = _inverse_backbone(sampler.trajectory, sample)
    for name in first.features:
        if name == "molecule_entity_id":
            a, b = first.features[name], second.features[name]
            np.testing.assert_array_equal(a[:, None] == a[None], b[:, None] == b[None])
            continue
        np.testing.assert_allclose(first.features[name], second.features[name], atol=1e-5, equal_nan=True, err_msg=name)


class Indices(BatchLoss):
    def __call__(self, x, *, key):
        return -x.argmax(-1).sum(-1).astype(jnp.float32), {}


def test_native_pool_composes_with_beam_search_and_resample(tiny_model, on_cpu):
    run = trajectory(tiny_model, 3, key=KEY, cfg=CFG, pad_to=5)
    designer = InverseFolding(RFD4SequenceSampler(tiny_model, run), num_sequences=2, include_original=True)
    oracle = Refolded(designer, Indices())
    result = beam_search(
        run,
        oracle,
        key=jax.random.key(52),
        checkpoints=(1, 2),
        beam_width=1,
        n_branch=2,
        batch_size=1,
        reward_batch_size=1,
    )
    np.testing.assert_array_equal(result.values, -result.aux["sequence"].sum(-1))
    best = oracle.resample(result.best(2), 2, key=jax.random.key(53), batch_size=1)
    np.testing.assert_array_equal(best.values, -best.aux["sequence"].sum(-1))
    assert np.all((best.aux["sequence_index"] >= 0) & (best.aux["sequence_index"] <= 2))
    np.testing.assert_array_equal(best.samples.coordinates, result.samples.coordinates[best.round, best.index])


def test_released_native_designer_samples_multiple_sequences_on_fixed_anchors(on_cpu):
    source = os.environ.get("RFD4_TEST_CHECKPOINT")
    if source is None:
        pytest.skip("set RFD4_TEST_CHECKPOINT to the published safetensors bundle")
    model = load_model(source)
    features = features_from_backbone(protein(), fixed_mask=np.array([True, False, False]))
    run = trajectory(model, features, key=KEY, cfg=replace(CFG, inverse_folding=True), pad_to=5)
    sample = output(run, advance(run, run.init(key=KEY), 0, 2, jax.random.key(55)))
    sampler = RFD4SequenceSampler(model, run)
    draws = eqx.filter_jit(lambda backend, s: backend.sample_structures(s, key=KEY, num_sequences=2))(sampler, sample)
    assert draws.sequence.shape == (2, 3, 20)
    np.testing.assert_array_equal(draws.coordinates[:, :3, 1], np.broadcast_to(sample.coordinates[:3, 1], (2, 3, 3)))
    np.testing.assert_array_equal(draws.residue_type[:, 0], RESIDUE_INDEX["ALA"])
    assert np.isfinite(draws.coordinates).all()
