from types import SimpleNamespace
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.design import BatchLoss, InverseFolding, Refolded
from mufold.models.mpnn import MPNNSequenceSampler
from mufold.models.mpnn.model import DEFAULT_WEIGHTS, MPNN
from mufold.models.rfd4 import MPNNAdapter, RFD4Sample, to_mpnn_input
from mufold.models.rfd4.constants import C_SEQ
from mufold.models.rfd4.search import RFD4Trajectory
from mufold.weights import repo_path


def sample():
    n = 8
    residue = jnp.array([1, 5, 20, 2, 19, 21, -1, 22])
    xyz = jnp.arange(n * 37 * 3, dtype=jnp.float32).reshape(n, 37, 3)
    xyz = xyz.at[1, 4].set(jnp.nan)
    mask = jnp.ones((n, 37), bool).at[1, 4].set(False).at[2, 1].set(False).at[6].set(False)
    return RFD4Sample(
        jax.nn.one_hot(jnp.array([0, 4, 19]), 20),
        xyz,
        mask,
        residue,
        jnp.zeros(0),
        jnp.array([0, 0, 0, 1, 1, 1, 0, 2]),
        jnp.array([1, 2, 4, 11, 11, 12, 0, 1]),
        jnp.array([0, 0, 0, 0, ord("A"), 0, 0, 0]),
    )


def run():
    return cast(
        RFD4Trajectory,
        SimpleNamespace(design_rows=jnp.arange(3), features={C_SEQ: jnp.array([0, 5, 0, 2, 19, 21, 0, 0])}),
    )


def test_adapter_uses_oxygen_slot_masks_missing_atoms_and_keeps_target_sequence():
    s = sample()
    inp = to_mpnn_input(s, jnp.arange(3), fixed_mask=run().features[C_SEQ] != 0)
    np.testing.assert_array_equal(inp.xyz[0], s.coordinates[0, jnp.array([0, 1, 2, 4])])
    np.testing.assert_array_equal(inp.xyz[3:6], s.coordinates[3:6, jnp.array([0, 1, 2, 4])])
    assert not np.array_equal(inp.xyz[0, 3], s.coordinates[0, 3])
    assert np.isfinite(inp.xyz).all()
    np.testing.assert_array_equal(inp.xyz[1, 3], 0)
    np.testing.assert_array_equal(inp.xyz[2], 0)
    np.testing.assert_array_equal(inp.xyz[6:], 0)
    np.testing.assert_array_equal(inp.sequence, [0, 4, 19, 1, 18, 20, 20, 20])
    np.testing.assert_array_equal(inp.residue_mask, [True, True, False, True, True, True, False, False])
    np.testing.assert_array_equal(inp.designed_mask, [True, False, False, False, False, False, False, False])
    np.testing.assert_array_equal(inp.atom_mask[1], [True, True, True, False])
    np.testing.assert_array_equal(inp.residue_idx[:6], [0, 1, 3, 0, 1, 2])
    np.testing.assert_array_equal(inp.chain, s.chain_iid)


def test_adapter_preserves_gaps_and_insertions_with_interleaved_chains_under_jit():
    s = sample()
    order = jnp.array([0, 3, 1, 4, 2, 5, 6, 7])
    s = eqx.tree_at(
        lambda x: (x.coordinates, x.atom_mask, x.residue_type, x.chain_iid, x.residue_index, x.insertion_code),
        s,
        tuple(
            x[order]
            for x in (s.coordinates, s.atom_mask, s.residue_type, s.chain_iid, s.residue_index, s.insertion_code)
        ),
    )
    indices = eqx.filter_jit(lambda x: to_mpnn_input(x, jnp.array([0, 2, 4])).residue_idx)(s)
    np.testing.assert_array_equal(indices[:6], [0, 0, 1, 1, 3, 2])


@pytest.mark.parametrize("include_original", [True, False])
def test_designer_keeps_rfd4_sequence_and_samples_all_mpnn_alternatives_once(monkeypatch, include_original):
    calls = []

    def sample_mpnn(model, inp, key, *, num_sequences):
        calls.append((model.kind, num_sequences))
        sequence = jnp.broadcast_to(inp.sequence, (num_sequences, len(inp.sequence)))
        sequence = jnp.where(inp.designed_mask[None], jnp.arange(6, 6 + num_sequences)[:, None], sequence)
        lp = -jnp.arange(1, len(inp.sequence) + 1, dtype=jnp.float32)
        return SimpleNamespace(sequence=sequence, log_probs=jnp.broadcast_to(lp[None, :, None], (*sequence.shape, 21)))

    monkeypatch.setattr("mufold.models.mpnn.search.mpnn_sample", sample_mpnn)
    sampler = MPNNSequenceSampler(MPNN("protein_mpnn", {}), MPNNAdapter(run()))
    designer = InverseFolding(sampler, num_sequences=3, include_original=include_original)
    designed = designer(sample(), key=jax.random.key(0))
    assert calls == [("protein_mpnn", 3)]
    offset = int(include_original)
    assert designed.sequence.shape == (3 + offset, 3, 20)
    if include_original:
        np.testing.assert_array_equal(designed.sequence[0], sample().sequence)
        assert np.isnan(designed.aux["log_probability"][0])
    np.testing.assert_array_equal(designed.sequence[offset:].argmax(-1), [[6, 4, 19], [7, 4, 19], [8, 4, 19]])
    np.testing.assert_array_equal(designed.aux["log_probability"][offset:], -1)
    np.testing.assert_array_equal(designed.aux["mean_log_probability"][offset:], -1)


def test_mpnn_sampler_applies_temperature_to_the_adapted_input():
    model = MPNN("protein_mpnn", {})
    sampler = MPNNSequenceSampler(model, MPNNAdapter(run()), temperature=0.25)
    assert float(sampler.mpnn_input(sample()).temperature) == 0.25
    with pytest.raises(ValueError, match="temperature must be finite and positive"):
        MPNNSequenceSampler(model, MPNNAdapter(run()), temperature=0)


@pytest.mark.parametrize("kind", ["ca_protein_mpnn", "ligand_mpnn"])
def test_designer_requires_a_full_backbone_protein_checkpoint(kind):
    with pytest.raises(ValueError, match="protein_mpnn or soluble_mpnn"):
        MPNNSequenceSampler(MPNN(kind, {}), MPNNAdapter(run()))


def test_real_mpnn_pool_and_reward_keep_native_or_best_redesign(on_cpu):
    if not exists(repo_path("mpnn", DEFAULT_WEIGHTS["protein_mpnn"])):
        pytest.skip("released ProteinMPNN weights unavailable")
    mpnn = MPNN.from_checkpoint("protein_mpnn")
    designer = InverseFolding(MPNNSequenceSampler(mpnn, MPNNAdapter(run())), num_sequences=3, include_original=True)
    s = sample()
    pool = eqx.filter_jit(lambda d, s: d(s, key=jax.random.key(11)))(designer, s)
    np.testing.assert_array_equal(pool.sequence[0], s.sequence)
    np.testing.assert_array_equal(pool.sequence[1:, 1].argmax(-1), 4)
    np.testing.assert_array_equal(pool.sequence[1:, 2].argmax(-1), 19)
    assert np.isfinite(pool.aux["log_probability"][1:]).all()

    class Indices(BatchLoss):
        def __call__(self, x, *, key):
            return -x.argmax(-1).sum(-1).astype(jnp.float32), {}

    oracle = Refolded(designer, Indices())
    key = jax.random.key(12)
    values, aux = eqx.filter_jit(lambda loss, s, k: loss(s, key=k))(
        oracle, jax.tree.map(lambda x: x[None], s), jax.random.split(key, 1)
    )
    supplied_key = jax.random.split(key, 1)[0]
    expected_pool = eqx.filter_jit(lambda d, s, k: d(s, key=k).sequence)(designer, s, jax.random.split(supplied_key)[0])
    expected_values = -expected_pool.argmax(-1).sum(-1)
    winner = int(expected_values.argmin())
    np.testing.assert_array_equal(values, expected_values[winner])
    np.testing.assert_array_equal(aux["sequence"][0], expected_pool[winner].argmax(-1))
    np.testing.assert_array_equal(aux["sequence_index"], winner)
