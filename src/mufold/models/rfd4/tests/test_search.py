import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.alphabet import AMINO_ACIDS
from mufold.design import BatchLoss, Refolded, beam_search, sample_sequence
from mufold.models.rfd4 import generate
from mufold.models.rfd4.config import SamplerConfig
from mufold.models.rfd4.search import trajectory

CFG = SamplerConfig(num_steps=4, tail_steps=0, recycling_steps=1)


@eqx.filter_jit
def advance(run, state, start, stop, key):
    return run.advance(state, jnp.asarray(start), jnp.asarray(stop), key=key)


@eqx.filter_jit
def output(run, state):
    return run.output(state)


def test_resuming_preserves_both_modalities_readouts_and_randomness(tiny_model, on_cpu):
    run = trajectory(tiny_model, 4, key=jax.random.key(0), cfg=CFG, pad_to=6)
    state = run.init(key=jax.random.key(1))
    key = jax.random.key(2)
    full = advance(run, state, 0, 4, key)
    prefix = advance(run, state, 0, 2, key)
    resumed = advance(run, prefix, 2, 4, key)
    for a, b in zip(full[:-1], resumed[:-1], strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(jax.random.key_data(full.feature_key), jax.random.key_data(resumed.feature_key))
    branched = advance(run, prefix, 2, 4, jax.random.key(3))
    assert not np.allclose(branched.bb_ca, resumed.bb_ca)
    sample = output(run, full)
    assert sample.sequence.shape == (4, 20)
    assert sample.coordinates.shape == (6, 37, 3)
    assert np.isfinite(sample.coordinates).all()
    assert not np.asarray(sample.atom_mask)[4:].any()
    np.testing.assert_array_equal(sample.coordinates[4:], 0)


def test_lookahead_covering_the_remaining_steps_is_a_full_completion(tiny_model, on_cpu):
    run = trajectory(tiny_model, 4, key=jax.random.key(4), cfg=CFG)
    state = advance(run, run.init(key=jax.random.key(5)), 0, 1, jax.random.key(6))
    key = jax.random.key(7)
    expected = output(run, advance(run, state, 1, 4, key))
    actual = eqx.filter_jit(lambda r, s, k: r.lookahead(s, jnp.int32(1), key=k, num_steps=10))(run, state, key)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(a, b)


def test_generate_uses_the_same_trajectory(tiny_model, on_cpu):
    key = jax.random.key(8)
    layout, initial, steps = jax.random.split(key, 3)
    run = trajectory(tiny_model, 4, key=layout, cfg=CFG)
    expected = output(run, advance(run, run.init(key=initial), 0, 4, steps))
    actual = generate(tiny_model, 4, key=key, cfg=CFG, precision="fp32")
    np.testing.assert_allclose(actual.coordinates, expected.coordinates, atol=2e-5, rtol=2e-5)
    np.testing.assert_array_equal(actual.sequence, expected.sequence)


class SequenceObjective(BatchLoss):
    def __call__(self, x, *, key):
        return jnp.square(x[..., 0] - 0.4).sum(-1), {"composition": x.mean(-2)}


def test_output_and_search_oracle_preserve_all_decoder_amino_acids(tiny_model, on_cpu):
    expected_ids = np.asarray([AMINO_ACIDS.index(aa) for aa in "ARNDCQEGHILKMFPSTWYV"] + [20])
    native_ids = jnp.arange(1, 22)
    run = trajectory(tiny_model, 21, key=jax.random.key(12), cfg=CFG)
    state = run.init(key=jax.random.key(13))
    logits = jnp.full_like(state.sequence_logits, -100).at[jnp.arange(21), native_ids].set(100)
    sample = output(run, state._replace(sequence_logits=logits))

    np.testing.assert_array_equal(sample.residue_type, native_ids)
    np.testing.assert_array_equal(sample.sequence, jax.nn.one_hot(expected_ids, 20))
    batch = jax.tree.map(lambda leaf: leaf[None], sample)
    oracle = Refolded(sample_sequence, SequenceObjective())
    _, aux = oracle(batch, key=jax.random.split(jax.random.key(14), 1))
    np.testing.assert_array_equal(aux["sequence"][0], expected_ids)


def test_existing_beam_search_scores_generated_sequences_and_reports_rounds(tiny_model, on_cpu):
    run = trajectory(tiny_model, 4, key=jax.random.key(9), cfg=CFG)
    oracle = Refolded(sample_sequence, SequenceObjective())
    rounds = []
    result = beam_search(
        run,
        oracle,
        key=jax.random.key(10),
        start_key=jax.random.key(11),
        checkpoints=(2, 4),
        beam_width=2,
        n_branch=2,
        batch_size=2,
        reward_batch_size=1,
        lookahead_steps=2,
        on_round=rounds.append,
    )
    best = result.best(2)
    assert best.samples.sequence.shape == (2, 4, 20)
    assert best.samples.coordinates.shape == (2, 4, 37, 3)
    assert len(rounds) == 2
    assert best.finished is not None
    assert best.finished.all()
    assert np.isfinite(best.values).all()
    expected = np.where(np.any(best.samples.sequence != 0, -1), best.samples.sequence.argmax(-1), 20)
    np.testing.assert_array_equal(best.aux["sequence"], expected)
    assert isinstance(rounds[0].samples.coordinates, np.ndarray)
