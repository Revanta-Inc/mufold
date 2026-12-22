import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.alphabet import AMINO_ACIDS
from mufold.design import BatchLoss, Refolded, sample_sequence
from mufold.models.rfd4.config import SamplerConfig
from mufold.models.rfd4.search import trajectory

CFG = SamplerConfig(num_steps=4, tail_steps=0, recycling_steps=1)


@eqx.filter_jit
def advance(run, state, start, stop, key):
    return run.advance(state, jnp.asarray(start), jnp.asarray(stop), key=key)


@eqx.filter_jit
def output(run, state):
    return run.output(state)


def test_resuming_and_long_lookahead_match_an_uninterrupted_run(tiny_model, on_cpu):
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
    looked = eqx.filter_jit(lambda r, s: r.lookahead(s, jnp.int32(2), key=key, num_steps=10))(run, prefix)
    assert eqx.tree_equal(looked, sample)
    assert sample.sequence.shape == (4, 20)
    assert sample.coordinates.shape == (6, 37, 3)
    assert np.isfinite(sample.coordinates).all()
    assert not np.asarray(sample.atom_mask)[4:].any()
    np.testing.assert_array_equal(sample.coordinates[4:], 0)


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
