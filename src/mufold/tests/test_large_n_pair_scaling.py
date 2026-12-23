"""Regression tests for shared chunking, pair-bias projection, and large-N pair scaling."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.nn.attention import project_pair_bias
from mufold.nn.chunk import map_rows, update_rows_inplace
from mufold.nn.linear import linear
from mufold.nn.msa import OuterProductMean
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast


@pytest.mark.parametrize("n", [8, 11])
def test_chunk_helpers_match_unchunked(n: int):
    x = jax.random.normal(jax.random.key(0), (2, n, 5, 3))

    def slab(i0, sz):
        sl = jax.lax.dynamic_slice_in_dim(x, i0, sz, axis=1)
        return (sl * 2.0 + 1.0, None, sl.sum(axis=-1))

    ref_a, ref_none, ref_b = slab(0, n)
    got_a, got_none, got_b = map_rows(n, slab, chunk_size=4, axis=1)
    assert got_none is None
    assert ref_none is None
    np.testing.assert_allclose(np.asarray(got_a), np.asarray(ref_a), atol=1e-6)
    np.testing.assert_allclose(np.asarray(got_b), np.asarray(ref_b), atol=1e-6)
    got_neg = map_rows(
        n,
        lambda i0, sz: jax.lax.dynamic_slice_in_dim(x, i0, sz, axis=-3) * 2.0 + 1.0,
        chunk_size=4,
        axis=-3,
    )
    np.testing.assert_allclose(np.asarray(got_neg), np.asarray(ref_a), atol=1e-6)

    buf = jax.random.normal(jax.random.key(1), (n, 5, 4), jnp.bfloat16)
    bias = jax.random.normal(jax.random.key(2), (n, 5, 4), jnp.float32)
    ref_u = (buf + bias).astype(jnp.bfloat16)
    got_u = update_rows_inplace(
        buf,
        lambda s, i0, sz: s + jax.lax.dynamic_slice_in_dim(bias, i0, sz, axis=0),
        chunk_size=4,
    )
    assert got_u.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(got_u, np.float32), np.asarray(ref_u, np.float32))


def test_project_pair_bias_chunked_matches_unchunked():
    z = jax.random.normal(jax.random.key(3), (9, 9, 16))
    norm_z = LayerNorm(16)
    lin_z = linear(16, 4, jax.random.key(4))

    ref = project_pair_bias(z, norm_z, lin_z, heads_first=True)
    got = project_pair_bias(z, norm_z, lin_z, heads_first=True, row_chunk=4)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-5, rtol=1e-5)


def test_pair_bias_gradient_in_a_block_scan_stacks_no_pair_residuals():
    n, c_z, n_blocks = 9, 16, 3
    norm_z = LayerNorm(c_z)
    weights = jax.random.normal(jax.random.key(5), (n_blocks, 4, c_z))
    lin_z = linear(c_z, 4, jax.random.key(4))

    def loss(z):
        def block(a, weight):
            bias = project_pair_bias(z, norm_z, eqx.tree_at(lambda m: m.weight, lin_z, weight))
            return jnp.tanh(a + bias.mean()), None

        return jax.lax.scan(block, jnp.float32(0.0), weights)[0]

    def scans(jaxpr):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "scan":
                yield eqn
            for sub in jax.tree.leaves(list(eqn.params.values()), is_leaf=lambda p: hasattr(p, "jaxpr")):
                if hasattr(sub, "jaxpr"):
                    yield from scans(sub.jaxpr)

    z = jax.random.normal(jax.random.key(3), (n, n, c_z))
    found = list(scans(jax.make_jaxpr(jax.grad(loss))(z).jaxpr))
    assert found
    assert (n_blocks, n, n, c_z) not in {var.aval.shape for eqn in found for var in eqn.outvars}


def test_outer_product_mean_add_to_matches_out_of_place():
    opm = OuterProductMean(16, 8, 12, key=jax.random.key(5))
    z = jax.random.normal(jax.random.key(6), (9, 9, 12), jnp.bfloat16)
    for n_seq in (3, 12):
        m = jax.random.normal(jax.random.key(7 + n_seq), (n_seq, 9, 16))
        mask = jnp.ones((n_seq, 9))
        with autocast(jnp.bfloat16):
            ref = z + opm(m, mask, chunk_size=4).astype(z.dtype)
            got = opm(m, mask, chunk_size=4, add_to=z)
        assert got.dtype == jnp.bfloat16
        np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(ref, np.float32), atol=5e-2, rtol=5e-2)


def test_large_n_trunk_parity(monkeypatch):
    from mufold.models.esmfold2.tests._fixtures import random_lm_states, tiny_model

    # Verify ESMFold2 large-N bf16 recompute/in-place trunk matches default bf16 trunk numerically.
    n = 7
    model = tiny_model("release")
    f = {
        "token_index": jnp.arange(n, dtype=jnp.int32),
        "residue_index": jnp.arange(n, dtype=jnp.int32),
        "asym_id": jnp.zeros(n, dtype=jnp.int32),
        "sym_id": jnp.zeros(n, dtype=jnp.int32),
        "entity_id": jnp.zeros(n, dtype=jnp.int32),
        "res_type": jnp.full((n,), 5, dtype=jnp.int32),
        "token_bonds": jnp.zeros((n, n, 1), dtype=jnp.float32),
        "token_attention_mask": jnp.ones(n, dtype=jnp.bool_),
        "ref_pos": jax.random.normal(jax.random.key(11), (24, 3)),
        "ref_element": jnp.full((24,), 6, dtype=jnp.int32),
        "ref_charge": jnp.zeros(24, dtype=jnp.float32),
        "ref_atom_name_chars": jnp.zeros((24, 4), dtype=jnp.int32),
        "ref_space_uid": jnp.minimum(jnp.arange(24, dtype=jnp.int32) // 3, n - 1),
        "atom_attention_mask": jnp.arange(24) < n * 3,
        "atom_to_token": jnp.minimum(jnp.arange(24, dtype=jnp.int32) // 3, n - 1),
        "distogram_atom_idx": jnp.arange(n, dtype=jnp.int32) * 3,
        "msa": jnp.full((2, n), 5, dtype=jnp.int32),
        "has_deletion": jnp.zeros((2, n), dtype=jnp.float32),
        "deletion_value": jnp.zeros((2, n), dtype=jnp.float32),
        "msa_attention_mask": jnp.ones((2, n), dtype=jnp.bool_),
        "deletion_mean": jnp.zeros(n, dtype=jnp.float32),
    }
    hidden = random_lm_states(n).astype(jnp.bfloat16)
    draws = model.draw_trunk(jax.random.key(9), n, msa_depth=2, num_loops=1, lm_dropout=0.0, init_dtype=jnp.bfloat16)

    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "9999")
    inp_small = model.embed_inputs(f)
    z_small = model.trunk(f, inp_small, hidden, draws, num_loops=1, lm_dropout=0.0, kernel="xla", precision="bf16")

    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "2")
    inp_large = model.embed_inputs(f, retain_encodings=False, retain_z_init=False, pair_dtype=jnp.bfloat16)
    z_large = model.trunk(f, inp_large, hidden, draws, num_loops=1, lm_dropout=0.0, kernel="xla", precision="bf16")
    assert z_large.dtype == jnp.bfloat16
    np.testing.assert_allclose(np.asarray(z_large, np.float32), np.asarray(z_small, np.float32), atol=0.15, rtol=0.1)
