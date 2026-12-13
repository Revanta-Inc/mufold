"""Regression tests for shared chunking, pair-bias projection, and large-N pair scaling."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.nn import attention as attention_mod
from mufold.nn.attention import project_pair_bias
from mufold.nn.chunk import map_rows, row_chunk_size, update_rows_inplace
from mufold.nn.linear import linear
from mufold.nn.msa import OuterProductMean
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast, bf16_pair_carry


@pytest.mark.parametrize("n", [8, 11])
def test_chunk_helpers_match_unchunked(n: int):
    # Small non-power-of-2 N that fits within budget must stay unchunked (no power-of-2 round-down).
    assert row_chunk_size(76, 1024) == 76
    assert row_chunk_size(4096, 1 << 20, budget=100 << 20) == 64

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


def test_project_pair_bias_chunked_and_cuda_dispatch(monkeypatch):
    z = jax.random.normal(jax.random.key(3), (9, 9, 16))
    norm_z = LayerNorm(16)
    lin_z = linear(16, 4, jax.random.key(4))

    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "9999")
    ref = project_pair_bias(z, norm_z, lin_z, heads_first=True)
    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "0")
    got = project_pair_bias(z, norm_z, lin_z, heads_first=True, row_chunk=4)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-5, rtol=1e-5)

    called: list[bool] = []
    fake_dt = SimpleNamespace(
        supports_pair_bias_ln=lambda *_a: True,
        pair_bias_ln=lambda z_in, *_a, **_kw: (called.append(True), jnp.zeros((4, z_in.shape[0], z_in.shape[1])))[1],
    )
    monkeypatch.setattr(attention_mod, "cuda_dt", lambda: fake_dt)
    out = project_pair_bias(z, norm_z, lin_z, heads_first=False)
    assert called == [True]
    assert out.shape == (9, 9, 4)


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


def test_bf16_pair_carry_threshold_and_large_n_trunk_parity(monkeypatch):
    from mufold.models.esmfold2.tests._fixtures import random_lm_states, tiny_model

    with autocast(jnp.bfloat16):
        assert not bf16_pair_carry(2048)
        assert bf16_pair_carry(2048, remat=True)
        assert bf16_pair_carry(2049)
        monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "4")
        assert bf16_pair_carry(8)
    with autocast(None):
        assert not bf16_pair_carry(4096)
        assert not bf16_pair_carry(4096, remat=True)

    import equinox as eqx

    from mufold.nn.scan import cast_stacked_bf16

    class _W(eqx.Module):
        w: jax.Array

    mod = _W(jnp.ones((2, 4, 4), jnp.float32))

    def _f(x):
        with autocast(jnp.bfloat16):
            wb = cast_stacked_bf16(mod).w
            assert wb.dtype == jnp.bfloat16
            return (x @ wb[0]).sum()

    assert jax.grad(_f)(jnp.ones((4,), jnp.float32)).shape == (4,)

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
