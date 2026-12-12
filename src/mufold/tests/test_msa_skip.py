"""Offline unit tests for prefix-packed MSA row sampling and conditional chunk skipping."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.protenix2.config import ModelConfig, StageConfig
from mufold.models.protenix2.model.protenix import Protenix, TrunkDraws, draw_trunk
from mufold.nn.alphafold3.msa import MSAModule, MSAStack, OuterProductMean


def _randomize_zeros(module: eqx.Module, key: jax.Array, scale: float = 0.1) -> eqx.Module:
    leaves, treedef = jax.tree.flatten(module)
    keys = jax.random.split(key, len(leaves))
    return jax.tree.unflatten(
        treedef,
        [
            jax.random.normal(k, x.shape, x.dtype) * scale if eqx.is_inexact_array(x) and jnp.all(x == 0) else x
            for x, k in zip(leaves, keys, strict=True)
        ],
    )


@pytest.mark.parametrize(
    ("n_total", "n_valid", "max_rows"),
    [(1000, 1000, 500), (1000, 300, 500), (1000, 1, 500), (100, 0, 500)],
)
def test_draw_trunk_prefix_packs_active_msa_rows(n_total: int, n_valid: int, max_rows: int) -> None:
    cfg = ModelConfig(msa_min_rows=1, msa_max_rows=max_rows)
    valid = jnp.arange(n_total) < n_valid
    draws = draw_trunk(jax.random.key(7), cfg, valid, n_cycle=8, msa_sampling=True)
    assert draws.msa_order is not None
    assert draws.msa_depth is not None
    for c in range(8):
        rows = draws.msa_rows[c]
        order = draws.msa_order[c]
        depth = int(draws.msa_depth[c])
        assert 0 <= depth <= min(n_valid, max_rows)
        assert bool(jnp.array_equal(rows[order], jnp.arange(n_total) < depth))
        assert not bool(rows[n_valid:].any())


def test_draw_trunk_without_sampling_leaves_order_and_depth_unset() -> None:
    valid = jnp.ones(16, dtype=jnp.bool_)
    draws = draw_trunk(jax.random.key(0), ModelConfig(), valid, n_cycle=2, msa_sampling=False)
    assert draws.msa_order is None
    assert draws.msa_depth is None
    assert bool(draws.msa_rows.all())


@pytest.mark.parametrize("n_seq", [2048, 2500])
@pytest.mark.parametrize("depth", [1, 777, 2048])
def test_msa_module_active_seqs_matches_full_masked_pass(n_seq: int, depth: int) -> None:
    n_tok, c_m, c_z, c_si = 16, 16, 16, 24
    k_mod, k_rand, k_msa, k_hd, k_dv, k_si, k_z, k_ord = jax.random.split(jax.random.key(42), 8)
    mod = _randomize_zeros(MSAModule(key=k_mod, n_blocks=2, c_m=c_m, c_z=c_z, c_s_inputs=c_si, opm_first=True), k_rand)
    msa = jax.random.randint(k_msa, (n_seq, n_tok), 0, 32, dtype=jnp.int8)
    hd = jax.random.bernoulli(k_hd, 0.2, (n_seq, n_tok, 1)).astype(jnp.float32)
    dv = jax.random.uniform(k_dv, (n_seq, n_tok, 1), dtype=jnp.float32)
    s_in = jax.random.normal(k_si, (n_tok, c_si), dtype=jnp.float32) * 0.2
    z0 = jax.random.normal(k_z, (n_tok, n_tok, c_z), dtype=jnp.float32) * 0.2
    token_mask = jnp.ones((n_tok,), dtype=jnp.bool_)

    order = jax.random.permutation(k_ord, n_seq).astype(jnp.int32)
    rank = jnp.zeros(n_seq, jnp.int32).at[order].set(jnp.arange(n_seq, dtype=jnp.int32))
    mm_ref = ((rank < depth)[:, None] & token_mask[None, :]).astype(jnp.float32)
    mm_packed = ((jnp.arange(n_seq) < depth)[:, None] & token_mask[None, :]).astype(jnp.float32)

    def run_ref(m: MSAModule) -> jax.Array:
        emb = m.embed_msa(msa, hd, dv, s_in)
        return m(emb, z0, None, msa_mask=mm_ref, trimul_kernel="xla", triattn_kernel="xla")

    def run_fast(m: MSAModule) -> jax.Array:
        d = jnp.int32(depth)
        emb = m.embed_msa(msa[order], hd[order], dv[order], s_in, active_seqs=d)
        return m(emb, z0, None, msa_mask=mm_packed, active_seqs=d, trimul_kernel="xla", triattn_kernel="xla")

    ref = eqx.filter_jit(run_ref)(mod)
    fast = eqx.filter_jit(run_fast)(mod)
    np.testing.assert_allclose(np.asarray(fast), np.asarray(ref), rtol=1e-5, atol=1e-5)


def test_inactive_tail_chunks_are_skipped_without_touching_nan() -> None:
    """Dead tail chunks beyond `active_seqs` must not be evaluated (NaNs in dead chunks stay isolated)."""
    n_seq, n_tok, c_m, c_z = 32, 6, 8, 8
    k1, k2, k3, k4 = jax.random.split(jax.random.key(11), 4)
    opm = _randomize_zeros(OuterProductMean(c_m, c_z, c_hidden=4, key=k1), k2)
    stack = _randomize_zeros(MSAStack(key=k3, c_m=c_m, c_z=c_z, c=4), k4)
    m = jax.random.normal(jax.random.key(12), (n_seq, n_tok, c_m))
    z = jax.random.normal(jax.random.key(13), (n_tok, n_tok, c_z))
    depth = 10
    mask = (jnp.arange(n_seq) < depth)[:, None].astype(jnp.float32) * jnp.ones((1, n_tok))

    # Corrupt everything past the active chunk boundary (chunk_size=8 -> chunks 0,1 active [0:16], [16:32] dead).
    m_nan = m.at[16:].set(jnp.nan)
    ref_opm = eqx.filter_jit(lambda a: opm(a, mask, chunk_size=8))(m)
    got_opm = eqx.filter_jit(lambda a: opm(a, mask, chunk_size=8, active_seqs=jnp.int32(depth)))(m_nan)
    assert bool(jnp.isfinite(got_opm).all())
    np.testing.assert_allclose(np.asarray(got_opm), np.asarray(ref_opm), rtol=1e-5, atol=1e-5)

    ref_stack = eqx.filter_jit(lambda a: stack(a, z, chunk_size=8))(m)
    got_stack = eqx.filter_jit(lambda a: stack(a, z, chunk_size=8, active_seqs=jnp.int32(depth)))(m_nan)
    assert bool(jnp.isfinite(got_stack[:depth]).all())
    np.testing.assert_allclose(np.asarray(got_stack[:depth]), np.asarray(ref_stack[:depth]), rtol=1e-5, atol=1e-5)


def test_protenix_embed_trunk_prefix_skip_matches_masked_path() -> None:
    cfg = ModelConfig(
        c_s=32,
        c_z=32,
        c_s_inputs=48 + 65,
        c_atom=16,
        c_atompair=8,
        c_token=48,
        n_blocks=1,
        n_heads=4,
        n_cycle=2,
        c_m=16,
        msa_n_blocks=2,
        template_c=16,
        template_n_blocks=0,
        diffusion_c_token=32,
        atom_encoder=StageConfig(1, 2),
        diffusion_transformer=StageConfig(1, 2),
        atom_decoder=StageConfig(1, 2),
        confidence_n_blocks=1,
    )
    model = _randomize_zeros(Protenix(cfg, key=jax.random.key(0)), jax.random.key(1), scale=0.05)
    n, a, s = 8, 16, 2048
    k_msa, k_hd, k_dv = jax.random.split(jax.random.key(2), 3)
    batch = {
        "restype": jax.nn.one_hot(jnp.arange(n) % 20, 32, dtype=jnp.float32),
        "profile": jnp.full((n, 32), 1.0 / 32, dtype=jnp.float32),
        "deletion_mean": jnp.zeros((n,), dtype=jnp.float32),
        "token_index": jnp.arange(n, dtype=jnp.int32),
        "residue_index": jnp.arange(n, dtype=jnp.int32),
        "asym_id": jnp.zeros((n,), dtype=jnp.int32),
        "entity_id": jnp.zeros((n,), dtype=jnp.int32),
        "sym_id": jnp.zeros((n,), dtype=jnp.int32),
        "token_bonds": jnp.zeros((n, n), dtype=jnp.float32),
        "ref_pos": jnp.zeros((a, 3), dtype=jnp.float32),
        "ref_charge": jnp.zeros((a,), dtype=jnp.float32),
        "ref_mask": jnp.ones((a,), dtype=jnp.float32),
        "ref_element": jnp.zeros((a, 128), dtype=jnp.float32),
        "ref_atom_name_chars": jnp.zeros((a, 4, 64), dtype=jnp.float32),
        "atom_to_token_idx": (jnp.arange(a, dtype=jnp.int32) // 2),
        "atom_to_tokatom_idx": jnp.zeros((a,), dtype=jnp.int32),
        "msa": jax.random.randint(k_msa, (s, n), 0, 32, dtype=jnp.int8),
        "has_deletion": jax.random.bernoulli(k_hd, 0.2, (s, n)).astype(jnp.float32),
        "deletion_value": jax.random.uniform(k_dv, (s, n), dtype=jnp.float32),
        "token_mask": jnp.ones((n,), dtype=jnp.bool_),
        "atom_mask": jnp.ones((a,), dtype=jnp.bool_),
        "msa_row_mask": jnp.ones((s,), dtype=jnp.bool_),
        "d_lm": jnp.zeros((1, 32, 128, 3), dtype=jnp.float32),
        "v_lm": jnp.zeros((1, 32, 128, 1), dtype=jnp.float32),
        "rep_atom_idx": jnp.arange(n, dtype=jnp.int32) * 2,
    }
    draws_fast = draw_trunk(
        jax.random.key(5), cfg, batch["msa_row_mask"], n_cycle=2, mc_dropout=False, msa_sampling=True
    )
    draws_ref = TrunkDraws(draws_fast.msa_rows, draws_fast.mc_dropout, draws_fast.dropout_key, draws_fast.dropout_mask)

    run = eqx.filter_jit(
        lambda m, d: m.embed_trunk(batch, d, n_cycle=2, padded=False, trimul_kernel="xla", triattn_kernel="xla")
    )
    out_ref = run(model, draws_ref)
    out_fast = run(model, draws_fast)
    np.testing.assert_allclose(np.asarray(out_fast.z), np.asarray(out_ref.z), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(out_fast.s), np.asarray(out_ref.s), rtol=1e-4, atol=1e-4)


def test_outer_product_mean_bf16_deep_msa_chunked_matches_unchunked() -> None:
    from mufold.nn.precision import autocast

    n_seq, depth, n_tok, c_m, c_z = 2048, 1900, 6, 8, 8
    k1, k2, k3 = jax.random.split(jax.random.key(21), 3)
    opm = _randomize_zeros(OuterProductMean(c_m, c_z, c_hidden=4, key=k1), k2)
    m = jax.random.normal(k3, (n_seq, n_tok, c_m))
    mask = (jnp.arange(n_seq) < depth)[:, None].astype(jnp.bfloat16) * jnp.ones((1, n_tok), jnp.bfloat16)
    with autocast(jnp.bfloat16):
        unchunked = opm(m.astype(jnp.bfloat16), mask, chunk_size=0)
        chunked = opm(m.astype(jnp.bfloat16), mask, active_seqs=jnp.int32(depth))
    ref_fp32 = opm(m, mask.astype(jnp.float32), chunk_size=0)
    assert chunked.dtype == unchunked.dtype == jnp.bfloat16
    np.testing.assert_allclose(np.asarray(chunked, np.float32), np.asarray(unchunked, np.float32), atol=1e-2, rtol=2e-2)
    np.testing.assert_allclose(np.asarray(chunked, np.float32), np.asarray(ref_fp32, np.float32), atol=1e-2, rtol=2e-2)
