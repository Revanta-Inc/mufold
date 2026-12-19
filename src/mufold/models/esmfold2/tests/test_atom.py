from typing import Any

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.esmfold2.model import atom
from mufold.models.esmfold2.model._atom_attention import _inv_freq
from mufold.tests._fixtures import highest_precision as highest_precision

KEY = jax.random.key(0)
HEADS, D_ATOM, D_TOKEN, WINDOW = 4, 128, 96, 16
HALF_WINDOW = WINDOW // 2
ROPE: dict[str, Any] = {
    "spatial_rope_base_frequency": 20.0,
    "n_spatial_rope_pairs_per_axis": 2,
    "n_uid_rope_pairs": 10,
    "uid_rope_base_frequency": 1e4,
}
FLIP_TOL: dict[str, Any] = {"atol": 2e-2, "rtol": 2e-2}
WINDOWED_VS_DENSE_ATOL = 1e-6


def _randomize(module, seed: int):
    rng = np.random.default_rng(seed)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0.0, 0.2, x.shape), x.dtype) if eqx.is_inexact_array(x) else x,
        module,
    )


def _synthetic_atom_features(n_atoms: int = 36, n_tokens: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    ref_pos = jnp.asarray(rng.normal(scale=3.0, size=(n_atoms, 3)), jnp.float32)
    mask = jnp.asarray(rng.random(n_atoms) < 0.8)
    mask = mask.at[0].set(True).at[-1].set(False)
    ref_space_uid = jnp.asarray(np.arange(n_atoms) // (n_atoms // n_tokens), jnp.int32)
    ref_charge = jnp.asarray(rng.normal(size=(n_atoms,)), jnp.float32)
    ref_element = jnp.asarray(rng.integers(1, 16, size=(n_atoms,)), jnp.int32)
    ref_atom_name_chars = jnp.asarray(rng.integers(0, 64, size=(n_atoms, 4)), jnp.int32)
    atom_to_token = jnp.clip(ref_space_uid, 0, n_tokens - 1)
    r_l = jnp.asarray(rng.normal(scale=2.0, size=(n_atoms, 3)), jnp.float32)
    pred_r1 = jnp.asarray(rng.normal(scale=2.0, size=(n_atoms, 3)), jnp.float32)
    return (ref_pos, mask, ref_space_uid, ref_charge, ref_element, ref_atom_name_chars, atom_to_token), r_l, pred_r1


def _synthetic_params(n_atoms: int = 36, seed: int = 1) -> atom.AttentionParams:
    (ref_pos, mask, ref_space_uid, *_), _, _ = _synthetic_atom_features(n_atoms=n_atoms, seed=seed)
    cos, sin = atom.build_3d_rope(
        ref_pos,
        ref_space_uid,
        D_ATOM // HEADS,
        ROPE["n_spatial_rope_pairs_per_axis"],
        ROPE["n_uid_rope_pairs"],
        ROPE["spatial_rope_base_frequency"],
        ROPE["uid_rope_base_frequency"],
    )
    return atom.AttentionParams(cos, sin, mask)


def test_rope_tables_are_rounded_to_bfloat16():
    (ref_pos, _, ref_space_uid, *_), _, _ = _synthetic_atom_features(n_atoms=32, seed=10)
    cos, sin = atom.build_3d_rope(ref_pos, ref_space_uid, 32, 2, 10, 20.0, 1e4)
    assert cos.dtype == sin.dtype == jnp.bfloat16
    freqs = np.concatenate(
        [
            (np.asarray(ref_pos)[:, :, None] * _inv_freq(20.0, 2)).reshape(-1, 6),
            np.asarray(ref_space_uid, np.float32)[:, None] * _inv_freq(1e4, 10),
        ],
        axis=-1,
    )
    exact = np.cos(freqs.astype(np.float64))
    assert np.abs(np.asarray(cos, np.float32) - exact).max() > 1e-4
    assert np.abs(np.asarray(cos, np.float32) - exact).max() < 5e-3


def test_rope_with_more_frequency_pairs_than_the_head_has_room_for_is_rejected():
    pos, uid = jnp.asarray([[1.0, 2.0, 3.0]]), jnp.asarray([5])
    with pytest.raises(ValueError, match="frequency pairs"):
        atom.build_3d_rope(pos, uid, head_dim=16, n_spatial_per_axis=2, n_uid_pairs=3)


def test_rms_norm_uses_float32_epsilon():
    x = jnp.asarray(np.random.default_rng(11).normal(scale=1e-4, size=(4, 16)), jnp.float32)
    got = atom.rms_norm(x)
    want = x * jax.lax.rsqrt(jnp.mean(x**2, axis=-1, keepdims=True) + jnp.finfo(jnp.float32).eps)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-6, rtol=1e-6)
    other = x * jax.lax.rsqrt(jnp.mean(x**2, axis=-1, keepdims=True) + 1e-6)
    assert float(jnp.abs(other - got).max()) > 0.1
    assert atom.rms_norm(x.astype(jnp.bfloat16)).dtype == jnp.bfloat16


PATTERNS = {
    "all": lambda n, rng: np.ones(n, bool),
    "suffix": lambda n, rng: np.arange(n) < max(n - 9, 0),
    "holes": lambda n, rng: rng.random(n) < 0.8,
    "none": lambda n, rng: np.zeros(n, bool),
}
WINDOWED_VS_DENSE = [
    (n, half_window, block, pattern)
    for n, half_window, block in [(40, 8, None), (97, 3, 5), (130, 20, 16), (64, 4, 64)]
    for pattern in ("all", "holes")
] + [(40, 8, None, "suffix"), (7, 1, None, "holes"), (7, 1, None, "none")]


def random_qkv(n, seed, heads=2, dim=8):
    rng = np.random.default_rng(seed)
    return tuple(jnp.asarray(rng.standard_normal((n, heads, dim)), jnp.bfloat16) for _ in range(3))


@pytest.mark.parametrize(("n", "half_window", "block", "pattern"), WINDOWED_VS_DENSE)
def test_windowed_matches_dense(n, half_window, block, pattern):
    q, k, v = random_qkv(n, n * 31 + half_window, heads=4, dim=32)
    valid = jnp.asarray(PATTERNS[pattern](n, np.random.default_rng(n + half_window)))
    scale = 32**-0.5
    dense = jax.jit(atom.dense_band_attention, static_argnums=(4, 5))(q, k, v, valid, half_window, scale)
    fast = jax.jit(lambda q, k, v, valid: atom.windowed_band_attention(q, k, v, valid, half_window, scale, block))(
        q, k, v, valid
    )
    d = np.abs(np.asarray(dense, np.float32) - np.asarray(fast, np.float32))
    dense_np = np.asarray(dense, np.float32)
    assert (d > WINDOWED_VS_DENSE_ATOL).mean() < 1e-3
    assert (d <= 2**-7 * np.abs(dense_np) + WINDOWED_VS_DENSE_ATOL).all()


@pytest.mark.parametrize("windowed", [False, True])
def test_padded_atoms_do_not_poison_the_gradient(windowed):
    module = _randomize(atom.SWA3DRoPEAttention(D_ATOM, HEADS, HALF_WINDOW, key=KEY), seed=12)
    params = _synthetic_params(n_atoms=36, seed=13)
    x = jnp.asarray(np.random.default_rng(14).normal(size=(36, D_ATOM)), jnp.float32)
    grad = jax.grad(lambda x_: module(x_, params, windowed=windowed).sum())(x)
    assert np.isfinite(np.asarray(grad)).all()
    assert float(jnp.abs(grad).max()) > 0


def test_windowed_attention_never_forms_the_dense_score_matrix():
    n, hw = 400, 8
    q, k, v = random_qkv(n, 5, heads=4, dim=32)
    valid = jnp.ones(n, bool)

    def biggest(fn):
        jaxpr = jax.make_jaxpr(fn)(q, k, v, valid)
        return max(
            int(np.prod(var.aval.shape))
            for eqn in jaxpr.eqns
            for var in eqn.outvars
            if isinstance(var.aval, jax.core.ShapedArray)
        )

    assert biggest(lambda q, k, v, valid: atom.dense_band_attention(q, k, v, valid, hw, 0.18)) >= 4 * n * n
    assert biggest(lambda q, k, v, valid: atom.windowed_band_attention(q, k, v, valid, hw, 0.18)) < n * n


def test_padded_tokens_come_out_zero_and_padded_atoms_ignore_their_token_index():
    n_tokens = 6
    module = _randomize(atom.EsmFold2AtomEncoder(D_ATOM, D_TOKEN, 2, HEADS, WINDOW, 2, True, **ROPE, key=KEY), seed=15)
    args, r_l, pred_r1 = _synthetic_atom_features(n_atoms=36, n_tokens=n_tokens, seed=16)
    exact = module(*args, r_l, pred_r1, n_tokens=n_tokens)
    padded = module(*args, r_l, pred_r1, n_tokens=n_tokens + 3)
    np.testing.assert_allclose(np.asarray(padded.a[:n_tokens]), np.asarray(exact.a), **FLIP_TOL)
    assert padded.a.shape[0] == n_tokens + 3
    assert not np.asarray(padded.a[n_tokens:]).any()
    garbage = jnp.where(args[1], args[-1], 10**6)
    again = module(*args[:-1], garbage, r_l, pred_r1, n_tokens=n_tokens)
    np.testing.assert_allclose(np.asarray(again.a), np.asarray(exact.a), **FLIP_TOL)


def test_diffusion_samples_are_a_vmap_over_the_noisy_coordinates():
    n_tokens = 6
    module = _randomize(atom.EsmFold2AtomEncoder(D_ATOM, D_TOKEN, 2, HEADS, WINDOW, 2, True, **ROPE, key=KEY), seed=17)
    args, r_l, _ = _synthetic_atom_features(n_atoms=36, n_tokens=n_tokens, seed=18)
    *feats, atom_to_token = args
    base = module.embed_features(*feats)
    samples = jnp.stack([r_l, -r_l, 2 * r_l])
    batched = jax.jit(jax.vmap(lambda r: module.encode(base, atom_to_token, r, n_tokens=n_tokens).a))(samples)
    for i in range(3):
        one = module(*feats, atom_to_token, samples[i], n_tokens=n_tokens).a
        np.testing.assert_allclose(np.asarray(batched[i]), np.asarray(one), **FLIP_TOL)


@pytest.mark.parametrize("windowed", [False, True])
def test_encoder_and_decoder_compile_with_static_n_tokens(windowed):
    n_tokens = 6
    enc = _randomize(atom.EsmFold2AtomEncoder(D_ATOM, D_TOKEN, 2, HEADS, WINDOW, 2, True, **ROPE, key=KEY), seed=19)
    args, r_l, pred_r1 = _synthetic_atom_features(n_atoms=36, n_tokens=n_tokens, seed=20)
    enc_args = (*args, r_l, pred_r1)
    out = eqx.filter_jit(lambda e, *a: e(*a, n_tokens=n_tokens, windowed=windowed))(enc, *enc_args)
    eager = enc(*enc_args, n_tokens=n_tokens, windowed=windowed)
    np.testing.assert_allclose(np.asarray(out.a), np.asarray(eager.a), **FLIP_TOL)

    dec = _randomize(atom.EsmFold2AtomDecoder(D_ATOM, D_TOKEN, 2, HEADS, WINDOW, 2, **ROPE, key=KEY), seed=21)
    dec_args = (out.a, out.q, out.c, out.params, args[-1])
    r_jit, ints = eqx.filter_jit(lambda d, *a: d(*a, windowed=windowed))(dec, *dec_args)
    r_eager, _ = dec(*dec_args, windowed=windowed)
    assert ints is None
    np.testing.assert_allclose(np.asarray(r_jit), np.asarray(r_eager), **FLIP_TOL)


def test_prestacked_transformer_matches_the_list_form():
    from mufold.nn.scan import prestack

    listed = _randomize(atom.SWAAtomTransformer(D_ATOM, 3, HEADS, WINDOW, 2, **ROPE, key=KEY), seed=22)
    stacked = prestack(listed, lambda t: (t.blocks,))
    rng = np.random.default_rng(23)
    args = (
        jnp.asarray(rng.normal(size=(36, D_ATOM)), jnp.float32),
        jnp.asarray(rng.normal(size=(36, D_ATOM)), jnp.float32),
        _synthetic_params(n_atoms=36, seed=24),
    )
    want, _ = listed(*args)
    got, _ = stacked(*args)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=0, rtol=0)
    assert float(jnp.abs(got).max()) > 0


def test_windowed_band_attention_grad_and_vmap_under_bf16_autocast():
    from mufold.nn.precision import autocast

    n, half_w, heads, dim = 40, 8, 4, 32
    k = jax.random.split(jax.random.key(91), 4)
    q = jax.random.normal(k[0], (2, n, heads, dim), jnp.bfloat16) * 0.3
    kk = jax.random.normal(k[1], (2, n, heads, dim), jnp.bfloat16) * 0.3
    v = jax.random.normal(k[2], (2, n, heads, dim), jnp.bfloat16) * 0.3
    valid = jnp.arange(n) < (n - 3)
    widx = atom.build_window_index(valid, half_w)
    scale = dim**-0.5

    def loss(q_: jnp.ndarray, k_: jnp.ndarray, v_: jnp.ndarray) -> jnp.ndarray:
        out = atom.windowed_band_attention(q_, k_, v_, valid, half_w, scale, window_index=widx)
        return jnp.sum(out.astype(jnp.float32) ** 2)

    with jax.default_matmul_precision(None), autocast(jnp.bfloat16):
        dq, dk, dv = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(q[0], kk[0], v[0])
        v_dq, v_dk, v_dv = jax.jit(jax.vmap(jax.grad(loss, argnums=(0, 1, 2))))(q, kk, v)
    for arr in (dq, dk, dv, v_dq, v_dk, v_dv):
        assert jnp.isfinite(arr).all()
    np.testing.assert_allclose(np.asarray(v_dq[0], np.float32), np.asarray(dq, np.float32), rtol=2e-2, atol=2e-2)


def test_swa_attention_fp32_gradients_match_finite_differences():
    attn = atom.SWA3DRoPEAttention(64, 4, half_window=8, key=jax.random.key(0))
    x = jax.random.normal(jax.random.key(1), (24, 64), jnp.float32)
    cos, sin = atom.build_3d_rope(
        jax.random.normal(jax.random.key(2), (24, 3), jnp.float32),
        jnp.arange(24, dtype=jnp.int32),
        16,
        1,
        2,
        10.0,
        100.0,
    )
    params = atom.AttentionParams(cos, sin, jnp.ones(24, bool))
    probe = jax.random.normal(jax.random.key(3), x.shape, jnp.float32)

    def loss(x_):
        return jnp.sum(attn(x_, params, windowed=False) * probe)

    g = jax.grad(loss)(x)
    d = g / jnp.linalg.norm(g)
    fd = float((loss(x + 1e-3 * d) - loss(x - 1e-3 * d)) / 2e-3)
    np.testing.assert_allclose(float(jnp.sum(g * d)), fd, rtol=1e-2, atol=1e-3)
