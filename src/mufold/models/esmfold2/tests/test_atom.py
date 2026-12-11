from typing import Any

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.esmfold2.model import atom
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "atom"
KEY = jax.random.key(0)
HEADS, D_ATOM, D_TOKEN, WINDOW = 4, 128, 96, 16
HALF_WINDOW = WINDOW // 2
ROPE: dict[str, Any] = {
    "spatial_rope_base_frequency": 20.0,
    "n_spatial_rope_pairs_per_axis": 2,
    "n_uid_rope_pairs": 10,
    "uid_rope_base_frequency": 1e4,
}
SMALL_D_ATOM = 48
SMALL_ROPE = {
    "spatial_rope_base_frequency": 10.0,
    "n_spatial_rope_pairs_per_axis": 1,
    "n_uid_rope_pairs": 2,
    "uid_rope_base_frequency": 100.0,
}

# MPS matmul roundoff changes BF16 rounding relative to the CPU capture.
ON_CPU = jax.default_backend() == "cpu"
EXACT = {"atol": 0.0, "rtol": 0.0} if ON_CPU else {"atol": 2e-2, "rtol": 2e-2}
STRICT = {"atol": 1e-6, "rtol": 1e-6} if ON_CPU else {"atol": 2e-2, "rtol": 2e-2}
# Rounding at BF16 boundaries compounds through the block.
FLIP_TOL: dict[str, Any] = {"atol": 2e-2, "rtol": 2e-2}
DEFAULT_TOL = FLIP_TOL
TOL: dict[str, dict[str, float]] = {
    "rope_real": EXACT,
    "rope_padded": EXACT,
    "apply_rope_full": EXACT,
    "rms_norm_tiny": STRICT,
}
WINDOWED_VS_DENSE_ATOL = 1e-6


def bf16(x):
    return jnp.asarray(x).astype(jnp.bfloat16)


def f32(x):
    return jnp.asarray(x).astype(jnp.float32)


def params_of(inp):
    return atom.AttentionParams(bf16(inp["cos"]), bf16(inp["sin"]), inp["mask"])


def _rope(inp, head_dim, rope):
    cos, sin = atom.build_3d_rope(
        inp["ref_pos"],
        inp["ref_space_uid"],
        head_dim,
        rope["n_spatial_rope_pairs_per_axis"],
        rope["n_uid_rope_pairs"],
        rope["spatial_rope_base_frequency"],
        rope["uid_rope_base_frequency"],
    )
    return {
        "cos": f32(cos),
        "sin": f32(sin),
        "spatial_inv_freq": atom._inv_freq(rope["spatial_rope_base_frequency"], rope["n_spatial_rope_pairs_per_axis"]),
        "uid_inv_freq": atom._inv_freq(rope["uid_rope_base_frequency"], rope["n_uid_rope_pairs"]),
    }


def run_rope_real(fx, inp, windowed=False):
    return _rope(inp, D_ATOM // HEADS, ROPE)


def run_rope_padded(fx, inp, windowed=False):
    return _rope(inp, SMALL_D_ATOM // HEADS, SMALL_ROPE)


def run_apply_rope_full(fx, inp, windowed=False):
    return atom.apply_rotary_emb_3d(inp["x"], bf16(inp["cos"]), bf16(inp["sin"]))


def run_rms_norm_tiny(fx, inp, windowed=False):
    return atom.rms_norm(inp["x"])


def attention(fx, d_atom=D_ATOM, half_window=HALF_WINDOW):
    return fx_.load(atom.SWA3DRoPEAttention(d_atom, HEADS, half_window, key=KEY), fx)


def block(fx):
    return fx_.load(atom.SWAAtomBlock(D_ATOM, HEADS, HALF_WINDOW, 2, key=KEY), fx)


def transformer(fx):
    return fx_.load(atom.SWAAtomTransformer(D_ATOM, 3, HEADS, WINDOW, 2, **ROPE, key=KEY), fx)


def encoder(fx, structure_prediction=True):
    return fx_.load(
        atom.EsmFold2AtomEncoder(D_ATOM, D_TOKEN, 3, HEADS, WINDOW, 2, structure_prediction, **ROPE, key=KEY), fx
    )


def decoder(fx):
    return fx_.load(atom.EsmFold2AtomDecoder(D_ATOM, D_TOKEN, 3, HEADS, WINDOW, 2, **ROPE, key=KEY), fx)


def run_swa_attention_suffix(fx, inp, windowed=False):
    return attention(fx)(inp["x"], params_of(inp), windowed=windowed)


run_swa_attention_holes = run_swa_attention_suffix


def run_swa_attention_small(fx, inp, windowed=False):
    return attention(fx, SMALL_D_ATOM, 3)(inp["x"], params_of(inp), windowed=windowed)


def run_swa_block(fx, inp, windowed=False):
    return block(fx)(inp["x"], inp["c_l"], params_of(inp), windowed=windowed)


def run_atom_transformer(fx, inp, windowed=False):
    q, ints = transformer(fx)(inp["x"], inp["c_l"], params_of(inp), return_intermediates=True, windowed=windowed)
    return {"q": q, "intermediates": ints}


def encoder_inputs(inp):
    return tuple(
        inp[k]
        for k in (
            "ref_pos",
            "atom_attention_mask",
            "ref_space_uid",
            "ref_charge",
            "ref_element",
            "ref_atom_name_chars",
            "atom_to_token",
        )
    )


def _encoder(fx, inp, structure_prediction, windowed):
    out = encoder(fx, structure_prediction)(
        *encoder_inputs(inp),
        inp.get("r_l"),
        inp.get("pred_r1"),
        n_tokens=int(fx["in.n_tokens"]),
        return_intermediates=True,
        windowed=windowed,
    )
    return {
        "a": out.a,
        "q": out.q,
        "c": out.c,
        "cos": f32(out.params.cos),
        "sin": f32(out.params.sin),
        "intermediates": out.intermediates,
    }


def run_atom_encoder_inputs(fx, inp, windowed=False):
    return _encoder(fx, inp, False, windowed)


def run_atom_encoder_diffusion(fx, inp, windowed=False):
    return _encoder(fx, inp, True, windowed)


run_atom_encoder_diffusion_holes = run_atom_encoder_diffusion


def run_atom_decoder_holes(fx, inp, windowed=False):
    r_l, ints = decoder(fx)(
        inp["a_i"],
        inp["q_l"],
        inp["c_l"],
        params_of(inp),
        inp["atom_to_token"],
        return_intermediates=True,
        windowed=windowed,
    )
    return {"r_l": r_l, "intermediates": ints}


RUNNERS = {name.removeprefix("run_"): fn for name, fn in list(globals().items()) if name.startswith("run_")}
NO_ATTENTION = {"rope_real", "rope_padded", "apply_rope_full", "rms_norm_tiny"}
CASES = [(name, False) for name in sorted(RUNNERS)] + [(name, True) for name in sorted(set(RUNNERS) - NO_ATTENTION)]


def tol(name):
    return TOL.get(name, DEFAULT_TOL)


@pytest.mark.parametrize(("name", "windowed"), CASES)
def test_matches_torch_reference(name, windowed):
    fx = fx_.load_fixture(AREA, name)
    out = RUNNERS[name](fx, fx_.inputs(fx), windowed=windowed)
    worst = fx_.compare(out, fx, **tol(name))
    print(f"{name} (windowed={windowed}): worst abs deviation {worst:.2e}")


def test_rope_tables_are_rounded_to_bfloat16():
    fx = fx_.load_fixture(AREA, "rope_real")
    inp = fx_.inputs(fx)
    cos, sin = atom.build_3d_rope(inp["ref_pos"], inp["ref_space_uid"], 32, 2, 10, 20.0, 1e4)
    assert cos.dtype == sin.dtype == jnp.bfloat16
    freqs = np.concatenate(
        [
            (np.asarray(inp["ref_pos"])[:, :, None] * atom._inv_freq(20.0, 2)).reshape(-1, 6),
            np.asarray(inp["ref_space_uid"], np.float32)[:, None] * atom._inv_freq(1e4, 10),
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
    fx = fx_.load_fixture(AREA, "rms_norm_tiny")
    x = fx_.inputs(fx)["x"]
    np.testing.assert_allclose(np.asarray(atom.rms_norm(x)), fx["out"], atol=1e-6, rtol=1e-6)
    other = x * jax.lax.rsqrt(jnp.mean(x**2, axis=-1, keepdims=True) + 1e-6)
    assert float(jnp.abs(other - fx["out"]).max()) > 0.1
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
    print(f"n={n} hw={half_window} block={block} {pattern}: worst abs deviation {d.max():.2e}")
    dense_np = np.asarray(dense, np.float32)
    assert (d > WINDOWED_VS_DENSE_ATOL).mean() < 1e-3
    assert (d <= 2**-7 * np.abs(dense_np) + WINDOWED_VS_DENSE_ATOL).all()


@pytest.mark.parametrize("windowed", [False, True])
def test_padded_atoms_do_not_poison_the_gradient(windowed):
    fx = fx_.load_fixture(AREA, "swa_attention_holes")
    inp = fx_.inputs(fx)
    module = attention(fx)
    grad = jax.grad(lambda x: module(x, params_of(inp), windowed=windowed).sum())(inp["x"])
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
    fx = fx_.load_fixture(AREA, "atom_encoder_diffusion_holes")
    inp, module = fx_.inputs(fx), encoder(fx)
    n_tokens = int(fx["in.n_tokens"])
    args = encoder_inputs(inp)
    exact = module(*args, inp["r_l"], inp["pred_r1"], n_tokens=n_tokens)
    padded = module(*args, inp["r_l"], inp["pred_r1"], n_tokens=n_tokens + 3)
    np.testing.assert_allclose(np.asarray(padded.a[:n_tokens]), np.asarray(exact.a), **FLIP_TOL)
    assert padded.a.shape[0] == n_tokens + 3
    assert not np.asarray(padded.a[n_tokens:]).any()
    garbage = jnp.where(inp["atom_attention_mask"], inp["atom_to_token"], 10**6)
    again = module(*args[:-1], garbage, inp["r_l"], inp["pred_r1"], n_tokens=n_tokens)
    np.testing.assert_allclose(np.asarray(again.a), np.asarray(exact.a), **FLIP_TOL)


def test_diffusion_samples_are_a_vmap_over_the_noisy_coordinates():
    fx = fx_.load_fixture(AREA, "atom_encoder_diffusion")
    inp, module = fx_.inputs(fx), encoder(fx)
    n_tokens = int(fx["in.n_tokens"])
    *feats, atom_to_token = encoder_inputs(inp)
    base = module.embed_features(*feats)
    samples = jnp.stack([inp["r_l"], -inp["r_l"], 2 * inp["r_l"]])
    batched = jax.jit(jax.vmap(lambda r: module.encode(base, atom_to_token, r, n_tokens=n_tokens).a))(samples)
    for i in range(3):
        one = module(*feats, atom_to_token, samples[i], n_tokens=n_tokens).a
        np.testing.assert_allclose(np.asarray(batched[i]), np.asarray(one), **FLIP_TOL)


@pytest.mark.parametrize("windowed", [False, True])
def test_encoder_and_decoder_compile_with_static_n_tokens(windowed):
    fx = fx_.load_fixture(AREA, "atom_encoder_diffusion_holes")
    inp, module = fx_.inputs(fx), encoder(fx)
    n_tokens = int(fx["in.n_tokens"])
    args = (*encoder_inputs(inp), inp["r_l"], inp["pred_r1"])
    out = eqx.filter_jit(lambda e, *a: e(*a, n_tokens=n_tokens, windowed=windowed))(module, *args)
    eager = module(*args, n_tokens=n_tokens, windowed=windowed)
    np.testing.assert_allclose(np.asarray(out.a), np.asarray(eager.a), **FLIP_TOL)
    dfx = fx_.load_fixture(AREA, "atom_decoder_holes")
    dinp = fx_.inputs(dfx)
    module = decoder(dfx)
    args = (dinp["a_i"], dinp["q_l"], dinp["c_l"], params_of(dinp), dinp["atom_to_token"])
    r_jit, ints = eqx.filter_jit(lambda d, *a: d(*a, windowed=windowed))(module, *args)
    r_eager, _ = module(*args, windowed=windowed)
    assert ints is None
    np.testing.assert_allclose(np.asarray(r_jit), np.asarray(r_eager), **FLIP_TOL)


def test_prestacked_transformer_matches_the_list_form():
    from mufold.nn.scan import prestack

    fx = fx_.load_fixture(AREA, "atom_transformer")
    inp = fx_.inputs(fx)
    listed = transformer(fx)
    stacked = prestack(listed, lambda t: (t.blocks,))
    args = (inp["x"], inp["c_l"], params_of(inp))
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
