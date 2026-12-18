import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert import load_weights, tree_keys
from mufold.nn.attention import AttentionPairBias
from mufold.nn.conditioning import FourierEmbedding
from mufold.nn.diffusion_transformer import DiffusionTransformer, DiffusionTransformerLayer
from mufold.nn.precision import autocast
from mufold.nn.scan import prestack
from mufold.tests._fixtures import highest_precision as highest_precision

N, C, H = 7, 16, 4


def _randomize[M: eqx.Module](module: M, seed: int = 0, scale: float = 0.5) -> M:
    leaves, treedef = jax.tree.flatten(module, is_leaf=eqx.is_array)
    keys = iter(jax.random.split(jax.random.key(seed), len(leaves)))
    return jax.tree.unflatten(
        treedef,
        [scale * jax.random.normal(next(keys), leaf.shape) if eqx.is_array(leaf) else leaf for leaf in leaves],
    )


def _inputs(seed: int = 1) -> tuple[jax.Array, jax.Array, jax.Array]:
    k1, k2 = jax.random.split(jax.random.key(seed))
    s = jax.random.normal(k1, (N, C))
    bias = 2.0 * jax.random.normal(k2, (H, N, N))
    mask = jnp.ones(N).at[-2:].set(0.0)
    return s, bias, mask


def _numpy_core(q, k, v, bias, mask, inf: float = 1e6) -> np.ndarray:
    q, k, v, bias, mask = (np.asarray(x, np.float64) for x in (q, k, v, bias, mask))
    logits = np.einsum("ihd,jhd->hij", q, k) / np.sqrt(q.shape[-1]) + bias
    logits = logits + (1 - mask)[None, None, :] * -inf
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p = p / p.sum(-1, keepdims=True)
    return np.einsum("hij,jhd->ihd", p, v)


def _numpy_attention(m: AttentionPairBias, s, bias, mask) -> np.ndarray:
    w = {k: np.asarray(v, np.float64) for k, v in tree_keys(m)}
    s = np.asarray(s, np.float64)

    def heads(x: np.ndarray) -> np.ndarray:
        return x.reshape(N, H, C // H)

    q = heads(s @ w["proj_q.weight"].T + w["proj_q.bias"])
    k, v = heads(s @ w["proj_k.weight"].T), heads(s @ w["proj_v.weight"].T)
    g = 1 / (1 + np.exp(-(s @ w["proj_g.weight"].T)))
    o = _numpy_core(q, k, v, bias, mask).reshape(N, C)
    return (g * o) @ w["proj_o.weight"].T


def test_attention_without_pair_bias_projection_has_no_proj_z_and_matches_numpy():
    m = AttentionPairBias(C, None, H, initial_norm=False, compute_pair_bias=False, key=jax.random.key(0))
    m = _randomize(m)
    assert {k for k, _ in tree_keys(m)} == {
        "proj_q.weight",
        "proj_q.bias",
        "proj_k.weight",
        "proj_v.weight",
        "proj_g.weight",
        "proj_o.weight",
    }
    s, bias, mask = _inputs()
    heads_last = jnp.moveaxis(bias, 0, -1)
    np.testing.assert_array_equal(m.pair_bias(heads_last), bias)
    out = m(s, m.pair_bias(heads_last), mask)
    want = _numpy_attention(m, s, bias, mask)
    assert np.abs(want).max() > 1.0
    np.testing.assert_allclose(np.asarray(out), want, atol=1e-5, rtol=1e-5)


def test_fp32_core_is_the_default_core_at_float32():
    base = _randomize(AttentionPairBias(C, 8, H, key=jax.random.key(0)))
    fp32 = _randomize(AttentionPairBias(C, 8, H, fp32_core=True, key=jax.random.key(0)))
    s, bias, mask = _inputs()
    np.testing.assert_array_equal(fp32(s, bias, mask), base(s, bias, mask))


def _readable_core(fp32_core: bool) -> AttentionPairBias:
    m = AttentionPairBias(
        C,
        None,
        H,
        initial_norm=False,
        compute_pair_bias=False,
        fp32_core=fp32_core,
        key=jax.random.key(0),
    )
    return eqx.tree_at(
        lambda m: (m.proj_g.weight, m.proj_o.weight),
        _randomize(m),
        (jnp.zeros((C, C)), jnp.eye(C)),
    )


def test_fp32_core_keeps_the_attention_float32_under_bf16_autocast():
    m = _readable_core(fp32_core=True)
    s, bias, mask = _inputs()
    with autocast(jnp.bfloat16):
        out = m(s, bias, mask)
        q, k, v = (p(s).reshape(N, H, C // H) for p in (m.proj_q, m.proj_k, m.proj_v))
    assert out.dtype == jnp.bfloat16
    core = _numpy_core(q, k, v, bias, mask).reshape(N, C)
    want = np.asarray(jnp.asarray(core, jnp.float32).astype(jnp.bfloat16), np.float32) / 2
    got = np.asarray(out, np.float32)
    ulp = 2.0**-7 * np.maximum(np.abs(want), np.abs(got))
    assert np.all(np.abs(got - want) <= ulp)

    with autocast(jnp.bfloat16):
        rough = np.asarray(_readable_core(fp32_core=False)(s, bias, mask), np.float32)
    assert (np.abs(rough - want) / ulp).max() > 2


def _transformer(compute_pair_bias: bool, depth: int = 3, **kw) -> DiffusionTransformer:
    t = DiffusionTransformer(
        depth,
        H,
        C,
        12,
        8 if compute_pair_bias else None,
        compute_pair_bias=compute_pair_bias,
        key=jax.random.key(0),
        **kw,
    )
    return _randomize(t)


def test_precomputed_layer_major_bias_is_split_per_layer():
    t = _transformer(compute_pair_bias=False)
    b = jax.random.normal(jax.random.key(3), (N, N, 3 * H))
    got = np.asarray(t.pair_biases(b))
    for layer in range(3):
        want = np.moveaxis(np.asarray(b)[..., layer * H : (layer + 1) * H], -1, 0)
        np.testing.assert_array_equal(got[layer], want)
    windows = jax.random.normal(jax.random.key(4), (2, 5, 6, 3 * H))
    got = np.asarray(t.pair_biases(windows))
    np.testing.assert_array_equal(got[1, 0], np.moveaxis(np.asarray(windows)[0, ..., H : 2 * H], -1, 0))


def test_transformer_without_proj_z_is_the_layer_loop_on_those_biases():
    t = _transformer(compute_pair_bias=False)
    s_cond = jax.random.normal(jax.random.key(5), (N, 12))
    a = jax.random.normal(jax.random.key(6), (2, N, C))
    b = jax.random.normal(jax.random.key(7), (N, N, 3 * H))
    mask = jnp.ones(N).at[-1].set(0.0)
    got = t(a, s_cond, t.pair_biases(b), mask)
    want = a
    assert isinstance(t.layers, list)
    for i, layer in enumerate(t.layers):
        want = layer(want, s_cond, jnp.moveaxis(b[..., i * H : (i + 1) * H], -1, 0), mask)
    # CUDA fusion can change roundoff when other kernels are loaded.
    np.testing.assert_allclose(got, want, atol=1e-4, rtol=2e-4)
    stacked = prestack(t, lambda t: t.layers)
    np.testing.assert_allclose(stacked(a, s_cond, stacked.pair_biases(b), mask), got, atol=1e-4, rtol=2e-4)
    packed = stacked(a, s_cond, stacked.pair_biases(b), mask, projections=stacked.pack_token_projections())
    np.testing.assert_allclose(packed, want, atol=1e-4, rtol=2e-4)


def test_layer_without_proj_z_is_the_promera_layer_minus_its_projection():
    with_z = _randomize(DiffusionTransformerLayer(H, C, 12, 8, key=jax.random.key(0)))
    bare = DiffusionTransformerLayer(H, C, 12, None, compute_pair_bias=False, key=jax.random.key(0))
    keys = {k for k, _ in tree_keys(bare)}
    assert {"output_projection_linear.weight", "output_projection.0.weight"} <= keys
    assert keys == {k for k, _ in tree_keys(with_z) if "proj_z" not in k}
    without = load_weights(bare, {k: np.asarray(v) for k, v in tree_keys(with_z) if "proj_z" not in k})
    s_cond = jax.random.normal(jax.random.key(5), (N, 12))
    a = jax.random.normal(jax.random.key(6), (N, C))
    z = jax.random.normal(jax.random.key(8), (N, N, 8))
    bias = with_z.pair_bias_attn.pair_bias(z)
    mask = jnp.ones(N)
    np.testing.assert_array_equal(without(a, s_cond, bias, mask), with_z(a, s_cond, bias, mask))


@pytest.mark.parametrize("fp32_residual", [True, False])
def test_fp32_residual_is_a_static_option(fp32_residual):
    t = _transformer(compute_pair_bias=False, depth=2, fp32_residual=fp32_residual)
    a = jax.random.normal(jax.random.key(6), (N, C)).astype(jnp.bfloat16)
    s_cond = jax.random.normal(jax.random.key(5), (N, 12))
    biases = t.pair_biases(jax.random.normal(jax.random.key(7), (N, N, 2 * H)))
    with autocast(jnp.bfloat16):
        out = t(a, s_cond, biases, jnp.ones(N))
    assert out.dtype == (jnp.float32 if fp32_residual else jnp.bfloat16)


@pytest.mark.parametrize("fp32_phase", [True, False])
def test_fourier_phase_precision_is_a_static_option(fp32_phase):
    f = FourierEmbedding(8, fp32_phase=fp32_phase, key=jax.random.key(0))
    times = jnp.array([0.3, 1.7])
    with autocast(jnp.bfloat16):
        out = f(times)
    if fp32_phase:
        assert out.dtype == jnp.float32
        np.testing.assert_array_equal(out, f(times))
    else:
        assert out.dtype == jnp.bfloat16


def test_diffusion_transformer_vmap_over_scan_with_multi_sample_bias():
    from mufold.nn.kernels import cuda_dt

    t = _randomize(
        DiffusionTransformer(1, 16, 768, 384, None, compute_pair_bias=False, key=jax.random.key(0)),
        scale=0.05,
    )
    b_outer, s_samples, n_tok = 2, 3, 16
    k = jax.random.split(jax.random.key(9), 3)
    a = jax.random.normal(k[0], (b_outer, s_samples, n_tok, 768), jnp.float32)
    s_cond = jax.random.normal(k[1], (b_outer, 1, n_tok, 384), jnp.bfloat16)
    biases = jax.random.normal(k[2], (b_outer, 1, 16, n_tok, n_tok), jnp.bfloat16)
    mask = jnp.ones((b_outer, n_tok), jnp.float32)

    with jax.default_matmul_precision(None), autocast(jnp.bfloat16):
        bundle = t.prepare_dt_weights()
        if cuda_dt() is not None:
            assert bundle is not None

        def run_one(a_i, s_i, b_i, m_i):
            def step(carry, _):
                return t(carry, s_i, b_i, m_i, dt_bundle=bundle), None

            out, _ = jax.lax.scan(step, a_i, None, length=2)
            return out

        def run_ref(a_i, s_i, b_i, m_i):
            def step(carry, _):
                return t(carry, s_i, b_i, m_i), None

            out, _ = jax.lax.scan(step, a_i, None, length=2)
            return out

        got = jax.jit(jax.vmap(run_one))(a, s_cond, biases, mask)
        ref = jnp.stack([jax.jit(run_ref)(a[i], s_cond[i], biases[i], mask[i]) for i in range(b_outer)])
    assert got.shape == (b_outer, s_samples, n_tok, 768)
    assert jnp.isfinite(got).all()
    rel = float(jnp.linalg.norm(got - ref)) / max(float(jnp.linalg.norm(ref)), 1e-8)
    assert rel < 0.05


def test_prepare_dt_weights_requests_bf16_and_skips_legacy_fp8_only_backend(monkeypatch):
    from types import SimpleNamespace

    from mufold.nn import diffusion_transformer as dt_mod

    t = DiffusionTransformer(1, 16, 768, 384, None, compute_pair_bias=False, key=jax.random.key(0))
    seen: list[bool | None] = []
    modern = SimpleNamespace(
        prepare_diffusion_transformer=lambda *, allow_fp8=None, **_kw: seen.append(allow_fp8) or "ok"
    )
    legacy = SimpleNamespace(prepare_diffusion_transformer=lambda *, w_sn1, **_kw: "bad")
    with autocast(jnp.bfloat16):
        monkeypatch.setattr(dt_mod, "cuda_dt", lambda: modern)
        assert t.prepare_dt_weights() == "ok"
        assert seen == [False]
        monkeypatch.setattr(dt_mod, "cuda_dt", lambda: legacy)
        assert t.prepare_dt_weights() is None


def test_dt_nvfp4_kwargs_guards_legacy_backend():
    from types import SimpleNamespace

    from mufold.nn.diffusion_transformer import dt_nvfp4_kwargs

    modern = SimpleNamespace(run_diffusion_transformer=lambda a, s, b, bdl, *, use_nvfp4=None: a)
    legacy = SimpleNamespace(run_diffusion_transformer=lambda a, s, b, bdl: a)
    pred = jnp.asarray(True)
    assert dt_nvfp4_kwargs(modern, pred) == {"use_nvfp4": pred}
    assert dt_nvfp4_kwargs(modern, None) == {}
    assert dt_nvfp4_kwargs(legacy, pred) == {}
