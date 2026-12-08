import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert import load_weights_async, tree_keys
from mufold.nn.scan import Stacked, prestack, scan_blocks
from mufold.nn.transition import Transition, pack_transitions


class Network(eqx.Module):
    input: Transition
    layers: list[Transition] | Stacked

    def __init__(self, normalized):
        def layer(seed):
            result = Transition(8, 12, key=jax.random.key(seed), use_norm=normalized)
            return eqx.tree_at(
                lambda m: m.fc3.weight,
                result,
                jax.random.normal(jax.random.key(seed + 10), result.fc3.weight.shape) * 0.1,
            )

        self.input = layer(0)
        self.layers = [layer(1), layer(2)]

    def __call__(self, x):
        return scan_blocks(self.layers, self.input(x), lambda m, x: x + m(x))


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("stack_first", [False, True])
def test_packed_transition_loads_native_keys_and_preserves_gradients(normalized, stack_first):
    source = Network(normalized)
    weights = {name: np.asarray(value) for name, value in tree_keys(source)}

    def prepare(model):
        if stack_first:
            return pack_transitions(prestack(model, lambda m: (m.layers,)))
        return prestack(pack_transitions(model), lambda m: (m.layers,))

    pending = load_weights_async(eqx.filter_eval_shape(Network, normalized), weights, prepare=prepare)
    expected_shape = jax.tree.structure(pending.shape)
    actual = pending.result()
    assert jax.tree.structure(actual) == expected_shape
    assert eqx.tree_equal(actual, pack_transitions(actual))
    x = jax.random.normal(jax.random.key(100), (5, 8))

    def objective(model, x):
        result = model(x)
        return jnp.square(result).sum(), result

    with jax.default_matmul_precision("highest"):
        evaluate = eqx.filter_jit(jax.value_and_grad(objective, argnums=1, has_aux=True))
        want, got = evaluate(source, x), evaluate(actual, x)
    assert np.linalg.norm(want[1]) > 1e-5
    for expected, result in zip(jax.tree.leaves(want), jax.tree.leaves(got), strict=True):
        np.testing.assert_allclose(result, expected, rtol=2e-5, atol=2e-6)


def test_fused_swiglu_residual_and_update_preserve_fp32_stream(monkeypatch):
    from mufold.nn import transition as transition_mod
    from mufold.nn.precision import autocast
    from mufold.nn.transition import PackedTransition

    layer = Transition(32, 64, key=jax.random.key(0))
    layer = eqx.tree_at(lambda m: m.fc3.weight, layer, jax.random.normal(jax.random.key(1), (32, 64)) * 0.1)
    x = jax.random.normal(jax.random.key(2), (5, 9, 32))
    u = jax.random.normal(jax.random.key(3), (5, 9, 32))
    monkeypatch.setattr(transition_mod, "fused_swiglu_supported", lambda *args: True)

    for mod in (layer, PackedTransition(layer)):
        with autocast(jnp.bfloat16):
            ref_fn = jax.value_and_grad(
                lambda a, b, m=mod: (jnp.square(y := (a + b) + m(a + b, kernel="xla")).sum(), y),
                (0, 1),
                has_aux=True,
            )
            got_fn = jax.value_and_grad(
                lambda a, b, m=mod: (jnp.square(y := m(a, kernel="auto", residual=True, update=b)).sum(), y),
                (0, 1),
                has_aux=True,
            )
            ((_, y_ref), g_ref), ((_, y_got), g_got) = ref_fn(x, u), got_fn(x, u)
        assert y_got.dtype == jnp.float32
        np.testing.assert_allclose(y_got, y_ref, rtol=3e-2, atol=3e-2)
        for gr, gg in zip(g_ref, g_got, strict=True):
            assert gg.dtype == jnp.float32
            np.testing.assert_allclose(gg, gr, rtol=5e-2, atol=5e-2)


def test_fused_swiglu_disabled_under_fast_inference_false(monkeypatch):
    from mufold.nn import swiglu as swiglu_mod
    from mufold.nn.kernels import fast_inference

    w12 = jnp.zeros((64, 32), jnp.bfloat16)
    w3 = jnp.zeros((32, 32), jnp.bfloat16)
    monkeypatch.setattr(swiglu_mod.hpf_jax, "supports_swiglu", lambda *args: True)
    assert swiglu_mod.fused_swiglu_supported(jnp.bfloat16, 32, w12, w3)
    with fast_inference(False):
        assert not swiglu_mod.fused_swiglu_supported(jnp.bfloat16, 32, w12, w3)


def test_chunked_transition_and_msa_match_unchunked_with_remainder():
    from mufold.nn.msa import OuterProductMean, PairWeightedAveraging
    from mufold.nn.transition import PackedTransition

    k = jax.random.split(jax.random.key(7), 9)
    tr = Transition(8, 16, key=k[0])
    tr = eqx.tree_at(lambda m: m.fc3.weight, tr, jax.random.normal(k[1], tr.fc3.weight.shape) * 0.1)
    x = jax.random.normal(k[2], (7, 5, 8))
    for mod in (tr, PackedTransition(tr)):
        np.testing.assert_allclose(mod(x, chunk_size=11), mod(x, chunk_size=0), rtol=1e-5, atol=1e-5)

    opm = OuterProductMean(8, 4, 6, key=k[3])
    opm = eqx.tree_at(lambda m: m.proj_o.weight, opm, jax.random.normal(k[4], opm.proj_o.weight.shape) * 0.1)
    m = jax.random.normal(k[5], (7, 5, 8))
    mask = (jax.random.uniform(k[6], (7, 5)) > 0.2).astype(jnp.float32)
    with jax.default_matmul_precision("highest"):
        ref_opm, got_opm = opm(m, mask, chunk_size=0), opm(m, mask, chunk_size=2)
    np.testing.assert_allclose(got_opm, ref_opm, rtol=1e-5, atol=1e-5)

    pwa = PairWeightedAveraging(8, 6, 4, 2, key=k[7])
    pwa = eqx.tree_at(lambda m: m.proj_o.weight, pwa, jax.random.normal(k[8], pwa.proj_o.weight.shape) * 0.1)
    z = jax.random.normal(jax.random.key(9), (5, 5, 6))
    pair_mask = jnp.ones((5, 5)).at[:, -1].set(0.0)
    with jax.default_matmul_precision("highest"):
        ref_pwa, got_pwa = pwa(m, z, pair_mask, chunk_size=0), pwa(m, z, pair_mask, chunk_size=3)
        g_ref = jax.grad(lambda a: (pwa(a, z, pair_mask, chunk_size=0) ** 2).sum())(m)
        g_got = jax.grad(lambda a: (pwa(a, z, pair_mask, chunk_size=3) ** 2).sum())(m)
    np.testing.assert_allclose(got_pwa, ref_pwa, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(g_got, g_ref, rtol=1e-5, atol=1e-5)
