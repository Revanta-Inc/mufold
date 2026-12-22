"""Tests for direct MLX weight loading (single-copy mx.array leaves) across inference and autodiff."""

import equinox as eqx
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from highpairformer import jax as hpf_jax

from mufold.convert.load import is_parameter, load_weights_async, to_numpy
from mufold.nn.scan import prestack
from mufold.nn.stages import StageCache, partition_params, staged_executables

requires_mlx = pytest.mark.skipif(hpf_jax.active_backend() != "mlx", reason="requires MLX on Apple Silicon GPU")


class _TinyNet(eqx.Module):
    w1: jax.Array
    b1: jax.Array
    scale: float = eqx.field(static=True)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.scale * ((x.astype(jnp.bfloat16) @ self.w1.T).astype(jnp.float32) + self.b1)


@requires_mlx
def test_direct_mlx_weight_loading_single_copy_and_grad(tmp_path) -> None:
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("tensorferry.mlx")
    from highpairformer.jax import _mlx
    from safetensors.numpy import save_file

    rng = np.random.default_rng(123)
    w_np = rng.standard_normal((8, 6)).astype(np.float32)
    b_np = rng.standard_normal((8,)).astype(np.float32)
    x_np = rng.standard_normal((4, 6)).astype(np.float32)

    ckpt = tmp_path / "tiny.safetensors"
    save_file({"w1": w_np, "b1": b_np}, str(ckpt))

    shape = eqx.filter_eval_shape(lambda: _TinyNet(jnp.zeros((8, 6), jnp.bfloat16), jnp.zeros((8,), jnp.float32), 0.5))
    pending = load_weights_async(shape, ckpt)
    assert isinstance(pending.shape.w1, jax.ShapeDtypeStruct)
    model = pending.result()

    assert isinstance(model.w1, mx.array)
    assert isinstance(model.b1, mx.array)
    assert model.w1.dtype == mx.bfloat16
    assert model.b1.dtype == mx.float32
    assert is_parameter(model.w1)
    np.testing.assert_array_equal(to_numpy(model.w1), w_np.astype(ml_dtypes.bfloat16))
    np.testing.assert_array_equal(to_numpy(model.b1), b_np)

    # Staged execution shares one compiled executable between pending.shape and loaded mx.array weights,
    # and does not duplicate weights in _ARRAY_CACHE.
    _mlx._ARRAY_CACHE.clear()
    cache = StageCache()
    x_jax = jnp.asarray(x_np)
    params, _ = partition_params(model)
    assert isinstance(params.w1, mx.array)

    def get_stage(target):
        return staged_executables(
            cache,
            target,
            (x_jax,),
            {},
            bind=lambda static, _: (lambda p, inp: eqx.combine(p, static)(inp),),
            options=(None,),
            plan=lambda p, arrs: (lambda _: (p, arrs[0]),),
        )[0]

    stage_from_shape = get_stage(pending.shape)
    stage = get_stage(model)
    assert stage is stage_from_shape
    assert len(cache) == 1
    out_mx = stage(params, x_jax)
    assert id(model.w1) not in _mlx._ARRAY_CACHE
    assert id(model.b1) not in _mlx._ARRAY_CACHE

    ref_model = _TinyNet(jnp.asarray(w_np, jnp.bfloat16), jnp.asarray(b_np), 0.5)
    out_ref = ref_model(x_jax)
    np.testing.assert_allclose(np.asarray(out_mx), np.asarray(out_ref), atol=1e-5, rtol=1e-5)

    # jax.value_and_grad inside hpf_jax.filter_jit works directly against mx.array weights.
    @hpf_jax.filter_jit
    def loss_and_grad(m: _TinyNet, inp: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.value_and_grad(lambda z: jnp.mean(m(z) ** 2))(inp)

    val_mx, grad_mx = loss_and_grad(model, x_jax)
    val_ref, grad_ref = eqx.filter_jit(lambda m, inp: jax.value_and_grad(lambda z: jnp.mean(m(z) ** 2))(inp))(
        ref_model, x_jax
    )
    np.testing.assert_allclose(np.asarray(val_mx), np.asarray(val_ref), atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(np.asarray(grad_mx), np.asarray(grad_ref), atol=1e-3, rtol=1e-3)


@requires_mlx
def test_prestacking_mlx_blocks_keeps_them_on_mlx() -> None:
    mx = pytest.importorskip("mlx.core")
    rng = np.random.default_rng(0)
    blocks = [_TinyNet(rng.normal(size=(8, n)).astype(np.float32), np.ones(8, np.float32), 0.5) for n in (6, 6, 4)]
    expected = prestack(blocks, lambda b: (b,))
    actual = prestack(jax.tree.map(mx.array, blocks), lambda b: (b,))
    assert [len(group) for group in actual.groups] == [2, 1]
    assert all(isinstance(leaf, mx.array) for leaf in jax.tree.leaves(actual))
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(to_numpy(got), want)
