from typing import Any

import jax
import jax.numpy as jnp
import pytest

from mufold.nn.alphafold3.pairformer import PairformerBlock, PairformerStack, _plan_pair_block
from mufold.nn.kernels import cuda_infer
from mufold.nn.precision import autocast

KERNELS: dict[str, Any] = {"trimul_kernel": "xla", "triattn_kernel": "xla"}


@pytest.fixture
def small_block():
    return PairformerBlock(
        key=jax.random.key(0),
        n_heads=2,
        c_z=8,
        c_s=8,
        c_hidden_mul=8,
        c_hidden_pair_att=4,
        no_heads_pair=2,
    )


def test_block_requires_s_when_configured_with_it(small_block):
    z = jax.random.normal(jax.random.key(1), (4, 4, 8))
    with pytest.raises(ValueError, match="c_s > 0"):
        small_block(None, z, **KERNELS)


def randomize(module, key, scale: float = 0.2):
    leaves, treedef = jax.tree.flatten(module)
    keys = jax.random.split(key, len(leaves))
    return jax.tree.unflatten(
        treedef,
        [
            jax.random.normal(k, leaf.shape, leaf.dtype) * scale if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf
            for k, leaf in zip(keys, leaves, strict=True)
        ],
    )


def test_wide_pairformer_hybrid_cuda_matches_xla():
    if cuda_infer("auto") is None:
        pytest.skip("requires CUDA GPU with built highpairformer inference kernels")
    stack = randomize(
        PairformerStack(key=jax.random.key(0), n_blocks=2, c_z=384, c_s=0, hidden_scale_up=True),
        jax.random.key(2),
        scale=0.05,
    )
    z = jax.random.normal(jax.random.key(1), (32, 32, 384), jnp.bfloat16)
    mask = jnp.ones((32, 32), jnp.bfloat16)
    with autocast(jnp.bfloat16):
        plan = _plan_pair_block(stack.blocks[0], z, "auto", "auto")
        assert plan is not None
        assert plan.use_trimul
        _, got = jax.jit(lambda m, z_, mask_: m(None, z_, mask_, trimul_kernel="auto", triattn_kernel="auto"))(
            stack, z, mask
        )
        _, want = jax.jit(lambda m, z_, mask_: m(None, z_, mask_, trimul_kernel="xla", triattn_kernel="xla"))(
            stack, z, mask
        )
    rel = float(jnp.linalg.norm(got.astype(jnp.float32) - want.astype(jnp.float32))) / max(
        float(jnp.linalg.norm(want.astype(jnp.float32))), 1e-8
    )
    assert jnp.isfinite(got).all()
    assert rel < 0.08
