import jax
import jax.numpy as jnp
import pytest

from mufold.nn.alphafold3.transformer import (
    AtomTransformer,
    AttentionPairBias,
    DiffusionTransformer,
)


def randomize(module, key, scale=0.2):
    leaves, treedef = jax.tree.flatten(module)
    keys = jax.random.split(key, len(leaves))
    return jax.tree.unflatten(
        treedef,
        [
            jax.random.normal(k, leaf.shape, leaf.dtype) * scale if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf
            for k, leaf in zip(keys, leaves, strict=True)
        ],
    )


def test_atom_transformer_rejects_mismatched_blocking():
    atom = AtomTransformer(key=jax.random.key(0), c_atom=8, c_atompair=6, n_queries=4, n_keys=8)
    q = jax.random.normal(jax.random.key(1), (8, 8))
    p = jax.random.normal(jax.random.key(2), (2, 4, 16, 6))
    with pytest.raises(ValueError, match="blocked as"):
        atom(q, q, p)


def test_local_path_rejects_extra_attn_bias():
    block = AttentionPairBias(c_a=8, c_s=4, c_z=6, n_heads=2, key=jax.random.key(0))
    a = jax.random.normal(jax.random.key(1), (8, 8))
    s = jax.random.normal(jax.random.key(2), (8, 4))
    p = jax.random.normal(jax.random.key(3), (2, 4, 8, 6))
    with pytest.raises(ValueError, match="extra_attn_bias"):
        block(a, s, p, n_queries=4, n_keys=8, extra_attn_bias=jnp.zeros((8, 8)))


def test_af3_diffusion_transformer_vmap_over_scan_with_multi_sample_bias():
    from mufold.nn.alphafold3.transformer import Prepared
    from mufold.nn.kernels import cuda_dt
    from mufold.nn.precision import autocast

    stack = randomize(
        DiffusionTransformer(768, 384, 128, n_blocks=1, n_heads=16, key=jax.random.key(0)),
        jax.random.key(1),
        scale=0.05,
    )
    b_outer, s_samples, n_tok = 2, 3, 16
    k = jax.random.split(jax.random.key(11), 3)
    a = jax.random.normal(k[0], (b_outer, s_samples, n_tok, 768), jnp.bfloat16)
    s_cond = jax.random.normal(k[1], (b_outer, 1, n_tok, 384), jnp.bfloat16)
    z = jax.random.normal(k[2], (b_outer, n_tok, n_tok, 128), jnp.bfloat16)

    with jax.default_matmul_precision(None), autocast(jnp.bfloat16):
        check_prep = stack.prepare(z=z[0])
        if cuda_dt() is not None:
            assert check_prep.dt_bundle is not None

        def run_one(a_i, s_i, z_i):
            prep = stack.prepare(z=z_i)

            def step(carry, _):
                return stack(carry, s_i, z_i, prepared=prep), None

            out, _ = jax.lax.scan(step, a_i, None, length=2)
            return out

        def run_ref(a_i, s_i, z_i):
            prep = stack.prepare(z=z_i)
            prep_ref = Prepared(prep.bias, prep.condition, None)

            def step(carry, _):
                return stack(carry, s_i, z_i, prepared=prep_ref), None

            out, _ = jax.lax.scan(step, a_i, None, length=2)
            return out

        got = jax.jit(jax.vmap(run_one))(a, s_cond, z)
        ref = jnp.stack([jax.jit(run_ref)(a[i], s_cond[i], z[i]) for i in range(b_outer)])
    assert got.shape == (b_outer, s_samples, n_tok, 768)
    assert jnp.isfinite(got).all()
    rel = float(jnp.linalg.norm(got.astype(jnp.float32) - ref.astype(jnp.float32))) / max(
        float(jnp.linalg.norm(ref.astype(jnp.float32))), 1e-8
    )
    assert rel < 0.05
