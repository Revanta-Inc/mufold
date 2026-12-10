import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors.numpy import save_file

from mufold.convert.load import tree_keys
from mufold.models.opendde.config import ModelConfig, StageConfig
from mufold.models.opendde.inference import load_model, prepare
from mufold.models.opendde.model.opendde import OpenDDE
from mufold.nn.alphafold3.pairformer import PairformerStack
from mufold.nn.recycling import EmbeddedInputs
from mufold.nn.scan import Stacked, prestack

XLA = {"trimul_kernel": "xla", "triattn_kernel": "xla"}


def looped_stack(stack, s, z, pair_mask=None, *, remat=False, prepared_groups=None, **kwargs):
    del prepared_groups
    for block in stack.blocks:
        s, z = block(s, z, pair_mask, **kwargs)
    return s, z


def looped_recycle(step, carry, steps, xs=None, *, stop_gradient=False):
    for i in range(steps):
        carry = jax.lax.stop_gradient(carry) if stop_gradient else carry
        carry = step(carry, None if xs is None else jax.tree.map(lambda a, i=i: a[i], xs))
    return carry


def looped_transformer(module, a, s, z, **kwargs):
    for block in module.blocks:
        a = block(a, s, z, **kwargs)
    return a


def randomize(shape, dtype=jnp.float32):
    rng = np.random.default_rng(123)
    return jax.tree.map(
        lambda a: jnp.asarray(rng.normal(0, 0.1, a.shape), dtype) if isinstance(a, jax.ShapeDtypeStruct) else a,
        shape,
    )


def stack(n_blocks=3, c_s=32, dtype=jnp.float32):
    shape = eqx.filter_eval_shape(
        PairformerStack,
        key=jax.random.key(0),
        n_blocks=n_blocks,
        c_s=c_s,
        c_z=32,
        n_heads=4,
        hidden_scale_up=True,
    )
    return randomize(shape, dtype)


def close(actual, expected, dtype=jnp.float32):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    rtol, atol = (3e-2, 4e-3) if dtype == jnp.bfloat16 else (5e-5, 5e-6)
    for a, b in zip(
        jax.tree.leaves(eqx.filter(actual, eqx.is_array)),
        jax.tree.leaves(eqx.filter(expected, eqx.is_array)),
        strict=True,
    ):
        assert a.dtype == b.dtype
        np.testing.assert_allclose(np.asarray(a, np.float32), np.asarray(b, np.float32), rtol=rtol, atol=atol)


@pytest.mark.parametrize("c_s", [0, 32])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("stacked", [False, True])
def test_stack_forward_masks_bias_and_checkpoint_layout(c_s, dtype, stacked):
    model = stack(c_s=c_s, dtype=dtype)
    keys_before = [(k, v.shape) for k, v in tree_keys(model)]
    z = jax.random.normal(jax.random.key(2), (3, 3, 32)).astype(dtype)
    s = None if not c_s else z[0]
    mask = jnp.ones((3, 3), dtype).at[0].set(0)
    bias = jnp.eye(3, dtype=dtype) * -4

    def evaluate(call):
        return jax.jit(lambda m, s, z: call(m, s, z, mask, extra_attn_bias=bias, **XLA))(model, s, z)

    expected = evaluate(looped_stack)
    if stacked:
        model = prestack(model, lambda m: (m.blocks,))
    close(evaluate(lambda m, *args, **kw: m(*args, **kw)), expected, dtype)
    if not stacked:
        assert [(k, v.shape) for k, v in tree_keys(model)] == keys_before


@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("remat", [False, True])
def test_stack_reverse_mode_reaches_every_block_and_inputs(stacked, remat):
    model = stack()
    s = jnp.linspace(-1, 1, 2 * 32).reshape(2, 32)
    z = jnp.linspace(-2, 2, 2 * 2 * 32).reshape(2, 2, 32)

    def evaluate(call):
        def loss(m, s, z):
            out = call(m, s, z, **XLA)
            return sum(jnp.mean(a**2) for a in out)

        return jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2)))(model, s, z)

    expected = evaluate(looped_stack)
    for block in expected[1][0].blocks:
        assert float(jnp.linalg.norm(block.pair_transition.linear_no_bias.weight)) > 0
    if stacked:
        model = prestack(model, lambda m: (m.blocks,))
        value, (grad_model, grad_s, grad_z) = expected
        expected = value, (prestack(grad_model, lambda m: (m.blocks,)), grad_s, grad_z)
    actual = evaluate(lambda m, *args, **kw: m(*args, remat=remat, **kw))
    close(actual, expected)


def test_production_width_forward():
    model = randomize(
        eqx.filter_eval_shape(
            PairformerStack,
            key=jax.random.key(0),
            n_blocks=2,
            c_s=384,
            c_z=384,
            hidden_scale_up=True,
        )
    )
    s = jnp.linspace(-1, 1, 2 * 384).reshape(2, 384)
    z = jnp.linspace(-1, 1, 4 * 384).reshape(2, 2, 384)
    expected = jax.jit(lambda m, s, z: looped_stack(m, s, z, **XLA))(model, s, z)
    actual = jax.jit(lambda m, s, z: m(s, z, **XLA))(model, s, z)
    close(actual, expected)
    from mufold.nn.precision import autocast

    with autocast(jnp.bfloat16):
        _, z_fp32 = jax.jit(lambda m, s, z: m(s, z, **XLA))(model, s, z)
        _, z_bf16 = jax.jit(lambda m, s, z: m(s, z, **XLA))(model, s.astype(jnp.bfloat16), z.astype(jnp.bfloat16))
    assert z_fp32.dtype == jnp.float32
    assert z_bf16.dtype == jnp.bfloat16


def test_parameter_dtype_mismatch_is_explicit():
    model = stack(n_blocks=2)
    block = jax.tree.map(lambda a: a.astype(jnp.bfloat16), model.blocks[1])
    model = eqx.tree_at(lambda m: m.blocks[1], model, block)
    with pytest.raises(ValueError, match="matching parameter dtypes"):
        model(jnp.ones((2, 32)), jnp.ones((2, 2, 32)), **XLA)


@pytest.mark.parametrize("n_blocks", [0, 1, 3])
@pytest.mark.parametrize("stacked", [False, True])
def test_stack_is_one_scan_and_empty_is_identity(n_blocks, stacked):
    model = stack(n_blocks=n_blocks)
    if stacked:
        model = prestack(model, lambda m: (m.blocks,))
    s, z = jnp.ones((2, 32)), jnp.ones((2, 2, 32))
    jaxpr = jax.make_jaxpr(lambda m, s, z: m(s, z, **XLA))(model, s, z)
    assert sum(e.primitive.name == "scan" for e in jaxpr.jaxpr.eqns) == int(n_blocks > 0)
    if stacked:
        restacked = (e.primitive.name == "concatenate" and e.params["dimension"] == 0 for e in jaxpr.jaxpr.eqns)
        assert not any(restacked)
    if not n_blocks:
        close(jax.jit(lambda m, s, z: m(s, z, **XLA))(model, s, z), (s, z))


@pytest.fixture(scope="module")
def trunk():
    config = ModelConfig(
        c_s=32,
        c_z=32,
        c_s_inputs=73,
        c_atom=8,
        c_atompair=4,
        c_token=8,
        n_blocks=2,
        n_heads=4,
        n_cycle=3,
        c_m=8,
        msa_n_blocks=1,
        template_c=32,
        template_n_blocks=1,
        refiner_n_blocks=0,
        confidence_n_blocks=0,
        diffusion_c_token=32,
        c_z_pair_diffusion=8,
        atom_encoder=StageConfig(0, 2),
        atom_decoder=StageConfig(0, 2),
        diffusion_transformer=StageConfig(0, 4),
        n_queries=2,
        n_keys=2,
    )
    return randomize(eqx.filter_eval_shape(OpenDDE, config, key=jax.random.key(0)))


@pytest.mark.parametrize("n_blocks", [0, 2])
def test_load_prestacked_pairformers_from_checkpoint(tmp_path, trunk, n_blocks):
    from dataclasses import replace

    config = replace(
        trunk.config,
        n_blocks=n_blocks,
        template_n_blocks=n_blocks,
        refiner_n_blocks=n_blocks,
        confidence_n_blocks=n_blocks,
    )
    model = randomize(eqx.filter_eval_shape(OpenDDE, config, key=jax.random.key(0)))
    checkpoint = tmp_path / "model.safetensors"
    save_file({k: np.asarray(v) for k, v in tree_keys(model)}, checkpoint)
    pending = load_model(checkpoint, config=config)
    loaded = pending.result()
    expected = prepare(model)
    close(loaded, expected)
    close(load_model(checkpoint, config=config, stacked=False).result(), model)
    close(prepare(loaded), loaded)
    assert eqx.tree_equal(pending.shape, eqx.filter_eval_shape(lambda: loaded))
    for module in (
        loaded.pairformer_stack,
        loaded.template_embedder.pairformer_stack,
        loaded.structural_token_refiner,
        loaded.confidence_head.pairformer_stack,
    ):
        assert module.n_blocks == n_blocks
        assert isinstance(module.blocks, Stacked) == bool(n_blocks)


@pytest.mark.parametrize("with_features", [False, True])
def test_real_trunk_forward_and_gradients(monkeypatch, trunk, with_features):
    monkeypatch.setattr(
        OpenDDE,
        "embed_inputs",
        lambda self, b, n: EmbeddedInputs(s_inputs=b["s_inputs"], s_init=b["s"], z_init=b["z"]),
    )
    batch = {
        "s_inputs": jnp.linspace(-1, 1, 2 * 73).reshape(2, 73),
        "s": jnp.linspace(-1, 1, 2 * 32).reshape(2, 32),
        "z": jnp.linspace(-1, 1, 4 * 32).reshape(2, 2, 32),
    }
    features = (
        {
            "template_features": jnp.linspace(-1, 1, 4 * 108).reshape(1, 2, 2, 108),
            "msa": {
                "msa": jnp.ones((2, 2, 32)) / 32,
                "has_deletion": jnp.zeros((2, 2, 1)),
                "deletion_value": jnp.zeros((2, 2, 1)),
            },
        }
        if with_features
        else {}
    )

    def evaluate():
        def loss(args):
            m, b, f = args
            out = m.embed_trunk(b, 2, **f, **XLA)
            value = jnp.mean(out.s**2) + jnp.mean(out.z**2)
            return value, out

        return eqx.filter_jit(eqx.filter_value_and_grad(loss, has_aux=True))((trunk, batch, features))

    actual = evaluate()
    import mufold.models.opendde.model.opendde as opendde_module

    monkeypatch.setattr(PairformerStack, "__call__", looped_stack)
    monkeypatch.setattr(opendde_module, "recycle", looped_recycle)
    expected = evaluate()
    close(actual, expected)
    assert float(jnp.linalg.norm(actual[1][0].linear_no_bias_z_cycle.weight)) > 0


@pytest.mark.parametrize("with_features", [False, True])
@pytest.mark.parametrize("fp32_residuals", [False, True])
def test_bf16_trunk_recycling_and_checkpointed_gradients(monkeypatch, trunk, with_features, fp32_residuals):
    from mufold.nn.precision import autocast

    stream_dtype = jnp.float32 if fp32_residuals else jnp.bfloat16
    monkeypatch.setattr(
        OpenDDE,
        "embed_inputs",
        lambda self, b, n: EmbeddedInputs(s_inputs=b["s_inputs"], s_init=b["s"], z_init=b["z"]),
    )
    batch = {
        "s_inputs": jnp.linspace(-1, 1, 2 * 73).reshape(2, 73),
        "s": jnp.linspace(-1, 1, 2 * 32).reshape(2, 32).astype(stream_dtype),
        "z": jnp.linspace(-1, 1, 4 * 32).reshape(2, 2, 32).astype(stream_dtype),
    }
    features = (
        {
            "template_features": jnp.linspace(-1, 1, 4 * 108).reshape(1, 2, 2, 108),
            "msa": {
                "msa": jnp.ones((2, 2, 32)) / 32,
                "has_deletion": jnp.zeros((2, 2, 1)),
                "deletion_value": jnp.zeros((2, 2, 1)),
            },
        }
        if with_features
        else {}
    )

    def objective(b, model, remat):
        with autocast(jnp.bfloat16):
            out = model.embed_trunk(b, 2, n_cycle=2, remat=remat, fp32_residuals=fp32_residuals, **features, **XLA)
        assert out.s.dtype == out.z.dtype == stream_dtype
        return jnp.mean(out.s.astype(jnp.float32) ** 2) + jnp.mean(out.z.astype(jnp.float32) ** 2)

    assert "bf16[" in str(jax.make_jaxpr(lambda b: objective(b, trunk, False))(batch))
    evaluate = eqx.filter_jit(eqx.filter_value_and_grad(objective))
    plain, remat = evaluate(batch, trunk, False), evaluate(batch, trunk, True)
    for a, b in zip(jax.tree.leaves(plain), jax.tree.leaves(remat), strict=True):
        assert jnp.isfinite(a).all()
        assert jnp.isfinite(b).all()
        np.testing.assert_allclose(np.asarray(a, np.float32), np.asarray(b, np.float32), atol=2e-4, rtol=0.02)
    assert jnp.linalg.norm(remat[1]["s"]) > 0


@pytest.mark.parametrize("n_blocks", [1, 3])
def test_scanned_diffusion_transformer_matches_loop(n_blocks):
    from mufold.nn.alphafold3.transformer import DiffusionTransformer

    # Randomize zero output projections to avoid identity blocks.
    model = randomize(eqx.filter_eval_shape(DiffusionTransformer, 16, 12, 8, n_blocks, 4, key=jax.random.key(0)))
    a = jax.random.normal(jax.random.key(1), (2, 6, 16))
    s = jax.random.normal(jax.random.key(2), (6, 12))
    z = jax.random.normal(jax.random.key(3), (6, 6, 8))
    bias = jax.random.normal(jax.random.key(4), (6, 6))

    actual = jax.jit(lambda m: m(a, s, z, extra_attn_bias=bias))(model)
    expected = jax.jit(lambda m: looped_transformer(m, a, s, z, extra_attn_bias=bias))(model)
    close(actual, expected)


def test_scanned_atom_transformer_matches_loop():
    from mufold.nn.alphafold3.transformer import AtomTransformer

    model = randomize(
        eqx.filter_eval_shape(
            AtomTransformer,
            key=jax.random.key(0),
            c_atom=8,
            c_atompair=4,
            n_blocks=3,
            n_heads=2,
            n_queries=4,
            n_keys=8,
        )
    )
    n_atom = 12
    q = jax.random.normal(jax.random.key(1), (n_atom, 8))
    c = jax.random.normal(jax.random.key(2), (n_atom, 8))
    p = jax.random.normal(jax.random.key(3), (n_atom // 4, 4, 8, 4))

    actual = jax.jit(lambda m: m(q, c, p))(model)
    expected = jax.jit(
        lambda m: looped_transformer(m.diffusion_transformer, q, c, p, n_queries=m.n_queries, n_keys=m.n_keys)
    )(model)
    close(actual, expected)
    jaxpr = jax.make_jaxpr(lambda m: m(q, c, p))(model)
    assert any(e.primitive.name == "scan" for e in jaxpr.jaxpr.eqns)
