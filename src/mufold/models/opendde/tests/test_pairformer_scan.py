import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors.numpy import save_file

import mufold.models.opendde.model.opendde as opendde_module
from mufold.convert.load import tree_keys
from mufold.models.opendde.config import StageConfig
from mufold.models.opendde.inference import load_model, prepare
from mufold.models.opendde.model.opendde import OpenDDE
from mufold.models.opendde.tests._tiny import tiny_model
from mufold.nn.alphafold3.pairformer import PairformerStack
from mufold.nn.precision import autocast
from mufold.nn.recycling import EmbeddedInputs
from mufold.nn.scan import Stacked
from mufold.tests._fixtures import highest_precision as highest_precision

XLA = {"trimul_kernel": "xla", "triattn_kernel": "xla"}
NO_BLOCKS = StageConfig(0, 2)


def _looped_stack(stack, s, z, pair_mask=None, *, remat=False, prepared_groups=None, **kwargs):
    del remat, prepared_groups
    if s is not None:
        s = s.astype(jnp.float32)
    for block in stack.blocks:
        s, z = block(s, z, pair_mask, **kwargs)
    return s, z


def _looped_recycle(step, carry, steps, xs=None, *, stop_gradient=False):
    for i in range(steps):
        carry = jax.lax.stop_gradient(carry) if stop_gradient else carry
        carry = step(carry, None if xs is None else jax.tree.map(lambda a, i=i: a[i], xs))
    return carry


def _close(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, b in zip(
        jax.tree.leaves(eqx.filter(actual, eqx.is_array)),
        jax.tree.leaves(eqx.filter(expected, eqx.is_array)),
        strict=True,
    ):
        assert a.dtype == b.dtype
        np.testing.assert_allclose(np.asarray(a, np.float32), np.asarray(b, np.float32), rtol=5e-5, atol=5e-6)


@pytest.fixture(scope="module")
def trunk():
    return tiny_model(
        seed=123,
        n_cycle=3,
        refiner_n_blocks=0,
        confidence_n_blocks=0,
        atom_encoder=NO_BLOCKS,
        atom_decoder=NO_BLOCKS,
        diffusion_transformer=NO_BLOCKS,
        n_queries=2,
        n_keys=2,
    )


@pytest.mark.parametrize("n_blocks", [0, 2])
def test_load_prestacked_pairformers_from_checkpoint(tmp_path, n_blocks):
    model = tiny_model(
        n_blocks=n_blocks,
        template_n_blocks=n_blocks,
        refiner_n_blocks=n_blocks,
        confidence_n_blocks=n_blocks,
    )
    checkpoint = tmp_path / "model.safetensors"
    save_file({k: np.asarray(v) for k, v in tree_keys(model)}, checkpoint)
    pending = load_model(checkpoint, config=model.config, precision="fp32")
    loaded = pending.result()
    _close(loaded, prepare(model))
    _close(load_model(checkpoint, config=model.config, precision="fp32", stacked=False).result(), model)
    _close(prepare(loaded), loaded)
    assert eqx.tree_equal(pending.shape, eqx.filter_eval_shape(lambda: loaded))
    for module in (
        loaded.pairformer_stack,
        loaded.template_embedder.pairformer_stack,
        loaded.structural_token_refiner,
        loaded.confidence_head.pairformer_stack,
    ):
        assert module.n_blocks == n_blocks
        assert isinstance(module.blocks, Stacked) == bool(n_blocks)


def _stub_trunk_inputs(monkeypatch, with_features: bool, stream_dtype=jnp.float32):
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
    return batch, features


@pytest.mark.parametrize("with_features", [False, True])
def test_real_trunk_forward_and_gradients(monkeypatch, trunk, with_features):
    batch, features = _stub_trunk_inputs(monkeypatch, with_features)

    def evaluate():
        def loss(args):
            m, b, f = args
            out = m.embed_trunk(b, 2, **f, **XLA)
            return jnp.mean(out.s**2) + jnp.mean(out.z**2), out

        return eqx.filter_jit(eqx.filter_value_and_grad(loss, has_aux=True))((trunk, batch, features))

    actual = evaluate()
    monkeypatch.setattr(PairformerStack, "__call__", _looped_stack)
    monkeypatch.setattr(opendde_module, "recycle", _looped_recycle)
    _close(actual, evaluate())
    assert float(jnp.linalg.norm(actual[1][0].linear_no_bias_z_cycle.weight)) > 0


@pytest.mark.parametrize("with_features", [False, True])
def test_bf16_trunk_recycling_and_checkpointed_gradients(monkeypatch, trunk, with_features):
    batch, features = _stub_trunk_inputs(monkeypatch, with_features, jnp.float32)

    def objective(b, model, remat, z_dtype):
        with autocast(jnp.bfloat16):
            out = model.embed_trunk(b, 2, n_cycle=2, remat=remat, **features, **XLA)
        assert out.s.dtype == jnp.float32
        assert out.z.dtype == z_dtype
        return jnp.mean(out.s**2) + jnp.mean(out.z.astype(jnp.float32) ** 2)

    assert "bf16[" in str(jax.make_jaxpr(lambda b: objective(b, trunk, False, jnp.float32))(batch))
    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "0")
    evaluate = eqx.filter_jit(eqx.filter_value_and_grad(lambda b, m, r: objective(b, m, r, jnp.bfloat16)))
    plain, remat = evaluate(batch, trunk, False), evaluate(batch, trunk, True)
    for a, b in zip(jax.tree.leaves(plain), jax.tree.leaves(remat), strict=True):
        assert jnp.isfinite(a).all()
        assert jnp.isfinite(b).all()
        np.testing.assert_allclose(np.asarray(a, np.float32), np.asarray(b, np.float32), atol=2e-4, rtol=0.02)
    assert jnp.linalg.norm(remat[1]["s"]) > 0
