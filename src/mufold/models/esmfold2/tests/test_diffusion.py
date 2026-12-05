
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert import load_weights
from mufold.models.esmfold2.catalog import CATALOG
from mufold.models.esmfold2.model.diffusion import (
    AdaptiveLayerNorm,
    AttentionPairBias,
    ConditionedTransitionBlock,
    DiffusionConditioning,
    DiffusionTransformer,
    FourierEmbedding,
    TransitionLayer,
    edm_denoised,
    edm_input,
)
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.scan import prestack
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "conditioning"
TOL = {"atol": 1e-5, "rtol": 1e-5}
CORE_REL = 5e-6
KEY = jax.random.key(0)
D_MODEL, D_COND, D_PAIR, HEADS = 64, 48, 16, 4
C_S_INPUTS, FOURIER, SIGMA_DATA = 24, 32, 16.0

pytestmark = fx_.needs(AREA)

class Core(eqx.Module):
    conditioning: DiffusionConditioning
    s_to_token: Linear
    token_transformer: DiffusionTransformer
    s_step_norm: LayerNorm
    token_norm: LayerNorm

    def __init__(
        self, c_token: int, c_z: int, c_s_inputs: int, fourier_dim: int, heads: int, blocks: int, *, key: jax.Array
    ) -> None:
        k_cond, k_s, k_transformer = jax.random.split(key, 3)
        self.conditioning = DiffusionConditioning(c_z, c_token, c_s_inputs, SIGMA_DATA, fourier_dim, key=k_cond)
        self.s_to_token = Linear(c_token, c_token, key=k_s, use_bias=False)
        self.token_transformer = DiffusionTransformer(c_token, c_z, heads, blocks, c_token, key=k_transformer)
        self.s_step_norm = LayerNorm(c_token)
        self.token_norm = LayerNorm(c_token)


def stub_encoder(r_noisy, tok_idx, atom_mask, wq, wa, n_tokens):
    q = jnp.tanh(r_noisy @ wq)
    onehot = jax.nn.one_hot(tok_idx, n_tokens) * atom_mask[:, None]
    return onehot.T @ (q @ wa) / jnp.maximum(onehot.sum(0), 1.0)[:, None], q


def stub_decoder(a, q_skip, tok_idx, atom_mask, wd, wo):
    return (jnp.take(a @ wd, tok_idx, axis=0) + q_skip) @ wo * atom_mask[:, None]


def denoise(core: Core, inp: dict, n_tokens: int) -> dict[str, jax.Array]:
    t = inp["t_hat"]
    z = core.conditioning.pair(inp["z_trunk"], inp["relative_position_encoding"])
    s = core.conditioning.single(inp["s_inputs"], t)
    r_noisy = edm_input(inp["x_noisy"], t, SIGMA_DATA)
    a, q_skip = stub_encoder(r_noisy, inp["tok_idx"], inp["atom_mask"], inp["stub_wq"], inp["stub_wa"], n_tokens)
    a = a + core.s_to_token(core.s_step_norm(s))
    a = core.token_transformer(a, s, z, inp["token_mask"])
    a = core.token_norm(a)
    r_update = stub_decoder(a, q_skip, inp["tok_idx"], inp["atom_mask"], inp["stub_wd"], inp["stub_wo"])
    x_denoised = edm_denoised(inp["x_noisy"], r_update, t, SIGMA_DATA)
    return {"x_denoised": x_denoised, "token_repr": a, "r_noisy": r_noisy, "r_update": r_update}


def run_fourier_embedding(fx, inp):
    return fx_.load(FourierEmbedding(FOURIER, key=KEY), fx)(inp["t"])


def run_transition_layer(fx, inp):
    return fx_.load(TransitionLayer(D_MODEL, 2, key=KEY), fx)(inp["x"])


def run_adaptive_layer_norm(fx, inp):
    return fx_.load(AdaptiveLayerNorm(D_MODEL, D_COND, key=KEY), fx)(inp["a"], inp["s"])


def attention(fx):
    return fx_.load(AttentionPairBias(D_MODEL, D_PAIR, HEADS, D_COND, key=KEY), fx)


def run_attention_pair_bias(fx, inp):
    return attention(fx)(inp["a"], inp["s"], inp["z"], inp["mask"])


def run_attention_pair_bias_no_mask(fx, inp):
    return attention(fx)(inp["a"], inp["s"], inp["z"])


def run_attention_pair_bias_all_masked(fx, inp):
    return attention(fx)(inp["a"], inp["s"], inp["z"], inp["mask"])


def run_conditioned_transition_block(fx, inp):
    return fx_.load(ConditionedTransitionBlock(D_MODEL, D_COND, 2, key=KEY), fx)(inp["a"], inp["s"])


def transformer(fx):
    return fx_.load(DiffusionTransformer(D_MODEL, D_PAIR, HEADS, 3, D_COND, key=KEY), fx)


def run_diffusion_transformer(fx, inp):
    return transformer(fx)(inp["a"], inp["s"], inp["z"], inp["mask"])


def conditioning(fx):
    return fx_.load(DiffusionConditioning(D_PAIR, D_COND, C_S_INPUTS, SIGMA_DATA, FOURIER, key=KEY), fx)


def run_diffusion_conditioning(fx, inp):
    cond = conditioning(fx)
    s = jax.vmap(cond.single, in_axes=(None, 0))(inp["s_inputs"], inp["t_hat"])
    return {"s": s, "z": cond.pair(inp["z_trunk"], inp["relative_position_encoding"])}


def run_diffusion_core_high_noise(fx, inp):
    core = fx_.load(Core(D_MODEL, D_PAIR, C_S_INPUTS, FOURIER, HEADS, 3, key=KEY), fx)
    return denoise(core, inp, n_tokens=inp["token_mask"].shape[0])


RUNNERS = {name.removeprefix("run_"): fn for name, fn in list(globals().items()) if name.startswith("run_")}


def compare_scaled(out, fx, rel):
    worst = 0.0
    for key, ref in fx_.expected(fx).items():
        value = np.asarray(out[key])
        assert value.shape == ref.shape, f"{key}: {value.shape} != {ref.shape}"
        scale = max(float(np.abs(ref).max()), 1e-30)
        error = float(np.abs(value - ref).max(initial=0.0))
        assert error <= rel * scale, f"{key}: worst deviation {error:.2e} exceeds {rel} * {scale:.3g}"
        worst = max(worst, error / scale)
    return worst


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_matches_torch_reference(name):
    fx = fx_.load_fixture(AREA, name)
    out = RUNNERS[name](fx, fx_.inputs(fx))
    if name.startswith("diffusion_core"):
        # Large residuals cancel, so scale error by each array's peak.
        print(f"{name}: worst deviation relative to the largest value {compare_scaled(out, fx, CORE_REL):.2e}")
    else:
        print(f"{name}: worst abs deviation {fx_.compare(out, fx, **TOL):.2e}")


def test_fully_masked_keys_attend_uniformly():
    fx = fx_.load_fixture(AREA, "attention_pair_bias_all_masked")
    inp = fx_.inputs(fx)
    block = attention(fx)
    got = block(inp["a"], inp["s"], inp["z"], inp["mask"])
    assert not np.any(np.asarray(inp["mask"]))

    n = inp["a"].shape[0]
    x = block.adaln(inp["a"], inp["s"])
    v = jnp.split(block.kv_proj(x), 2, axis=-1)[1]
    g = jax.nn.sigmoid(block.g_proj(x))
    ctx = g * jnp.broadcast_to(v.mean(axis=0), (n, D_MODEL))
    want = jax.nn.sigmoid(block.out_gate(inp["s"])) * block.out_proj(ctx)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-5, rtol=1e-5)

    unmasked = block(inp["a"], inp["s"], inp["z"])
    assert float(jnp.abs(got - unmasked).max()) > 1e-2


def test_hoisted_pair_biases_match_the_inline_bias():
    fx = fx_.load_fixture(AREA, "diffusion_transformer")
    inp = fx_.inputs(fx)
    model = transformer(fx)
    biases = model.pair_biases(inp["z"])
    assert biases.shape == (3, HEADS, inp["a"].shape[0], inp["a"].shape[0])
    inline = model(inp["a"], inp["s"], inp["z"], inp["mask"])
    hoisted = model(inp["a"], inp["s"], None, inp["mask"], pair_biases=biases)
    np.testing.assert_allclose(np.asarray(hoisted), np.asarray(inline), atol=1e-6, rtol=1e-6)
    assert float(jnp.abs(hoisted).max()) > 1e-2


def test_prestacked_transformer_matches_the_list_form():
    fx = fx_.load_fixture(AREA, "diffusion_transformer")
    inp = fx_.inputs(fx)
    model = transformer(fx)
    stacked = prestack(model, lambda t: (t.attn_blocks, t.transition_blocks))
    want = model(inp["a"], inp["s"], inp["z"], inp["mask"])
    got = stacked(inp["a"], inp["s"], inp["z"], inp["mask"])
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=0, rtol=0)
    hoisted = stacked(inp["a"], inp["s"], None, inp["mask"], pair_biases=stacked.pair_biases(inp["z"]))
    np.testing.assert_allclose(np.asarray(hoisted), np.asarray(want), atol=1e-6, rtol=1e-6)


def test_zero_noise_level_is_clamped_before_the_log():
    fx = fx_.load_fixture(AREA, "diffusion_conditioning")
    inp = fx_.inputs(fx)
    cond = conditioning(fx)
    at_zero = cond.single(inp["s_inputs"], jnp.float32(0.0))
    at_floor = cond.single(inp["s_inputs"], jnp.float32(1e-20 * SIGMA_DATA))
    np.testing.assert_allclose(np.asarray(at_zero), np.asarray(at_floor), atol=1e-6, rtol=1e-6)


@pytest.mark.slow
def test_released_token_core(weights_root):
    fx = fx_.load_fixture(AREA, "real_weights_token_core")
    inp = fx_.inputs(fx)
    checkpoint = fx_.converted(weights_root, CATALOG["esmfold2_fast"].file)
    prefix = "structure_head.diffusion_module"
    conditioning = load_weights(
        eqx.filter_eval_shape(lambda: DiffusionConditioning(256, 768, 451, SIGMA_DATA, 256, key=KEY)),
        checkpoint,
        prefix=f"{prefix}.conditioning",
    )
    transformer = load_weights(
        eqx.filter_eval_shape(lambda: DiffusionTransformer(768, 256, 16, 12, 768, key=KEY)),
        checkpoint,
        prefix=f"{prefix}.token_transformer",
    )
    s, z = conditioning(inp["t_hat"], inp["s_inputs"], inp["z_trunk"], inp["relative_position_encoding"])
    compare_scaled({"s": s, "z": z, "a": transformer(inp["a"], s, z, inp["mask"])}, fx, 2e-5)
