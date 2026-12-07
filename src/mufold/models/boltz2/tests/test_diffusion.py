import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.boltz2.config import ScoreModelConfig
from mufold.models.boltz2.model.diffusion import (
    AtomDiffusion,
    score_model_blocks,
    single_conditioning_static,
    single_conditioning_step,
)
from mufold.models.boltz2.model.diffusion_conditioning import (
    DiffusionConditioning,
    DiffusionConditioningOutput,
)
from mufold.models.boltz2.tests import _fixtures as fx_
from mufold.models.boltz2.tests.test_encoders import (
    DEC_DEPTH,
    DEC_HEADS,
    DIMS,
    ENC_DEPTH,
    ENC_HEADS,
    TOK_DEPTH,
    TOK_HEADS,
    TOKEN_S,
    feats_of,
    load,
)
from mufold.nn.conditioning import SingleConditioning
from mufold.nn.scan import Stacked, prestack
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "diffusion"
TOL = {"atol": 5e-5, "rtol": 1e-5}
KEY = jax.random.key(0)
SCORE = ScoreModelConfig(
    dim_fourier=16,
    atom_encoder_depth=ENC_DEPTH,
    atom_encoder_heads=ENC_HEADS,
    token_transformer_depth=TOK_DEPTH,
    token_transformer_heads=TOK_HEADS,
    atom_decoder_depth=DEC_DEPTH,
    atom_decoder_heads=DEC_HEADS,
)


def conditioning_of(fx: dict[str, np.ndarray]) -> DiffusionConditioningOutput:
    return DiffusionConditioningOutput(
        **{f: jnp.asarray(fx[f"in.cond.{f}"]) for f in DiffusionConditioningOutput._fields}
    )


def score_model_and_context(fx: dict[str, np.ndarray], **kwargs):
    model = load(AtomDiffusion(DIMS, SCORE, key=KEY), fx)
    inp = fx_.inputs(fx)
    ctx = eqx.filter_jit(model.context)(feats_of(fx), inp["s_inputs"], inp["s_trunk"], conditioning_of(fx), **kwargs)
    return model, ctx, inp


def run_diffusion_conditioning(fx, inp):
    module = load(DiffusionConditioning(DIMS, SCORE, key=KEY), fx)
    return eqx.filter_jit(module)(inp["s_trunk"], inp["z_trunk"], inp["relpos"], feats_of(fx))._asdict()


def run_single_conditioning(fx, inp):
    module = SingleConditioning(TOKEN_S, TOKEN_S, 16, 2, key=KEY)
    return eqx.filter_jit(load(module, fx))(inp["times"], inp["s_trunk"], inp["s_inputs"])


def run_score_model(fx, inp):
    model, ctx, inp = score_model_and_context(fx)
    denoise = eqx.filter_jit(model.denoise)
    return {f"denoised{j}": denoise(ctx, inp[f"noisy{j}"], jnp.full((2,), inp[f"sigma{j}"])) for j in range(2)}


RUNNERS = {
    "diffusion_conditioning": run_diffusion_conditioning,
    "single_conditioning": run_single_conditioning,
    "score_model": run_score_model,
}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_module_parity(name: str) -> None:
    fx = fx_.load_fixture(AREA, name)
    out = RUNNERS[name](fx, fx_.inputs(fx))
    worst = fx_.compare(out, fx, **TOL)
    print(f"{name}: worst |d| = {worst:.2e}")


def test_single_conditioning_split_matches_module() -> None:
    fx = fx_.load_fixture(AREA, "single_conditioning")
    inp = fx_.inputs(fx)
    module = load(SingleConditioning(TOKEN_S, TOKEN_S, 16, 2, key=KEY), fx)
    whole = module(inp["times"], inp["s_trunk"], inp["s_inputs"])
    static = single_conditioning_static(module, inp["s_trunk"], inp["s_inputs"])
    split = single_conditioning_step(module, inp["times"], static)
    np.testing.assert_array_equal(np.asarray(split), np.asarray(whole))


def test_hoisted_conditions_match_per_step() -> None:
    fx = fx_.load_fixture(AREA, "score_model")
    model, hoisted, inp = score_model_and_context(fx)
    _, plain, _ = score_model_and_context(fx, hoist_conditions=False)
    sigma = jnp.full((2,), inp["sigma1"])
    a = eqx.filter_jit(model.denoise)(hoisted, inp["noisy1"], sigma)
    b = eqx.filter_jit(model.denoise)(plain, inp["noisy1"], sigma)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-5, rtol=1e-6)


def test_shared_noise_level_matches_per_sample() -> None:
    fx = fx_.load_fixture(AREA, "score_model")
    model, ctx, inp = score_model_and_context(fx)
    per_sample = eqx.filter_jit(model.denoise)(ctx, inp["noisy0"], jnp.full((2,), inp["sigma0"]))
    shared = eqx.filter_jit(model.denoise)(ctx, inp["noisy0"], jnp.full((1,), inp["sigma0"]))
    np.testing.assert_allclose(np.asarray(shared), np.asarray(per_sample), atol=1e-5, rtol=1e-6)


def test_prestacked_score_model_matches() -> None:
    fx = fx_.load_fixture(AREA, "score_model")
    model, ctx, inp = score_model_and_context(fx)
    stacked = prestack(model, score_model_blocks)
    assert all(isinstance(blocks, Stacked) for blocks in score_model_blocks(stacked))
    stacked_ctx = stacked.context(feats_of(fx), inp["s_inputs"], inp["s_trunk"], conditioning_of(fx))
    sigma = jnp.full((2,), inp["sigma1"])
    a = eqx.filter_jit(model.denoise)(ctx, inp["noisy1"], sigma)
    b = eqx.filter_jit(stacked.denoise)(stacked_ctx, inp["noisy1"], sigma)
    np.testing.assert_allclose(np.asarray(b), np.asarray(a), atol=1e-6, rtol=1e-6)


def test_prestacked_diffusion_conditioning_matches() -> None:
    fx = fx_.load_fixture(AREA, "diffusion_conditioning")
    inp = fx_.inputs(fx)
    module = load(DiffusionConditioning(DIMS, SCORE, key=KEY), fx)
    stacked = prestack(
        module,
        lambda m: (m.atom_enc_proj_z, m.atom_dec_proj_z, m.token_trans_proj_z),
    )
    assert isinstance(stacked.atom_enc_proj_z, Stacked)
    assert isinstance(stacked.atom_dec_proj_z, Stacked)
    assert isinstance(stacked.token_trans_proj_z, Stacked)
    ref = eqx.filter_jit(module)(inp["s_trunk"], inp["z_trunk"], inp["relpos"], feats_of(fx))
    got = eqx.filter_jit(stacked)(inp["s_trunk"], inp["z_trunk"], inp["relpos"], feats_of(fx))
    for field in DiffusionConditioningOutput._fields:
        np.testing.assert_allclose(
            np.asarray(getattr(got, field)), np.asarray(getattr(ref, field)), atol=1e-6, rtol=1e-6
        )

    from mufold.models.boltz2.model.diffusion_conditioning import _heads, _project

    x = inp["z_trunk"]
    assert _project([], x).shape == (*x.shape[:-1], 0)
    one = _heads(x.shape[-1], 2, 1, KEY)
    one_stacked = prestack(one, lambda h: (h,))
    np.testing.assert_allclose(np.asarray(_project(one_stacked, x)), np.asarray(_project(one, x)), atol=1e-6)
    g_ref = jax.grad(lambda z: jnp.sum(_project(module.token_trans_proj_z, z)))(x)
    g_got = jax.grad(lambda z: jnp.sum(_project(stacked.token_trans_proj_z, z)))(x)
    np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), atol=1e-5, rtol=1e-5)
