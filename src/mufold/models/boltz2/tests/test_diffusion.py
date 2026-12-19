import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.models.boltz2.config import Dims, ScoreModelConfig
from mufold.models.boltz2.model.diffusion import (
    AtomDiffusion,
    score_model_blocks,
    single_conditioning_static,
    single_conditioning_step,
)
from mufold.models.boltz2.model.diffusion_conditioning import (
    DiffusionConditioning,
    DiffusionConditioningOutput,
    _heads,
    _project,
)
from mufold.nn.conditioning import SingleConditioning
from mufold.nn.scan import Stacked, prestack
from mufold.tests._fixtures import highest_precision as highest_precision

KEY = jax.random.key(0)
ATOM_S, ATOM_Z, TOKEN_S, TOKEN_Z = 16, 4, 16, 8
W, H = 8, 32
DIMS = Dims(
    atom_s=ATOM_S,
    atom_z=ATOM_Z,
    token_s=TOKEN_S,
    token_z=TOKEN_Z,
    atom_feature_dim=388,
    atoms_per_window_queries=W,
    atoms_per_window_keys=H,
)
SCORE = ScoreModelConfig(
    dim_fourier=16,
    atom_encoder_depth=2,
    atom_encoder_heads=2,
    token_transformer_depth=2,
    token_transformer_heads=4,
    atom_decoder_depth=2,
    atom_decoder_heads=2,
)


def _randomize(module, seed: int):
    rng = np.random.default_rng(seed)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0.0, 0.2, x.shape), x.dtype) if eqx.is_inexact_array(x) else x,
        module,
    )


def _synthetic_scene(seed: int = 0):
    rng = np.random.default_rng(seed)
    n_tokens, n_atoms = 4, 16
    atom_to_token = np.repeat(np.arange(n_tokens, dtype=np.int32), n_atoms // n_tokens)
    feats = {
        "ref_pos": jnp.asarray(rng.normal(size=(n_atoms, 3)), jnp.float32),
        "ref_charge": jnp.zeros((n_atoms,), jnp.float32),
        "ref_element": jnp.zeros((n_atoms, 128), jnp.float32),
        "ref_atom_name_chars": jnp.zeros((n_atoms, 4, 64), jnp.float32),
        "ref_space_uid": jnp.asarray(atom_to_token, jnp.int32),
        "atom_pad_mask": jnp.ones((n_atoms,), jnp.float32).at[-2:].set(0.0),
        "atom_to_token": jnp.asarray(atom_to_token, jnp.int32),
        "token_pad_mask": jnp.ones((n_tokens,), jnp.float32),
    }
    s_inputs = jnp.asarray(rng.normal(size=(n_tokens, TOKEN_S)), jnp.float32)
    s_trunk = jnp.asarray(rng.normal(size=(n_tokens, TOKEN_S)), jnp.float32)
    z_trunk = jnp.asarray(rng.normal(size=(n_tokens, n_tokens, TOKEN_Z)), jnp.float32)
    relpos = jnp.asarray(rng.normal(size=(n_tokens, n_tokens, TOKEN_Z)), jnp.float32)
    noisy = jnp.asarray(rng.normal(size=(2, n_atoms, 3)), jnp.float32)
    return feats, s_inputs, s_trunk, z_trunk, relpos, noisy


def test_single_conditioning_split_matches_module() -> None:
    module = _randomize(SingleConditioning(TOKEN_S, TOKEN_S, 16, 2, key=KEY), seed=1)
    rng = np.random.default_rng(2)
    times = jnp.asarray([0.1, -0.4], jnp.float32)
    s_trunk = jnp.asarray(rng.normal(size=(4, TOKEN_S)), jnp.float32)
    s_inputs = jnp.asarray(rng.normal(size=(4, TOKEN_S)), jnp.float32)
    whole = module(times, s_trunk, s_inputs)
    static = single_conditioning_static(module, s_trunk, s_inputs)
    split = single_conditioning_step(module, times, static)
    np.testing.assert_array_equal(np.asarray(split), np.asarray(whole))


def test_hoisted_conditions_match_per_step() -> None:
    feats, s_inputs, s_trunk, z_trunk, relpos, noisy = _synthetic_scene(seed=3)
    cond_mod = _randomize(DiffusionConditioning(DIMS, SCORE, key=KEY), seed=4)
    cond = cond_mod(s_trunk, z_trunk, relpos, feats)
    model = _randomize(AtomDiffusion(DIMS, SCORE, key=KEY), seed=5)
    hoisted = eqx.filter_jit(model.context)(feats, s_inputs, s_trunk, cond, hoist_conditions=True)
    plain = eqx.filter_jit(model.context)(feats, s_inputs, s_trunk, cond, hoist_conditions=False)
    sigma = jnp.full((2,), 3.5, jnp.float32)
    a = eqx.filter_jit(model.denoise)(hoisted, noisy, sigma)
    b = eqx.filter_jit(model.denoise)(plain, noisy, sigma)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-5, rtol=1e-6)


def test_shared_noise_level_matches_per_sample() -> None:
    feats, s_inputs, s_trunk, z_trunk, relpos, noisy = _synthetic_scene(seed=6)
    cond = _randomize(DiffusionConditioning(DIMS, SCORE, key=KEY), seed=7)(s_trunk, z_trunk, relpos, feats)
    model = _randomize(AtomDiffusion(DIMS, SCORE, key=KEY), seed=8)
    ctx = eqx.filter_jit(model.context)(feats, s_inputs, s_trunk, cond)
    per_sample = eqx.filter_jit(model.denoise)(ctx, noisy, jnp.full((2,), 2.0, jnp.float32))
    shared = eqx.filter_jit(model.denoise)(ctx, noisy, jnp.full((1,), 2.0, jnp.float32))
    np.testing.assert_allclose(np.asarray(shared), np.asarray(per_sample), atol=1e-5, rtol=1e-6)


def test_prestacked_score_model_matches() -> None:
    feats, s_inputs, s_trunk, z_trunk, relpos, noisy = _synthetic_scene(seed=9)
    cond = _randomize(DiffusionConditioning(DIMS, SCORE, key=KEY), seed=10)(s_trunk, z_trunk, relpos, feats)
    model = _randomize(AtomDiffusion(DIMS, SCORE, key=KEY), seed=11)
    ctx = model.context(feats, s_inputs, s_trunk, cond)
    stacked = prestack(model, score_model_blocks)
    assert all(isinstance(blocks, Stacked) for blocks in score_model_blocks(stacked))
    stacked_ctx = stacked.context(feats, s_inputs, s_trunk, cond)
    sigma = jnp.full((2,), 3.5, jnp.float32)
    a = eqx.filter_jit(model.denoise)(ctx, noisy, sigma)
    b = eqx.filter_jit(stacked.denoise)(stacked_ctx, noisy, sigma)
    np.testing.assert_allclose(np.asarray(b), np.asarray(a), atol=1e-6, rtol=1e-6)


def test_prestacked_diffusion_conditioning_matches() -> None:
    feats, _, s_trunk, z_trunk, relpos, _ = _synthetic_scene(seed=12)
    module = _randomize(DiffusionConditioning(DIMS, SCORE, key=KEY), seed=13)
    stacked = prestack(
        module,
        lambda m: (m.atom_enc_proj_z, m.atom_dec_proj_z, m.token_trans_proj_z),
    )
    assert isinstance(stacked.atom_enc_proj_z, Stacked)
    assert isinstance(stacked.atom_dec_proj_z, Stacked)
    assert isinstance(stacked.token_trans_proj_z, Stacked)
    ref = eqx.filter_jit(module)(s_trunk, z_trunk, relpos, feats)
    got = eqx.filter_jit(stacked)(s_trunk, z_trunk, relpos, feats)
    for field in DiffusionConditioningOutput._fields:
        np.testing.assert_allclose(
            np.asarray(getattr(got, field)), np.asarray(getattr(ref, field)), atol=1e-6, rtol=1e-6
        )

    assert _project([], z_trunk).shape == (*z_trunk.shape[:-1], 0)
    one = _heads(z_trunk.shape[-1], 2, 1, KEY)
    one_stacked = prestack(one, lambda h: (h,))
    np.testing.assert_allclose(
        np.asarray(_project(one_stacked, z_trunk)), np.asarray(_project(one, z_trunk)), atol=1e-6
    )
    g_ref = jax.grad(lambda z: jnp.sum(_project(module.token_trans_proj_z, z)))(z_trunk)
    g_got = jax.grad(lambda z: jnp.sum(_project(stacked.token_trans_proj_z, z)))(z_trunk)
    np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), atol=1e-5, rtol=1e-5)
