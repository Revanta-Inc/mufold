from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.nn.alphafold3.diffusion import DiffusionModule, hoist_token_biases
from mufold.nn.attention import trunk_indices

N_ATOM, N_TOKEN, N_SAMPLE = 70, 12, 3
C_ATOM, C_ATOMPAIR, C_TOKEN, C_S, C_Z, C_S_INPUTS = 16, 8, 32, 24, 16, 20
TOL: dict[str, Any] = {"rtol": 1e-5, "atol": 1e-5}


def randomize(module, key, scale=0.2):
    leaves, treedef = jax.tree.flatten(module)
    keys = jax.random.split(key, len(leaves))
    return jax.tree.unflatten(
        treedef,
        [
            jax.random.normal(k, leaf.shape, leaf.dtype) * scale if eqx.is_inexact_array(leaf) else leaf
            for k, leaf in zip(keys, leaves, strict=True)
        ],
    )


def build():
    module = DiffusionModule(
        key=jax.random.key(0),
        c_atom=C_ATOM,
        c_atompair=C_ATOMPAIR,
        c_token=C_TOKEN,
        c_s=C_S,
        c_z=C_Z,
        c_s_inputs=C_S_INPUTS,
        atom_encoder={"n_blocks": 2, "n_heads": 2},
        transformer={"n_blocks": 3, "n_heads": 4},
        atom_decoder={"n_blocks": 2, "n_heads": 2},
    )
    module = randomize(module, jax.random.key(1))
    keys = jax.random.split(jax.random.key(2), 12)
    q_idx, _, _, _, _ = trunk_indices(N_ATOM, 32, 128)
    n_trunks = q_idx.shape[0]
    batch = {
        "ref_pos": jax.random.normal(keys[0], (N_ATOM, 3)),
        "ref_charge": jax.random.normal(keys[1], (N_ATOM,)),
        "ref_mask": jnp.ones((N_ATOM,)),
        "ref_element": jax.random.normal(keys[2], (N_ATOM, 128)),
        "ref_atom_name_chars": jax.random.normal(keys[3], (N_ATOM, 4, 64)),
        "d_lm": jax.random.normal(keys[4], (n_trunks, 32, 128, 3)),
        "v_lm": (jax.random.uniform(keys[5], (n_trunks, 32, 128, 1)) > 0.3).astype(jnp.float32),
        "atom_to_token_idx": jnp.sort(jax.random.randint(keys[6], (N_ATOM,), 0, N_TOKEN)),
    }
    s_inputs = jax.random.normal(keys[7], (N_TOKEN, C_S_INPUTS))
    s_trunk = jax.random.normal(keys[8], (N_TOKEN, C_S))
    pair_z = jax.random.normal(keys[9], (N_TOKEN, N_TOKEN, C_Z))
    extra = jax.random.normal(keys[10], (N_TOKEN, N_TOKEN))
    x_noisy = 10.0 * jax.random.normal(keys[11], (N_SAMPLE, N_ATOM, 3))
    cache = module.atom_attention_encoder.prepare_cache(
        *(batch[k] for k in ("ref_pos", "ref_charge", "ref_mask", "ref_element")),
        batch["ref_atom_name_chars"],
        batch["d_lm"],
        batch["v_lm"],
        batch["atom_to_token_idx"],
        z=pair_z,
    )
    return module, batch, s_inputs, s_trunk, pair_z, extra, x_noisy, cache


@pytest.fixture(scope="module")
def setup():
    return build()


def run(setup, levels, *, hoist, token_biases=True):
    module, batch, s_inputs, s_trunk, pair_z, extra, x_noisy, cache = setup
    context = None
    if hoist:
        context = module.prepare(batch, s_trunk, pair_z, cache, extra_attn_bias=extra, hoist_token_biases=token_biases)
    return jax.jit(
        lambda x, lv: module(x, lv, batch, s_inputs, s_trunk, pair_z, cache, extra_attn_bias=extra, context=context)
    )(x_noisy, levels)


@pytest.mark.parametrize("token_biases", [True, False])
def test_prepared_context_matches_the_uncached_denoiser(setup, token_biases):
    levels = jnp.array([40.0, 3.0, 0.2])
    expected = run(setup, levels, hoist=False)
    actual = run(setup, levels, hoist=True, token_biases=token_biases)
    assert float(jnp.abs(expected).max()) > 1.0
    np.testing.assert_allclose(actual, expected, **TOL)


@pytest.mark.parametrize("hoist", [False, True])
def test_shared_noise_level_matches_per_sample_levels(setup, hoist):
    t_hat = jnp.float32(7.5)
    per_sample = run(setup, jnp.broadcast_to(t_hat, (N_SAMPLE,)), hoist=hoist)
    shared = run(setup, jnp.reshape(t_hat, (1,)), hoist=hoist)
    np.testing.assert_allclose(shared, per_sample, **TOL)


def test_token_bias_hoist_respects_the_memory_budget():
    assert hoist_token_biases(24, 16, 873)
    assert not hoist_token_biases(24, 16, 1700)
    assert hoist_token_biases(24, 16, 1700, itemsize=2)
    assert not hoist_token_biases(24, 16, 10, budget=0)


def test_diffusion_bf16_autocast_keeps_conditioning_and_atom_modules_fp32(setup):
    from mufold.nn.precision import autocast

    module, batch, s_inputs, s_trunk, pair_z, extra, x_noisy, cache = setup
    levels = jnp.array([40.0, 3.0, 0.2])
    relp_ids = {
        k: jnp.zeros(N_TOKEN, jnp.int32) for k in ("asym_id", "residue_index", "entity_id", "token_index", "sym_id")
    }
    with autocast(jnp.bfloat16):
        assert "bf16[" not in str(jax.make_jaxpr(module.diffusion_conditioning.prepare_pair)(relp_ids, pair_z))
        assert "bf16[" not in str(jax.make_jaxpr(module.diffusion_conditioning)(levels, s_inputs, s_trunk, pair_z))
        ctx = module.prepare(batch, s_trunk, pair_z, cache, extra_attn_bias=extra, hoist_token_biases=True)
        assert ctx.atoms.encoder.bias is not None
        assert ctx.atoms.encoder.bias.dtype == jnp.float32
        assert ctx.token is not None
        assert ctx.token.bias is not None
        assert ctx.token.bias.dtype == jnp.bfloat16
        assert "bf16[" not in str(
            jax.make_jaxpr(
                lambda r: module.atom_attention_encoder.encode(ctx.atoms, r, batch["atom_to_token_idx"], N_TOKEN)
            )(x_noisy)
        )
        assert "bf16[" not in str(
            jax.make_jaxpr(
                lambda a, q: module.atom_attention_decoder(
                    a, q, None, None, batch["atom_to_token_idx"], prepared=ctx.atoms.decoder
                )
            )(jnp.zeros((N_SAMPLE, N_TOKEN, C_TOKEN)), jnp.zeros((N_SAMPLE, N_ATOM, C_ATOM)))
        )
        assert "bf16[" in str(
            jax.make_jaxpr(
                lambda x, lv: module(x, lv, batch, s_inputs, s_trunk, pair_z, cache, extra_attn_bias=extra, context=ctx)
            )(x_noisy, levels)
        )
