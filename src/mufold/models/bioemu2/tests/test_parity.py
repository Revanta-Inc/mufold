import os
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert import load_weights
from mufold.models.bioemu2 import BioEmu2
from mufold.models.bioemu2.config import tiny_config
from mufold.models.bioemu2.sampler import SamplerConfig, SamplerDraws, draw_sampler_noise, sample_structures

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def reference():
    return dict(np.load(FIXTURES / "model.npz"))


@pytest.fixture(scope="module")
def model(reference):
    weights = {k.removeprefix("weight."): v for k, v in reference.items() if k.startswith("weight.")}
    shape = eqx.filter_eval_shape(BioEmu2, tiny_config(), key=jax.random.key(0))
    return load_weights(shape, weights)


@pytest.fixture(scope="module")
def features(reference):
    feats = {k.removeprefix("input."): jnp.asarray(v) for k, v in reference.items() if k.startswith("input.")}
    feats["dt"] = feats["dt"].reshape(())
    feats["is_dynamics_conditioned"] = feats["is_dynamics_conditioned"].reshape(())
    return feats


@pytest.fixture(scope="module")
def trunk(model, features):
    with jax.default_matmul_precision("highest"):
        return eqx.filter_jit(lambda m, f: m.trunk(f, recycling_steps=1, kernel="xla"))(model, features)


@pytest.mark.parity
def test_recycled_trunk_sequence_derivative_matches_reference(model, features, trunk, reference):
    def objective(m, embedding):
        state = m.sequence_embedder(embedding, features, recycling_steps=1, stop_recycling_gradient=True, kernel="xla")
        return jnp.square(state.s).sum() + 0.1 * jnp.square(state.z).sum()

    with jax.default_matmul_precision("highest"):
        actual = eqx.filter_jit(jax.grad(objective, argnums=1))(model, trunk.s_inputs)
    np.testing.assert_allclose(actual, reference["expected.embedding_gradient"], atol=3e-5, rtol=3e-5)


@pytest.mark.parity
@pytest.mark.parametrize(
    ("name", "field"),
    [
        ("embedding", "s_inputs"),
        ("single", "single"),
        ("pair", "pair"),
        ("relpos", "relative_position_encoding"),
        ("distogram", "distogram"),
    ],
)
def test_trunk_stages(reference, trunk, name, field):
    np.testing.assert_allclose(getattr(trunk, field), reference[f"expected.{name}"], atol=1e-5, rtol=2e-5)


@pytest.mark.parity
def test_structure_conditioning_and_denoiser(model, features, trunk, reference):
    with jax.default_matmul_precision("highest"):
        context = eqx.filter_jit(lambda m, f, t: m.compute_static_context(f, t))(model, features, trunk)
        for name, value in (
            ("context_z", context.z),
            ("atom_q", context.atom_encoder_context.q),
            ("atom_c", context.atom_encoder_context.c),
            ("atom_p", context.atom_encoder_context.p),
        ):
            np.testing.assert_allclose(value, reference[f"expected.{name}"], atol=1e-5, rtol=2e-5)
        pred = eqx.filter_jit(lambda m, c, t, x, s: m.denoise(c, t, x, s))(
            model,
            context,
            trunk,
            jnp.asarray(reference["noisy"]),
            jnp.asarray(reference["sigma"]),
        )
        np.testing.assert_allclose(pred, reference["expected.denoised"], atol=2e-5, rtol=3e-5)


@pytest.mark.parametrize("bias_budget", [0, 256 << 20])
def test_cached_conditioning_preserves_denoiser_and_trunk_derivatives(
    model, features, trunk, reference, monkeypatch, bias_budget
):
    from mufold.models.bioemu2.model import diffusion

    monkeypatch.setattr(diffusion, "PAIR_BIAS_CACHE_BUDGET", bias_budget)

    def probe(embeddings, *, cached):
        context = model.compute_static_context(features, embeddings, cache_conditioning=cached)
        assert (context.attention_biases is not None) == (cached and bias_budget > 0)
        coords = model.denoise(
            context,
            embeddings,
            jnp.asarray(reference["noisy"]),
            jnp.asarray(reference["sigma"]),
            remat=True,
        )
        return jnp.square(coords).mean(), coords

    with jax.default_matmul_precision("highest"):

        def evaluate(cached):
            return eqx.filter_jit(jax.value_and_grad(lambda t: probe(t, cached=cached), has_aux=True))(trunk)

        actual, expected = evaluate(True), evaluate(False)
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(got, want, atol=2e-6, rtol=3e-5)


@pytest.mark.parametrize("which", ["atom", "coupling"])
def test_projecting_tokens_before_broadcast_preserves_padding_and_derivatives(model, features, trunk, which):
    from mufold.models.bioemu2.model.layers import broadcast_projection, broadcast_tokens, sequential

    layer = model.structure_module.layers[0]
    project = (
        layer.atom_block.compute_modulation
        if which == "atom"
        else lambda c: sequential(layer.coupling.q_coupling_cond, c)
    )
    ids, mask = features["token_idx_at_atom"], features["atom_pad_mask"]
    assert np.any(~np.asarray(mask))

    def probe(c, *, fast):
        result = broadcast_projection(project, c, ids, mask) if fast else project(broadcast_tokens(c, ids, mask))
        return jnp.square(result).sum(), result

    with jax.default_matmul_precision("highest"):

        def evaluate(fast):
            return eqx.filter_jit(jax.value_and_grad(lambda c: probe(c, fast=fast), has_aux=True))(trunk.single)

        actual, expected = evaluate(True), evaluate(False)
    assert np.linalg.norm(expected[1]) > 1e-5
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(got, want, rtol=3e-5, atol=2e-5)


@pytest.mark.parity
def test_dynamics_gate_and_unconditional_branch(model, features, trunk, reference):
    feats = features | {"is_dynamics_conditioned": jnp.asarray(False)}
    with jax.default_matmul_precision("highest"):
        context = model.compute_static_context(feats, trunk)
        pred = eqx.filter_jit(lambda m, c, t, x, time: m.structure_module.denoise(c, t.s_inputs, t.single, x, time))(
            model,
            context,
            trunk,
            jnp.asarray(reference["noisy"]),
            jnp.log(reference["sigma"] / 16) * 0.25,
        )
        np.testing.assert_allclose(pred, reference["expected.dynamics_off_update"], atol=1e-5, rtol=2e-5)
        state = model.sequence_embedder(trunk.s_inputs, features, unconditional=True, kernel="xla")
        np.testing.assert_allclose(state.s, reference["expected.unconditional_single"], atol=1e-5, rtol=2e-5)
        np.testing.assert_allclose(state.z, reference["expected.unconditional_pair"], atol=1e-5, rtol=2e-5)


@pytest.mark.parity
@pytest.mark.parametrize(("noise_scale", "modulation_cache_bytes"), [(None, 0), (None, 1), (None, 1 << 20), (1.003, 0)])
def test_edm_sampler_replays_reference_randomness(model, features, trunk, modulation_cache_bytes, noise_scale):
    fixture = dict(np.load(FIXTURES / "sampler.npz"))
    draws = SamplerDraws(*(jnp.asarray(fixture[k]) for k in SamplerDraws._fields))
    sampler = SamplerConfig(modulation_cache_bytes=modulation_cache_bytes)
    if noise_scale is None:
        assert sampler.noise_scale == float(fixture["default.noise_scale"])
        expected = fixture["expected.default"]
    else:
        sampler = replace(sampler, noise_scale=noise_scale)
        expected = fixture["expected"]
    assert np.max(np.abs(fixture["expected.default"] - fixture["expected"])) > 1e-4
    with jax.default_matmul_precision("highest"):
        actual = eqx.filter_jit(
            lambda m, f, t, d: sample_structures(
                m,
                f,
                t,
                key=jax.random.key(0),
                sampling_steps=4,
                draws=d,
                sampler=sampler,
            )
        )(model, features, trunk, draws)
    np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=3e-5)


@pytest.mark.parametrize("modulation_cache_bytes", [0, 1 << 20])
def test_batched_ensemble_preserves_samples_and_sequence_path_gradient(model, features, trunk, modulation_cache_bytes):
    draws = draw_sampler_noise(jax.random.key(37), num_samples=3, num_steps=4, n_atoms=len(features["atom_mask"]))

    def probe(single, *, batch_size):
        xyz = sample_structures(
            model,
            features,
            eqx.tree_at(lambda t: t.single, trunk, single),
            key=jax.random.key(0),
            num_samples=3,
            sampling_steps=4,
            sampler=replace(
                SamplerConfig(),
                sample_batch_size=batch_size,
                modulation_cache_bytes=modulation_cache_bytes if batch_size > 1 else 0,
            ),
            draws=draws,
            remat=True,
        )
        return jnp.square(xyz).mean(), xyz

    with jax.default_matmul_precision("highest"):

        def evaluate(batch_size):
            return eqx.filter_jit(jax.value_and_grad(lambda s: probe(s, batch_size=batch_size), has_aux=True))(
                trunk.single
            )

        (actual_value, actual_xyz), actual_gradient = evaluate(2)
        (expected_value, expected_xyz), expected_gradient = evaluate(1)
    assert np.linalg.norm(expected_gradient) > 1e-6
    assert np.std(expected_xyz, axis=0).max() > 0.1
    np.testing.assert_allclose(actual_value, expected_value, atol=2e-5, rtol=3e-5)
    np.testing.assert_allclose(actual_xyz, expected_xyz, atol=3e-4, rtol=5e-5)
    np.testing.assert_allclose(actual_gradient, expected_gradient, atol=3e-5, rtol=1e-4)


@pytest.mark.slow
@pytest.mark.parity
def test_released_checkpoint_matches_reference():
    path = os.environ.get("BIOEMU2_TEST_CHECKPOINT")
    if path is None:
        pytest.skip("set BIOEMU2_TEST_CHECKPOINT to the converted preview file")
    fixture = dict(np.load(FIXTURES / "released.npz"))
    model = BioEmu2.from_checkpoint(path)
    features = {k.removeprefix("input."): jnp.asarray(v) for k, v in fixture.items() if k.startswith("input.")}
    with jax.default_matmul_precision("highest"):
        trunk = eqx.filter_jit(lambda m, f: m.trunk(f, kernel="xla"))(model, features)
        for field, name in (
            ("s_inputs", "embedding"),
            ("single", "single"),
            ("pair", "pair"),
            ("relative_position_encoding", "relpos"),
            ("distogram", "distogram"),
        ):
            actual, expected = np.asarray(getattr(trunk, field)), fixture[f"expected.{name}"]
            error = np.max(np.abs(actual - expected))
            print(f"released {name}: max_abs={error:.8g}")
            if name in ("pair", "distogram"):
                # Cancellation leaves near-zero channels, so scale error by the output peak.
                assert error / np.max(np.abs(expected)) < 2e-6
                assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 3e-6
            else:
                np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5, err_msg=name)
        pred = eqx.filter_jit(lambda m, f, t, x, s: m.denoise(m.compute_static_context(f, t), t, x, s))(
            model,
            features,
            trunk,
            jnp.asarray(fixture["noisy"]),
            jnp.asarray(fixture["sigma"]),
        )
        print(f"released denoiser: max_abs={np.max(np.abs(np.asarray(pred) - fixture['expected.denoised'])):.8g}")
        np.testing.assert_allclose(pred, fixture["expected.denoised"], atol=5e-4, rtol=3e-5)
