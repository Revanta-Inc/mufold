from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.rfd4 import SamplerConfig, trajectory
from mufold.models.rfd4.inference import _CACHE, prepare, sample
from mufold.models.rfd4.model import RFD4, LocalLatentsTransformer, load_model
from mufold.models.rfd4.tests.test_parity import compare_outputs, model_from_fixture
from mufold.nn.scan import Stacked


@pytest.mark.parametrize("name", ["flow_rmsnorm_torch_fused", "flow_layer_norm"])
def test_scanned_flow_with_recycling_matches_upstream(name, tiny_model, on_cpu):
    model, batch, expected = model_from_fixture(name, LocalLatentsTransformer)
    original = eqx.tree_at(lambda m: m.nn, tiny_model, model)
    prepared = prepare(original)
    assert isinstance(prepared.nn.transformer_layers, Stacked)
    assert isinstance(original.nn.transformer_layers, list)
    assert eqx.tree_equal(prepare(prepared), prepared)
    compare_outputs(eqx.filter_jit(lambda m, b: m.nn(b, recycling_steps=2))(prepared, batch), expected)


@pytest.mark.parametrize(("depth", "every"), [(5, 2), (6, 3), (1, 1)])
def test_scan_keeps_pair_updates_between_the_correct_layers(depth, every, tiny_model, on_cpu):
    cfg = replace(tiny_model.cfg.nn, nlayers=depth, update_pair_repr_every_n=every)
    model = LocalLatentsTransformer(cfg, key=jax.random.key(91))
    model = jax.tree.map(lambda x: x + 0.03 if eqx.is_inexact_array(x) else x, model)
    original = eqx.tree_at(lambda m: m.nn, tiny_model, model)
    prepared = prepare(original)
    _, batch, _ = model_from_fixture("flow_rmsnorm_torch_fused", LocalLatentsTransformer)
    expected = eqx.filter_jit(lambda m, b: m.nn(b, recycling_steps=1))(original, batch)
    actual = eqx.filter_jit(lambda m, b: m.nn(b, recycling_steps=1))(prepared, batch)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5)


def test_scanned_decoder_keeps_coordinate_and_sequence_gradients(tiny_model, on_cpu):
    _, batch, _ = model_from_fixture("decoder", type(tiny_model.autoencoder.decoder))

    @eqx.filter_jit
    @eqx.filter_grad
    def gradient(latents, model):
        out = model.autoencoder.decoder({**batch, "z_latent": latents})
        return jnp.square(out["coors_nm"]).sum() + jnp.square(out["seq_logits"][:, 1:21]).mean()

    expected = gradient(batch["z_latent"], tiny_model)
    actual = gradient(batch["z_latent"], prepare(tiny_model))
    assert np.max(np.abs(actual)) > 1e-5
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("mode", ["generation", "inverse", "partial"])
def test_default_staged_sampling_matches_original_and_caches_executables(tiny_model, mode, on_cpu):
    from mufold.models.rfd4.tests.test_data import protein

    cfg = SamplerConfig(
        num_steps=3,
        tail_steps=0,
        recycling_steps=1,
        inverse_folding=mode == "inverse",
        partial_trajectory_fraction_steps=0.5 if mode == "partial" else None,
    )
    run = trajectory(tiny_model, 5 if mode == "generation" else protein(), key=jax.random.key(1), cfg=cfg, pad_to=7)
    key, steps = jax.random.split(jax.random.key(7))
    expected = sample(run, key, steps, precision="fp32", staged=False)
    for model in (tiny_model, prepare(tiny_model)):
        r = replace(run, model=model)
        actual = sample(r, key, steps, precision="fp32")
        count = len(_CACHE)
        second = sample(r, key, steps, precision="fp32", staged=True)
        assert len(_CACHE) == count
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(second), strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(actual.coordinates, expected.coordinates, atol=2e-4, rtol=2e-4)
        np.testing.assert_array_equal(actual.sequence, expected.sequence)
        np.testing.assert_array_equal(actual.atom_mask, expected.atom_mask)


def test_samples_are_jax_arrays_on_the_active_backend(tiny_model):
    cfg = SamplerConfig(num_steps=2, tail_steps=0, recycling_steps=0)
    run = trajectory(tiny_model, 4, key=jax.random.key(1), cfg=cfg)
    result = sample(run, *jax.random.split(jax.random.key(7)), precision="fp32")
    assert all(isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(result))


def test_scanned_checkpoint_loads_directly_in_runtime_layout(tmp_path, tiny_model, on_cpu):
    from safetensors.numpy import save_file

    from mufold.convert import tree_keys

    cfg = replace(tiny_model.cfg, nn=replace(tiny_model.cfg.nn, nlayers=6))
    original = RFD4(cfg, key=jax.random.key(1))
    source = tmp_path / "model.safetensors"
    save_file({k: np.asarray(v) for k, v in tree_keys(original)}, source)
    actual = load_model(source, cfg=cfg).result()
    expected = prepare(original)
    assert isinstance(actual.nn.pair_update_layers, Stacked)
    assert actual.nn.pair_update_layers.checkpoint_indices == (0, 2, 4)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(a, b)
    unstacked = load_model(source, cfg=cfg, stacked=False).result()
    assert isinstance(unstacked.nn.transformer_layers, list)


@pytest.mark.parametrize("decoded", [False, True])
def test_staged_generation_preserves_guidance_gradients(tiny_model, decoded, on_cpu):
    from mufold.design.structure import ActualRadiusOfGyration
    from mufold.models.rfd4 import Guidance, generate
    from mufold.models.rfd4.tests.test_guidance import AtomPenalty

    loss = AtomPenalty() if decoded else ActualRadiusOfGyration(target_radius=0)
    guide = Guidance(loss, bb_ca=1e-5, local_latents=1e-5 if decoded else 0)
    key, cfg = jax.random.key(83), SamplerConfig(num_steps=3, tail_steps=0, recycling_steps=0)
    expected = generate(tiny_model, 4, key=key, cfg=cfg, guidance=guide, precision="fp32", staged=False)
    actual = generate(prepare(tiny_model), 4, key=key, cfg=cfg, guidance=guide, precision="fp32")
    assert np.isfinite(actual.coordinates).all()
    np.testing.assert_allclose(actual.coordinates, expected.coordinates, atol=3e-4, rtol=3e-4)
    np.testing.assert_array_equal(actual.sequence, expected.sequence)
