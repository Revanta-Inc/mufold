from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from biotite.structure import concatenate

from mufold.design import ActualRadiusOfGyration, beam_search
from mufold.models.rfd4 import (
    Guidance,
    RFD4SequenceSampler,
    SamplerConfig,
    SpatialSampling,
    TokenSampling,
    features_from_partial_structure,
    features_from_structure,
    generate,
    inverse_fold,
    partial_diffuse,
    trajectory,
)
from mufold.models.rfd4.data import features_from_condition
from mufold.models.rfd4.diffusion import forward_marginal, noise_schedule, simulation_step
from mufold.models.rfd4.search import _sampler_schedule
from mufold.models.rfd4.spatial import resolve_sampling
from mufold.models.rfd4.tests.test_data import protein
from mufold.models.rfd4.tests.test_molecules import custom_ligand
from mufold.models.rfd4.tests.test_partial_diffusion import Compactness
from mufold.models.rfd4.tests.test_search import advance, output

CFG = SamplerConfig(num_steps=4, tail_steps=0, recycling_steps=0)
KEY = jax.random.key(91)


def releases():
    times, _, _ = _sampler_schedule(CFG)
    return SpatialSampling(
        bb_ca=TokenSampling(start_t=np.array([times[2, 0], 0, 0])),
        local_latents=TokenSampling(start_t=np.array([times[3, 1], 0, 0])),
    )


def test_token_temperatures_match_independent_scalar_sde_steps(on_cpu):
    rng = np.random.default_rng(3)
    x, velocity, noise = (jnp.asarray(rng.normal(size=(3, 4)), jnp.float32) for _ in range(3))
    k, sigma = jnp.array([[4.0], [8.0], [16.0]]), jnp.array([[2.0], [3.0], [5.0]])
    t, dt = jnp.float32(0.4), jnp.float32(0.02)
    gt = noise_schedule(t, CFG.bb_ca, tsr_k=k, tsr_sigma=sigma)
    actual = simulation_step(x, velocity, t, dt, gt, jnp.ones(3, bool), noise, CFG.bb_ca, tsr_k=k, tsr_sigma=sigma)
    for i in range(3):
        cfg = replace(CFG.bb_ca, tsr_k=float(k[i, 0]), tsr_sigma=float(sigma[i, 0]))
        expected = simulation_step(
            x[i : i + 1],
            velocity[i : i + 1],
            t,
            dt,
            noise_schedule(t, cfg),
            jnp.ones(1, bool),
            noise[i : i + 1],
            cfg,
        )
        np.testing.assert_allclose(actual[i], expected[0], atol=2e-7, rtol=2e-6)
    assert not np.allclose(gt[0], gt[-1])


@pytest.mark.parametrize("mode", ["generation", "partial", "inverse"])
def test_uniform_temperature_maps_match_global_sampler_settings(tiny_model, mode, on_cpu):
    cfg = replace(
        CFG,
        inverse_folding=mode == "inverse",
        partial_trajectory_fraction_steps=0.5 if mode == "partial" else None,
    )
    spatial = SpatialSampling(
        bb_ca=TokenSampling(tsr_k=8.0, tsr_sigma=5.0),
        local_latents=TokenSampling(tsr_k=np.full(3, 2.0), tsr_sigma=6.0),
    )
    scalar = replace(
        cfg,
        bb_ca=replace(cfg.bb_ca, tsr_k=8.0, tsr_sigma=5.0),
        local_latents=replace(cfg.local_latents, tsr_k=2.0, tsr_sigma=6.0),
    )
    condition = 3 if mode == "generation" else protein()
    run = trajectory(tiny_model, condition, key=KEY, cfg=cfg, spatial=spatial, pad_to=5)
    baseline = trajectory(tiny_model, condition, key=KEY, cfg=scalar, pad_to=5)
    a = advance(run, run.init(key=KEY), 0, run.num_steps, KEY)
    b = advance(baseline, baseline.init(key=KEY), 0, baseline.num_steps, KEY)
    for actual, expected in zip(a[:4], b[:4], strict=True):
        np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-6)
    np.testing.assert_array_equal(jax.random.key_data(a.feature_key), jax.random.key_data(b.feature_key))
    np.testing.assert_array_equal(a.bb_ca[3:], 0)
    np.testing.assert_array_equal(a.local_latents[3:], 0)


def test_held_regions_follow_seed_marginals_then_release_independently(tiny_model, on_cpu):
    run = trajectory(tiny_model, protein(), key=KEY, cfg=CFG, spatial=releases(), pad_to=5)
    state = eqx.filter_jit(lambda r: r.init(key=KEY))(run)
    assert state.spatial is not None
    assert run.spatial is not None
    np.testing.assert_array_equal(run.spatial.release_steps[:3], [[2, 3], [0, 0], [0, 0]])
    ca_mask, latent_mask = run._emit()
    for stop in (1, 2):
        current = advance(run, state, 0, stop, KEY)
        ca = forward_marginal(run.features["coords_nm"][:, 1], state.spatial.ca_noise, run.times[stop, 0], ca_mask)
        latent = forward_marginal(
            state.spatial.clean_latents, state.spatial.latent_noise, run.times[stop, 1], latent_mask
        )
        np.testing.assert_allclose(current.bb_ca[0], ca[0], atol=2e-7)
        np.testing.assert_allclose(current.local_latents[0], latent[0], atol=2e-7)
        assert not np.allclose(current.bb_ca[1], ca[1])
    at_three = advance(run, state, 0, 3, KEY)
    ca = forward_marginal(run.features["coords_nm"][:, 1], state.spatial.ca_noise, run.times[3, 0], ca_mask)
    latent = forward_marginal(state.spatial.clean_latents, state.spatial.latent_noise, run.times[3, 1], latent_mask)
    assert not np.allclose(at_three.bb_ca[0], ca[0])
    np.testing.assert_allclose(at_three.local_latents[0], latent[0], atol=2e-7)
    final = advance(run, at_three, 3, 4, KEY)
    assert not np.allclose(final.local_latents[0], state.spatial.clean_latents[0])


def test_uniform_release_at_schedule_start_matches_existing_partial_diffusion(tiny_model, on_cpu):
    cfg = replace(CFG, partial_trajectory_fraction_steps=0.5)
    times, _, _ = _sampler_schedule(cfg)
    spatial = SpatialSampling(
        bb_ca=TokenSampling(start_t=float(times[0, 0])), local_latents=TokenSampling(start_t=float(times[0, 1]))
    )
    run = trajectory(tiny_model, protein(), key=KEY, cfg=cfg, spatial=spatial)
    baseline = trajectory(tiny_model, protein(), key=KEY, cfg=cfg)
    assert run.spatial is not None
    assert not run.spatial.holds_tokens
    a = advance(run, run.init(key=KEY), 0, 2, KEY)
    b = advance(baseline, baseline.init(key=KEY), 0, 2, KEY)
    for actual, expected in zip(a[:4], b[:4], strict=True):
        np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-6)


def test_guidance_and_clean_scoring_respect_held_source_regions(tiny_model, on_cpu):
    run = trajectory(tiny_model, protein(), key=KEY, cfg=CFG, spatial=releases(), pad_to=5)
    guided = replace(run, guidance=Guidance(ActualRadiusOfGyration(target_radius=0)))
    state = run.init(key=KEY)
    plain = advance(run, state, 0, 1, KEY)
    result = advance(guided, state, 0, 1, KEY)
    np.testing.assert_array_equal(result.bb_ca[0], plain.bb_ca[0])
    np.testing.assert_array_equal(result.local_latents[0], plain.local_latents[0])
    assert not np.allclose(result.bb_ca[1:3], plain.bb_ca[1:3])
    sample = eqx.filter_jit(lambda r, s: r.denoised(s, jnp.int32(1)))(guided, result)
    source_ca = protein().coord[protein().atom_name == "CA"]
    np.testing.assert_allclose(sample.coordinates[0, 1], source_ca[0], atol=2e-5)
    assert sample.residue_type[0] == run.features["residue_type"][0]


def test_component_temperature_context_and_padding_are_independent(tiny_model, on_cpu):
    atoms = concatenate([protein(), custom_ligand()])
    context = atoms.res_name == "TESTX"
    f = features_from_structure(atoms, sequence_mask=True, coordinate_groups=-1, context_mask=context)
    k = np.where(f["token_type"] == 3, 8.0, 16.0)
    run = trajectory(tiny_model, f, key=KEY, cfg=CFG, pad_to=10, spatial=SpatialSampling(bb_ca=TokenSampling(tsr_k=k)))
    state = advance(run, run.init(key=KEY), 0, 4, KEY)
    sample = output(run, state)
    np.testing.assert_array_equal(sample.coordinates[3:8, 1], atoms.coord[context])
    np.testing.assert_array_equal(state.bb_ca[3:], 0)
    np.testing.assert_array_equal(state.local_latents[3:], 0)
    free = features_from_structure(atoms, coordinate_groups=-1)
    mixed = trajectory(tiny_model, free, key=KEY, cfg=CFG, spatial=SpatialSampling(bb_ca=TokenSampling(tsr_k=k)))
    baseline = trajectory(tiny_model, free, key=KEY, cfg=CFG)
    initial = mixed.init(key=KEY)
    a = advance(mixed, initial, 0, 1, KEY)
    b = advance(baseline, initial, 0, 1, KEY)
    np.testing.assert_allclose(a.bb_ca[:3], b.bb_ca[:3], atol=3e-7)
    assert not np.allclose(a.bb_ca[3:8], b.bb_ca[3:8], atol=1e-8)


def test_spatial_trajectories_resume_branch_and_use_bounded_lookaheads(tiny_model, on_cpu):
    run = trajectory(tiny_model, protein(), key=KEY, cfg=CFG, spatial=releases())
    initial = run.init(key=KEY)
    full = advance(run, initial, 0, 4, KEY)
    prefix = advance(run, initial, 0, 2, KEY)
    resumed = advance(run, prefix, 2, 4, KEY)
    assert eqx.tree_equal(full, resumed)
    branched = advance(run, prefix, 2, 4, jax.random.key(92))
    assert not np.allclose(full.bb_ca, branched.bb_ca)
    look = eqx.filter_jit(lambda r, s: r.lookahead(s, jnp.int32(2), key=KEY, num_steps=4))(run, prefix)
    assert eqx.tree_equal(look, output(run, full))
    result = beam_search(run, Compactness(), key=KEY, checkpoints=(2, 4), beam_width=1, n_branch=2, lookahead_steps=1)
    assert np.isfinite(result.best(1).values).all()
    backend = RFD4SequenceSampler(tiny_model, run)
    assert backend.trajectory.spatial is not None
    assert not backend.trajectory.spatial.requires_seed
    assert not backend.trajectory.spatial.holds_tokens
    draws = backend.sample_structures(output(run, full), key=KEY)
    assert np.isfinite(draws.coordinates).all()


def test_public_helpers_forward_spatial_controls_and_staged_sampling(tiny_model, on_cpu):
    spatial = releases()
    f = features_from_partial_structure(protein())
    expected = generate(tiny_model, f, key=KEY, cfg=CFG, spatial=spatial, precision="fp32", staged=False)
    actual = partial_diffuse(tiny_model, protein(), key=KEY, cfg=CFG, spatial=spatial, precision="fp32")
    np.testing.assert_allclose(actual.coordinates, expected.coordinates, atol=2e-5, rtol=2e-5)
    np.testing.assert_array_equal(actual.sequence, expected.sequence)
    inverse = inverse_fold(
        tiny_model,
        protein(),
        key=KEY,
        cfg=CFG,
        spatial=SpatialSampling(local_latents=TokenSampling(tsr_k=2.0)),
        precision="fp32",
    )
    np.testing.assert_array_equal(inverse.coordinates[:, 1], protein().coord[protein().atom_name == "CA"])


@pytest.mark.parametrize("field", ["start_t", "tsr_k", "tsr_sigma"])
@pytest.mark.parametrize(
    "value", [True, [True, False, True], [0.5], [0.5] * 4, [[0.5] * 3], float("nan"), float("inf"), 1e50]
)
def test_invalid_spatial_shapes_and_values_fail_before_tracing(field, value, on_cpu):
    spatial = SpatialSampling(bb_ca=TokenSampling(**{field: value}))
    f = features_from_condition(3)
    times, _, _ = _sampler_schedule(CFG)
    with pytest.raises(ValueError, match=field):
        resolve_sampling(spatial, f, CFG, np.asarray(times))


@pytest.mark.parametrize(("field", "value"), [("start_t", -0.1), ("start_t", 1.0), ("tsr_k", 0), ("tsr_sigma", -1)])
def test_invalid_spatial_ranges_fail_before_tracing(field, value, on_cpu):
    times, _, _ = _sampler_schedule(CFG)
    with pytest.raises(ValueError, match=field):
        resolve_sampling(
            SpatialSampling(bb_ca=TokenSampling(**{field: value})), features_from_condition(3), CFG, np.asarray(times)
        )


def test_release_seed_and_schedule_requirements_are_explicit(tiny_model, on_cpu):
    with pytest.raises(ValueError, match="resolved finite"):
        trajectory(tiny_model, 3, key=KEY, cfg=CFG, spatial=releases())
    with pytest.raises(ValueError, match="inverse_folding"):
        trajectory(tiny_model, protein(), key=KEY, cfg=replace(CFG, inverse_folding=True), spatial=releases())
    cfg = replace(CFG, partial_trajectory_fraction_steps=0.5)
    with pytest.raises(ValueError, match="precedes the retained schedule"):
        trajectory(tiny_model, protein(), key=KEY, cfg=cfg, spatial=releases())
    with pytest.raises(ValueError, match="vf_tsr"):
        trajectory(
            tiny_model,
            3,
            key=KEY,
            cfg=replace(CFG, bb_ca=replace(CFG.bb_ca, sampling_mode="vf")),
            spatial=SpatialSampling(bb_ca=TokenSampling(tsr_k=2)),
        )
