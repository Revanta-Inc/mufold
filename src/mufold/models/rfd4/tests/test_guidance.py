import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.design import BatchLoss, Refolded, beam_search, sample_sequence
from mufold.design.conditions import BinderDesign, Range
from mufold.design.outputs import OutputRequirements
from mufold.design.structure import (
    ActualRadiusOfGyration,
    BigramExcess,
    BinderTargetContact,
    OutputLoss,
    PLDDTLoss,
    SampledBinderTargetContact,
    TargetTemplateRMSD,
    UnigramExcess,
)
from mufold.models.rfd4 import Guidance, GuidanceSchedule, generate, trajectory
from mufold.models.rfd4.config import SamplerConfig
from mufold.models.rfd4.constants import C_SEQ, PROTEIN_TO_SHARED, RESIDUE_INDEX
from mufold.models.rfd4.data import features_from_condition
from mufold.models.rfd4.tests.test_data import protein
from mufold.models.rfd4.tests.test_search import advance, output

CFG = SamplerConfig(num_steps=4, tail_steps=0, recycling_steps=0)
KEY = jax.random.key(0)


def native_features(n, pad_to=None):
    return jax.tree.map(jnp.asarray, features_from_condition(n, pad_to=pad_to))


def no_decode(ca, latents):
    raise AssertionError("CA-only guidance must not trace or call the autoencoder")


def toy_decode(ca, latents):
    coordinates = jnp.broadcast_to(ca[:, None] * 10, (len(ca), 37, 3))
    coordinates = coordinates.at[:, 3, 0].add(7)
    coordinates = coordinates.at[:, 4, 0].add(latents[:, 0])
    return {
        "coordinates": coordinates,
        "atom_mask": jnp.broadcast_to(jnp.arange(37) < 5, (len(ca), 37)),
        "seq_logits": jnp.pad(latents[:, :20], ((0, 0), (1, 126))),
    }


def delta(guidance, ca, latents, features, rows, targets, *, times=(0.5, 0.5), decode=no_decode):
    return guidance.delta(
        ca,
        latents,
        features=features,
        design_rows=jnp.asarray(rows, jnp.int32),
        target_rows=jnp.asarray(targets, jnp.int32),
        times=jnp.asarray(times),
        decode=decode,
        key=KEY,
    )


def objective(guidance, ca, latents, features, rows, targets, *, decode=no_decode):
    out = guidance._output(
        ca,
        latents,
        features=features,
        design_rows=jnp.asarray(rows, jnp.int32),
        target_rows=jnp.asarray(targets, jnp.int32),
        decode=decode,
    )
    return guidance.loss(out.full_sequence[jnp.asarray(rows)], out, key=KEY)[0]


def test_composed_ca_losses_skip_decoder_and_match_finite_differences(on_cpu):
    features = native_features(8, pad_to=10)
    ca = jax.random.normal(KEY, (10, 3)) * 2
    latents = jnp.ones((10, 32))
    rows, targets = list(range(4)), list(range(4, 8))
    template = jax.random.normal(jax.random.key(1), (4, 3)) * 10
    loss = (
        SampledBinderTargetContact()
        + 0.2 * ActualRadiusOfGyration(target_radius=1)
        + 0.3 * TargetTemplateRMSD(template)
    )
    guidance = Guidance(loss, bb_ca=1.0, local_latents=1.0)
    assert not loss.requires_sequence
    assert loss.backbone_atoms == ("CA",)
    assert not guidance.requires_decoder
    update, latent_update = eqx.filter_jit(delta)(guidance, ca, latents, features, rows, targets)
    direction = jax.random.normal(jax.random.key(2), ca.shape).at[8:].set(0)
    step = 1e-3
    measured = (
        objective(guidance, ca + step * direction, latents, features, rows, targets)
        - objective(guidance, ca - step * direction, latents, features, rows, targets)
    ) / (2 * step)
    np.testing.assert_allclose(-(update * direction).sum(), measured, atol=4e-3, rtol=2e-3)
    np.testing.assert_array_equal(update[8:], 0)
    np.testing.assert_array_equal(latent_update, 0)
    before = objective(guidance, ca, latents, features, rows, targets)
    after = objective(guidance, ca + 1e-4 * update, latents, features, rows, targets)
    assert after < before


def test_contact_gradient_has_correct_units_direction_and_fixed_context(on_cpu):
    features = native_features(2, pad_to=4)
    features["is_in_context_conditioning"] = features["is_in_context_conditioning"].at[1].set(True)
    features["atom37_mask"] = features["atom37_mask"].at[1, 1].set(True)
    features["coords"] = features["coords"].at[1, 1, 0].set(20)
    ca = jnp.zeros((4, 3)).at[1, 0].set(100)
    guidance = Guidance(SampledBinderTargetContact(), bb_ca=0.001)
    update, latent_update = delta(guidance, ca, jnp.zeros((4, 32)), features, [0], [1])
    expected = jnp.zeros_like(ca).at[0, 0].set(0.001 * 10 * jax.nn.sigmoid(12.0))
    np.testing.assert_allclose(update, expected, atol=1e-8)
    np.testing.assert_array_equal(latent_update, 0)


class AtomPenalty(OutputLoss):
    @property
    def requirements(self):
        return OutputRequirements(backbone=True, coordinates=True, coordinate_gradients=True)

    @property
    def requires_sequence(self):
        return False

    def __call__(self, sequence, output, *, key):
        value = jnp.where(output.structure_mask[:, None], output.structure_coordinates**2, 0).sum()
        return value, {"squared_atoms": value}


def test_decoded_atom_losses_use_native_slots_and_emit_masks(on_cpu):
    features = native_features(3, pad_to=5)
    features["is_in_context_conditioning"] = features["is_in_context_conditioning"].at[2].set(True)
    features["supports_local_latent"] = features["supports_local_latent"].at[1].set(False)
    ca = jnp.ones((5, 3))
    latents = jnp.ones((5, 32))
    guidance = Guidance(AtomPenalty(), bb_ca=0.001, local_latents=0.01)
    assert guidance.requires_decoder
    out = guidance._output(
        ca, latents, features=features, design_rows=jnp.array([0]), target_rows=jnp.array([1, 2]), decode=toy_decode
    )
    assert out.backbone_coordinates is not None
    assert out.structure_coordinates is not None
    assert out.structure_mask is not None
    np.testing.assert_array_equal(out.backbone_coordinates[0, 3], [11, 10, 10])
    assert out.structure_coordinates.shape == (5 * 37, 3)
    assert not out.structure_mask.reshape(5, 37)[3:].any()
    dc, dz = eqx.filter_jit(lambda c, z: delta(guidance, c, z, features, [0], [1, 2], decode=toy_decode))(ca, latents)
    assert np.linalg.norm(dc[:2]) > 0
    assert np.linalg.norm(dz[0]) > 0
    np.testing.assert_array_equal(dc[2:], 0)
    np.testing.assert_array_equal(dz[1:], 0)


def test_soft_sequence_losses_preserve_alphabet_and_exact_conditions(on_cpu):
    features = native_features(3, pad_to=4)
    features[C_SEQ] = features[C_SEQ].at[1].set(RESIDUE_INDEX["ARG"])
    ca = jnp.ones((4, 3))
    latents = jnp.broadcast_to(jnp.linspace(-2, 2, 32), (4, 32))
    guidance = Guidance(UnigramExcess() + 0.2 * BigramExcess(), bb_ca=0, local_latents=1)
    out = guidance._output(
        ca,
        latents,
        features=features,
        design_rows=jnp.array([0, 1, 2]),
        target_rows=jnp.zeros(0, jnp.int32),
        decode=toy_decode,
    )
    expected = jnp.zeros(20).at[jnp.asarray(PROTEIN_TO_SHARED)].set(jax.nn.softmax(latents[0, :20]))
    np.testing.assert_allclose(out.full_sequence[0], expected, atol=1e-7)
    np.testing.assert_array_equal(out.full_sequence[1], jax.nn.one_hot(PROTEIN_TO_SHARED[1], 20))
    np.testing.assert_array_equal(out.full_sequence[3], 0)
    dc, dz = delta(guidance, ca, latents, features, [0, 1, 2], [], decode=toy_decode)
    assert np.linalg.norm(dz[jnp.array([0, 2])]) > 0
    np.testing.assert_array_equal(dz[1], 0)
    np.testing.assert_array_equal(dz[3], 0)
    np.testing.assert_array_equal(dc, 0)
    direction = jax.random.normal(jax.random.key(3), latents.shape).at[jnp.array([1, 3])].set(0)
    step = 1e-3
    measured = (
        objective(guidance, ca, latents + step * direction, features, [0, 1, 2], [], decode=toy_decode)
        - objective(guidance, ca, latents - step * direction, features, [0, 1, 2], [], decode=toy_decode)
    ) / (2 * step)
    np.testing.assert_allclose(-(dz * direction).sum(), measured, atol=2e-5, rtol=2e-3)


def test_schedule_uses_separate_modality_times_and_skips_inactive_decoder(on_cpu):
    features = native_features(2)
    ca, latents = jnp.ones((2, 3)), jnp.ones((2, 32))
    calls = []

    def decode(c, z):
        jax.debug.callback(lambda: calls.append(1), ordered=True)
        return toy_decode(c, z)

    guidance = Guidance(
        AtomPenalty(),
        bb_ca=GuidanceSchedule(0.001, t_start=0.2, t_end=0.4),
        local_latents=GuidanceSchedule(0.001, t_start=0.6, t_end=0.8),
    )
    run = eqx.filter_jit(lambda t: delta(guidance, ca, latents, features, [0], [1], times=t, decode=decode))
    inactive = jax.block_until_ready(run(jnp.array([0.1, 0.9])))
    assert calls == []
    for leaf in inactive:
        np.testing.assert_array_equal(leaf, 0)
    dc, dz = jax.block_until_ready(run(jnp.array([0.3, 0.3])))
    assert len(calls) == 1
    assert np.linalg.norm(dc) > 0
    np.testing.assert_array_equal(dz, 0)
    dc, dz = jax.block_until_ready(run(jnp.array([0.7, 0.7])))
    assert len(calls) == 2
    assert np.linalg.norm(dz) > 0
    np.testing.assert_array_equal(dc, 0)
    schedule = GuidanceSchedule(2, t_start=0.2, t_end=0.4)
    np.testing.assert_array_equal(jax.vmap(schedule)(jnp.array([0.19, 0.2, 0.4, 0.41])), [0, 2, 2, 0])


def test_delta_is_detached_from_the_denoiser_input_graph(on_cpu):
    features = native_features(3)
    guidance = Guidance(ActualRadiusOfGyration(target_radius=0))
    ca = jax.random.normal(KEY, (3, 3))

    def update(c):
        return delta(guidance, c, jnp.ones((3, 32)), features, [0, 1, 2], [])[0].sum()

    assert np.linalg.norm(delta(guidance, ca, jnp.ones((3, 32)), features, [0, 1, 2], [])[0]) > 0
    np.testing.assert_array_equal(jax.grad(update)(ca), 0)


def test_updates_preserve_state_dtypes_with_float32_strengths(on_cpu):
    features = native_features(3)
    ca = jax.random.normal(KEY, (3, 3)).astype(jnp.bfloat16)
    latents = jnp.ones((3, 32), jnp.bfloat16)
    guidance = Guidance(ActualRadiusOfGyration(target_radius=0), bb_ca=0.001)
    dc, dz = eqx.filter_jit(delta)(guidance, ca, latents, features, [0, 1, 2], [])
    assert dc.dtype == ca.dtype
    assert dz.dtype == latents.dtype
    assert np.isfinite(dc).all()
    assert np.linalg.norm(np.asarray(dc, np.float32)) > 0


@pytest.mark.parametrize("loss", [BinderTargetContact(), PLDDTLoss()])
def test_missing_prediction_heads_are_rejected_before_sampling(loss):
    with pytest.raises(ValueError, match="does not support required outputs"):
        Guidance(loss)


@pytest.mark.parametrize(
    ("scale", "kwargs"),
    [
        (-1, {}),
        (float("nan"), {}),
        (float("inf"), {}),
        (1, {"t_start": -0.1}),
        (1, {"t_end": 1.1}),
        (1, {"t_start": 0.8, "t_end": 0.2}),
    ],
)
def test_invalid_schedules_fail_before_tracing(scale, kwargs):
    with pytest.raises(ValueError, match=r"guidance scale|guidance window"):
        GuidanceSchedule(scale, **kwargs)


def test_guidance_is_applied_after_integration_without_changing_random_streams(tiny_model, on_cpu):
    guidance = Guidance(ActualRadiusOfGyration(target_radius=0), bb_ca=0.001)
    plain = trajectory(tiny_model, 4, key=KEY, cfg=CFG, pad_to=6)
    guided = trajectory(tiny_model, 4, key=KEY, cfg=CFG, pad_to=6, guidance=guidance)
    initial = plain.init(key=jax.random.key(4))
    key = jax.random.key(5)
    base = advance(plain, initial, 0, 1, key)
    actual = advance(guided, initial, 0, 1, key)
    clean = plain.denoised(initial, jnp.int32(0)).coordinates[:, 1] / 10
    xyz = clean[:4] * 10
    rg = jnp.sqrt(jnp.square(xyz - xyz.mean(0)).sum(-1).mean())
    gradient = (xyz - xyz.mean(0)) / (4 * rg) * 10
    expected = jnp.zeros_like(initial.bb_ca).at[:4].set(-0.001 * gradient)
    np.testing.assert_allclose(actual.bb_ca - base.bb_ca, expected, atol=3e-7, rtol=3e-4)
    for a, b in zip(actual[1:-1], base[1:-1], strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(jax.random.key_data(actual.feature_key), jax.random.key_data(base.feature_key))


def test_guided_generate_resumes_and_lookahead_composes(tiny_model, on_cpu):
    key = jax.random.key(6)
    layout, initial_key, steps = jax.random.split(key, 3)
    guidance = Guidance(ActualRadiusOfGyration(target_radius=1), bb_ca=GuidanceSchedule(0.001, t_end=0.8))
    run = trajectory(tiny_model, 4, key=layout, cfg=CFG, pad_to=6, guidance=guidance)
    state = run.init(key=initial_key)
    full = advance(run, state, 0, 4, steps)
    prefix = advance(run, state, 0, 2, steps)
    resumed = advance(run, prefix, 2, 4, steps)
    for a, b in zip(full[:-1], resumed[:-1], strict=True):
        np.testing.assert_array_equal(a, b)
    expected = output(run, full)
    actual = generate(tiny_model, 4, key=key, cfg=CFG, pad_to=6, guidance=guidance, precision="fp32")
    looked = eqx.filter_jit(lambda r, s: r.lookahead(s, jnp.int32(2), key=steps, num_steps=10))(run, prefix)
    for sample in (actual, looked):
        np.testing.assert_allclose(sample.coordinates, expected.coordinates, atol=2e-5, rtol=2e-5)
        np.testing.assert_array_equal(sample.sequence, expected.sequence)


def test_binder_guidance_combines_contacts_compactness_and_target_template(tiny_model, on_cpu):
    target = protein()
    loss = (
        SampledBinderTargetContact()
        + 0.1 * ActualRadiusOfGyration(target_radius=1)
        + 0.2 * TargetTemplateRMSD(jnp.asarray(target.coord[target.atom_name == "CA"]))
    )
    guidance = Guidance(loss, bb_ca=0.001)
    run = trajectory(tiny_model, BinderDesign(target, Range(4, 4)), key=KEY, cfg=CFG, pad_to=8, guidance=guidance)
    assert not guidance.requires_decoder
    np.testing.assert_array_equal(run.target_rows, [4, 5, 6])
    initial = run.init(key=jax.random.key(10))
    key = jax.random.key(11)
    plain = eqx.tree_at(lambda r: r.guidance, run, None)
    baseline = advance(plain, initial, 0, 1, key)
    guided = advance(run, initial, 0, 1, key)
    assert not np.allclose(guided.bb_ca[:4], baseline.bb_ca[:4], atol=1e-7, rtol=0)
    assert not np.allclose(guided.bb_ca[4:7], baseline.bb_ca[4:7], atol=1e-7, rtol=0)
    np.testing.assert_array_equal(guided.bb_ca[7:], 0)
    np.testing.assert_array_equal(guided.local_latents, baseline.local_latents)
    sample = output(run, advance(run, guided, 1, 4, key))
    assert np.isfinite(sample.coordinates).all()
    np.testing.assert_array_equal(sample.residue_type[4:7], RESIDUE_INDEX["ALA"])
    assert not sample.atom_mask[7:].any()


def test_zero_strength_preserves_unguided_sampling(tiny_model, on_cpu):
    key = jax.random.key(7)
    guidance = Guidance(ActualRadiusOfGyration(target_radius=0), bb_ca=0, local_latents=0)
    expected = generate(tiny_model, 4, key=key, cfg=CFG, precision="fp32")
    actual = generate(tiny_model, 4, key=key, cfg=CFG, guidance=guidance, precision="fp32")
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("loss", [UnigramExcess(), AtomPenalty()])
def test_real_decoder_provides_finite_latent_gradients(tiny_model, loss, on_cpu):
    guidance = Guidance(loss, bb_ca=0.001, local_latents=0.001)
    run = trajectory(tiny_model, 4, key=KEY, cfg=CFG, pad_to=6, guidance=guidance)
    state = run.init(key=jax.random.key(8))

    @eqx.filter_jit
    def compute(r, s):
        return guidance.delta(
            s.bb_ca,
            s.local_latents,
            features=r.features,
            design_rows=r.design_rows,
            target_rows=r.target_rows,
            times=jnp.array([0.5, 0.5]),
            decode=lambda c, z: r._decode(s._replace(bb_ca=c, local_latents=z)),
            key=KEY,
        )

    dc, dz = compute(run, state)
    assert np.isfinite(dc).all()
    assert np.isfinite(dz).all()
    assert np.linalg.norm(dz[:4]) > 0
    np.testing.assert_array_equal(dc[4:], 0)
    np.testing.assert_array_equal(dz[4:], 0)


class SequenceObjective(BatchLoss):
    def __call__(self, x, *, key):
        return jnp.square(x[..., 0] - 0.4).sum(-1), {}


def test_guidance_runs_inside_batched_beam_search(tiny_model, on_cpu):
    run = trajectory(
        tiny_model,
        4,
        key=KEY,
        cfg=CFG,
        pad_to=6,
        guidance=Guidance(ActualRadiusOfGyration(target_radius=1), bb_ca=0.001),
    )
    result = beam_search(
        run,
        Refolded(sample_sequence, SequenceObjective()),
        key=jax.random.key(9),
        checkpoints=(2, 4),
        beam_width=2,
        n_branch=2,
        batch_size=2,
        reward_batch_size=1,
        lookahead_steps=2,
    )
    best = result.best(2)
    assert np.isfinite(best.values).all()
    assert np.isfinite(best.samples.coordinates).all()
    assert not np.asarray(best.samples.atom_mask)[:, 4:].any()
