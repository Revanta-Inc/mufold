from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.design import OutputRequirements, TargetTemplateDistogram, TargetTemplateRMSD
from mufold.tests._design import output_for

BINDER, TARGET, BINS = 5, 9, 64
N = BINDER + TARGET
KEY = jax.random.key(0)


def template_points():
    return jnp.cumsum(jax.random.normal(jax.random.key(3), (TARGET, 3)) * 2.2, axis=0)


def sharp_logits(distances, bins, *, wrong=False):
    nearest = jnp.argmin(jnp.abs(distances[..., None] - bins), axis=-1)
    chosen = (BINS - 1 - nearest) if wrong else nearest
    return 12.0 * jax.nn.one_hot(chosen, BINS)


def distogram_output(template, *, wrong=False):
    noise = jax.random.normal(jax.random.key(1), (N, N, BINS))
    output = output_for(noise, BINDER)
    distances = jnp.sqrt(jnp.square(template[:, None] - template[None]).sum(-1))
    block = sharp_logits(distances, output.distogram_bins, wrong=wrong)
    logits = noise.at[BINDER:, BINDER:].set(block)
    return replace(output, distogram_logits=logits)


def test_a_distogram_that_describes_the_template_scores_low_and_one_that_does_not_scores_high():
    template = template_points()
    loss = TargetTemplateDistogram(template)
    seq = jnp.zeros((BINDER, 20))
    good, metrics = loss(seq, distogram_output(template), key=KEY)
    bad, _ = loss(seq, distogram_output(template, wrong=True), key=KEY)
    assert good < 0.01
    assert bad > 5
    assert metrics["template_distogram"] == good
    assert metrics["template_distance_mae"] < 2.0


def test_the_distogram_term_reads_only_the_target_block_and_follows_the_rows():
    template = template_points()
    loss = TargetTemplateDistogram(template)
    seq = jnp.zeros((BINDER, 20))
    output = distogram_output(template)
    value = loss(seq, output, key=KEY)[0]
    scrambled = replace(output, distogram_logits=output.distogram_logits.at[:BINDER].set(0.0))
    np.testing.assert_allclose(loss(seq, scrambled, key=KEY)[0], value)
    indices = jax.random.permutation(jax.random.key(7), N + 4)[:N]
    padded = jnp.zeros((N + 4, N + 4, BINS)).at[indices[:, None], indices[None, :]].set(output.distogram_logits)
    moved = replace(
        output_for(padded, BINDER),
        binder_rows=indices[:BINDER],
        target_rows=indices[BINDER:],
        token_mask=jnp.zeros(N + 4, bool).at[indices].set(True),
    )
    np.testing.assert_allclose(loss(seq, moved, key=KEY)[0], value)


def test_unresolved_rows_and_far_pairs_are_left_out():
    template = template_points()
    output = distogram_output(template, wrong=True)
    seq = jnp.zeros((BINDER, 20))
    everything = TargetTemplateDistogram(template)(seq, output, key=KEY)[0]
    mask = jnp.arange(TARGET) < 6
    first = TargetTemplateDistogram(template, mask)(seq, output, key=KEY)[0]
    nan_rows = TargetTemplateDistogram(template.at[6:].set(jnp.nan))(seq, output, key=KEY)[0]
    np.testing.assert_allclose(first, nan_rows)
    assert np.isfinite(nan_rows)
    wrong_bins = TargetTemplateDistogram(template, cutoff=6.0)(seq, output, key=KEY)[0]
    assert np.isfinite(wrong_bins)
    assert float(everything) > 0
    none = TargetTemplateDistogram(template, jnp.zeros(TARGET, bool))(seq, output, key=KEY)[0]
    assert none == 0.0


def test_the_distogram_gradient_raises_the_templates_bin():
    template = template_points()
    loss = TargetTemplateDistogram(template)
    output = distogram_output(template, wrong=True)
    seq = jnp.zeros((BINDER, 20))

    def value(logits):
        return loss(seq, replace(output, distogram_logits=logits), key=KEY)[0]

    grad = jax.grad(value)(output.distogram_logits)
    stepped = output.distogram_logits - 5.0 * grad
    assert value(stepped) < value(output.distogram_logits)
    assert not jnp.any(grad[:BINDER])


def test_the_distogram_term_needs_a_distogram_and_one_row_per_target_row():
    template = template_points()
    output = distogram_output(template)
    seq = jnp.zeros((BINDER, 20))
    assert TargetTemplateDistogram(template).requirements == OutputRequirements(distogram=True)
    with pytest.raises(ValueError, match="one template row per target row"):
        TargetTemplateDistogram(template[:-1])(seq, output, key=KEY)
    with pytest.raises(ValueError, match="requires distogram"):
        TargetTemplateDistogram(template)(seq, replace(output, distogram_logits=None), key=KEY)
    combined = 2 * TargetTemplateDistogram(template)
    value = combined(seq, output, key=KEY)[0]
    np.testing.assert_allclose(value, 2 * TargetTemplateDistogram(template)(seq, output, key=KEY)[0])


def structure_output(template, *, noise=0.0, offset=0.0):
    rotation = jnp.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    target = template @ rotation.T + jnp.array([10.0, -4.0, 7.0]) + offset
    target = target + noise * jax.random.normal(jax.random.key(11), target.shape)
    backbone = jnp.zeros((N, 4, 3)).at[BINDER:, 1].set(target)
    backbone = backbone.at[:BINDER, 1].set(jax.random.normal(jax.random.key(12), (BINDER, 3)) * 30)
    output = output_for(jax.random.normal(jax.random.key(1), (N, N, BINS)), BINDER)
    return replace(output, backbone_coordinates=backbone, backbone_mask=jnp.ones((N, 4)))


def test_a_rigidly_moved_template_has_no_rmsd_and_a_distorted_one_has_the_distortion():
    template = template_points()
    loss = TargetTemplateRMSD(template)
    seq = jnp.zeros((BINDER, 20))
    exact, metrics = loss(seq, structure_output(template), key=KEY)
    assert exact < 1e-3
    assert metrics["template_rmsd"] == exact
    moved = structure_output(template).backbone_coordinates.at[BINDER + 4, 1, 2].add(3.0)
    value = loss(seq, replace(structure_output(template), backbone_coordinates=moved), key=KEY)[0]
    assert 0.5 < float(value) < 3.0 / np.sqrt(TARGET) + 1e-3


def test_the_rmsd_ignores_unresolved_rows_and_a_tolerance_makes_a_hinge():
    template = template_points()
    seq = jnp.zeros((BINDER, 20))
    output = structure_output(template, noise=0.4)
    plain = TargetTemplateRMSD(template)(seq, output, key=KEY)[0]
    assert plain > 0.1
    assert TargetTemplateRMSD(template, tolerance=float(plain) + 0.01)(seq, output, key=KEY)[0] == 0.0
    np.testing.assert_allclose(
        TargetTemplateRMSD(template, tolerance=0.1)(seq, output, key=KEY)[0], plain - 0.1, rtol=1e-5
    )
    bad = template.at[3].set(template[3] + 20.0)
    outlier = TargetTemplateRMSD(bad)(seq, structure_output(template), key=KEY)[0]
    masked = TargetTemplateRMSD(bad, mask=jnp.arange(TARGET) != 3)(seq, structure_output(template), key=KEY)[0]
    nan_row = TargetTemplateRMSD(bad.at[3].set(jnp.nan))(seq, structure_output(template), key=KEY)[0]
    assert outlier > 2.0
    assert masked < 1e-3
    np.testing.assert_allclose(masked, nan_row, atol=1e-6)


def test_the_rmsd_gradient_pulls_the_target_toward_the_template():
    template = template_points()
    seq = jnp.zeros((BINDER, 20))
    loss = TargetTemplateRMSD(template)
    output = structure_output(template, noise=1.0)

    def value(backbone):
        return loss(seq, replace(output, backbone_coordinates=backbone), key=KEY)[0]

    grad = jax.grad(value)(output.backbone_coordinates)
    assert jnp.all(jnp.isfinite(grad))
    assert not jnp.any(grad[:BINDER])
    assert not jnp.any(grad[:, [0, 2, 3]])
    stepped = output.backbone_coordinates - 2.0 * grad
    assert value(stepped) < value(output.backbone_coordinates)
    target = output.backbone_coordinates[BINDER:, 1]
    force, torque = grad[BINDER:, 1].sum(0), jnp.cross(target - target.mean(0), grad[BINDER:, 1]).sum(0)
    np.testing.assert_allclose(force, 0.0, atol=1e-5)
    np.testing.assert_allclose(torque, 0.0, atol=1e-4)


def test_the_rmsd_term_asks_for_coordinate_gradients_and_checks_its_inputs():
    template = template_points()
    loss = TargetTemplateRMSD(template)
    assert loss.requirements == OutputRequirements(backbone=True, coordinate_gradients=True)
    seq = jnp.zeros((BINDER, 20))
    output = structure_output(template)
    with pytest.raises(ValueError, match="requires backbone"):
        loss(seq, replace(output, backbone_coordinates=None), key=KEY)
    with pytest.raises(ValueError, match="one template row per target row"):
        TargetTemplateRMSD(template[:-1])(seq, output, key=KEY)
    noisy = structure_output(template, noise=0.7)
    jitted = jax.jit(lambda out: loss(seq, out, key=KEY)[0])(noisy)
    np.testing.assert_allclose(jitted, loss(seq, noisy, key=KEY)[0], rtol=1e-5)
