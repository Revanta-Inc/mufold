from dataclasses import replace

import jax
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.design import PairContacts
from mufold.steering import SteeringConfig


def check_prediction(predict, steered_predict, model, job, **options):
    objective = PairContacts([[0, 2], [1, 3]], cutoff=6.0, contact=[True, False])
    key = jax.random.key(41)
    plain = predict(model, job, key=key, **options)
    zero, report = steered_predict(model, job, objective=objective, config=SteeringConfig(steps=0), key=key, **options)
    if hpf_jax.active_backend() == "mlx":
        # Plain prediction runs the trunk on MLX GPU while steered_predict uses JAX autodiff on CPU.
        np.testing.assert_allclose(plain.coords, zero.coords, atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(
            plain.distogram_distribution.logits, zero.distogram_distribution.logits, atol=1e-3, rtol=1e-3
        )
    else:
        np.testing.assert_array_equal(plain.coords, zero.coords)
        np.testing.assert_array_equal(plain.distogram_distribution.logits, zero.distogram_distribution.logits)
    np.testing.assert_array_equal(plain.ranking, zero.ranking)
    assert report.steps == 0
    # One round and one pass, so the reported loss is the one being minimized.
    config = SteeringConfig(steps=3, lr=0.01, rounds=1, lookahead=1)
    result, report = steered_predict(model, job, objective=objective, config=config, key=key, **options)
    assert type(result) is type(plain)
    assert result.coords.shape == plain.coords.shape
    assert np.isfinite(np.asarray(result.coords)).all()
    assert report.steps > 0
    assert report.loss_before_release < report.loss_at_zero_offset
    assert np.isfinite(report.loss_after_release)
    assert report.probabilities_after.shape == (2,)
    assert report.sampled_pair_distances.shape == (result.n_sample, 2)
    assert report.sampled_pair_satisfied.shape == (result.n_sample, 2)
    assert np.isfinite(report.sampled_pair_distances).all()
    np.testing.assert_array_equal(result.distogram_distribution.boundaries, plain.distogram_distribution.boundaries)
    n = result.distogram_distribution.logits.shape[0]
    np.testing.assert_array_equal(result.distogram_distribution.asym_id, result.job.features["asym_id"][:n])
    samples = result.samples()
    assert len(samples) == result.n_sample
    assert all(np.isfinite(sample.atoms.coord).all() for sample in samples)
    repeat, repeated = steered_predict(
        model,
        job,
        objective=objective,
        config=replace(config, probe_releases=(2, 4)),
        key=key,
        **options,
    )
    if hpf_jax.active_backend() == "mlx":
        # Metal scatter-add atomics have non-deterministic float reduction order (~1e-5 relative).
        np.testing.assert_allclose(result.coords, repeat.coords, atol=5e-3, rtol=1e-3)
    else:
        np.testing.assert_array_equal(result.coords, repeat.coords)
    np.testing.assert_array_equal(report.loss_curve, repeated.loss_curve)
    assert set(repeated.release_metrics) == {2, 4}
    for metrics in repeated.release_metrics.values():
        assert np.isfinite(metrics["pair_probability"]).all()
    return result, report
