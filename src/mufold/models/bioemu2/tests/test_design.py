import os
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Assembly, Protein
from mufold.convert import load_weights
from mufold.design import BinderTargetContact, SampledBinderTargetContact
from mufold.design.evaluation import EvaluationOptions, GradientPolicy
from mufold.models.bioemu2 import BioEmu2
from mufold.models.bioemu2.config import tiny_config
from mufold.models.bioemu2.data import features_for_job
from mufold.models.bioemu2.design import BioEmu2DesignLoss
from mufold.models.bioemu2.design_features import BioEmu2DesignFeatures, binder_rows_of_chain
from mufold.models.bioemu2.distogram import distogram_bin_centers, distogram_boundaries
from mufold.models.bioemu2.sampler import draw_sampler_noise, sample_structures
from mufold.tests._helpers import one_hot_sequence


@pytest.fixture(scope="module")
def model():
    arr = dict(np.load(Path(__file__).parent / "fixtures/model.npz"))
    w = {k.removeprefix("weight."): v for k, v in arr.items() if k.startswith("weight.")}
    return load_weights(eqx.filter_eval_shape(BioEmu2, tiny_config(), key=jax.random.key(0)), w)


@pytest.fixture(scope="module", autouse=True)
def precision():
    with jax.default_matmul_precision("highest"):
        yield


def _job(binder="GW", target="DC"):
    return features_for_job(Assembly([Protein(target, ids="T"), Protein(binder, ids="B")]), window_size=4)


def _df(job):
    return BioEmu2DesignFeatures(job, binder_rows_of_chain(job, "B"), window_size=4, straight_through=frozenset())


def test_native_sampler_matches_design_buffer_on_real_atoms(model):
    job = _job()
    f = _df(job)
    feats = f(f.full_sequence[f.binder_rows])[0]
    native = jax.tree.map(jnp.asarray, job.features)
    ev = eqx.filter_jit(lambda m, inp: m.trunk(inp, kernel="xla"))
    draws = draw_sampler_noise(jax.random.key(12), num_samples=2, num_steps=2, n_atoms=f.capacity)
    short = draws._replace(
        init_noise=draws.init_noise[:, : job.n_allocated_atom], noise=draws.noise[:, :, : job.n_allocated_atom]
    )
    samp = eqx.filter_jit(
        lambda m, inp, t, d: sample_structures(
            m, inp, t, key=jax.random.key(0), num_samples=2, sampling_steps=2, draws=d
        )
    )
    adapted, actual = samp(model, feats, ev(model, feats), draws), samp(model, native, ev(model, native), short)
    np.testing.assert_allclose(adapted[:, : job.n_atom], actual[:, : job.n_atom], atol=5e-4, rtol=3e-5)
    assert (
        np.linalg.norm(np.asarray(adapted[:, : job.n_atom] - actual[:, : job.n_atom]))
        / np.linalg.norm(np.asarray(actual[:, : job.n_atom]))
        < 1e-5
    )


def test_default_distogram_design_and_explicit_overrides(model):
    f = _df(_job())
    default = BioEmu2DesignLoss(model, f, output_loss=BinderTargetContact(), kernel="xla", sampling_steps=2)
    np.testing.assert_array_equal(default.distogram_boundaries, distogram_boundaries(5))
    np.testing.assert_array_equal(default.distogram_bins, distogram_bin_centers(5))
    bins, edges = np.array([1, 5, 10, 15, 30], np.float32), np.array([3, 7, 12, 20], np.float32)
    override = BioEmu2DesignLoss(
        model, f, output_loss=BinderTargetContact(), kernel="xla", distogram_bins=bins, distogram_boundaries=edges
    )
    np.testing.assert_array_equal(override.distogram_bins, bins)
    np.testing.assert_array_equal(override.distogram_boundaries, edges)
    for kw in ({"distogram_bins": bins}, {"distogram_boundaries": edges}):
        with pytest.raises(ValueError, match="both"):
            BioEmu2DesignLoss(model, f, output_loss=BinderTargetContact(), **kw)
    for values, bounds, last in ((None, None, 22), (bins, edges, 20)):
        BioEmu2DesignLoss(
            model,
            f,
            output_loss=BinderTargetContact(contact_distance=last),
            distogram_bins=values,
            distogram_boundaries=bounds,
        )
        with pytest.raises(ValueError, match="last finite bin boundary"):
            BioEmu2DesignLoss(
                model,
                f,
                output_loss=BinderTargetContact(contact_distance=last + 0.1),
                distogram_bins=values,
                distogram_boundaries=bounds,
            )


def test_proton_potts_objective_uses_shared_backbones_without_coordinate_gradients(model):
    from mufold.models.proton_potts import AcidOnLoss, ProtonPottsMPNN
    from mufold.models.proton_potts.tests.fixture_params import parameter
    from mufold.models.proton_potts.weights import expected_shapes

    proton = ProtonPottsMPNN({k: jnp.asarray(parameter(k, s)) for k, s in expected_shapes().items()})
    f = _df(_job("GW", "DH"))
    loss = BioEmu2DesignLoss(
        model,
        f,
        output_loss=AcidOnLoss(proton, switch_sites=((1, "HIS-P"),)),
        num_samples=2,
        sampling_steps=2,
        kernel="xla",
        remat=False,
    )
    x, key = f.full_sequence[f.binder_rows] * 0.7 + 0.3 / 20, jax.random.key(51)
    coords = jax.random.normal(key, (2, f.capacity, 3))
    (val, metrics), grad = eqx.filter_jit(
        jax.value_and_grad(lambda p: loss.evaluate_one(p, key=key, coordinates=coords), has_aux=True)
    )(x)
    assert np.isfinite(val)
    assert np.isfinite(grad).all()
    assert float(jnp.linalg.norm(grad)) > 1e-7
    assert metrics["samples"]["acid_valid_inputs"].all()
    assert metrics["samples"]["acid_binding_gap"].shape == (2,)


def test_design_features_support_unknown_residue_x_on_binder_and_target(model):
    job = _job("XX", "DX")
    df = BioEmu2DesignFeatures(job, binder_rows_of_chain(job, "B"), window_size=4)
    feats, full, _ = df(jnp.asarray(one_hot_sequence("GW")))
    assert int(jnp.argmax(feats["res_type"][1])) == 22
    assert int(jnp.argmax(feats["msa"][0, 1])) == 22
    np.testing.assert_array_equal(np.asarray(full[1]), np.zeros(20))
    tx = np.asarray(feats["atom_mask"]) & (np.asarray(feats["token_idx_at_atom"]) == 1)
    assert int(tx.sum()) == 5
    assert np.all(np.asarray(feats["residue_type"])[tx] == 22)
    loss = BioEmu2DesignLoss(
        model, df, output_loss=BinderTargetContact(), kernel="xla", evaluation=EvaluationOptions(remat=False)
    )
    val, grad = eqx.filter_jit(jax.value_and_grad(lambda p: loss.evaluate_one(p, key=jax.random.key(0))[0]))(
        jnp.full((2, 20), 0.05)
    )
    assert np.isfinite(float(val))
    assert np.isfinite(np.asarray(grad)).all()
    assert float(jnp.linalg.norm(grad)) > 0.0


@pytest.mark.slow
def test_released_designer_has_finite_nonzero_coordinate_gradients():
    from mufold.design import batch_value_and_grad
    from mufold.models.bioemu2.predict import load_model

    path = os.environ.get("BIOEMU2_TEST_CHECKPOINT")
    if path is None:
        pytest.skip("set BIOEMU2_TEST_CHECKPOINT to the converted preview file")
    job = features_for_job(Assembly([Protein("DH", ids="T"), Protein("GW", ids="B")]))
    df = BioEmu2DesignFeatures(job, binder_rows_of_chain(job, "B"))
    loss = BioEmu2DesignLoss(
        load_model(path).result(),
        df,
        output_loss=SampledBinderTargetContact(),
        sampling_steps=4,
        num_samples=2,
        gradients=GradientPolicy(coordinate_gradients=True),
        kernel="xla",
    )
    seq = (0.9 * df.full_sequence[df.binder_rows] + 0.1 / 20)[None]
    with jax.default_matmul_precision("highest"):
        (vals, metrics), grad = batch_value_and_grad(loss, seq, jax.random.split(jax.random.key(23), 1))
    assert np.isfinite(vals).all()
    assert np.isfinite(grad).all()
    assert np.all(np.linalg.norm(grad, axis=-1) > 1e-7)
    assert metrics["samples"]["target_contact"].shape == (1, 2)
