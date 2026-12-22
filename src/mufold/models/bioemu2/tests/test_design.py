import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Assembly, Protein
from mufold.design import BinderTargetContact
from mufold.design.evaluation import EvaluationOptions
from mufold.models.bioemu2.data import features_for_job
from mufold.models.bioemu2.design import BioEmu2DesignLoss
from mufold.models.bioemu2.design_features import BioEmu2DesignFeatures, binder_rows_of_chain
from mufold.models.bioemu2.distogram import distogram_bin_centers, distogram_boundaries
from mufold.models.bioemu2.sampler import draw_sampler_noise, sample_structures, sampler_from_preset
from mufold.models.proton_potts import AcidOnLoss, ProtonPottsMPNN
from mufold.models.proton_potts.tests.fixture_params import parameter
from mufold.models.proton_potts.weights import expected_shapes
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.tests._helpers import one_hot_sequence, soft_probabilities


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


def test_distogram_grid_overrides_and_cutoff_limits(model):
    f = _df(_job())

    def loss(cutoff=8.0, **options):
        return BioEmu2DesignLoss(model, f, output_loss=BinderTargetContact(contact_distance=cutoff), **options)

    grids = (
        ({}, distogram_bin_centers(5), distogram_boundaries(5)),
        ({"bins": [1, 5, 10, 15, 30], "boundaries": [3, 7, 12, 20]}, [1, 5, 10, 15, 30], [3, 7, 12, 20]),
    )
    for override, bins, boundaries in grids:
        options = {f"distogram_{name}": np.asarray(values, np.float32) for name, values in override.items()}
        built = loss(float(boundaries[-1]), **options)
        np.testing.assert_array_equal(built.distogram_bins, bins)
        np.testing.assert_array_equal(built.distogram_boundaries, boundaries)
        with pytest.raises(ValueError, match="last finite bin boundary"):
            loss(float(boundaries[-1]) + 0.1, **options)
        for name, values in options.items():
            with pytest.raises(ValueError, match="both"):
                loss(**{name: values})


@pytest.mark.parametrize("preset", ["edm_gd", "edm_fk", "edm_fkc"])
def test_guided_samplers_are_rejected(model, preset):
    with pytest.raises(ValueError, match=preset):
        BioEmu2DesignLoss(model, _df(_job()), output_loss=BinderTargetContact(), sampler=sampler_from_preset(preset))


def test_proton_potts_objective_uses_shared_backbones_without_coordinate_gradients(model):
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
    x, key = soft_probabilities("GW", sharpness=0.7), jax.random.key(51)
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
    assert np.isfinite(val)
    assert np.isfinite(grad).all()
    assert float(jnp.linalg.norm(grad)) > 0.0
