import os
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.alphabet import AMINO_ACIDS
from mufold.convert import load_weights
from mufold.design import ActualRadiusOfGyration, BinderTargetContact, PLDDTLoss, SampledBinderTargetContact
from mufold.design.evaluation import EvaluationOptions, GradientPolicy
from mufold.design.outputs import OutputRequirements, validate_output
from mufold.design.structure import OutputLoss
from mufold.design.validation import check_batch_independence, check_directional_derivatives, tangent_direction
from mufold.models.bioemu2 import BioEmu2
from mufold.models.bioemu2.config import tiny_config
from mufold.models.bioemu2.data import Assembly, Protein, features_for_job
from mufold.models.bioemu2.design import BioEmu2DesignLoss
from mufold.models.bioemu2.design_features import BioEmu2DesignFeatures, binder_rows_of_chain
from mufold.models.bioemu2.distogram import distogram_bin_centers, distogram_boundaries
from mufold.models.bioemu2.sampler import SamplerConfig, draw_sampler_noise, sample_structures

FIXTURE = Path(__file__).parent / "fixtures/model.npz"


@pytest.fixture(scope="module")
def model():
    arrays = dict(np.load(FIXTURE))
    weights = {k.removeprefix("weight."): v for k, v in arrays.items() if k.startswith("weight.")}
    return load_weights(eqx.filter_eval_shape(BioEmu2, tiny_config(), key=jax.random.key(0)), weights)


@pytest.fixture(scope="module", autouse=True)
def precision():
    with jax.default_matmul_precision("highest"):
        yield


def prepared(binder="AGW", target="DCH"):
    return features_for_job(
        Assembly([Protein(target, ids="T"), Protein(binder, ids="B")], name="design"), window_size=4
    )


def design_features(job):
    return BioEmu2DesignFeatures(job, binder_rows_of_chain(job, "B"), window_size=4, straight_through=frozenset())


def soft_sequence(features):
    hard = features.full_sequence[features.binder_rows]
    return hard * 0.7 + 0.3 / 20


def contact_loss(model, features, **kwargs):
    return BioEmu2DesignLoss(
        model,
        features,
        output_loss=BinderTargetContact(),
        kernel="xla",
        sampling_steps=2,
        **kwargs,
    )


@pytest.mark.parametrize("binder", ["AGW", "G", "WRA"])
def test_hard_design_topology_and_trunk_equal_native_rebuilding(model, binder):
    job = prepared(binder)
    f = design_features(prepared("G" * len(binder)))
    hard = jax.nn.one_hot(jnp.asarray([AMINO_ACIDS.index(aa) for aa in binder]), 20)
    feats, full, bb = f(hard)
    n = job.n_atom
    for key in ("template_coords", "element", "charge", "name_encoding", "token_idx_at_atom", "ref_space_uid"):
        np.testing.assert_array_equal(feats[key][:n], job.features[key][:n], err_msg=key)
    np.testing.assert_array_equal(feats["res_type"].argmax(-1), job.features["res_type"])
    np.testing.assert_array_equal(feats["msa"], job.features["msa"])
    np.testing.assert_allclose(feats["profile"], job.features["profile"])
    assert int(feats["atom_pad_mask"].sum()) == n
    assert np.all(feats["atom_pad_mask"][bb])
    native = jax.tree.map(jnp.asarray, job.features)
    evaluate = eqx.filter_jit(lambda m, f: m.trunk(f, kernel="xla"))
    a, b = evaluate(model, feats), evaluate(model, native)
    for field in ("s_inputs", "single", "pair", "distogram"):
        np.testing.assert_allclose(getattr(a, field), getattr(b, field), atol=2e-6, rtol=2e-5, err_msg=field)
    np.testing.assert_array_equal(full[f.binder_rows], hard)


def test_native_sampler_matches_design_buffer_on_real_atoms(model):
    job = prepared("GW", "DC")
    f = design_features(job)
    feats, _, _ = f(f.full_sequence[f.binder_rows])
    native = jax.tree.map(jnp.asarray, job.features)
    evaluate = eqx.filter_jit(lambda m, f: m.trunk(f, kernel="xla"))
    adapted_trunk, native_trunk = evaluate(model, feats), evaluate(model, native)
    draws = draw_sampler_noise(jax.random.key(12), num_samples=2, num_steps=2, n_atoms=f.capacity)
    short = draws._replace(
        init_noise=draws.init_noise[:, : job.n_allocated_atom], noise=draws.noise[:, :, : job.n_allocated_atom]
    )
    sample = eqx.filter_jit(
        lambda m, f, t, d: sample_structures(
            m,
            f,
            t,
            key=jax.random.key(0),
            num_samples=2,
            sampling_steps=2,
            draws=d,
        )
    )
    adapted = sample(model, feats, adapted_trunk, draws)
    actual = sample(model, native, native_trunk, short)
    # The first denoising step amplifies padding-dependent reduction noise.
    np.testing.assert_allclose(adapted[:, : job.n_atom], actual[:, : job.n_atom], atol=5e-4, rtol=3e-5)
    relative = np.linalg.norm(np.asarray(adapted[:, : job.n_atom] - actual[:, : job.n_atom]))
    assert relative / np.linalg.norm(np.asarray(actual[:, : job.n_atom])) < 1e-5


def test_unsupported_confidence_and_stopped_coordinate_objectives_fail_early(model):
    f = design_features(prepared())
    for objective, message in (
        (PLDDTLoss(), "plddt"),
        (ActualRadiusOfGyration(5), "coordinate_gradients"),
    ):
        with pytest.raises(ValueError, match=message):
            BioEmu2DesignLoss(model, f, output_loss=objective)


def test_default_distogram_design_and_explicit_overrides(model):
    f = design_features(prepared("GW", "DC"))
    default = contact_loss(model, f)
    np.testing.assert_array_equal(default.distogram_boundaries, distogram_boundaries(5))
    np.testing.assert_array_equal(default.distogram_bins, distogram_bin_centers(5))
    bins = np.array([1, 5, 10, 15, 30], np.float32)
    boundaries = np.array([3, 7, 12, 20], np.float32)
    override = contact_loss(model, f, distogram_bins=bins, distogram_boundaries=boundaries)
    np.testing.assert_array_equal(override.distogram_bins, bins)
    np.testing.assert_array_equal(override.distogram_boundaries, boundaries)
    with pytest.raises(ValueError, match="both"):
        contact_loss(model, f, distogram_bins=bins)
    with pytest.raises(ValueError, match="both"):
        contact_loss(model, f, distogram_boundaries=boundaries)
    for values, edges, last in ((None, None, 22), (bins, boundaries, 20)):
        BioEmu2DesignLoss(
            model,
            f,
            output_loss=BinderTargetContact(contact_distance=last),
            distogram_bins=values,
            distogram_boundaries=edges,
        )
        with pytest.raises(ValueError, match="last finite bin boundary"):
            BioEmu2DesignLoss(
                model,
                f,
                output_loss=BinderTargetContact(contact_distance=last + 0.1),
                distogram_bins=values,
                distogram_boundaries=edges,
            )


def test_contact_gradient_and_independent_batches_use_shared_evaluation(model):
    f = design_features(prepared("GW", "DC"))
    loss = contact_loss(model, f, evaluation=EvaluationOptions(remat=False))
    x = soft_sequence(f)
    k = jax.random.key(4)
    forward = eqx.filter_jit(lambda loss, x: loss.evaluate_one(x, key=k)[0])
    derivative = eqx.filter_jit(jax.value_and_grad(lambda x: forward(loss, x)))(x)
    value, grad = derivative
    assert np.isfinite(value)
    assert np.all(np.linalg.norm(grad, axis=-1) > 1e-7)
    direction = tangent_direction(jax.random.normal(jax.random.key(9), x.shape))
    check_directional_derivatives(
        lambda p: forward(loss, p), x, grad, direction, preserve_argmax=True, atol=2e-5, rtol=0.03
    )
    xs = jnp.stack([x, x.at[0].set(jnp.roll(x[0], 1))])
    alternative = contact_loss(model, f, evaluation=EvaluationOptions(batch_size=None, remat=False))
    check_batch_independence(loss, xs, jax.random.split(k, 2), alternative=alternative, atol=2e-6, rtol=3e-5)


class BackboneSequenceLoss(OutputLoss):
    @property
    def requirements(self):
        return OutputRequirements(backbone=True, coordinates=True, ligand_context=True, sidechain_context=True)

    def __call__(self, sequence, output, *, key):
        del key
        xyz = output.backbone_coordinates[output.binder_rows, 1]
        score = jnp.sum(sequence * jnp.arange(20)[None] * xyz[:, :1]) / len(sequence)
        return score, {"score": score}


def test_supplied_structures_average_inside_each_design_and_keep_direct_sequence_gradients(model):
    f = design_features(prepared("GW", "DC"))
    loss = BioEmu2DesignLoss(
        model, f, output_loss=BackboneSequenceLoss(), num_samples=2, sampling_steps=2, kernel="xla", remat=False
    )
    x, key = soft_sequence(f), jax.random.key(11)
    coordinates = jnp.arange(2 * f.capacity * 3, dtype=jnp.float32).reshape(2, f.capacity, 3) / 20
    fn = eqx.filter_jit(lambda loss, p, xyz: loss.evaluate_one(p, key=key, coordinates=xyz))
    value, metrics = fn(loss, x, coordinates)
    np.testing.assert_allclose(value, metrics["samples"]["score"].mean(), atol=1e-5)
    assert metrics["samples"]["score"].shape == (2,)
    one = BioEmu2DesignLoss(model, f, output_loss=BackboneSequenceLoss(), sampling_steps=2, kernel="xla", remat=False)
    expected = [fn(one, x, coordinates[i : i + 1])[0] for i in range(2)]
    np.testing.assert_allclose(value, jnp.mean(jnp.stack(expected)), atol=1e-5)
    gradient = eqx.filter_jit(jax.grad(lambda p: fn(loss, p, coordinates)[0]))(x)
    check_directional_derivatives(
        lambda p: fn(loss, p, coordinates)[0],
        x,
        gradient,
        tangent_direction(jax.random.normal(key, x.shape)),
        preserve_argmax=True,
        atol=3e-3,
        rtol=0.02,
    )
    state = loss.trunk(x, key=key)
    output = loss.output(state, coordinates[0], requirements=loss.terms.requirements)
    validate_output(output, loss.terms.requirements, check_values=True)
    assert output.plddt_token is None
    assert output.pae is None
    assert output.sidechain_context is not None
    assert int(output.sidechain_context.mask.sum()) > 0


def test_coordinate_gradient_policy_and_finite_differences_through_sampling(model):
    f = design_features(prepared("GW", "DC"))
    loss = BioEmu2DesignLoss(
        model,
        f,
        output_loss=SampledBinderTargetContact(),
        sampling_steps=2,
        kernel="xla",
        remat=True,
        gradients=GradientPolicy(coordinate_gradients=True),
        sampler=SamplerConfig(alignment_reverse_diff=True, step_scale=1.5),
    )
    x, key = soft_sequence(f), jax.random.key(15)
    fn = eqx.filter_jit(lambda loss, p: loss.evaluate_one(p, key=key)[0])
    gradient = eqx.filter_jit(jax.grad(lambda p: fn(loss, p)))(x)
    assert np.isfinite(gradient).all()
    assert float(jnp.linalg.norm(gradient)) > 1e-6
    check_directional_derivatives(
        lambda p: fn(loss, p),
        x,
        gradient,
        tangent_direction(jax.random.normal(key, x.shape)),
        preserve_argmax=True,
        atol=3e-3,
        rtol=0.05,
    )


def test_proton_potts_objective_uses_shared_backbones_without_coordinate_gradients(model):
    from mufold.models.proton_potts import AcidOnLoss, ProtonPottsMPNN
    from mufold.models.proton_potts.tests.fixture_params import parameter
    from mufold.models.proton_potts.weights import expected_shapes

    proton = ProtonPottsMPNN({name: jnp.asarray(parameter(name, shape)) for name, shape in expected_shapes().items()})
    f = design_features(prepared("GW", "DH"))
    objective = AcidOnLoss(proton, switch_sites=((1, "HIS-P"),))
    loss = BioEmu2DesignLoss(
        model, f, output_loss=objective, num_samples=2, sampling_steps=2, kernel="xla", remat=False
    )
    x, key = soft_sequence(f), jax.random.key(51)
    coordinates = jax.random.normal(key, (2, f.capacity, 3))
    fn = eqx.filter_jit(lambda loss, sequence, xyz: loss.evaluate_one(sequence, key=key, coordinates=xyz))
    (value, metrics), gradient = eqx.filter_jit(jax.value_and_grad(lambda p: fn(loss, p, coordinates), has_aux=True))(x)
    assert np.isfinite(value)
    assert np.isfinite(gradient).all()
    assert float(jnp.linalg.norm(gradient)) > 1e-7
    assert metrics["samples"]["acid_valid_inputs"].all()
    assert metrics["samples"]["acid_binding_gap"].shape == (2,)


@pytest.mark.slow
def test_released_designer_has_finite_nonzero_coordinate_gradients():
    from mufold.design import batch_value_and_grad
    from mufold.models.bioemu2.predict import load_model

    path = os.environ.get("BIOEMU2_TEST_CHECKPOINT")
    if path is None:
        pytest.skip("set BIOEMU2_TEST_CHECKPOINT to the converted preview file")
    model = load_model(path).result()
    job = features_for_job(Assembly([Protein("DH", ids="T"), Protein("GW", ids="B")], name="released_design"))
    features = BioEmu2DesignFeatures(job, binder_rows_of_chain(job, "B"))
    loss = BioEmu2DesignLoss(
        model,
        features,
        output_loss=SampledBinderTargetContact(),
        sampling_steps=4,
        num_samples=2,
        gradients=GradientPolicy(coordinate_gradients=True),
        kernel="xla",
    )
    sequence = (0.9 * features.full_sequence[features.binder_rows] + 0.1 / 20)[None]
    with jax.default_matmul_precision("highest"):
        (values, metrics), gradient = batch_value_and_grad(loss, sequence, jax.random.split(jax.random.key(23), 1))
    print("released design loss", np.asarray(values), "gradient norm", float(jnp.linalg.norm(gradient)))
    assert np.isfinite(values).all()
    assert np.isfinite(gradient).all()
    assert np.all(np.linalg.norm(gradient, axis=-1) > 1e-7)
    assert metrics["samples"]["target_contact"].shape == (1, 2)


def test_design_features_support_unknown_residue_x_on_binder_and_target(model):
    job = features_for_job(Assembly([Protein("DX", ids="T"), Protein("XX", ids="B")], name="unk_design"), window_size=4)
    features = BioEmu2DesignFeatures(job, binder_rows_of_chain(job, "B"), window_size=4)
    seq = jax.nn.one_hot(jnp.asarray([AMINO_ACIDS.index("G"), AMINO_ACIDS.index("W")]), 20)
    feats, full, _ = features(seq)

    # Fixed target X keeps token 22 (UNK) with 5 heavy atoms and an all-zero 20-AA row.
    assert int(jnp.argmax(feats["res_type"][1])) == 22
    assert int(jnp.argmax(feats["msa"][0, 1])) == 22
    np.testing.assert_array_equal(np.asarray(full[1]), np.zeros(20))
    target_x_atoms = np.asarray(feats["atom_mask"]) & (np.asarray(feats["token_idx_at_atom"]) == 1)
    assert int(target_x_atoms.sum()) == 5
    assert np.all(np.asarray(feats["residue_type"])[target_x_atoms] == 22)

    # Mutable binder X positions are replaced by the supplied 20-AA sequence and differentiate cleanly.
    loss = contact_loss(model, features, evaluation=EvaluationOptions(remat=False))
    soft_seq = jnp.full((2, 20), 1.0 / 20.0)
    value, grad = eqx.filter_jit(jax.value_and_grad(lambda p: loss.evaluate_one(p, key=jax.random.key(0))[0]))(soft_seq)
    assert np.isfinite(float(value))
    assert np.isfinite(np.asarray(grad)).all()
    assert float(jnp.linalg.norm(grad)) > 0.0
