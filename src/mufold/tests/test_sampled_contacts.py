import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.design import SampledBinderTargetContact
from mufold.design.structure import StructureOutput


def output(distance=10.0):
    xyz = jnp.zeros((2, 4, 3)).at[1, :, 0].set(distance)
    return StructureOutput(
        None,
        None,
        jax.nn.one_hot(jnp.array([0, 0]), 20),
        jnp.arange(2),
        jnp.array([0, 1]),
        jnp.ones(2, bool),
        jnp.array([0]),
        jnp.array([1]),
        backbone_coordinates=xyz,
        backbone_mask=jnp.ones((2, 4), bool),
    )


def test_contact_value_and_distance_derivative_have_the_expected_scale():
    objective = SampledBinderTargetContact(softness=2.0)
    sequence, key = jnp.ones((1, 20)) / 20, jax.random.key(0)

    def fn(distance):
        return objective(sequence, output(distance), key=key)[0]

    value, derivative = jax.value_and_grad(fn)(jnp.asarray(10.0))
    np.testing.assert_allclose(value, jax.nn.softplus(1.0), rtol=1e-6)
    np.testing.assert_allclose(derivative, jax.nn.sigmoid(1.0) / 2, rtol=1e-6)
    assert objective.requirements.coordinate_gradients
    assert not objective.requirements.distogram


def test_rigid_motion_and_masked_ca_atoms():
    objective = SampledBinderTargetContact()
    original = output()
    xyz = original.backbone_coordinates
    transformed = xyz[..., ::-1] + jnp.array([11.0, -2.0, 9.0])
    moved = eqx.tree_at(lambda x: x.backbone_coordinates, original, transformed)
    sequence, key = jnp.ones((1, 20)) / 20, jax.random.key(0)
    np.testing.assert_allclose(objective(sequence, original, key=key)[0], objective(sequence, moved, key=key)[0])
    missing = eqx.tree_at(lambda x: x.backbone_mask, original, original.backbone_mask.at[1, 1].set(False))
    assert float(objective(sequence, missing, key=key)[0]) == 1e6
