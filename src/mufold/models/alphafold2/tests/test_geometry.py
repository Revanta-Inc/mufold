import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.alphafold2.model import geometry
from mufold.models.alphafold2.model.geometry import Rigid3Array, Rot3Array, Vec3Array


def _random_rigids(seed: int, n: int = 32) -> tuple[Rigid3Array, Vec3Array, Rot3Array]:
    rng = np.random.default_rng(seed)
    a = Vec3Array.from_array(jnp.asarray(rng.normal(size=(n, 3)), jnp.float32))
    q = jnp.asarray(rng.normal(size=(n, 4)), jnp.float32)
    rot = Rot3Array.from_quaternion(q[:, 0], q[:, 1], q[:, 2], q[:, 3])
    return Rigid3Array(rot, a), a, rot


def test_undefined_dihedral_is_zero():
    p = Vec3Array.from_array(jnp.array([1.0, -2.0, 3.0]))
    assert float(geometry.dihedral_angle(p, p, p, p)) == 0.0


def test_zero_quaternion_is_identity():
    z = jnp.zeros(())
    rot = Rot3Array.from_quaternion(z, z, z, z).to_array()
    np.testing.assert_array_equal(np.asarray(rot), np.eye(3))


def test_struct_of_array_indexing_and_shape():
    rigid, _, _ = _random_rigids(0, n=32)
    arr = np.asarray(rigid.to_array())
    assert rigid.shape == (32,)
    assert len(rigid) == 32
    assert rigid.dtype == jnp.float32
    assert rigid[3:7].shape == (4,)
    assert rigid[:, None].shape == (32, 1)
    assert rigid[..., None, None].shape == (32, 1, 1)
    np.testing.assert_array_equal(np.asarray(rigid[5].to_array()), arr[5])
    with pytest.raises(TypeError):
        len(rigid[0])


def test_round_trips():
    rigid, vec, rot = _random_rigids(1, n=16)
    for cls, obj in ((Vec3Array, vec), (Rot3Array, rot), (Rigid3Array, rigid)):
        arr = obj.to_array()
        np.testing.assert_array_equal(np.asarray(cls.from_array(arr).to_array()), np.asarray(arr))


def test_pytrees_under_vmap_and_scan():
    g1, _, _ = _random_rigids(2, n=12)
    g2, _, _ = _random_rigids(3, n=12)
    composed = jax.vmap(lambda a, b: a @ b)(g1, g2)
    np.testing.assert_array_equal(np.asarray(composed.to_array()), np.asarray((g1 @ g2).to_array()))

    def body(carry: Rigid3Array, g: Rigid3Array) -> tuple[Rigid3Array, jax.Array]:
        carry = carry @ g
        return carry, carry.translation.x

    final, xs = jax.lax.scan(body, Rigid3Array.identity(()), g1[:4])
    expected = g1[0] @ g1[1] @ g1[2] @ g1[3]
    np.testing.assert_allclose(np.asarray(final.to_array()), np.asarray(expected.to_array()), atol=1e-5)
    assert xs.shape == (4,)
