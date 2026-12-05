import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.alphafold2.model import geometry
from mufold.models.alphafold2.model.geometry import Rigid3Array, Rot3Array, Vec3Array
from mufold.models.alphafold2.tests.parity import assert_close
from mufold.tests._fixtures import highest_precision as highest_precision

TOL = {"atol": 1e-6, "rtol": 1e-6}
PARALLEL = [1, 2, 3]  # Parallel-vector rows in the fixture.
# Near-parallel inputs amplify Gram-Schmidt roundoff.
JIT_TOL = {"rot/from_two_vectors": {"atol": 1e-5, "rtol": 1e-5}}
FUNCTIONS = Path(__file__).parent / "fixtures" / "functions"


def load_functions(name: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    path = FUNCTIONS / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"{path.name} not captured")
    with np.load(path) as data:
        split = {k: k.partition(":") for k in data.files}
        inputs = {rest: data[k] for k, (kind, _, rest) in split.items() if kind == "input"}
        outputs = {rest: data[k] for k, (kind, _, rest) in split.items() if kind == "output"}
    return inputs, outputs


def _port_outputs(i: dict[str, jax.Array]) -> dict[str, jax.Array]:
    a, b, c, d = (Vec3Array.from_array(i[k]) for k in "abcd")
    r1, r2 = Rot3Array.from_array(i["rot1"]), Rot3Array.from_array(i["rot2"])
    g1, g2 = Rigid3Array.from_array(i["rigid1"]), Rigid3Array.from_array(i["rigid2"])
    s = i["scale"]
    qw, qx, qy, qz = (i["quat"][:, n] for n in range(4))
    return {
        "vec/add": (a + b).to_array(),
        "vec/sub": (a - b).to_array(),
        "vec/mul": (a * s).to_array(),
        "vec/rmul": (s * a).to_array(),
        "vec/truediv": (a / s).to_array(),
        "vec/neg": (-a).to_array(),
        "vec/cross": a.cross(b).to_array(),
        "vec/dot": a.dot(b),
        "vec/norm": a.norm(),
        "vec/norm_eps0": a.norm(0.0),
        "vec/norm2": a.norm2(),
        "vec/normalized": a.normalized().to_array(),
        "vec/square_euclidean_distance": geometry.square_euclidean_distance(a, b),
        "vec/square_euclidean_distance_eps0": geometry.square_euclidean_distance(a, b, 0.0),
        "vec/euclidean_distance": geometry.euclidean_distance(a, b),
        "vec/dihedral_angle": geometry.dihedral_angle(a, b, c, d),
        "rot/from_two_vectors": Rot3Array.from_two_vectors(a, b).to_array(),
        "rot/from_quaternion": Rot3Array.from_quaternion(qw, qx, qy, qz).to_array(),
        "rot/from_quaternion_unnormalized": Rot3Array.from_quaternion(qw, qx, qy, qz, normalize=False).to_array(),
        "rot/matmul": (r1 @ r2).to_array(),
        "rot/inverse": r1.inverse().to_array(),
        "rot/apply_to_point": r1.apply_to_point(a).to_array(),
        "rot/apply_inverse_to_point": r1.apply_inverse_to_point(a).to_array(),
        "rigid/matmul": (g1 @ g2).to_array(),
        "rigid/inverse": g1.inverse().to_array(),
        "rigid/apply_to_point": g1.apply_to_point(a).to_array(),
        "rigid/apply_inverse_to_point": g1.apply_inverse_to_point(a).to_array(),
        "rigid/compose_rotation": g1.compose_rotation(r2).to_array(),
        "rigid/scale_translation": g1.scale_translation(s).to_array(),
        "rigid/from_array4x4": Rigid3Array.from_array4x4(i["m44"]).to_array(),
    }


@functools.cache
def _fixture() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    return load_functions("multimer_geometry")


@functools.cache
def _eager() -> dict[str, np.ndarray]:
    inputs, _ = _fixture()
    out = _port_outputs({k: jnp.asarray(v) for k, v in inputs.items()})
    return {k: np.asarray(v) for k, v in out.items()}


@functools.cache
def _jitted() -> dict[str, np.ndarray]:
    inputs, _ = _fixture()
    out = jax.jit(_port_outputs)({k: jnp.asarray(v) for k, v in inputs.items()})
    return {k: np.asarray(v) for k, v in out.items()}


GEOMETRY_OUTPUTS = (
    sorted(load_functions("multimer_geometry")[1]) if (FUNCTIONS / "multimer_geometry.npz").exists() else []
)


@pytest.mark.parametrize("name", GEOMETRY_OUTPUTS)
def test_geometry_eager(name: str):
    assert_close(_eager()[name], _fixture()[1][name], **TOL, what=name)


@pytest.mark.parametrize("name", GEOMETRY_OUTPUTS)
def test_geometry_jit(name: str):
    actual, expected = _jitted()[name], _fixture()[1][name]
    if name == "rot/from_two_vectors":
        actual, expected = (
            np.delete(actual, PARALLEL, axis=0),
            np.delete(expected, PARALLEL, axis=0),
        )
    assert_close(actual, expected, **JIT_TOL.get(name, TOL), what=name)


def test_undefined_dihedral_is_zero():
    p = Vec3Array.from_array(jnp.array([1.0, -2.0, 3.0]))
    assert float(geometry.dihedral_angle(p, p, p, p)) == 0.0
    assert float(_fixture()[1]["vec/dihedral_angle"][2]) == 0.0


def test_zero_quaternion_is_identity():
    z = jnp.zeros(())
    rot = Rot3Array.from_quaternion(z, z, z, z).to_array()
    np.testing.assert_array_equal(np.asarray(rot), np.eye(3))


def test_struct_of_array_indexing_and_shape():
    rigid = Rigid3Array.from_array(jnp.asarray(_fixture()[0]["rigid1"]))
    assert rigid.shape == (32,)
    assert len(rigid) == 32
    assert rigid.dtype == jnp.float32
    assert rigid[3:7].shape == (4,)
    assert rigid[:, None].shape == (32, 1)
    assert rigid[..., None, None].shape == (32, 1, 1)
    np.testing.assert_array_equal(np.asarray(rigid[5].to_array()), _fixture()[0]["rigid1"][5])
    with pytest.raises(TypeError):
        len(rigid[0])


def test_round_trips():
    inputs, _ = _fixture()
    for cls, key in ((Vec3Array, "a"), (Rot3Array, "rot1"), (Rigid3Array, "rigid1")):
        x = jnp.asarray(inputs[key])
        np.testing.assert_array_equal(np.asarray(cls.from_array(x).to_array()), inputs[key])


def test_pytrees_under_vmap_and_scan():
    inputs, _ = _fixture()
    g1 = Rigid3Array.from_array(jnp.asarray(inputs["rigid1"]))
    g2 = Rigid3Array.from_array(jnp.asarray(inputs["rigid2"]))
    composed = jax.vmap(lambda a, b: a @ b)(g1, g2)
    np.testing.assert_array_equal(np.asarray(composed.to_array()), np.asarray((g1 @ g2).to_array()))

    def body(carry: Rigid3Array, g: Rigid3Array) -> tuple[Rigid3Array, jax.Array]:
        carry = carry @ g
        return carry, carry.translation.x

    final, xs = jax.lax.scan(body, Rigid3Array.identity(()), g1[:4])
    expected = g1[0] @ g1[1] @ g1[2] @ g1[3]
    np.testing.assert_allclose(np.asarray(final.to_array()), np.asarray(expected.to_array()), atol=1e-5)
    assert xs.shape == (4,)
