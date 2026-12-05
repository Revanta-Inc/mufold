import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.alphafold2.model import all_atom, quat_affine, r3
from mufold.models.alphafold2.tests.parity import assert_close
from mufold.tests._fixtures import highest_precision as highest_precision

TOL = {"atol": 1e-6, "rtol": 1e-6}


FUNCTIONS = Path(__file__).parent / "fixtures" / "functions"
FUNCTION_RUNNERS: dict[str, Callable[..., Any]] = {}


@dataclass(frozen=True)
class FunctionFixture:
    name: str
    inputs: dict[str, np.ndarray]
    outputs: dict[str, np.ndarray]
    extra: dict[str, Any]

    @property
    def jnp_inputs(self) -> dict[str, Any]:
        return {k: jnp.asarray(v) for k, v in self.inputs.items()}


def load_function_fixture(name: str) -> FunctionFixture:
    path = FUNCTIONS / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"{path.name} not captured")
    with np.load(path) as data:
        inputs, outputs = {}, {}
        for key in data.files:
            kind, _, rest = key.partition(":")
            if kind == "input":
                inputs[rest] = data[key]
            elif kind == "output":
                outputs[rest] = data[key]
        meta = json.loads(str(data["meta"]))
    return FunctionFixture(name, inputs, outputs, meta["extra"])


def function_parity(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def register(fn: Callable[..., Any]) -> Callable[..., Any]:
        if name in FUNCTION_RUNNERS:
            raise ValueError(f"two runners for function fixture {name!r}")
        FUNCTION_RUNNERS[name] = fn
        return fn

    return register


def _as_tuple(x: Any) -> Any:
    if isinstance(x, r3.Vecs):
        return (x.x, x.y, x.z)
    if isinstance(x, r3.Rots):
        return (x.xx, x.xy, x.xz, x.yx, x.yy, x.yz, x.zx, x.zy, x.zz)
    if isinstance(x, r3.Rigids):
        return (x.rot, x.trans)
    return x


def flatten(tree: Any, prefix: str = "") -> dict[str, np.ndarray]:
    tree = _as_tuple(tree)
    if isinstance(tree, dict):
        out: dict[str, np.ndarray] = {}
        for k, v in tree.items():
            out.update(flatten(v, f"{prefix}/{k}" if prefix else str(k)))
        return out
    if isinstance(tree, list | tuple):
        out = {}
        for i, v in enumerate(tree):
            out.update(flatten(v, f"{prefix}/{i}" if prefix else str(i)))
        return out
    return {prefix: np.asarray(tree)}


def compare(actual: Any, expected: dict[str, np.ndarray], *, what: str, **tol: float) -> float:
    flat = flatten(actual)
    assert set(flat) == set(expected), (sorted(flat), sorted(expected))
    worst = 0.0
    for key, want in expected.items():
        got = flat[key]
        if np.issubdtype(want.dtype, np.floating):
            assert_close(got, want, what=f"{what}:{key}", **(tol or TOL))
            worst = max(worst, float(np.max(np.abs(got.astype(np.float64) - want), initial=0.0)))
        else:
            np.testing.assert_array_equal(got, want, err_msg=f"{what}:{key}")
    return worst


@function_parity("all_atom_torsion_angles_to_frames")
def test_torsion_angles_to_frames():
    f = load_function_fixture("all_atom_torsion_angles_to_frames")
    x = f.jnp_inputs
    frames = all_atom.torsion_angles_to_frames(
        x["aatype"], r3.rigids_from_tensor_flat12(x["backb_to_global"]), x["torsion_angles_sin_cos"]
    )
    compare(r3.rigids_to_tensor_flat12(frames), f.outputs, what=f.name)


@function_parity("all_atom_frames_to_atom14_pos")
def test_frames_and_literature_positions_to_atom14_pos():
    f = load_function_fixture("all_atom_frames_to_atom14_pos")
    x = f.jnp_inputs
    pos = all_atom.frames_and_literature_positions_to_atom14_pos(
        x["aatype"], r3.rigids_from_tensor_flat12(x["all_frames_to_global"])
    )
    compare(r3.vecs_to_tensor(pos), f.outputs, what=f.name)


@function_parity("all_atom_atom14_atom37")
def test_atom14_atom37_conversions():
    f = load_function_fixture("all_atom_atom14_atom37")
    x = f.jnp_inputs
    out = {
        "atom37": all_atom.atom14_to_atom37(x["atom14"], x),
        "atom37_2d": all_atom.atom14_to_atom37(x["atom14_2d"], x),
        "atom14": all_atom.atom37_to_atom14(x["atom37"], x),
    }
    compare(out, f.outputs, what=f.name)


@function_parity("all_atom_atom37_to_torsion_angles")
def test_atom37_to_torsion_angles():
    f = load_function_fixture("all_atom_atom37_to_torsion_angles")
    x = f.jnp_inputs
    out = {
        "default": all_atom.atom37_to_torsion_angles(**x),
        "placeholder": all_atom.atom37_to_torsion_angles(**x, placeholder_for_undefined=True),
    }
    compare(out, f.outputs, what=f.name)


def test_torsion_angles_gap_token_reads_as_unknown():
    f = load_function_fixture("all_atom_atom37_to_torsion_angles")
    x = f.jnp_inputs
    assert int(x["aatype"][0, 3]) == 21
    gap = all_atom.atom37_to_torsion_angles(**x)
    unk = all_atom.atom37_to_torsion_angles(**{**x, "aatype": x["aatype"].at[0, 3].set(20)})
    for key in gap:
        np.testing.assert_array_equal(gap[key], unk[key])
    np.testing.assert_array_equal(gap["torsion_angles_mask"][0, 3, 3:], 0.0)


def test_frames_gather_clips_out_of_range_aatype():
    n = 3
    backb = r3.rigids_from_tensor_flat12(jnp.tile(jnp.eye(4)[:3].reshape(12), (n, 1)))
    angles = jnp.tile(jnp.array([0.0, 1.0]), (n, 7, 1))
    pos = [
        r3.vecs_to_tensor(
            all_atom.frames_and_literature_positions_to_atom14_pos(
                jnp.full(n, t), all_atom.torsion_angles_to_frames(jnp.full(n, t), backb, angles)
            )
        )
        for t in (20, 21)
    ]
    np.testing.assert_array_equal(pos[0], pos[1])
    np.testing.assert_array_equal(np.asarray(pos[0])[:, 5:], 0.0)


@function_parity("all_atom_r3")
def test_r3():
    f = load_function_fixture("all_atom_r3")
    x = f.jnp_inputs
    a = r3.rigids_from_tensor_flat12(x["a_flat12"])
    b = r3.rigids_from_tensor_flat12(x["b_flat12"])
    v = r3.vecs_from_tensor(x["points"])
    p0, p1, p2 = (r3.vecs_from_tensor(x[k]) for k in ("p0", "p1", "p2"))
    out = {
        "mul_rigids": r3.rigids_to_tensor_flat12(r3.rigids_mul_rigids(a, b)),
        "invert": r3.rigids_to_tensor_flat12(r3.invert_rigids(a)),
        "mul_vecs": r3.vecs_to_tensor(r3.rigids_mul_vecs(a, v)),
        "from_3_points": r3.rigids_to_tensor_flat12(r3.rigids_from_3_points(p0, p1, p2)),
        "flat9": r3.rigids_to_tensor_flat12(r3.rigids_from_tensor_flat9(x["flat9"])),
        "to_flat9": r3.rigids_to_tensor_flat9(a),
        "from_4x4": r3.rigids_to_tensor_flat12(r3.rigids_from_tensor4x4(x["m4x4"])),
        "squared_distance": r3.vecs_squared_distance(v, r3.rigids_mul_vecs(b, v)),
        "cross": r3.vecs_to_tensor(r3.vecs_cross_vecs(v, p0)),
        "robust_norm": r3.vecs_robust_norm(r3.vecs_sub(v, p1)),
    }
    compare(out, f.outputs, what=f.name)


def _quat_suite(x: dict[str, jax.Array]) -> dict[str, jax.Array]:
    affine = x["affine"]
    qa = quat_affine.QuatAffine.from_tensor(affine)
    composed = qa.pre_compose(x["update"])
    rot, trans = quat_affine.make_transform_from_reference(x["n_xyz"], x["ca_xyz"], x["c_xyz"])
    pts = [x["points"][..., i] for i in range(3)]
    rigid = r3.rigids_from_quataffine(composed)
    return {
        "quat_to_rot": quat_affine.rot_list_to_tensor(quat_affine.quat_to_rot(affine[..., :4])),
        "quat_multiply": quat_affine.quat_multiply(affine[..., :4], x["quat2"]),
        "pre_compose": composed.to_tensor(),
        "apply_to_point": jnp.stack(qa.apply_to_point(pts, extra_dims=1), -1),
        "invert_point": jnp.stack(qa.invert_point(pts, extra_dims=1), -1),
        "scale_translation": qa.scale_translation(10.0).to_tensor(),
        "rigids_from_quataffine": r3.rigids_to_tensor_flat12(rigid),
        "rigids_to_quataffine": quat_affine.rot_list_to_tensor(r3.rigids_to_quataffine(rigid).rotation),
        "reference_rot": rot,
        "reference_trans": trans,
        "rot_to_quat": quat_affine.rot_to_quat(rot, unstack_inputs=True),
        "normalized": quat_affine.QuatAffine(affine[..., :4] * 3.0, affine[..., 4:], unstack_inputs=True).to_tensor(),
    }


@function_parity("all_atom_quat_affine")
def test_quat_affine(on_cpu):
    f = load_function_fixture("all_atom_quat_affine")
    compare(_quat_suite(f.jnp_inputs), f.outputs, what=f.name)


def test_rot_to_quat_sign_is_eigh_s():
    f = load_function_fixture("all_atom_quat_affine")
    x = f.jnp_inputs
    rot, _ = quat_affine.make_transform_from_reference(x["n_xyz"], x["ca_xyz"], x["c_xyz"])
    q = quat_affine.rot_to_quat(rot, unstack_inputs=True)
    back = quat_affine.rot_list_to_tensor(quat_affine.quat_to_rot(q))
    np.testing.assert_allclose(back, rot, atol=2e-6)
    np.testing.assert_allclose(quat_affine.rot_list_to_tensor(quat_affine.quat_to_rot(-q)), back, atol=1e-7)


def test_quat_affine_is_a_pytree():
    f = load_function_fixture("all_atom_quat_affine")
    qa = quat_affine.QuatAffine.from_tensor(jnp.asarray(f.inputs["affine"]))
    leaves = jax.tree.leaves(qa)
    assert len(leaves) == 1 + 9 + 3
    doubled = jax.vmap(lambda a: a.scale_translation(2.0))(qa)
    np.testing.assert_allclose(doubled.translation[0], 2 * qa.translation[0])

    def body(carry: r3.Rigids, _: None) -> tuple[r3.Rigids, r3.Vecs]:
        return r3.rigids_mul_rigids(carry, carry), carry.trans

    rig = r3.rigids_from_quataffine(qa)
    _, traj = jax.lax.scan(body, rig, None, length=3)
    assert isinstance(traj, r3.Vecs)
    assert traj.x.shape == (3, *qa.translation[0].shape)


def test_geometry_under_jit():
    f = load_function_fixture("all_atom_quat_affine")
    eager = _quat_suite(f.jnp_inputs)
    jitted = jax.jit(_quat_suite)(f.jnp_inputs)
    for key in eager:
        if key == "rot_to_quat":  # Eigenvector signs can differ between implementations.
            continue
        np.testing.assert_allclose(jitted[key], eager[key], atol=1e-5, rtol=1e-5, err_msg=key)


@pytest.mark.parametrize("extra_dims", [0, 1])
def test_invert_point_inverts_apply_to_point(extra_dims: int):
    f = load_function_fixture("all_atom_quat_affine")
    qa = quat_affine.QuatAffine.from_tensor(jnp.asarray(f.inputs["affine"]))
    pts = jnp.asarray(f.inputs["points"])
    pts = pts if extra_dims else pts[:, 0]
    split = [pts[..., i] for i in range(3)]
    back = qa.invert_point(qa.apply_to_point(split, extra_dims), extra_dims)
    np.testing.assert_allclose(jnp.stack(back, -1), pts, atol=1e-5)
