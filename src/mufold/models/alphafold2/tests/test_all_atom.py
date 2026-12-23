from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.alphafold2.model import all_atom, geometry, quat_affine, r3
from mufold.models.alphafold2.model import all_atom_multimer as aam
from mufold.models.alphafold2.model.geometry import Rigid3Array, Rot3Array, Vec3Array
from mufold.models.alphafold2.tests.parity import compare, load_fixture
from mufold.tests._fixtures import highest_precision as highest_precision

TOL = {"atol": 1e-6, "rtol": 1e-6}
NO_BACKBONE = 3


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


def _monomer_outputs(name: str, x: dict[str, jax.Array]) -> Any:
    if name == "all_atom_torsion_angles_to_frames":
        return r3.rigids_to_tensor_flat12(
            all_atom.torsion_angles_to_frames(
                x["aatype"], r3.rigids_from_tensor_flat12(x["backb_to_global"]), x["torsion_angles_sin_cos"]
            )
        )
    if name == "all_atom_frames_to_atom14_pos":
        return r3.vecs_to_tensor(
            all_atom.frames_and_literature_positions_to_atom14_pos(
                x["aatype"], r3.rigids_from_tensor_flat12(x["all_frames_to_global"])
            )
        )
    if name == "all_atom_atom14_atom37":
        return {
            "atom37": all_atom.atom14_to_atom37(x["atom14"], x),
            "atom37_2d": all_atom.atom14_to_atom37(x["atom14_2d"], x),
            "atom14": all_atom.atom37_to_atom14(x["atom37"], x),
        }
    if name == "all_atom_atom37_to_torsion_angles":
        return {
            "default": all_atom.atom37_to_torsion_angles(**x),
            "placeholder": all_atom.atom37_to_torsion_angles(**x, placeholder_for_undefined=True),
        }
    if name == "all_atom_r3":
        a, b = r3.rigids_from_tensor_flat12(x["a_flat12"]), r3.rigids_from_tensor_flat12(x["b_flat12"])
        v = r3.vecs_from_tensor(x["points"])
        p0, p1, p2 = (r3.vecs_from_tensor(x[k]) for k in ("p0", "p1", "p2"))
        return {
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
    assert name == "all_atom_quat_affine"
    return _quat_suite(x)


MONOMER_CASES = (
    "all_atom_torsion_angles_to_frames",
    "all_atom_frames_to_atom14_pos",
    "all_atom_atom14_atom37",
    "all_atom_atom37_to_torsion_angles",
    "all_atom_r3",
    "all_atom_quat_affine",
)


@pytest.mark.parametrize("name", MONOMER_CASES)
def test_monomer_all_atom_parity(name: str, on_cpu):
    f = load_fixture("functions", name)
    out = _monomer_outputs(name, f.jnp_inputs)
    if name == "all_atom_quat_affine":  # q and -q are the same rotation, and LAPACK builds pick different signs
        q = out["rot_to_quat"]
        out["rot_to_quat"] = q * jnp.sign(jnp.sum(q * f.outputs["rot_to_quat"], axis=-1, keepdims=True))
    compare(out, f.outputs, **TOL)


def _multimer_outputs(i: dict[str, jax.Array]) -> dict[str, jax.Array]:
    aa = i["aatype"]
    positions = Vec3Array.from_array(i["all_atom_positions"])
    frames = aam.torsion_angles_to_frames(aa, Rigid3Array.from_array(i["backb_to_global"]), i["torsion_angles_sin_cos"])
    atom14_pos = aam.frames_and_literature_positions_to_atom14_pos(aa, frames)
    atom14_from_37, atom14_from_37_mask = aam.atom37_to_atom14(aa, positions, i["all_atom_mask"])
    chi_angles, chi_mask = aam.compute_chi_angles(positions, i["all_atom_mask"], aa)
    template_chi_angles, template_chi_mask = jax.vmap(
        lambda p, m, a: aam.compute_chi_angles(Vec3Array.from_array(p), m, a)
    )(i["template_all_atom_positions"], i["template_all_atom_mask"], i["template_aatype"])
    rigid, rigid_mask = aam.make_backbone_affine(positions, i["all_atom_mask"], aa)
    return {
        "get_atom37_mask": aam.get_atom37_mask(aa),
        "get_atom14_mask": aam.get_atom14_mask(aa),
        "get_atom14_to_atom37_map": aam.get_atom14_to_atom37_map(aa),
        "get_atom37_to_atom14_map": aam.get_atom37_to_atom14_map(aa),
        "atom14_to_atom37_2d": aam.atom14_to_atom37(i["atom14_data_2d"], aa),
        "atom14_to_atom37_3d": aam.atom14_to_atom37(i["atom14_data_3d"], aa),
        "atom37_to_atom14/positions": atom14_from_37.to_array(),
        "atom37_to_atom14/mask": atom14_from_37_mask,
        "torsion_angles_to_frames": frames.to_array(),
        "frames_and_literature_positions_to_atom14_pos": atom14_pos.to_array(),
        "compute_chi_angles/chi_angles": chi_angles,
        "compute_chi_angles/chi_mask": chi_mask,
        "template_chi_angles": template_chi_angles,
        "template_chi_mask": template_chi_mask,
        "make_backbone_affine/rigid": rigid.to_array(),
        "make_backbone_affine/mask": rigid_mask,
    }


MULTIMER_TABLES = {
    "table/chi_atom_indices": aam.CHI_ATOM_INDICES,
    "table/restype_atom14_to_atom37": aam.RESTYPE_ATOM14_TO_ATOM37,
    "table/restype_atom37_to_atom14": aam.RESTYPE_ATOM37_TO_ATOM14,
    "table/restype_atom37_mask": aam.RESTYPE_ATOM37_MASK,
    "table/restype_atom14_mask": aam.RESTYPE_ATOM14_MASK,
}


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_multimer_all_atom_parity(jit: bool, on_cpu):
    f = load_fixture("functions", "multimer_all_atom")
    actual = {**MULTIMER_TABLES, **(jax.jit(_multimer_outputs) if jit else _multimer_outputs)(f.jnp_inputs)}
    expected = {k: f.outputs[k] for k in actual}
    if jit:
        for tree in (actual, expected):
            tree["make_backbone_affine/rigid"] = np.delete(tree["make_backbone_affine/rigid"], NO_BACKBONE, 0)
    compare(actual, expected, **TOL)


def test_torsion_angles_gap_token_reads_as_unknown():
    rng = np.random.default_rng(1)
    aatype = jnp.array([[0, 4, 12, 21, 7]], jnp.int32)
    pos = jnp.asarray(rng.normal(size=(1, 5, 37, 3)), jnp.float32)
    mask = jnp.ones((1, 5, 37), jnp.float32)
    gap = all_atom.atom37_to_torsion_angles(aatype, pos, mask)
    unk = all_atom.atom37_to_torsion_angles(aatype.at[0, 3].set(20), pos, mask)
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


def test_quat_affine_round_trips():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(8, 4))
    affine = np.concatenate([q / np.linalg.norm(q, axis=-1, keepdims=True), rng.normal(size=(8, 3))], axis=-1)
    qa = quat_affine.QuatAffine.from_tensor(jnp.asarray(affine, jnp.float32))
    rot = quat_affine.rot_list_to_tensor(qa.rotation)
    back = quat_affine.quat_to_rot(quat_affine.rot_to_quat(rot, unstack_inputs=True))
    np.testing.assert_allclose(quat_affine.rot_list_to_tensor(back), rot, atol=2e-6)

    points = jnp.asarray(rng.normal(size=(8, 5, 3)), jnp.float32)
    split = [points[..., i] for i in range(3)]
    np.testing.assert_allclose(jnp.stack(qa.invert_point(qa.apply_to_point(split, 1), 1), -1), points, atol=1e-5)


def test_degenerate_geometry_is_finite():
    p = Vec3Array.from_array(jnp.array([1.0, -2.0, 3.0]))
    assert float(geometry.dihedral_angle(p, p, p, p)) == 0.0
    z = jnp.zeros(())
    np.testing.assert_array_equal(Rot3Array.from_quaternion(z, z, z, z).to_array(), np.eye(3))
