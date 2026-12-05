import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.alphafold2.model import all_atom_multimer as aam
from mufold.models.alphafold2.model.geometry import Rigid3Array, Vec3Array
from mufold.models.alphafold2.tests.parity import assert_close
from mufold.models.alphafold2.tests.test_geometry import load_functions
from mufold.tests._fixtures import highest_precision as highest_precision

TOL = {"atol": 1e-6, "rtol": 1e-6}
NO_BACKBONE = 3


def _port_outputs(i: dict[str, jax.Array]) -> dict[str, jax.Array]:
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


TABLES = {
    "table/chi_atom_indices": aam.CHI_ATOM_INDICES,
    "table/restype_atom14_to_atom37": aam.RESTYPE_ATOM14_TO_ATOM37,
    "table/restype_atom37_to_atom14": aam.RESTYPE_ATOM37_TO_ATOM14,
    "table/restype_atom37_mask": aam.RESTYPE_ATOM37_MASK,
    "table/restype_atom14_mask": aam.RESTYPE_ATOM14_MASK,
}


@functools.cache
def _fixture() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    return load_functions("multimer_all_atom")


def _run(jit: bool) -> dict[str, np.ndarray]:
    inputs, _ = _fixture()
    fn = jax.jit(_port_outputs) if jit else _port_outputs
    try:
        cpu = jax.devices("cpu")[0]
    except RuntimeError:
        pytest.skip("needs the CPU backend: JAX_PLATFORMS excludes it")
    with jax.default_device(cpu):
        out = fn({k: jnp.asarray(v) for k, v in inputs.items()})
    return {k: np.asarray(v) for k, v in out.items()}


_eager = functools.cache(lambda: _run(jit=False))
_jitted = functools.cache(lambda: _run(jit=True))
FUNCTION_OUTPUTS = (
    sorted(k for k in load_functions("multimer_all_atom")[1] if k not in TABLES)
    if (Path(__file__).parent / "fixtures/functions/multimer_all_atom.npz").exists()
    else []
)


@pytest.mark.parametrize("name", sorted(TABLES))
def test_tables(name: str):
    expected = _fixture()[1][name]
    np.testing.assert_array_equal(TABLES[name], expected)
    assert np.asarray(TABLES[name]).dtype.kind == expected.dtype.kind


@pytest.mark.parametrize("name", FUNCTION_OUTPUTS)
def test_all_atom_eager(name: str):
    actual, expected = _eager()[name], _fixture()[1][name]
    assert actual.dtype.kind == expected.dtype.kind, (actual.dtype, expected.dtype)
    assert_close(actual, expected, **TOL, what=name)


@pytest.mark.parametrize("name", FUNCTION_OUTPUTS)
def test_all_atom_jit(name: str):
    actual, expected = _jitted()[name], _fixture()[1][name]
    if name == "make_backbone_affine/rigid":
        actual, expected = np.delete(actual, NO_BACKBONE, 0), np.delete(expected, NO_BACKBONE, 0)
    assert_close(actual, expected, **TOL, what=name)
