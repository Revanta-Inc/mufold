from pathlib import Path

import numpy as np
import pytest

from mufold.models.boltz2.data.affinity import affinity_crop, affinity_mw
from mufold.models.boltz2.tests._fixtures import fixture_path

FIXTURES = Path(__file__).parent / "fixtures" / "affinity"
FIELDS = (
    "asym_id",
    "res_idx",
    "mol_type",
    "atom_num",
    "center_coords",
    "resolved_mask",
    "affinity_mask",
)


@pytest.fixture(scope="module")
def ref() -> dict[str, np.ndarray]:
    with np.load(fixture_path("affinity", "crop.npz")) as f:
        return {k: f[k] for k in f.files}


CASES = ("protein_budget", "atom_budget", "fits", "residue_windows")


@pytest.mark.parametrize("case", CASES)
def test_affinity_crop_matches_reference(ref, case):
    kept = affinity_crop(*(ref[f"in.{case}.{k}"] for k in FIELDS))
    np.testing.assert_array_equal(kept, ref[f"out.{case}.kept"])


def test_crop_stops_at_first_overflow():
    asym = np.array([0, 1, 1, 1, 2])
    coords = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0]], np.float32)
    args = (asym, np.array([0, 0, 1, 2, 0]), np.array([3, 0, 0, 0, 0]), np.ones(5, int), coords,
            np.ones(5, bool), np.array([True, False, False, False, False]))  # fmt: skip
    np.testing.assert_array_equal(affinity_crop(*args, max_tokens=3), [0])
    np.testing.assert_array_equal(affinity_crop(*args, max_tokens=5), [0, 1, 2, 3, 4])


def test_nucleic_acids_count_as_protein_tokens():
    asym = np.array([0, 1, 1])
    args = (asym, np.array([0, 0, 1]), np.array([3, 1, 1]), np.ones(3, int),
            np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], np.float32), np.ones(3, bool),
            np.array([True, False, False]))  # fmt: skip
    np.testing.assert_array_equal(affinity_crop(*args, max_tokens_protein=1), [0])
    np.testing.assert_array_equal(affinity_crop(*args, max_tokens_protein=2), [0, 1, 2])


def test_affinity_mw_matches_reference(ref):
    import pickle

    path = Path("~/.boltz/mols").expanduser() / f"{ref['in.mw.ccd']}.pkl"
    if not path.exists():
        pytest.skip("Boltz CCD molecules (~/.boltz/mols) not available")
    with path.open("rb") as f:
        mol = pickle.load(f)
    assert affinity_mw(mol) == float(ref["out.mw.affinity_mw"])
