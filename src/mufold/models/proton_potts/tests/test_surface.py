import numpy as np
import pytest

from mufold import AtomArray
from mufold.models.proton_potts._surface import psea_sse, shrake_rupley_sasa
from mufold.models.proton_potts.label_features import titratable_features


def _helix_ca(n: int, *, start: np.ndarray | None = None) -> np.ndarray:
    """Ideal alpha-helix CA coordinates (radius 2.3 Å, rise 1.5 Å, 100°/residue)."""
    origin = np.zeros(3) if start is None else start
    t = np.arange(n, dtype=np.float64)
    theta = np.radians(100.0) * t
    return origin + np.column_stack([2.3 * np.cos(theta), 2.3 * np.sin(theta), 1.5 * t])


def _strand_ca(n: int, *, start: np.ndarray | None = None) -> np.ndarray:
    """Ideal beta-strand CA coordinates (pleated zig-zag along x, 3.3 Å/residue)."""
    origin = np.zeros(3) if start is None else start
    t = np.arange(n, dtype=np.float64)
    y = 1.1 * np.where(t % 2 == 0, 1.0, -1.0)
    z = 0.25 * np.where(t % 2 == 0, 1.0, -1.0)
    return origin + np.column_stack([3.3 * t, y, z])


def _build_protein(ca_coords: np.ndarray, chain_ids: np.ndarray, res_ids: np.ndarray) -> AtomArray:
    """Build a multi-atom protein AtomArray (N, CA, C, O, CB) around given CA coordinates."""
    offsets = np.array([[-1.2, 0.4, -0.3], [0.0, 0.0, 0.0], [1.2, -0.3, 0.4], [1.9, -1.1, 0.6], [0.2, 1.3, 0.8]])
    names = np.array(["N", "CA", "C", "O", "CB"])
    elems = np.array(["N", "C", "C", "O", "C"])
    n_res = len(ca_coords)
    arr = AtomArray(n_res * len(names))
    arr.coord = (ca_coords[:, None, :] + offsets[None, :, :]).reshape(-1, 3).astype(np.float32)
    arr.chain_id = np.repeat(chain_ids, len(names))
    arr.res_id = np.repeat(res_ids, len(names))
    arr.res_name = np.full(len(arr), "ALA")
    arr.atom_name = np.tile(names, n_res)
    arr.element = np.tile(elems, n_res)
    return arr


# Reference values: biotite 2.0.0, sasa(vdw_radii="Single", ignore_ions=False) and annotate_sse.
def test_shrake_rupley_sasa_matches_biotite_including_metals():
    ca = np.vstack([_helix_ca(14), _strand_ca(10, start=np.array([8.0, 0.0, 0.0]))])
    atoms = _build_protein(ca, np.repeat(["A", "B"], [14, 10]), np.r_[1:15, 1:11])
    atoms.element[:4] = ["ZN", "FE", "CA", "XX"]
    areas = shrake_rupley_sasa(atoms.coord, atoms.element)
    np.testing.assert_allclose(areas[:5], [47.566856, 7.0298467, 29.749943, 31.655188, 14.250012], rtol=1e-5)
    by_name = [areas[atoms.atom_name == name].sum() for name in ("N", "CA", "C", "O", "CB")]
    np.testing.assert_allclose(by_name, [520.87183, 198.92197, 171.40472, 599.84998, 633.76331], rtol=1e-5)


def test_shrake_rupley_sasa_edge_cases_and_validation():
    assert len(shrake_rupley_sasa(np.empty((0, 3), dtype=np.float32), [])) == 0

    # Isolated carbon: 4 * pi * (1.7 + 1.4)^2
    iso = shrake_rupley_sasa(np.array([[0.0, 0.0, 0.0]]), ["C"])
    np.testing.assert_allclose(iso, [4.0 * np.pi * (1.7 + 1.4) ** 2], rtol=1e-5)

    # Non-finite coordinates yield NaN without poisoning finite atoms.
    mixed = shrake_rupley_sasa(np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0], [np.inf, 0.0, 0.0]]), ["C", "C", "C"])
    np.testing.assert_allclose(mixed[0], iso[0], rtol=1e-5)
    assert np.isnan(mixed[1])
    assert np.isnan(mixed[2])

    # Coincident identical atoms are mutually occluded (0.0) rather than double-counting.
    coinc = shrake_rupley_sasa(np.zeros((2, 3), dtype=np.float32), ["C", "C"])
    np.testing.assert_array_equal(coinc, [0.0, 0.0])

    with pytest.raises(ValueError, match="n_points"):
        shrake_rupley_sasa(np.zeros((1, 3)), ["C"], n_points=0)
    with pytest.raises(ValueError, match="probe_radius"):
        shrake_rupley_sasa(np.zeros((1, 3)), ["C"], probe_radius=-0.1)
    with pytest.raises(ValueError, match="elements length"):
        shrake_rupley_sasa(np.zeros((2, 3)), ["C"])


def test_psea_sse_matches_biotite_on_helix_gap_insertion_codes_and_short_strands():
    helices = np.vstack([_helix_ca(12), _helix_ca(10, start=np.array([0.0, 0.0, 20.0]))])
    residues = np.r_[1:6, 5, 5, 6:11, 20:30]
    assert "".join(psea_sse(helices, residues, np.full(22, "A"))) == "caaaaaaaaaaccaaaaaaaac"

    strand = _strand_ca(6)
    assert "".join(psea_sse(strand, range(1, 7), ["A"] * 6)) == "cccccc"
    apart = np.array([0.0, 4.7, 0.0])
    sheet = np.vstack([strand, (strand + apart)[::-1], (strand - apart)[::-1]])
    assert "".join(psea_sse(sheet, np.tile(np.arange(1, 7), 3), np.repeat(list("ABC"), 6))) == "cbbbcccccccccccccc"

    # Chain breaks end a helix even when residue numbers continue.
    helix = _helix_ca(12)
    assert "".join(psea_sse(helix, range(1, 13), np.repeat(["A", "B"], 6))) == "c" * 12
    helix[0], helix[-1] = np.inf, np.nan
    labels = psea_sse(helix, range(1, 13), ["A"] * 12)
    assert (labels[0], labels[-1]) == ("", "")
    assert len(psea_sse(np.empty((0, 3)), [], [])) == 0


def test_titratable_features_read_helix_and_ring_area():
    atoms = _build_protein(_helix_ca(10), np.full(10, "A"), np.arange(1, 11))
    histidine = atoms.res_id == 5
    atoms.res_name[histidine] = "HIS"
    atoms.atom_name[histidine] = ["N", "CA", "C", "ND1", "NE2"]
    atoms.element[histidine] = ["N", "C", "C", "N", "N"]
    features = titratable_features(atoms)["his"].columns
    ring = histidine & np.isin(atoms.atom_name, ["ND1", "NE2"])
    area = shrake_rupley_sasa(atoms.coord, atoms.element)[ring].sum()
    assert features["sse"][0] == "a"
    assert area > 0
    np.testing.assert_allclose([features["sasa_ring"][0], features["sasa_sc"][0]], area, rtol=1e-5)
