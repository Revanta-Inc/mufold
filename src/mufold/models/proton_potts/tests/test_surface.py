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


def _strand_ca(n: int, *, start: np.ndarray | None = None, flip: float = 1.0) -> np.ndarray:
    """Ideal beta-strand CA coordinates (pleated zig-zag along x, 3.3 Å/residue)."""
    origin = np.zeros(3) if start is None else start
    t = np.arange(n, dtype=np.float64)
    y = flip * 1.1 * np.where(t % 2 == 0, 1.0, -1.0)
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


def test_shrake_rupley_sasa_matches_biotite_single_radii_including_metals():
    ca = np.vstack([_helix_ca(14), _strand_ca(10, start=np.array([8.0, 0.0, 0.0]))])
    chains = np.array(["A"] * 14 + ["B"] * 10)
    res_ids = np.concatenate([np.arange(1, 15), np.arange(1, 11)])
    atoms = _build_protein(ca, chains, res_ids)
    # Include metal elements and an unknown element to verify the full VdW table and 1.80 Å fallback.
    atoms.element[0] = "ZN"
    atoms.element[1] = "FE"
    atoms.element[2] = "CA"
    atoms.element[3] = "XX"

    ours = shrake_rupley_sasa(atoms.coord, atoms.element)
    bt_struc = pytest.importorskip("biotite.structure")
    theirs = bt_struc.sasa(atoms.to_biotite(), vdw_radii="Single", ignore_ions=False)
    np.testing.assert_allclose(ours, theirs, atol=1e-4, rtol=1e-4)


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
    # Alpha-helix with insertion codes (diff == 0) plus a real intra-chain gap (res_id jumps 12 -> 20).
    helix1 = _helix_ca(12)
    helix2 = _helix_ca(10, start=np.array([0.0, 0.0, 20.0]))
    ca = np.vstack([helix1, helix2])
    chains = np.full(22, "A")
    res_ids = np.array([1, 2, 3, 4, 5, 5, 5, 6, 7, 8, 9, 10, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29])
    atoms = _build_protein(ca, chains, res_ids)
    # Give the two insertion-code residues distinct ins_codes so Biotite sees 22 separate residues.
    atoms.ins_code[5 * 5 : 6 * 5] = "A"
    atoms.ins_code[6 * 5 : 7 * 5] = "B"

    ours = psea_sse(ca, res_ids, chains)
    assert "a" in ours[:12]
    assert "a" in ours[12:]

    # Short 3-strict-residue strand (length 6): isolated stays coil, sandwiched in a 3-strand sheet becomes 'b'.
    s_iso = _strand_ca(6)
    assert np.all(psea_sse(s_iso, list(range(1, 7)), ["A"] * 6) == "c")

    s1 = _strand_ca(6, start=np.array([0.0, 0.0, 0.0]))
    s2 = _strand_ca(6, start=np.array([0.0, 4.7, 0.0]))[::-1]
    s3 = _strand_ca(6, start=np.array([0.0, -4.7, 0.0]))[::-1]
    sheet_ca = np.vstack([s1, s2, s3])
    sheet_chains = np.array(["A"] * 6 + ["B"] * 6 + ["C"] * 6)
    sheet_rids = np.concatenate([np.arange(1, 7), np.arange(1, 7), np.arange(1, 7)])
    sheet_atoms = _build_protein(sheet_ca, sheet_chains, sheet_rids)
    sheet_ours = psea_sse(sheet_ca, sheet_rids, sheet_chains)
    assert "b" in sheet_ours[:6]

    # Multi-chain with continuous res_ids breaks across chains; non-finite CA coords yield '' without crashing.
    h12 = _helix_ca(12)
    split_chains = np.array(["A"] * 6 + ["B"] * 6)
    assert np.all(psea_sse(h12, np.arange(1, 13), split_chains) == "c")
    h12_inf = h12.copy()
    h12_inf[0] = np.inf
    h12_inf[-1] = np.nan
    out_inf = psea_sse(h12_inf, np.arange(1, 13), np.full(12, "A"))
    assert out_inf[0] == ""
    assert out_inf[-1] == ""
    assert len(psea_sse(np.empty((0, 3)), [], [])) == 0

    try:
        from biotite.structure import PSeaElement, annotate_sse
    except ImportError:
        return
    np.testing.assert_array_equal(ours, PSeaElement.to_symbols(annotate_sse(atoms.to_biotite())))
    np.testing.assert_array_equal(sheet_ours, PSeaElement.to_symbols(annotate_sse(sheet_atoms.to_biotite())))


def test_titratable_features_exact_sse_and_sasa_parity_with_biotite():
    ca = _helix_ca(10)
    chains = np.full(10, "A")
    res_ids = np.arange(1, 11)
    atoms = _build_protein(ca, chains, res_ids)
    mask5 = atoms.res_id == 5
    atoms.res_name[mask5] = "HIS"
    idx5 = np.flatnonzero(mask5)
    atoms.atom_name[idx5[3]] = "ND1"
    atoms.element[idx5[3]] = "N"
    atoms.atom_name[idx5[4]] = "NE2"
    atoms.element[idx5[4]] = "N"

    feats = titratable_features(atoms)["his"].columns
    assert feats["sse"][0] == "a"
    assert feats["sasa_ring"][0] > 0
    assert feats["sasa_sc"][0] == pytest.approx(feats["sasa_ring"][0], rel=1e-5)

    try:
        from biotite.structure import sasa
    except ImportError:
        return
    bt_sasa = sasa(atoms.to_biotite(), vdw_radii="Single")
    expected_ring = float(bt_sasa[idx5[3:5]].sum())
    expected_sc = float(bt_sasa[idx5[3:5]].sum())  # ND1, NE2 are the only non-backbone atoms on res 5
    np.testing.assert_allclose(feats["sasa_ring"][0], expected_ring, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(feats["sasa_sc"][0], expected_sc, atol=1e-4, rtol=1e-4)
