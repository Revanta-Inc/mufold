import numpy as np
import pytest

from mufold.models.proton_potts.hbonds import find_hbonds

H_DIRECTION = np.array([np.cos(np.radians(4)), -np.sin(np.radians(4)), 0.0])


def system(*residues):
    atoms = [(rn, atom, xyz, i) for i, (rn, xyzs) in enumerate(residues) for atom, xyz in xyzs.items()]
    resn, name, xyz, residue = zip(*atoms, strict=True)
    return np.array(xyz, float), np.full(len(atoms), "A"), np.array(residue), np.array(resn), np.array(name)


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def backbone_donor():
    c, ca = (r * unit([-np.cos(np.radians(61)), s * np.sin(np.radians(61)), 0]) for r, s in ((1.33, 1), (1.46, -1)))
    return ("ALA", {"CA": [-5.0, 5.0, 0.0], "C": c}), ("GLY", {"N": [0.0, 0.0, 0.0], "CA": ca})


def test_backbone_hydrogen_sits_four_degrees_off_the_bisector():
    o = 3.0 * H_DIRECTION
    acceptor = ("GLY", {"C": o + 1.23 * unit(o + np.array([0.8, 0.6, 0.0])), "O": o})
    (bond,) = find_hbonds(*system(*backbone_donor(), acceptor))
    assert (bond.da, bond.ha) == (pytest.approx(3.0), pytest.approx(2.0))
    assert bond.dha == pytest.approx(180.0, abs=1e-4)
    np.testing.assert_allclose(bond.hydrogen, H_DIRECTION, atol=1e-6)
    assert not bond.override


def test_acceptor_behind_its_antecedent_is_rejected():
    o = 3.0 * H_DIRECTION
    acceptor = ("GLY", {"C": o - 1.23 * unit(o), "O": o})
    assert find_hbonds(*system(*backbone_donor(), acceptor)) == []


def test_free_cysteine_donates_with_the_thiol_geometry_and_a_disulfide_does_not():
    phi = np.radians(180.0 - 96.0)
    direction = np.array([np.cos(phi), np.sin(phi), 0.0])
    sg = np.array([1.82, 0.0, 0.0])
    o = sg + 1.34 * direction + 2.0 * direction
    cysteine = ("CYS", {"CB": np.zeros(3), "SG": sg})
    acceptor = ("GLY", {"C": o + 1.23 * unit([0.2, 1.0, 0.0]), "O": o})
    (bond,) = find_hbonds(*system(cysteine, acceptor))
    assert bond.ha == pytest.approx(2.0)
    assert bond.dha == pytest.approx(180.0, abs=1e-4)
    partner = ("CYS", {"CB": [3.86, 1.0, -1.2], "SG": [3.86, 0.0, 0.0]})
    assert find_hbonds(*system(cysteine, acceptor, partner)) == []
