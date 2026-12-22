import os

import equinox as eqx
import jax
import numpy as np
import pytest

from mufold.atom_array import AtomArray, BondType, concatenate, connect_via_residue_names
from mufold.atom_array import ccd_one_letter_code as one_letter_code
from mufold.models.rfd4 import (
    PackingError,
    PackingResult,
    SamplerConfig,
    features_from_structure,
    load_model,
    pack_side_chains,
    packing,
)
from mufold.models.rfd4.constants import C_CRDGRP, C_SEQ, RESIDUE_INDEX, RESIDUES
from mufold.models.rfd4.molecules import residue_chemistry
from mufold.models.rfd4.packing_geometry import packing_geometry_findings
from mufold.models.rfd4.tests.test_molecules import component, edges, identity, selenomethionine, source_sample


def packing_input(complex=True):
    binder = component("ALA", "B", 17)
    binder.ins_code[:] = "A"
    if not complex:
        return binder
    receptor = component("ASN", "R", 43)
    receptor.coord += [15, 0, 0]
    glycan = component("NAG", "G", 1)
    glycan = glycan[glycan.atom_name != "O1"]
    nd2 = receptor.coord[receptor.atom_name == "ND2"][0]
    c1 = glycan.coord[glycan.atom_name == "C1"][0]
    glycan.coord += nd2 + np.array([1.45, 0, 0]) - c1
    atoms = concatenate([binder, receptor, glycan])
    a = np.flatnonzero((atoms.res_name == "ASN") & (atoms.atom_name == "ND2"))[0]
    b = np.flatnonzero((atoms.res_name == "NAG") & (atoms.atom_name == "C1"))[0]
    atoms.bonds.add_bond(a, b, BondType.SINGLE)
    return atoms


@pytest.fixture
def decode_as(monkeypatch):
    """Replaces generation with the input structure, edited by a callback taking the call index and the sample."""

    def install(edit=lambda i, sample: sample):
        calls = []

        def generate(model, features, *, key, **kwargs):
            calls.append((features, np.asarray(jax.random.key_data(key))))
            return edit(len(calls) - 1, source_sample(features))

        monkeypatch.setattr(packing, "generate", generate)
        return calls

    return install


def shift(sample, slot, x):
    return eqx.tree_at(lambda s: s.coordinates, sample, sample.coordinates.at[0, slot, 0].add(x))


@pytest.mark.parametrize("complex", [False, True])
def test_fixed_identity_context_and_terminal_atoms(decode_as, complex):
    atoms = packing_input(complex)
    atoms.coord += [103, -35, 29]
    before = atoms.copy()
    seen = decode_as()
    results = pack_side_chains(None, atoms, repack_mask=atoms.chain_id == "B", key=jax.random.key(42), num_samples=2)
    assert len(results) == 2
    assert len(seen) == 2
    assert not np.array_equal(seen[0][1], seen[1][1])
    original_keys = [item[1].copy() for item in seen]
    pack_side_chains(None, atoms, repack_mask=atoms.chain_id == "B", key=jax.random.key(42), num_samples=2)
    for original, repeat in zip(original_keys, seen[2:], strict=True):
        np.testing.assert_array_equal(original, repeat[1])
    for f, _ in seen:
        assert f[C_SEQ][0] == RESIDUE_INDEX["ALA"]
        np.testing.assert_array_equal(f[C_CRDGRP][0, :5], [0, 0, 0, -1, 0])
        assert not f["is_in_context_conditioning"][0]
        if complex:
            assert f[C_SEQ][1] == RESIDUE_INDEX["ASN"]
            assert f["is_in_context_conditioning"][1:3].all()
    for result in results:
        packed = result.atoms
        original_by_id = {identity(atoms, i): atoms.coord[i] for i in range(len(atoms))}
        packed_by_id = {identity(packed, i): packed.coord[i] for i in range(len(packed))}
        assert packed_by_id.keys() == original_by_id.keys()
        for ident, coord in original_by_id.items():
            if ident[0] != "B" or ident[-1] in ("N", "CA", "C", "O", "OXT"):
                np.testing.assert_array_equal(packed_by_id[ident], coord)
            else:
                np.testing.assert_allclose(packed_by_id[ident], coord, atol=1e-4)
        assert edges(packed) == edges(atoms)
        assert result.backbone_max_displacement == pytest.approx(0, abs=1e-4)
    np.testing.assert_array_equal(atoms.coord, before.coord)
    np.testing.assert_array_equal(atoms.bonds.as_array(), before.bonds.as_array())


def test_missing_input_side_chain_atoms_are_generated(decode_as):
    full = packing_input(True)
    selection = full.chain_id == "B"
    groups = np.where(~selection | np.isin(full.atom_name, ("N", "CA", "C", "O")), 0, -1)
    complete = features_from_structure(full, coordinate_groups=groups, context_mask=~selection)
    atoms = full[~(selection & (full.atom_name == "CB"))]
    decode_as(lambda i, sample: source_sample(complete))
    packed = pack_side_chains(None, atoms, repack_mask=atoms.chain_id == "B", key=jax.random.key(0))[0].atoms
    cb = (packed.chain_id == "B") & (packed.atom_name == "CB")
    np.testing.assert_allclose(packed.coord[cb], full.coord[selection & (full.atom_name == "CB")], atol=1e-4)
    assert packed.ins_code[cb][0] == "A"
    assert edges(packed) == edges(full)


def test_selenomethionine_is_packed_as_methionine(decode_as):
    atoms = selenomethionine()
    decode_as()
    (result,) = pack_side_chains(None, atoms, repack_mask=np.ones(len(atoms), bool), key=jax.random.key(0))
    assert set(result.atoms.res_name) == {"MET"}
    assert "SD" in result.atoms.atom_name


def test_geometry_findings_report_strain_and_clashes():
    atoms = packing_input(False)
    changed = atoms.atom_name == "CB"
    assert packing_geometry_findings(atoms, changed) == []
    strained = atoms.copy()
    strained.coord[changed] += [8, 0, 0]
    (finding,) = packing_geometry_findings(strained, changed)
    pair = list(finding.atoms)
    assert finding.kind == "strained_bond"
    assert set(strained.atom_name[pair]) == {"CA", "CB"}
    assert finding.distance == pytest.approx(np.linalg.norm(np.subtract(*strained.coord[pair])))
    assert "outside" in finding.description
    clashing = packing_input(True)
    cb = np.flatnonzero((clashing.chain_id == "B") & (clashing.atom_name == "CB"))[0]
    distant = np.flatnonzero((clashing.chain_id == "R") & (clashing.atom_name == "CA"))[0]
    clashing.coord[distant] = clashing.coord[cb]
    (finding,) = packing_geometry_findings(clashing, (clashing.chain_id == "B") & (clashing.atom_name == "CB"))
    assert finding.kind == "clash"
    assert sorted(finding.atoms) == sorted((cb, distant))
    assert "covalently linked" in finding.description
    fixed_clash = packing_input(True)
    receptor_ca = np.flatnonzero((fixed_clash.chain_id == "R") & (fixed_clash.atom_name == "CA"))[0]
    glycan_c1 = np.flatnonzero((fixed_clash.chain_id == "G") & (fixed_clash.atom_name == "C1"))[0]
    fixed_clash.coord[glycan_c1] = fixed_clash.coord[receptor_ca]
    generated = (fixed_clash.chain_id == "B") & (fixed_clash.atom_name == "CB")
    assert packing_geometry_findings(fixed_clash, generated) == []


@pytest.mark.parametrize("mode", ["exact", "conditioned"])
def test_backbone_mode_reports_pre_restoration_displacement(decode_as, mode):
    atoms = packing_input(False)
    decode_as(lambda i, sample: shift(sample, 0, 0.05))
    result = pack_side_chains(
        None, atoms, repack_mask=np.ones(len(atoms), bool), key=jax.random.key(7), backbone_mode=mode
    )[0]
    n = result.atoms.coord[result.atoms.atom_name == "N"][0]
    source_n = atoms.coord[atoms.atom_name == "N"][0]
    np.testing.assert_allclose(n, source_n + ([0.05, 0, 0] if mode == "conditioned" else [0, 0, 0]), atol=1e-5)
    np.testing.assert_allclose(
        result.atoms.coord[result.atoms.atom_name == "OXT"], atoms.coord[atoms.atom_name == "OXT"]
    )
    assert result.backbone_max_displacement == pytest.approx(0.05, abs=1e-5)
    assert result.backbone_rmsd == pytest.approx(0.025, abs=1e-5)


def test_decoded_backbone_is_measured_in_the_input_frame(tiny_model, on_cpu):
    atoms = component("GLY", "A", 5)
    atoms.coord += [103, -35, 29]
    (result,) = pack_side_chains(
        tiny_model,
        atoms,
        repack_mask=np.ones(len(atoms), bool),
        key=jax.random.key(3),
        backbone_mode="conditioned",
        cfg=SamplerConfig(num_steps=2, tail_steps=0, recycling_steps=0),
        precision="fp32",
    )
    ca = atoms.atom_name == "CA"
    np.testing.assert_array_equal(result.atoms.coord[result.atoms.atom_name == "CA"], atoms.coord[ca])


def test_invalid_selection_fails():
    atoms = packing_input(True)
    selection = atoms.chain_id == "B"
    partial = selection.copy()
    partial[0] = False
    with pytest.raises(ValueError, match="uniform"):
        pack_side_chains(None, atoms, repack_mask=partial, key=jax.random.key(0))
    with pytest.raises(ValueError, match="standard amino"):
        pack_side_chains(None, atoms, repack_mask=atoms.chain_id == "G", key=jax.random.key(0))
    with pytest.raises(ValueError, match="covalently attached to fixed context: R:43:ASN:ND2-G:1:NAG:C1"):
        pack_side_chains(None, atoms, repack_mask=atoms.chain_id == "R", key=jax.random.key(0))
    with pytest.raises(ValueError, match="positive"):
        pack_side_chains(None, atoms, repack_mask=selection, key=jax.random.key(0), num_samples=0)
    with pytest.raises(ValueError, match="backbone_mode"):
        pack_side_chains(None, atoms, repack_mask=selection, key=jax.random.key(0), backbone_mode="other")
    unbonded = atoms.copy()
    unbonded.bonds = None
    with pytest.raises(ValueError, match="BondList"):
        pack_side_chains(None, unbonded, repack_mask=selection, key=jax.random.key(0))


def test_geometry_findings_are_returned_with_each_sample(decode_as):
    atoms = packing_input(False)
    decode_as(lambda i, sample: shift(sample, 3, 8 * i))
    first, second = pack_side_chains(
        None, atoms, repack_mask=np.ones(len(atoms), bool), key=jax.random.key(1), num_samples=2
    )
    assert first.findings == ()
    (finding,) = second.findings
    assert finding.kind == "strained_bond"
    assert set(second.atoms.atom_name[list(finding.atoms)]) == {"CA", "CB"}
    np.testing.assert_allclose(
        second.atoms.coord[second.atoms.atom_name == "CB"][0],
        atoms.coord[atoms.atom_name == "CB"][0] + [8, 0, 0],
        atol=1e-4,
    )


def test_unassembled_sample_keeps_other_samples(decode_as):
    atoms = packing_input(False)
    calls = decode_as(lambda i, s: eqx.tree_at(lambda s: s.atom_mask, s, s.atom_mask.at[0, 3].set(i == 0)))
    with pytest.raises(PackingError, match=r"1 of 2 samples.*lacks expected heavy atoms") as error:
        pack_side_chains(None, atoms, repack_mask=np.ones(len(atoms), bool), key=jax.random.key(1), num_samples=2)
    assert len(calls) == 2
    first, second = error.value.samples
    assert isinstance(first, PackingResult)
    assert isinstance(second, ValueError)


def helix(sequence):
    def place(a, b, c, bond, angle, torsion):
        bc = (c - b) / np.linalg.norm(c - b)
        normal = np.cross(b - a, bc)
        normal /= np.linalg.norm(normal)
        local = bond * np.array([-np.cos(angle), np.sin(angle) * np.cos(torsion), np.sin(angle) * np.sin(torsion)])
        return c + np.stack((bc, np.cross(normal, bc), normal), -1) @ local

    phi, psi, omega = np.radians([-57.8, -47.0, 180.0])
    n, ca = np.zeros(3), np.array([1.458, 0, 0])
    c = ca + 1.525 * np.array([np.cos(np.radians(68.8)), np.sin(np.radians(68.8)), 0])
    coords = []
    for i in range(len(sequence)):
        if i:
            n = place(n, ca, c, 1.329, np.radians(116.2), psi)
            ca = place(ca, c, n, 1.458, np.radians(121.7), omega)
            c = place(c, n, ca, 1.525, np.radians(111.2), phi)
        coords += [n, ca, c, place(n, ca, c, 1.231, np.radians(120.5), psi + np.pi)]
    names = {one_letter_code(name): name for name in RESIDUES[1:21]}
    atoms = AtomArray(4 * len(sequence))
    atoms.coord = np.asarray(coords, np.float32)
    atoms.chain_id[:] = "A"
    atoms.res_id = np.repeat(np.arange(1, len(sequence) + 1), 4)
    atoms.res_name = np.repeat([names[letter] for letter in sequence], 4)
    atoms.atom_name = np.tile(["N", "CA", "C", "O"], len(sequence))
    atoms.element = np.tile(["N", "C", "C", "O"], len(sequence))
    atoms.bonds = connect_via_residue_names(atoms)
    return atoms


def test_released_weights_pack_ideal_helix(on_cpu):
    source = os.environ.get("RFD4_TEST_CHECKPOINT")
    if source is None:
        pytest.skip("set RFD4_TEST_CHECKPOINT to the published safetensors bundle")
    atoms = helix("SEELLKRFHEWAKQ")
    model = load_model(source)
    results = pack_side_chains(
        model, atoms, repack_mask=np.ones(len(atoms), bool), key=jax.random.key(3), num_samples=2, precision="fp32"
    )
    for result in results:
        packed = result.atoms
        for number, name in zip(atoms.res_id[::4], atoms.res_name[::4], strict=True):
            heavy = {atom for atom, (z, _) in residue_chemistry(str(name)).items() if z > 1 and atom != "OXT"}
            assert set(packed.atom_name[packed.res_id == number]) == heavy
        backbone = np.isin(packed.atom_name, ("N", "CA", "C", "O"))
        np.testing.assert_array_equal(packed.coord[backbone], atoms.coord)
        assert np.isfinite(packed.coord).all()
        assert result.backbone_max_displacement < 1.0
        assert result.findings == ()
