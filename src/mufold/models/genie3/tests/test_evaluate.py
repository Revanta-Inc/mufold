import io

import numpy as np
import pytest
from biotite.structure import AtomArray, concatenate
from biotite.structure.io.pdbx import CIFFile, set_structure

from mufold.models.genie3.evaluate import Criteria, score_prediction


def _prediction(chains, sequences):
    arrays = []
    for i, (coords, sequence) in enumerate(zip(chains, sequences, strict=True)):
        atoms = AtomArray(len(coords))
        atoms.coord = coords
        atoms.chain_id[:] = chr(ord("A") + i)
        atoms.res_id[:] = np.arange(1, len(coords) + 1)
        atoms.res_name[:] = [{"A": "ALA", "G": "GLY"}[aa] for aa in sequence]
        atoms.atom_name[:] = "CA"
        atoms.element[:] = "C"
        arrays.append(atoms)
    cif = CIFFile()
    set_structure(cif, concatenate(arrays), data_block="prediction")
    text = io.StringIO()
    cif.write(text)
    n = sum(len(c) for c in chains)
    return {
        "structure": text.getvalue(),
        "pae": np.ones((n, n)),
        "plddt": np.full(n, 0.95),
        "ptm": 0.95,
        "iptm": 0.95,
        "chains_ptm": {chr(ord("A") + i): 0.95 for i in range(len(chains))},
    }


@pytest.fixture
def complex_coords():
    rng = np.random.default_rng(0)
    binder = rng.normal(size=(8, 3)) * 3
    near = rng.normal(size=(8, 3)) * 3 + [12, 0, 0]
    near[0] = binder[0] + [0, 0, 2]
    far = near + np.array([0, 30, 0])
    return binder, near, far


@pytest.mark.parametrize("swap", [False, True])
def test_homomer_chain_assignment_remaps_hotspots(complex_coords, swap):
    binder, near, far = complex_coords
    targets = [far, near] if swap else [near, far]
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    predicted = [(coords @ rotation) + [17, -9, 4] for coords in [binder, *targets]]
    sequence = "A" * len(binder)
    result = score_prediction(
        _prediction(predicted, [sequence] * 3),
        binder,
        [near, far],
        sequence,
        target_sequences=[sequence] * 2,
        interface_residues={0: [0]},
    )
    assert result.complex_rmsd < 1e-3
    assert result.binder_rmsd < 1e-3
    assert result.interface_fraction == 1
    assert result.n_hotspots == 1
    assert result.passes(Criteria())


@pytest.mark.parametrize("provide_sequences", [False, True])
def test_target_chains_without_known_sequence_equivalence_cannot_swap(complex_coords, provide_sequences):
    binder, near, far = complex_coords
    binder_sequence = "A" * len(binder)
    target_sequences = ["A" * len(near), "G" * len(far)]
    result = score_prediction(
        _prediction([binder, far, near], [binder_sequence, *target_sequences]),
        binder,
        [near, far],
        binder_sequence,
        target_sequences=target_sequences if provide_sequences else None,
        interface_residues={0: [0]},
    )
    assert result.complex_rmsd > Criteria().max_complex_rmsd
    assert result.interface_fraction == 0
    assert not result.passes(Criteria())


def test_monomer_target_keeps_its_assignment(complex_coords):
    binder, near, _ = complex_coords
    sequence = "A" * len(binder)
    result = score_prediction(
        _prediction([binder, near], [sequence] * 2),
        binder,
        [near],
        sequence,
        target_sequences=[sequence],
        interface_residues={0: [0]},
    )
    assert result.complex_rmsd < 1e-3
    assert result.interface_fraction == 1
    assert result.passes(Criteria())


def test_binder_cannot_swap_with_an_identical_sequence_target(complex_coords):
    binder, near, far = complex_coords
    sequence = "A" * len(binder)
    result = score_prediction(
        _prediction([near, binder, far], [sequence] * 3),
        binder,
        [near, far],
        sequence,
        target_sequences=[sequence] * 2,
    )
    assert result.complex_rmsd > Criteria().max_complex_rmsd
    assert not result.passes(Criteria())


def test_chain_length_mismatch_cannot_be_hidden_by_total_length(complex_coords):
    binder, near, far = complex_coords
    short, long = near[:-1], np.concatenate([far, near[-1:]])
    result = score_prediction(
        _prediction([binder, short, long], ["A" * len(c) for c in (binder, short, long)]),
        binder,
        [near, far],
        "A" * len(binder),
        target_sequences=["A" * len(near), "A" * len(far)],
    )
    assert np.isinf(result.complex_rmsd)
    assert not result.passes(Criteria())
