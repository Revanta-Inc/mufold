from dataclasses import dataclass

import numpy as np
from biotite.structure import AtomArray
from rdkit.Chem import GetPeriodicTable

from mufold.alphabet import AMINO_ACIDS
from mufold.models.mpnn.alphabet import LEGACY_ALPHABET, RESTYPE_ALPHABET
from mufold.models.mpnn.model import MPNNInput

THREE_TO_ONE = dict(
    zip(
        [
            "ALA",
            "ARG",
            "ASN",
            "ASP",
            "CYS",
            "GLN",
            "GLU",
            "GLY",
            "HIS",
            "ILE",
            "LEU",
            "LYS",
            "MET",
            "PHE",
            "PRO",
            "SER",
            "THR",
            "TRP",
            "TYR",
            "VAL",
        ],
        AMINO_ACIDS,
        strict=True,
    )
)
BACKBONE = ("N", "CA", "C", "O")


@dataclass(frozen=True)
class DesignSettings:
    design_chains: tuple[str, ...]
    num_sequences: int = 8
    temperature: float = 0.1
    seed: int = 0


def protein_residues(atoms: AtomArray) -> tuple[np.ndarray, list[list[int]]]:
    """Ligand-context atoms, and each protein residue's atom indices in `MPNNInput` row order."""
    chain_ids = np.asarray(atoms.chain_id).astype(str)
    residue_ids = np.asarray(atoms.res_id)
    insertion_codes = np.asarray(atoms.ins_code).astype(str)
    residue_names = np.asarray(atoms.res_name).astype(str)
    atomize = ~np.isin(residue_names, list(THREE_TO_ONE))
    if "atomize" in atoms.get_annotation_categories():
        atomize |= np.asarray(atoms.get_annotation("atomize"), bool)
    groups: list[list[int]] = []
    last = None
    for i in np.flatnonzero(~atomize):
        key = (chain_ids[i], int(residue_ids[i]), insertion_codes[i], residue_names[i])
        if key != last:
            groups.append([])
            last = key
        groups[-1].append(int(i))
    return atomize, groups


def atom_occupancy(atoms: AtomArray) -> np.ndarray:
    """Per-atom occupancy, 1 when the AtomArray has none; protein atoms at <= 0 are absent."""
    if "occupancy" in atoms.get_annotation_categories():
        return np.asarray(atoms.occupancy)
    return np.ones(len(atoms), np.float32)


def from_atom_array(atoms: AtomArray, settings: DesignSettings, *, ca_only: bool = False) -> MPNNInput:
    if len(atoms) == 0:
        raise ValueError("AtomArray is empty")
    chain_ids = np.asarray(atoms.chain_id).astype(str)
    residue_names = np.asarray(atoms.res_name).astype(str)
    atom_names = np.asarray(atoms.atom_name).astype(str)
    atomize, groups = protein_residues(atoms)
    if not groups:
        raise ValueError("AtomArray has no protein residues")
    n = len(groups)
    alphabet = LEGACY_ALPHABET if ca_only else RESTYPE_ALPHABET
    sequence = np.full(n, alphabet.index("X"), np.int32)
    xyz = np.zeros((n, 3) if ca_only else (n, 4, 3), np.float32)
    mask = np.zeros((n,) if ca_only else (n, 4), bool)
    chain = np.zeros(n, np.int32)
    residue_idx = np.zeros(n, np.int32)
    designed = np.zeros(n, bool)
    chain_map: dict[str, int] = {}
    count: dict[str, int] = {}
    occupancy = atom_occupancy(atoms)
    for r, indices in enumerate(groups):
        first = indices[0]
        chain_id = chain_ids[first]
        chain[r] = chain_map.setdefault(chain_id, len(chain_map))
        residue_idx[r] = count.get(chain_id, 0)
        count[chain_id] = residue_idx[r] + 1
        designed[r] = chain_id in settings.design_chains
        letter = THREE_TO_ONE.get(residue_names[first], "X")
        sequence[r] = alphabet.index(letter)
        for i in indices:
            if occupancy[i] <= 0:
                continue
            name = atom_names[i]
            if ca_only:
                if name == "CA":
                    xyz[r] = atoms.coord[i]
                    mask[r] = True
            elif name in BACKBONE:
                j = BACKBONE.index(name)
                xyz[r, j] = atoms.coord[i]
                mask[r, j] = True
    if not set(settings.design_chains).issubset(chain_map):
        missing = set(settings.design_chains) - set(chain_map)
        raise ValueError(f"design chain(s) absent: {sorted(missing)}")
    ligand_indices = np.flatnonzero(atomize)
    if "atomic_number" in atoms.get_annotation_categories():
        ligand_type = np.asarray(atoms.get_annotation("atomic_number"))[ligand_indices].astype(np.int32)
    else:
        periodic = GetPeriodicTable()
        elements = np.asarray(atoms.element).astype(str)
        ligand_type = np.asarray(
            [periodic.GetAtomicNumber(elements[i].title()) if elements[i] else 0 for i in ligand_indices],
            np.int32,
        )
    return MPNNInput(
        xyz,
        mask,
        sequence,
        residue_idx,
        chain,
        np.ones(n, bool),
        designed,
        settings.temperature,
        ligand_xyz=np.asarray(atoms.coord[ligand_indices], np.float32),
        ligand_type=ligand_type,
        ligand_mask=np.ones(len(ligand_indices), bool),
    )
