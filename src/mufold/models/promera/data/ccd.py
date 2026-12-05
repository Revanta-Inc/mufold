import functools
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mufold.ccd import ATOMIC_NUMBERS, Component, ConformerStore

__all__ = [
    "BRANCHED",
    "DNA",
    "LIGAND",
    "PROTEIN",
    "RNA",
    "STD_AA",
    "STD_DNA",
    "STD_RNA",
    "STD_TYPES",
    "TOKENS",
    "ResidueTemplate",
    "component_store",
    "is_std",
    "letter_to_rname",
    "residue_template",
    "residue_template_from_component",
    "rname_to_letter",
    "rname_to_token",
]

PROTEIN = "polymer:polypeptide(L)"
RNA = "polymer:polyribonucleotide"
DNA = "polymer:polydeoxyribonucleotide"
LIGAND = "non-polymer"
BRANCHED = "branched:oligosaccharide"
STD_TYPES = (PROTEIN, RNA, DNA)

STD_AA = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M",
    "MSE": "M",  # selenomethionine
    "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "UNK": "X",
}  # fmt: skip
STD_RNA = {"A": "A", "G": "G", "C": "C", "U": "U", "N": "N"}
STD_DNA = {"DA": "A", "DG": "G", "DC": "C", "DT": "T", "DN": "N"}
_STD = {PROTEIN: STD_AA, RNA: STD_RNA, DNA: STD_DNA}

# This vocabulary is shared by residue and MSA inputs.
TOKENS = (
    "<pad>", "<gap>",
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK",
    "A", "G", "C", "U", "N",
    "DA", "DG", "DC", "DT", "DN",
    "<other>",
)  # fmt: skip
TOKEN_INDEX = {name: i for i, name in enumerate(TOKENS)}


def is_std(rname: str, mol_type: str) -> bool:
    """Standard residues take one token; everything else one token per atom."""
    return rname in _STD.get(mol_type, ())


def letter_to_rname(letter: str, mol_type: str) -> str:
    """One-letter code -> CCD code. M is MET, X is UNK; unknown letters raise ValueError."""
    table = {v: k for k, v in _STD[mol_type].items()}
    if mol_type == PROTEIN:
        table["M"] = "MET"  # MSE also maps to M; the letter means MET
    try:
        return table[letter]
    except KeyError:
        raise ValueError(f"{mol_type} sequence has letter {letter!r} outside {''.join(sorted(table))}") from None


def rname_to_letter(rname: str, mol_type: str) -> str:
    """CCD code -> the letter used to look up and encode alignments."""
    if mol_type in _STD:
        return _STD[mol_type].get(rname, "X" if mol_type == PROTEIN else "N")
    return "X"


def rname_to_token(rname: str, mol_type: str) -> int:
    """The ``restype`` index: MSE reads as MET, anything non-standard as <other>."""
    if mol_type == PROTEIN and rname == "MSE":
        rname = "MET"
    return TOKEN_INDEX[rname if is_std(rname, mol_type) else "<other>"]


@dataclass(frozen=True, slots=True)
class ResidueTemplate:
    code: str
    atom_name: np.ndarray  # str, CIF order
    symbol: np.ndarray  # capitalized element symbol, as written to mmCIF
    atomic_number: np.ndarray  # int; 0 for unknown elements
    charge: np.ndarray  # int
    n_hydrogens: np.ndarray  # int, bonded H/D per heavy atom
    coord: np.ndarray  # [n, 3] float64 reference coordinates
    bonds: np.ndarray  # [k, 2] int, heavy-atom bonds in template indices

    def __len__(self) -> int:
        return len(self.atom_name)

    def index(self, atom_name: str) -> int:
        hits = np.flatnonzero(self.atom_name == atom_name)
        if not len(hits):
            raise ValueError(f"{self.code} has no atom {atom_name!r}")
        return int(hits[0])


def _store_path() -> Path | str:
    from mufold.weights import path

    return os.environ.get("PROMERA_CCD") or path("promera", "ccd_ideal.npz")


@functools.cache
def component_store(path: Path | str | None = None) -> ConformerStore:
    return ConformerStore.load(_store_path() if path is None else path)


def _residue_template_from_entry(code: str, entry: Mapping[str, np.ndarray], keep_leaving: bool) -> ResidueTemplate:
    element = entry["element"]
    hydrogen = np.isin(element, ("H", "D"))
    n_h = np.zeros(len(element), np.int64)
    for i, j in entry["bonds"]:
        if hydrogen[i]:
            n_h[j] += 1
        elif hydrogen[j]:
            n_h[i] += 1

    keep = ~hydrogen & (keep_leaving | ~entry["leaving"])
    if not bool(keep.any()):
        raise ValueError(f"CCD component {code!r} has no heavy atoms")
    if not entry["mask"][keep].all():
        raise ValueError(f"CCD component {code!r} has atoms without coordinates")
    renumber = np.full(len(element), -1)
    renumber[keep] = np.arange(int(keep.sum()))
    bonds = entry["bonds"]
    bonds = renumber[bonds[keep[bonds].all(axis=-1)]] if len(bonds) else np.zeros((0, 2), int)
    return ResidueTemplate(
        code=code,
        atom_name=entry["atom_name"][keep],
        symbol=np.asarray([str(e).capitalize() for e in element[keep]]),
        atomic_number=np.asarray([ATOMIC_NUMBERS.get(str(e), 0) for e in element[keep]]),
        charge=entry["charge"][keep].astype(np.int64),
        n_hydrogens=n_h[keep],
        coord=entry["coord"][keep].astype(np.float64),
        bonds=bonds.reshape(-1, 2),
    )


def residue_template_from_component(component: Component, keep_leaving: bool) -> ResidueTemplate:
    return _residue_template_from_entry(component.code, component.to_store_entry(keep_hydrogens=True), keep_leaving)


@functools.cache
def residue_template(code: str, keep_leaving: bool) -> ResidueTemplate:
    """Heavy atoms of `code`, with or without its leaving atoms."""
    entry = component_store().get(code)
    if entry is None:
        raise ValueError(f"CCD component {code!r} is not in the store")
    return _residue_template_from_entry(code, entry, keep_leaving)
