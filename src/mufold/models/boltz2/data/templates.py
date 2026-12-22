import gzip
import io
import itertools
import os
import pickle
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from mufold import cif as pdbx
from mufold.atom_array import AtomArray, filter_amino_acids, get_residue_starts
from mufold.models.boltz2.data import const
from mufold.templates import query_positions

__all__ = [
    "Template",
    "TemplateChain",
    "TemplateRecord",
    "dummy_template_features",
    "global_alignment_score",
    "local_alignments",
    "read_template_chains",
    "template_features",
    "template_records",
]

DEFAULT_MOL_DIR = Path("~/.boltz/mols").expanduser()

NUM_TOKENS = const.num_tokens
_TOKEN_ID = const.token_ids
_UNK = _TOKEN_ID["UNK"]
_AMINO = tuple(const.canonical_tokens)

# const.ref_atoms[:3] (the frame atoms, "always in the order N, CA, C" for protein),
# const.res_to_center_atom and const.res_to_disto_atom, per standard residue.
_NUC_FRAME = ("P", "OP1", "OP2")
_ATOMS: dict[str, tuple[tuple[str, str, str], str, str]] = {
    **{name: (("N", "CA", "C"), "CA", "CA" if name == "GLY" else "CB") for name in _AMINO},
    **dict.fromkeys(("A", "G", "DA", "DG"), (_NUC_FRAME, "C1'", "C4")),
    **dict.fromkeys(("C", "U", "DC", "DT"), (_NUC_FRAME, "C1'", "C2")),
    **dict.fromkeys(("N", "DN"), (_NUC_FRAME, "C1'", "C1'")),
}

# gemmi.one_letter_code: the residues gemmi tabulates with a standard letter (every
# CCD code tested); everything else is "X". (Nucleotide entries never reach a
# protein alignment.)
_ONE_LETTER = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "ASX": "B", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLX": "Z", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "PYL": "O", "SEC": "U", "SER": "S", "THR": "T",
    "TRP": "W", "TRY": "W", "TYR": "Y", "VAL": "V",
    "A": "A", "C": "C", "G": "G", "I": "I", "N": "N", "U": "U",
    "DA": "A", "DC": "C", "DG": "G", "DI": "I", "DN": "N", "DT": "T", "DU": "U",
}  # fmt: skip

# Biopython's PairwiseAligner(scoring="blastp") substitution matrix: BLOSUM62 over
# "ABCDEFGHIJKLMNOPQRSTUVWXYZ*" (J, O, U included). Letters outside it are an error.
_BLOSUM_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ*"
_BLOSUM62 = np.array(
    [
        row.split()
        for row in """
# A  B  C  D  E  F  G  H  I  J  K  L  M  N  O  P  Q  R  S  T  U  V  W  X  Y  Z  *
 4 -2  0 -2 -1 -2  0 -2 -1 -1 -1 -1 -1 -2 -1 -1 -1 -1  1  0  0  0 -3 -1 -2 -1 -4
-2  4 -3  4  1 -3 -1  0 -3 -3  0 -4 -3  4 -1 -2  0 -1  0 -1 -3 -3 -4 -1 -3  0 -4
 0 -3  9 -3 -4 -2 -3 -3 -1 -1 -3 -1 -1 -3 -1 -3 -3 -3 -1 -1  9 -1 -2 -1 -2 -3 -4
-2  4 -3  6  2 -3 -1 -1 -3 -3 -1 -4 -3  1 -1 -1  0 -2  0 -1 -3 -3 -4 -1 -3  1 -4
-1  1 -4  2  5 -3 -2  0 -3 -3  1 -3 -2  0 -1 -1  2  0  0 -1 -4 -2 -3 -1 -2  4 -4
-2 -3 -2 -3 -3  6 -3 -1  0  0 -3  0  0 -3 -1 -4 -3 -3 -2 -2 -2 -1  1 -1  3 -3 -4
 0 -1 -3 -1 -2 -3  6 -2 -4 -4 -2 -4 -3  0 -1 -2 -2 -2  0 -2 -3 -3 -2 -1 -3 -2 -4
-2  0 -3 -1  0 -1 -2  8 -3 -3 -1 -3 -2  1 -1 -2  0  0 -1 -2 -3 -3 -2 -1  2  0 -4
-1 -3 -1 -3 -3  0 -4 -3  4  3 -3  2  1 -3 -1 -3 -3 -3 -2 -1 -1  3 -3 -1 -1 -3 -4
-1 -3 -1 -3 -3  0 -4 -3  3  3 -3  3  2 -3 -1 -3 -2 -2 -2 -1 -1  2 -2 -1 -1 -3 -4
-1  0 -3 -1  1 -3 -2 -1 -3 -3  5 -2 -1  0 -1 -1  1  2  0 -1 -3 -2 -3 -1 -2  1 -4
-1 -4 -1 -4 -3  0 -4 -3  2  3 -2  4  2 -3 -1 -3 -2 -2 -2 -1 -1  1 -2 -1 -1 -3 -4
-1 -3 -1 -3 -2  0 -3 -2  1  2 -1  2  5 -2 -1 -2  0 -1 -1 -1 -1  1 -1 -1 -1 -1 -4
-2  4 -3  1  0 -3  0  1 -3 -3  0 -3 -2  6 -1 -2  0  0  1  0 -3 -3 -4 -1 -2  0 -4
-1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -4
-1 -2 -3 -1 -1 -4 -2 -2 -3 -3 -1 -3 -2 -2 -1  7 -1 -2 -1 -1 -3 -2 -4 -1 -3 -1 -4
-1  0 -3  0  2 -3 -2  0 -3 -2  1 -2  0  0 -1 -1  5  1  0 -1 -3 -2 -2 -1 -1  4 -4
-1 -1 -3 -2  0 -3 -2  0 -3 -2  2 -2 -1  0 -1 -2  1  5 -1 -1 -3 -3 -3 -1 -2  0 -4
 1  0 -1  0  0 -2  0 -1 -2 -2  0 -2 -1  1 -1 -1  0 -1  4  1 -1 -2 -3 -1 -2  0 -4
 0 -1 -1 -1 -1 -2 -2 -2 -1 -1 -1 -1 -1  0 -1 -1 -1 -1  1  5 -1  0 -2 -1 -2 -1 -4
 0 -3  9 -3 -4 -2 -3 -3 -1 -1 -3 -1 -1 -3 -1 -3 -3 -3 -1 -1  9 -1 -2 -1 -2 -3 -4
 0 -3 -1 -3 -2 -1 -3 -3  3  2 -2  1  1 -3 -1 -2 -2 -3 -2  0 -1  4 -3 -1 -1 -2 -4
-3 -4 -2 -4 -3  1 -2 -2 -3 -2 -3 -2 -1 -4 -1 -4 -2 -3 -3 -2 -2 -3 11 -1  2 -2 -4
-1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -4
-2 -3 -2 -3 -2  3 -3  2 -1 -1 -2 -1 -1 -2 -1 -3 -1 -2 -2 -2 -2 -1  2 -1  7 -2 -4
-1  0 -3  1  4 -3 -2  0 -3 -3  1 -3 -1  0 -1 -1  4  0  0 -1 -3 -2 -2 -1 -2  4 -4
-4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4  1
""".strip().splitlines()[1:]
    ],
    dtype=np.int64,
)
_BLOSUM_INDEX = np.full(256, -1, dtype=np.int64)
for _i, _letter in enumerate(_BLOSUM_ALPHABET):
    _BLOSUM_INDEX[ord(_letter)] = _i

_GLOBAL_OPEN, _GLOBAL_EXTEND = -12.0, -1.0  # blastp
_LOCAL_GAP = -1000  # open == extend: Biopython runs linear-gap Smith-Waterman


# --------------------------------------------------------------------------------------
# Inputs and parsed templates
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Template:
    """File inputs use label_asym_id for chain names; AtomArray inputs use chain_id and observed residues."""

    structure: str | os.PathLike | AtomArray
    chain_id: str | Sequence[str] | None = None
    template_id: str | Sequence[str] | None = None
    force: bool = False
    threshold: float | None = None
    name: str | None = None
    residue_map: Mapping[int, int] | None = None

    def resolved_name(self, index: int) -> str:
        if self.name is not None:
            return self.name
        if isinstance(self.structure, AtomArray):
            return f"template_{index}"
        return Path(self.structure).stem


@dataclass(frozen=True, eq=False)
class TemplateChain:
    """One template protein chain as template tokens, one per residue of its sequence."""

    sequence: str
    res_type: np.ndarray  # (n,) int64
    frame_rot: np.ndarray  # (n, 3, 3) float32
    frame_t: np.ndarray  # (n, 3) float32
    frame_mask: np.ndarray  # (n,) bool
    ca: np.ndarray  # (n, 3) float32
    cb: np.ndarray  # (n, 3) float32
    cb_mask: np.ndarray  # (n,) bool
    res_id: np.ndarray | None = None  # (n,) int64
    gap: np.ndarray | None = None  # (n,) bool
    resolved: np.ndarray | None = None  # (n,) bool


@dataclass(frozen=True)
class TemplateRecord:
    name: str
    query_chain: str
    query_st: int
    query_en: int
    template_chain: str
    template_st: int
    template_en: int
    force: bool = False
    threshold: float = float("inf")
    # (template token, query residue index) pairs from ``Template.residue_map``; None for an alignment.
    mapping: tuple[tuple[int, int], ...] | None = None


type _Residue = tuple[str, dict[str, np.ndarray] | None]
type _Chain = tuple[list[_Residue], np.ndarray, np.ndarray]  # residues, residue numbers, gap flags


def read_template_chains(
    structure: str | os.PathLike | AtomArray,
    *,
    mols: Mapping[str, Any] | None = None,
    mol_dir: str | os.PathLike | None = None,
    placeholders: bool = True,
) -> dict[str, TemplateChain]:
    """The template's protein chains, by name, in structure order."""
    if isinstance(structure, AtomArray):
        chains = _array_chains(structure, placeholders)
    else:
        chains = _cif_chains(Path(structure))
    return {name: _template_chain(*chain, mols, mol_dir) for name, chain in chains.items()}


def _read_block(path: Path) -> pdbx.CIFBlock:
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            cif = pdbx.CIFFile.read(io.StringIO(handle.read()))
    else:
        cif = pdbx.CIFFile.read(str(path))
    return cif[next(iter(cif.keys()))]


def _columns(block: pdbx.CIFBlock, category: str, *fields: str) -> list[np.ndarray]:
    """The fields of a category as string arrays; empty if any is missing."""
    if category not in block or any(f not in block[category] for f in fields):
        return []
    return [block[category][f].as_array(str) for f in fields]


def _cif_chains(path: Path) -> dict[str, _Chain]:
    block = _read_block(path)
    poly_type = dict(zip(*_columns(block, "entity_poly", "entity_id", "type"), strict=True))
    # entity -> full sequence, first monomer of each position (microheterogeneity).
    sequences: dict[str, list[tuple[str, str]]] = {}
    for entity, num, mon in zip(*_columns(block, "entity_poly_seq", "entity_id", "num", "mon_id"), strict=True):
        seq = sequences.setdefault(entity, [])
        if not seq or seq[-1][0] != num:
            seq.append((num, mon))

    atoms = pdbx.get_structure(
        block, model=1, altloc="first", use_author_fields=False, extra_fields=["label_entity_id"]
    )
    atoms = atoms[~np.isin(atoms.element, ("H", "D"))]

    chains: dict[str, _Chain] = {}
    for name in dict.fromkeys(atoms.chain_id):
        chain = atoms[atoms.chain_id == name]
        entity = str(chain.label_entity_id[0])
        if poly_type.get(entity) != "polypeptide(L)":
            continue
        full = sequences.get(entity, [])
        position = {num: k for k, (num, _) in enumerate(full)}
        observed: dict[int, dict[str, np.ndarray]] = {}
        for start in get_residue_starts(chain):
            seq_id = str(chain.res_id[start])
            if seq_id not in position:
                raise ValueError(f"{path}: residue {seq_id} of chain {name} is not in its sequence")
            k = position[seq_id]
            if k in observed:
                continue  # point mutation: gemmi keeps the first residue
            residue = chain[(chain.res_id == chain.res_id[start]) & (chain.res_name == chain.res_name[start])]
            if residue.res_name[0] != full[k][1]:
                raise ValueError(f"{path}: alignment mismatch at chain {name} residue {seq_id}")
            observed[k] = {str(a).upper(): c for a, c in zip(residue.atom_name, residue.coord, strict=True)}
        residues = [(mon, observed.get(k)) for k, (_, mon) in enumerate(full)]
        chains[name] = (residues, np.array([int(num) for num, _ in full], np.int64), np.zeros(len(full), bool))
    return chains


def _array_chains(atoms: AtomArray, placeholders: bool) -> dict[str, _Chain]:
    """The array's protein chains by residue number; a number it skips becomes a masked placeholder."""
    atoms = atoms[~np.isin(atoms.element, ("H", "D")) & filter_amino_acids(atoms)]
    chains: dict[str, _Chain] = {}
    for name in dict.fromkeys(atoms.chain_id):
        chain = atoms[atoms.chain_id == name]
        residues: list[_Residue] = []
        numbers: list[int] = []
        gaps: list[bool] = []
        previous: int | None = None
        starts = get_residue_starts(chain, add_exclusive_stop=True)
        for start, stop in itertools.pairwise(starts):
            residue = chain[start:stop]
            number = int(residue.res_id[0])
            if previous is not None and placeholders:
                if number < previous:
                    raise ValueError(
                        f"residue {number} follows {previous} in chain {name}: the residues are not in "
                        "increasing residue-number order, so their gaps are unknown; sort the array or "
                        "pass an explicit Template.residue_map"
                    )
                for missing in range(previous + 1, number):
                    residues.append(("UNK", None))
                    numbers.append(missing)
                    gaps.append(True)
            coords = {str(a).upper(): c for a, c in zip(residue.atom_name, residue.coord, strict=True)}
            residues.append((str(residue.res_name[0]), coords))
            numbers.append(number)
            gaps.append(False)
            previous = number
        chains[str(name)] = (residues, np.array(numbers, np.int64), np.array(gaps, bool))
    return chains


def _ccd_heavy_atoms(
    code: str, mols: Mapping[str, Any] | None, mol_dir: str | os.PathLike | None
) -> list[tuple[str, bool]]:
    """(name, leaving) of the CCD component's heavy atoms, in its order."""
    from rdkit import Chem

    mol = None if mols is None else mols.get(code)
    if mol is None:
        path = Path(mol_dir or DEFAULT_MOL_DIR) / f"{code}.pkl"
        if not path.exists():
            raise ValueError(f"CCD component {code} not found in {path.parent}")
        with path.open("rb") as handle:
            mol = pickle.load(handle)
    mol = Chem.RemoveHs(mol, sanitize=False)
    return [
        (
            atom.GetProp("name"),
            bool(atom.HasProp("leaving_atom") and int(atom.GetProp("leaving_atom")) == 1),
        )
        for atom in mol.GetAtoms()
    ]


def _template_chain(
    residues: list[_Residue],
    numbers: np.ndarray,
    gaps: np.ndarray,
    mols: Mapping[str, Any] | None,
    mol_dir: str | os.PathLike | None,
) -> TemplateChain:
    n = len(residues)
    res_type = np.zeros(n, np.int64)
    frame_atoms = np.zeros((n, 3, 3), np.float32)
    frame_mask = np.zeros(n, bool)
    ca = np.zeros((n, 3), np.float32)
    cb = np.zeros((n, 3), np.float32)
    cb_mask = np.zeros(n, bool)
    letters = []
    for k, (name, atoms) in enumerate(residues):
        letters.append(_ONE_LETTER.get(name, "X"))
        if gaps[k]:  # a placeholder: an UNK token without atoms, which `_row_features` never lays
            res_type[k] = _UNK
            continue
        present = atoms or {}
        if name == "MSE":  # gemmi reads selenomethionine as MET, SE in the SD slot
            name = "MET"
            if "SE" in present:
                present = {**present, "SD": present["SE"]}
        if name not in _TOKEN_ID:
            # Non-standard: one UNK token at the first CCD heavy atom kept (leaving
            # atoms absent from the file are dropped, as for a covalent residue).
            kept = [a for a, leaving in _ccd_heavy_atoms(name, mols, mol_dir) if not leaving or a in present]
            res_type[k] = _UNK
            if kept and kept[0] in present:
                ca[k] = cb[k] = present[kept[0]]
                cb_mask[k] = atoms is not None
            continue
        res_type[k] = _TOKEN_ID[name]
        frame, center, disto = _ATOMS[name]
        if all(a in present for a in frame):
            frame_atoms[k] = [present[a] for a in frame]
            frame_mask[k] = True
        if center in present:
            ca[k] = present[center]
        if disto in present:
            cb[k] = present[disto]
            cb_mask[k] = atoms is not None
    frame_rot, frame_t = _frames(frame_atoms, frame_mask)
    return TemplateChain(
        sequence="".join(letters),
        res_type=res_type,
        frame_rot=frame_rot,
        frame_t=frame_t,
        frame_mask=frame_mask,
        ca=ca,
        cb=cb,
        cb_mask=cb_mask,
        res_id=np.asarray(numbers, np.int64),
        gap=np.asarray(gaps, bool),
        resolved=np.array([atoms is not None for _, atoms in residues], bool),
    )


def _frames(atoms: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, ca, c = atoms[:, 0], atoms[:, 1], atoms[:, 2]
    v1, v2 = c - ca, n - ca
    eps = np.float32(1e-10)
    e1 = v1 / (np.sqrt(np.sum(v1 * v1, axis=-1)) + eps)[:, None]
    u2 = v2 - e1 * np.sum(e1 * v2, axis=-1)[:, None]
    e2 = u2 / (np.sqrt(np.sum(u2 * u2, axis=-1)) + eps)[:, None]
    e3 = np.cross(e1, e2)
    rot = np.stack([e1, e2, e3], axis=-1)
    rot = np.where(mask[:, None, None], rot, np.eye(3, dtype=np.float32))
    return rot.astype(np.float32), np.where(mask[:, None], ca, 0).astype(np.float32)


# --------------------------------------------------------------------------------------
# Alignment (Biopython PairwiseAligner, scoring="blastp")
# --------------------------------------------------------------------------------------


def _encode(sequence: str) -> np.ndarray:
    idx = _BLOSUM_INDEX[np.frombuffer(sequence.encode("latin-1"), dtype=np.uint8)]
    if (idx < 0).any():
        raise ValueError(f"sequence contains letters not in the alphabet: {sequence!r}")
    return idx


def global_alignment_score(query: str, template: str) -> float:
    a, b = _encode(query), _encode(template)
    sub = _BLOSUM62[a[:, None], b[None, :]].astype(np.float64)
    nb = len(b)
    inf = -np.inf
    cols = np.arange(nb + 1, dtype=np.float64)
    m = np.full(nb + 1, inf)
    m[0] = 0.0
    ix = np.full(nb + 1, inf)
    iy = np.full(nb + 1, inf)
    iy[1:] = _GLOBAL_OPEN + _GLOBAL_EXTEND * (cols[1:] - 1)
    for i in range(1, len(a) + 1):
        m_new = np.full(nb + 1, inf)
        m_new[1:] = np.maximum(np.maximum(m[:-1], ix[:-1]), iy[:-1]) + sub[i - 1]
        ix_new = np.maximum(np.maximum(m + _GLOBAL_OPEN, ix + _GLOBAL_EXTEND), iy + _GLOBAL_OPEN)
        ix_new[0] = _GLOBAL_OPEN + _GLOBAL_EXTEND * (i - 1)
        # Iy[j] = max(M[j-1], Ix[j-1]) + open, or Iy[j-1] + extend: a running max.
        opened = np.maximum(m_new, ix_new) + _GLOBAL_OPEN - cols * _GLOBAL_EXTEND
        iy_new = np.full(nb + 1, inf)
        iy_new[1:] = np.maximum.accumulate(opened)[:-1] + (cols[1:] - 1) * _GLOBAL_EXTEND
        m, ix, iy = m_new, ix_new, iy_new
    return float(max(m[nb], ix[nb], iy[nb]))


_H, _V, _D, _START, _END = 0x1, 0x2, 0x4, 0x8, 0x10


def local_alignments(query: str, template: str) -> list[tuple[int, int, int, int]]:
    a, b = _encode(query), _encode(template)
    na, nb = len(a), len(b)
    sub = _BLOSUM62[a[:, None], b[None, :]]
    g = _LOCAL_GAP
    score = np.zeros((na + 1, nb + 1), np.int64)
    trace = np.zeros((na + 1, nb + 1), np.uint8)
    trace[:, 0] = _START
    trace[0, :] = _START
    k = np.arange(nb, dtype=np.int64)  # columns 0..nb-1
    for i in range(1, na + 1):
        diag = score[i - 1, :-1] + sub[i - 1]  # columns 1..nb
        if i < na and nb > 1:
            vert = score[i - 1, 1:nb] + g  # interior columns 1..nb-1
            best_dv = np.maximum(np.maximum(diag[:-1], vert), 0)
            ext = np.concatenate([[0], best_dv])  # column 0 scores 0
            row = np.maximum.accumulate(ext - k * g) + k * g
            score[i, 1:nb] = row[1:]
            left = row[:-1] + g
            best = np.maximum(np.maximum(diag[:-1], left), vert)
            bits = np.where(diag[:-1] == best, _D, 0) | np.where(left == best, _H, 0) | np.where(vert == best, _V, 0)
            trace[i, 1:nb] = np.where(best <= 0, _START, bits)
        last = slice(1, nb + 1) if i == na else slice(nb, nb + 1)
        score[i, last] = np.maximum(diag[last.start - 1 :], 0)
        trace[i, last] = _D
    maximum = int(score.max())
    if maximum <= 0:
        return []
    ends = (score == maximum) & ((trace & _D) != 0) & ((trace & _START) == 0)
    ends[0, :] = ends[:, 0] = False
    trace[ends] |= _END

    # Drop steps into cells no path reaches or that end a path (no zero-score
    # extensions); unreachable cells lose their traces and cannot end a path.
    # Within a row, a horizontal step makes a cell depend on its left neighbor:
    # passable[j] = not end[j] and (other_step[j] or (h[j] and passable[j-1])), a
    # scan solved with running maxima of the last "source" and last "barrier".
    passable = np.zeros((na + 1, nb + 1), bool)
    passable[0, :] = passable[:, 0] = True
    cols = np.arange(nb + 1)
    for i in range(1, na + 1):
        t = trace[i, 1:].copy()
        t[~passable[i - 1, :-1]] &= ~np.uint8(_D)
        t[~passable[i - 1, 1:]] &= ~np.uint8(_V)
        other = (t & (_START | _V | _D)) != 0
        end = (t & _END) != 0
        horizontal = (t & _H) != 0
        source = np.concatenate([[True], other & ~end])
        barrier = np.concatenate([[False], np.where(horizontal, end, ~source[1:])])
        last_source = np.maximum.accumulate(np.where(source, cols, -1))
        last_barrier = np.maximum.accumulate(np.where(barrier, cols, -1))
        row_passable = last_source > last_barrier
        from_left = horizontal & row_passable[:-1]
        t[horizontal & ~row_passable[:-1]] &= ~np.uint8(_H)
        passable[i, 1:] = row_passable[1:]
        trace[i, 1:] = np.where(other | from_left, t, 0)

    out = []
    for i, j in np.argwhere((trace & _END) != 0):
        out.extend(_tracebacks(trace, int(i), int(j)))
    return out


def _tracebacks(trace: np.ndarray, i: int, j: int) -> Iterator[tuple[int, int, int, int]]:
    """Depth-first paths from end point ``(i, j)`` back to start points, H before V before D."""
    step = {_H: (0, 1), _V: (1, 0), _D: (1, 1)}

    def options(cell: tuple[int, int], end: bool) -> list[int]:
        bits = int(trace[cell]) & (_D if end else _H | _V | _D)
        return [m for m in (_H, _V, _D) if bits & m]

    stack = [((i, j), options((i, j), True), 0)]
    moves: list[int] = []
    while stack:
        cell, opts, k = stack[-1]
        if k == len(opts):
            stack.pop()
            if moves:
                moves.pop()
            continue
        stack[-1] = (cell, opts, k + 1)
        di, dj = step[opts[k]]
        prev = (cell[0] - di, cell[1] - dj)
        moves.append(opts[k])
        prev_opts = options(prev, False)
        if not prev_opts:
            if not trace[prev] & _START:
                raise RuntimeError(f"unexpected trace at {prev} in the local alignment")
            forward = moves[::-1]
            run = next((n for n, m in enumerate(forward) if m != forward[0]), len(forward))
            si, sj = step[forward[0]]
            yield prev[0], prev[0] + run * si, prev[1], prev[1] + run * sj
            moves.pop()
            continue
        stack.append((prev, prev_opts, 0))


# --------------------------------------------------------------------------------------
# Records and features
# --------------------------------------------------------------------------------------


def _as_list(ids: str | Sequence[str] | None) -> list[str] | None:
    if ids is None:
        return None
    return [ids] if isinstance(ids, str) else list(ids)


def template_records(
    name: str,
    sequences: Mapping[str, str],
    template_chains: Mapping[str, TemplateChain],
    *,
    chain_id: str | Sequence[str] | None = None,
    template_id: str | Sequence[str] | None = None,
    force: bool = False,
    threshold: float | None = None,
    residue_map: Mapping[int, int] | None = None,
) -> list[TemplateRecord]:
    chain_ids, template_ids = _as_list(chain_id), _as_list(template_id)
    matched = False
    if chain_ids is not None and template_ids is not None:
        if len(chain_ids) != len(template_ids):
            raise ValueError(f"template {name}: chain_id and template_id differ in length")
        matched = len(chain_ids) > 0
    chain_ids = list(sequences) if chain_ids is None else chain_ids
    template_ids = list(template_chains) if template_ids is None else template_ids
    for c in chain_ids:
        if c not in sequences:
            raise ValueError(f"template {name}: chain {c} is not one of the protein chains")
    for t in template_ids:
        if t not in template_chains:
            raise ValueError(f"template {name}: template chain {t} is not a protein chain")
    if force and threshold is None:
        raise ValueError(f"template {name} must have a threshold when force is set")
    threshold = float(threshold) if force and threshold is not None else float("inf")

    if residue_map is not None:
        if len(chain_ids) != 1 or len(template_ids) != 1:
            raise ValueError(
                f"template {name}: a residue_map needs exactly one query chain and one template chain, "
                f"got {len(chain_ids)} and {len(template_ids)}"
            )
        return [
            _mapped_record(
                name, chain_ids[0], sequences[chain_ids[0]], template_ids[0], template_chains[template_ids[0]],
                residue_map, force, threshold,
            )
        ]  # fmt: skip
    if matched:
        pairs = list(zip(chain_ids, template_ids, strict=True))
    elif not chain_ids or not template_ids:
        pairs = []
    else:
        scores = [
            [global_alignment_score(sequences[c], template_chains[t].sequence) for t in template_ids] for c in chain_ids
        ]
        rows, cols = linear_sum_assignment(np.array(scores), maximize=True)
        pairs = [(chain_ids[r], template_ids[c]) for r, c in zip(rows, cols, strict=True)]
    return [
        TemplateRecord(name, c, qs, qe, t, ts, te, force, threshold)
        for c, t in pairs
        for qs, qe, ts, te in local_alignments(sequences[c], template_chains[t].sequence)
    ]


def _mapped_record(
    name: str,
    query_chain: str,
    query: str,
    template_chain: str,
    chain: TemplateChain,
    residue_map: Mapping[int, int],
    force: bool,
    threshold: float,
) -> TemplateRecord:
    if chain.res_id is None or chain.resolved is None:
        raise ValueError(f"template {name}: chain {template_chain} carries no residue numbers")
    tokens = np.flatnonzero(chain.resolved)
    try:
        positions = query_positions(chain.res_id[tokens], len(query), residue_map=residue_map)
    except ValueError as error:
        raise ValueError(f"template {name}, chain {template_chain} on {query_chain}: {error}") from error
    pairs = tuple((int(k), int(q)) for k, q in zip(tokens, positions, strict=True) if q >= 0)
    queries = [q for _, q in pairs]
    return TemplateRecord(
        name, query_chain, min(queries, default=0), max(queries, default=-1) + 1, template_chain,
        pairs[0][0] if pairs else 0, pairs[-1][0] + 1 if pairs else 0, force, threshold, pairs,
    )  # fmt: skip


def dummy_template_features(num_tokens: int) -> dict[str, np.ndarray]:
    feats = _row(num_tokens)
    feats = {k: v[None] for k, v in feats.items()}
    feats["template_restype"] = _one_hot(feats.pop("template_restype"))
    feats["template_force"] = np.zeros(1, bool)
    feats["template_force_threshold"] = np.full(1, np.inf, np.float32)
    return _ordered(feats)


def _row(num_tokens: int) -> dict[str, np.ndarray]:
    n = num_tokens
    return {
        "template_restype": np.zeros(n, np.int64),
        "template_frame_rot": np.zeros((n, 3, 3), np.float32),
        "template_frame_t": np.zeros((n, 3), np.float32),
        "template_cb": np.zeros((n, 3), np.float32),
        "template_ca": np.zeros((n, 3), np.float32),
        "template_mask_cb": np.zeros(n, np.float32),
        "template_mask_frame": np.zeros(n, np.float32),
        "template_mask": np.zeros(n, np.float32),
        "query_to_template": np.zeros(n, np.int64),
        "visibility_ids": np.zeros(n, np.float32),
    }


def _one_hot(res_type: np.ndarray) -> np.ndarray:
    return (res_type[..., None] == np.arange(NUM_TOKENS)).astype(np.int64)


def _ordered(feats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    order = [*_row(0), "template_force", "template_force_threshold"]
    return {k: feats[k] for k in order}


def template_features(
    token_asym_id: np.ndarray,
    token_res_idx: np.ndarray,
    chain_asym_id: Mapping[str, int],
    protein_sequences: Mapping[str, str],
    templates: Sequence[Template],
    *,
    mols: Mapping[str, Any] | None = None,
    mol_dir: str | os.PathLike | None = None,
) -> dict[str, np.ndarray]:
    asym = np.asarray(token_asym_id, np.int64)
    res_idx = np.asarray(token_res_idx, np.int64)
    names = [t.resolved_name(i) for i, t in enumerate(templates)]
    if len(set(names)) != len(names):
        raise ValueError(f"template names must be unique, got {names}")
    rows = []
    for template, name in zip(templates, names, strict=True):
        chains = read_template_chains(
            template.structure, mols=mols, mol_dir=mol_dir, placeholders=template.residue_map is None
        )
        records = template_records(
            name,
            protein_sequences,
            chains,
            chain_id=template.chain_id,
            template_id=template.template_id,
            force=template.force,
            threshold=template.threshold,
            residue_map=template.residue_map,
        )
        if not records:
            raise ValueError(f"template {name}: none of its protein chains align to a protein chain of the job")
        rows.append(_row_features(asym, res_idx, chain_asym_id, chains, records, len(rows)))
    if not rows:
        return dummy_template_features(len(asym))
    feats = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    feats["template_restype"] = _one_hot(feats["template_restype"])
    return _ordered(feats)


def _row_features(
    asym: np.ndarray,
    res_idx: np.ndarray,
    chain_asym_id: Mapping[str, int],
    chains: Mapping[str, TemplateChain],
    records: Sequence[TemplateRecord],
    row_id: int,
) -> dict[str, np.ndarray]:
    """``compute_template_features`` for one template (records in order; later win)."""
    feats = _row(len(asym))
    templated: dict[int, int] = {}
    for rec in records:
        q_asym = chain_asym_id[rec.query_chain]
        q_tokens = np.flatnonzero(asym == q_asym)
        lookup = np.full(int(res_idx[q_tokens].max(initial=-1)) + 1, -1, np.int64)
        lookup[res_idx[q_tokens]] = q_tokens
        chain = chains[rec.template_chain]
        if rec.mapping is None:
            # WART: the alignment range is ignored -- the whole template chain is laid on
            # the query at this offset.
            src = np.arange(len(chain.res_type))
            query_res = src - (rec.template_st - rec.query_st)
        else:
            src = np.array([k for k, _ in rec.mapping], np.int64)
            query_res = np.array([q for _, q in rec.mapping], np.int64)
        ok = (query_res >= 0) & (query_res < len(lookup))
        src, query_res = src[ok], query_res[ok]
        present = lookup[query_res] >= 0
        src, query_res = src[present], query_res[present]
        if chain.gap is not None:  # a number the array skips is not templated: its query residue stays masked
            keep = ~chain.gap[src]
            src, query_res = src[keep], query_res[keep]
        dst = lookup[query_res]
        feats["template_restype"][dst] = chain.res_type[src]
        feats["template_frame_rot"][dst] = chain.frame_rot[src]
        feats["template_frame_t"][dst] = chain.frame_t[src]
        feats["template_cb"][dst] = chain.cb[src]
        feats["template_ca"][dst] = chain.ca[src]
        feats["template_mask_cb"][dst] = chain.cb_mask[src]
        feats["template_mask_frame"][dst] = chain.frame_mask[src]
        feats["template_mask"][dst] = 1.0  # WART: unresolved residues included
        templated[q_asym] = row_id
    for q_asym, pdb_id in templated.items():
        feats["visibility_ids"][asym == q_asym] = pdb_id
    for a in sorted(set(chain_asym_id.values())):
        if a not in templated:
            feats["visibility_ids"][asym == a] = -1 - a
    last = records[-1]
    feats["template_force"] = np.asarray(last.force)
    feats["template_force_threshold"] = np.asarray(last.threshold, np.float32)
    return feats
