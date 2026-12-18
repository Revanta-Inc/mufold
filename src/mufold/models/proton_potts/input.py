from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from mufold.atom_array import AtomArray, get_residue_starts
from mufold.cif import read_bcif, read_cif
from mufold.models.mpnn.input import BACKBONE, THREE_TO_ONE
from mufold.models.mpnn.model import MPNNInput
from mufold.models.proton_potts.alphabet import TOKENS, encode

if TYPE_CHECKING:
    from mufold.models.proton_potts.labeler import ProtonLabeler


@dataclass(frozen=True)
class ProtonInput:
    features: MPNNInput
    chain_ids: tuple[str, ...]
    residue_ids: tuple[int, ...]
    insertion_codes: tuple[str, ...]
    residue_names: tuple[str, ...]


def from_atom_array(
    atoms: AtomArray,
    design_chains: Sequence[str] = ("A",),
    *,
    tokens: Sequence[str] | None = None,
    designed_mask: np.ndarray | None = None,
    labeler: "ProtonLabeler | None" = None,
) -> ProtonInput:
    if labeler is not None:
        if tokens is not None:
            raise ValueError("Pass either tokens or a labeler, not both")
        atoms = labeler.annotate(atoms)
    protein = np.isin(atoms.res_name, (*THREE_TO_ONE, "UNK"))
    if "atomize" in atoms.get_annotation_categories():
        protein &= ~np.asarray(atoms.get_annotation("atomize"), bool)
    atoms = atoms[protein]
    if not len(atoms):
        raise ValueError("AtomArray has no protein residues")
    starts = get_residue_starts(atoms, add_exclusive_stop=True)
    n = len(starts) - 1
    first = starts[:-1]
    chains = tuple(str(x) for x in atoms.chain_id[first])
    names = tuple(str(x) for x in atoms.res_name[first])
    missing = set(design_chains) - set(chains)
    if missing:
        raise ValueError(f"Design chains absent: {sorted(missing)}")
    labels = list(tokens) if tokens is not None else list(names)
    if len(labels) != n:
        raise ValueError(f"Expected {n} protein-residue tokens, got {len(labels)}")
    annotations = atoms.get_annotation_categories()
    occupancy = atoms.occupancy if "occupancy" in annotations else np.ones(len(atoms))
    xyz, mask = np.zeros((n, 4, 3), np.float32), np.zeros((n, 4), bool)
    chain_map: dict[str, int] = {}
    counts: dict[str, int] = {}
    chain, residue_idx = np.zeros(n, np.int32), np.zeros(n, np.int32)
    for r, (start, stop) in enumerate(pairwise(starts)):
        if tokens is None and "protonation_label" in annotations:
            found = {str(x) for x in atoms.get_annotation("protonation_label")[start:stop] if str(x) in TOKENS}
            if len(found) > 1:
                raise ValueError(f"Conflicting protonation labels at protein row {r}")
            if found:
                labels[r] = found.pop()
        if tokens is None and names[r] in ("HIS", "ASP", "GLU") and "-" not in labels[r]:
            raise ValueError(f"Explicit protonation label required for {chains[r]}:{atoms.res_id[start]} {names[r]}")
        if labels[r].split("-")[0] != names[r]:
            raise ValueError(f"Token {labels[r]!r} does not match residue {names[r]} at row {r}")
        chain[r] = chain_map.setdefault(chains[r], len(chain_map))
        residue_idx[r] = counts.get(chains[r], 0)
        counts[chains[r]] = int(residue_idx[r]) + 1
        seen = set()
        for i in range(start, stop):
            if atoms.atom_name[i] not in BACKBONE:
                continue
            slot = BACKBONE.index(atoms.atom_name[i])
            if slot in seen:
                raise ValueError(f"Duplicate backbone atom at row {r}; resolve alternate locations first")
            if not np.isfinite(atoms.coord[i]).all():
                raise ValueError(f"Nonfinite backbone coordinate at row {r}")
            xyz[r, slot] = atoms.coord[i]
            mask[r, slot] = occupancy[i] > 0
            seen.add(slot)
    free = np.isin(chains, design_chains)
    if designed_mask is not None:
        if np.shape(designed_mask) != (n,):
            raise ValueError(f"designed_mask must have shape ({n},)")
        free &= np.asarray(designed_mask, bool)
    return ProtonInput(
        MPNNInput(xyz, mask, encode(labels), residue_idx, chain, np.ones(n, bool), free),
        chains,
        tuple(int(x) for x in atoms.res_id[first]),
        tuple(str(x) for x in atoms.ins_code[first]),
        names,
    )


def from_cif(
    path: str | Path,
    design_chains: Sequence[str] = ("A",),
    *,
    tokens: Sequence[str] | None = None,
    designed_mask: np.ndarray | None = None,
    labeler: "ProtonLabeler | None" = None,
) -> ProtonInput:
    reader = read_bcif if str(path).endswith(".bcif") else read_cif
    atoms = reader(path, model=1, extra_fields=["occupancy"])
    assert isinstance(atoms, AtomArray)
    return from_atom_array(atoms, design_chains, tokens=tokens, designed_mask=designed_mask, labeler=labeler)
