from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from biotite.structure import AtomArray

__all__ = [
    "CDR_WINDOWS",
    "ContactAtom",
    "ContactRestraint",
    "EpitopeConstraint",
    "EpitopeResidue",
    "TFGConstraint",
    "build_tfg_constraint_features",
]

CDR_WINDOWS: tuple[tuple[int, int], ...] = ((24, 40), (50, 66), (88, 115))

_AA3TO1: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


def _strict_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer, got the boolean {value!r}.")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value.strip()):
        return int(value.strip())
    raise ValueError(f"{label} must be an integer (or a string of digits), got {value!r}.")


def _strict_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{label} must be a finite number, got {value!r}.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{label} must be a finite number, got {value!r}.")
    return num


@dataclass(frozen=True, slots=True)
class ContactAtom:
    position: int
    chain: str | None = None
    entity: int | None = None
    copy: int | None = None
    atom: str | None = None

    def __post_init__(self) -> None:
        if self.chain is None and self.entity is None:
            raise ValueError("ContactAtom requires either 'chain' or 'entity'.")
        if self.chain is not None and (self.entity is not None or self.copy is not None):
            raise ValueError("ContactAtom cannot combine 'chain' with 'entity' or 'copy'.")
        object.__setattr__(self, "position", _strict_int(self.position, "ContactAtom.position"))
        if self.entity is not None:
            object.__setattr__(self, "entity", _strict_int(self.entity, "ContactAtom.entity"))
        if self.copy is not None:
            object.__setattr__(self, "copy", _strict_int(self.copy, "ContactAtom.copy"))


@dataclass(frozen=True, slots=True)
class ContactRestraint:
    """One TFG distance restraint between two atoms: ``[min_distance, max_distance]`` Å."""

    left: ContactAtom
    right: ContactAtom
    max_distance: float
    min_distance: float = 0.0

    def __post_init__(self) -> None:
        lo = _strict_number(self.min_distance, "ContactRestraint.min_distance")
        hi = _strict_number(self.max_distance, "ContactRestraint.max_distance")
        if lo < 0.0 or hi <= 0.0 or lo > hi:
            raise ValueError(f"invalid contact distance bounds [{lo}, {hi}]")
        object.__setattr__(self, "min_distance", lo)
        object.__setattr__(self, "max_distance", hi)


@dataclass(frozen=True, slots=True)
class EpitopeResidue:
    position: int
    chain: str | None = None
    entity: int | None = None
    copy: int | None = None
    residue: str | None = None

    def __post_init__(self) -> None:
        if self.chain is None and (self.entity is None or self.copy is None):
            raise ValueError("EpitopeResidue requires either 'chain' or both 'entity' and 'copy'.")
        if self.chain is not None and (self.entity is not None or self.copy is not None):
            raise ValueError("EpitopeResidue cannot combine 'chain' with 'entity' or 'copy'.")
        object.__setattr__(self, "position", _strict_int(self.position, "EpitopeResidue.position"))
        if self.entity is not None:
            object.__setattr__(self, "entity", _strict_int(self.entity, "EpitopeResidue.entity"))
        if self.copy is not None:
            object.__setattr__(self, "copy", _strict_int(self.copy, "EpitopeResidue.copy"))


@dataclass(frozen=True, slots=True)
class EpitopeConstraint:
    """Epitope-only rigid-body TFG constraint (requires ``movable_chains``)."""

    residues: tuple[EpitopeResidue, ...]
    paratope: str | Mapping[str, Sequence[tuple[int, int]]] = "all"
    min_fraction: float = 0.5

    def __post_init__(self) -> None:
        residues = tuple(self.residues)
        if not residues:
            raise ValueError("constraint.epitope.residues must be a non-empty list.")
        object.__setattr__(self, "residues", residues)
        frac = _strict_number(self.min_fraction, "constraint.epitope.min_fraction")
        if not 0.0 < frac <= 1.0:
            raise ValueError("constraint.epitope.min_fraction must be in (0, 1].")
        object.__setattr__(self, "min_fraction", frac)


@dataclass(frozen=True, slots=True)
class TFGConstraint:
    contact: tuple[ContactRestraint, ...] = ()
    movable_chains: tuple[str, ...] | None = None
    epitope: EpitopeConstraint | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "contact", tuple(self.contact))
        if self.epitope is not None and self.contact:
            raise ValueError("constraint.epitope and constraint.contact cannot be combined in one request.")
        if self.movable_chains is not None:
            chains = tuple(str(c) for c in self.movable_chains)
            if not chains:
                raise ValueError("constraint.movable_chains must be a non-empty list of chain ids.")
            if len(set(chains)) != len(chains):
                raise ValueError("constraint.movable_chains contains a repeated chain id.")
            object.__setattr__(self, "movable_chains", chains)

    @classmethod
    def from_dict(cls, spec: Mapping[str, Any]) -> TFGConstraint:
        if not isinstance(spec, Mapping):
            raise ValueError("constraint must be an object.")
        supported = {"contact", "movable_chains", "epitope"}
        unknown = sorted(set(spec.keys()) - supported)
        if unknown:
            raise ValueError(f"Unsupported constraint key(s): {', '.join(unknown)}.")

        contacts: list[ContactRestraint] = []
        for idx, item in enumerate(spec.get("contact") or ()):
            if not isinstance(item, Mapping):
                raise ValueError(f"constraint.contact[{idx}] must be an object.")
            e1 = item.get("entity1", item.get("left_entity"))
            e2 = item.get("entity2", item.get("right_entity"))
            c1 = item.get("copy1", item.get("left_copy"))
            c2 = item.get("copy2", item.get("right_copy"))
            p1 = item.get("position1", item.get("left_position"))
            p2 = item.get("position2", item.get("right_position"))
            a1 = item.get("atom1", item.get("left_atom"))
            a2 = item.get("atom2", item.get("right_atom"))
            ch1 = item.get("chain1")
            ch2 = item.get("chain2")
            contacts.append(
                ContactRestraint(
                    left=ContactAtom(position=p1, chain=ch1, entity=e1, copy=c1, atom=a1),
                    right=ContactAtom(position=p2, chain=ch2, entity=e2, copy=c2, atom=a2),
                    min_distance=item.get("min_distance", 0.0),
                    max_distance=item["max_distance"],
                )
            )

        movable = spec.get("movable_chains")
        if movable is not None:
            if not isinstance(movable, list) or not movable:
                raise ValueError("constraint.movable_chains must be a non-empty list of chain ids.")
            movable = tuple(str(c) for c in movable)

        epitope_obj: EpitopeConstraint | None = None
        if "epitope" in spec and spec["epitope"] is not None:
            epi = spec["epitope"]
            if not isinstance(epi, Mapping):
                raise ValueError("constraint.epitope must be an object.")
            extra = sorted(set(epi.keys()) - {"residues", "paratope", "min_fraction"})
            if extra:
                raise ValueError(f"Unknown constraint.epitope field(s): {extra}.")
            res_list = epi.get("residues")
            if not isinstance(res_list, list) or not res_list:
                raise ValueError("constraint.epitope.residues must be a non-empty list.")
            parsed_res = []
            for idx, r in enumerate(res_list):
                if not isinstance(r, Mapping):
                    raise ValueError(f"constraint.epitope.residues[{idx}] must be an object.")
                r_extra = sorted(set(r.keys()) - {"chain", "entity", "copy", "position", "residue"})
                if r_extra:
                    raise ValueError(f"constraint.epitope.residues[{idx}]: unknown field(s) {r_extra}.")
                parsed_res.append(
                    EpitopeResidue(
                        position=r.get("position"),
                        chain=r.get("chain"),
                        entity=r.get("entity"),
                        copy=r.get("copy"),
                        residue=r.get("residue"),
                    )
                )
            paratope_raw = epi.get("paratope", "all")
            paratope: str | Mapping[str, Sequence[tuple[int, int]]]
            if isinstance(paratope_raw, str):
                paratope = paratope_raw
            elif (
                isinstance(paratope_raw, Mapping)
                and set(paratope_raw.keys()) == {"windows"}
                and isinstance(paratope_raw["windows"], Mapping)
            ):
                paratope = {
                    str(ch): tuple((_strict_int(w[0], "window low"), _strict_int(w[1], "window high")) for w in spans)
                    for ch, spans in paratope_raw["windows"].items()
                }
            else:
                raise ValueError(
                    'constraint.epitope.paratope must be "cdr", "all" or {"windows": {chain: [[low, high], ...]}}.'
                )
            epitope_obj = EpitopeConstraint(
                residues=tuple(parsed_res),
                paratope=paratope,
                min_fraction=epi.get("min_fraction", 0.5),
            )

        return cls(contact=tuple(contacts), movable_chains=movable, epitope=epitope_obj)


def _default_contact_atom(atom_array: AtomArray, mask: np.ndarray) -> str:
    mol_types = set(atom_array.get_annotation("mol_type")[mask].astype(str).tolist())
    if "protein" in mol_types:
        return "CA"
    if "dna" in mol_types or "rna" in mol_types:
        return "C1'"
    raise ValueError("ligand contact endpoints must specify an explicit atom name.")


def _resolve_contact_atoms(atom_array: AtomArray, side: ContactAtom, label: str) -> np.ndarray:
    entity_ids = atom_array.get_annotation("entity_id_int")
    sym_ids = atom_array.get_annotation("sym_id_int")
    if side.chain is not None:
        mask = (atom_array.chain_id == side.chain) & (atom_array.res_id == side.position)
    else:
        assert side.entity is not None
        mask = (entity_ids == (side.entity - 1)) & (atom_array.res_id == side.position)
        if side.copy is not None:
            mask = mask & (sym_ids == (side.copy - 1))
    if not np.any(mask):
        raise ValueError(f"No residue found for {label}: {side}.")
    atom_name = side.atom if side.atom is not None else _default_contact_atom(atom_array, mask)
    atoms = np.flatnonzero(mask & (atom_array.atom_name == atom_name))
    if atoms.size == 0:
        raise ValueError(f"No atom {atom_name!r} found for {label}: {side}.")
    return atoms


def build_tfg_constraint_features(
    atom_array: AtomArray,
    constraint: TFGConstraint | Mapping[str, Any],
) -> dict[str, np.ndarray]:
    spec = constraint if isinstance(constraint, TFGConstraint) else TFGConstraint.from_dict(constraint)
    out: dict[str, np.ndarray] = {}

    # 1. movable_chains -> user_rigid_movable_atom
    if spec.movable_chains is None:
        movable = np.empty((0,), dtype=bool)
    else:
        present = set(np.unique(atom_array.chain_id).tolist())
        missing = [c for c in spec.movable_chains if c not in present]
        if missing:
            raise ValueError(
                f"constraint.movable_chains names chains that are absent: {missing}. Chains present: {sorted(present)}."
            )
        movable = np.isin(atom_array.chain_id, spec.movable_chains)
        if movable.all():
            raise ValueError("constraint.movable_chains names every chain; nothing would stay fixed.")
    out["user_rigid_movable_atom"] = movable

    # 2. contact -> user_distance_restraint_*
    pairs: list[tuple[int, int]] = []
    lowers: list[float] = []
    uppers: list[float] = []
    for idx, restraint in enumerate(spec.contact):
        left_atoms = _resolve_contact_atoms(atom_array, restraint.left, f"constraint.contact[{idx}].left")
        right_atoms = _resolve_contact_atoms(atom_array, restraint.right, f"constraint.contact[{idx}].right")
        if len(left_atoms) != len(right_atoms):
            raise ValueError(
                f"constraint.contact[{idx}]: asymmetric copy counts ({len(left_atoms)} vs {len(right_atoms)}); "
                "specify copy explicitly or keep entity counts equal."
            )
        for a1, a2 in zip(left_atoms, right_atoms, strict=True):
            pairs.append((int(a1), int(a2)))
            lowers.append(restraint.min_distance)
            uppers.append(restraint.max_distance)
    out["user_distance_restraint_index"] = (
        np.asarray(pairs, dtype=np.int64).T if pairs else np.empty((2, 0), dtype=np.int64)
    )
    out["user_distance_restraint_lower_bound"] = np.asarray(lowers, dtype=np.float32)
    out["user_distance_restraint_upper_bound"] = np.asarray(uppers, dtype=np.float32)

    # 3. epitope -> user_epitope_*
    if spec.epitope is not None:
        if movable.size == 0:
            raise ValueError("constraint.epitope requires constraint.movable_chains (the antibody chains that move).")
        epi = spec.epitope
        entity_ids = atom_array.get_annotation("entity_id_int")
        sym_ids = atom_array.get_annotation("sym_id_int")
        seen: dict[tuple[int, int, int], list[int]] = {}
        for idx, item in enumerate(epi.residues):
            if item.chain is not None:
                mask = (atom_array.chain_id == item.chain) & (atom_array.res_id == item.position)
            else:
                assert item.entity is not None
                assert item.copy is not None
                mask = (
                    (entity_ids == (item.entity - 1))
                    & (sym_ids == (item.copy - 1))
                    & (atom_array.res_id == item.position)
                )
            atoms = np.flatnonzero(mask)
            if atoms.size == 0:
                raise ValueError(f"constraint.epitope.residues[{idx}]: no atom found for {item}.")
            names = set(atom_array.res_name[atoms].astype(str).tolist())
            if len(names) != 1:
                raise ValueError(
                    f"constraint.epitope.residues[{idx}] resolves to several residue types {sorted(names)}."
                )
            name = names.pop()
            if name not in _AA3TO1:
                raise ValueError(f"constraint.epitope.residues[{idx}] is {name!r}, not a standard amino acid.")
            if item.residue is not None and _AA3TO1[name] != item.residue.upper():
                raise ValueError(
                    f"constraint.epitope.residues[{idx}]: residue {item.residue!r} given, "
                    f"the sequence has {_AA3TO1[name]!r}."
                )
            if movable[atoms].any():
                raise ValueError(
                    f"constraint.epitope.residues[{idx}] lies in a movable chain; the epitope must stay fixed."
                )
            key = (int(entity_ids[atoms[0]]) + 1, int(sym_ids[atoms[0]]) + 1, int(item.position))
            seen[key] = atoms.tolist()

        seen = dict(sorted(seen.items()))
        n = len(seen)
        k = max(1, math.ceil(Fraction(repr(epi.min_fraction)) * n))

        chain_ids = atom_array.chain_id
        moving_chains = sorted(set(chain_ids[movable].tolist()))
        para_spec = epi.paratope
        if para_spec == "all":
            para = movable.copy()
        elif para_spec == "cdr":
            para = np.zeros(len(atom_array), dtype=bool)
            for chain in moving_chains:
                for lo, hi in CDR_WINDOWS:
                    para |= movable & (chain_ids == chain) & (atom_array.res_id >= lo) & (atom_array.res_id <= hi)
        elif isinstance(para_spec, Mapping):
            para = np.zeros(len(atom_array), dtype=bool)
            for chain, spans in para_spec.items():
                if str(chain) not in moving_chains:
                    raise ValueError(
                        f"constraint.epitope.paratope.windows names {chain!r}, which is not a movable chain."
                    )
                if not spans:
                    raise ValueError(f"constraint.epitope.paratope.windows[{chain!r}] cannot be empty.")
                for lo, hi in spans:
                    lo_i, hi_i = _strict_int(lo, "window low"), _strict_int(hi, "window high")
                    if lo_i > hi_i:
                        raise ValueError(
                            f"constraint.epitope.paratope.windows[{chain!r}] has a window with low > high."
                        )
                    para |= (
                        movable & (chain_ids == str(chain)) & (atom_array.res_id >= lo_i) & (atom_array.res_id <= hi_i)
                    )
        else:
            raise ValueError(
                'constraint.epitope.paratope must be "cdr", "all" or a {chain: [(low, high), ...]} mapping.'
            )
        if not para.any():
            raise ValueError("constraint.epitope: the paratope selects no atom of the movable chains.")

        width = max(len(v) for v in seen.values())
        index = np.full((n, width), -1, dtype=np.int64)
        for row, atoms in enumerate(seen.values()):
            index[row, : len(atoms)] = atoms
        out["user_epitope_atom_index"] = index
        out["user_epitope_paratope_atom"] = para
        out["user_epitope_k"] = np.asarray([k], dtype=np.int64)

    return out
