"""Pure-Python fixed-width PDB reader and writer."""

from collections.abc import Iterable, Sequence
from os import PathLike
from pathlib import Path
from typing import IO, Any, Literal

import numpy as np

from mufold.atom_array import AtomArray, AtomArrayStack
from mufold.ccd import ATOMIC_NUMBERS

__all__ = ["read_pdb", "write_pdb"]

_EXTRA_FIELDS: dict[str, tuple[int, Any]] = {
    "atom_id": (1, np.int64),
    "altloc_id": (3, str),
    "occupancy": (11, np.float64),
    "b_factor": (12, np.float64),
    "charge": (14, np.int64),
}


def _parse_charge(text: str) -> int:
    s = text.strip()
    if not s:
        return 0
    if s[-1] in ("+", "-"):
        digits = s[:-1].strip()
        return (1 if s[-1] == "+" else -1) * int(digits) if digits.isdigit() else 0
    try:
        return int(s)
    except ValueError:
        return 0


def _infer_element(raw_atom_field: str, elem_field: str) -> str:
    if elem := elem_field.strip():
        return elem.upper()
    name = raw_atom_field.strip().upper()
    if not name:
        return ""
    if raw_atom_field[0].isdigit() or (len(name) == 4 and raw_atom_field[0].upper() == "H"):
        return "H"
    head = raw_atom_field[:2].strip().upper()
    if len(head) == 2 and head.isalpha() and head in ATOMIC_NUMBERS:
        return head
    letters = "".join(ch for ch in name if ch.isalpha())
    return letters[:1] if letters else ""


def _parse_pdb_models(lines: Iterable[str]) -> list[list[tuple[Any, ...]]]:
    models: list[list[tuple[Any, ...]]] = []
    current: list[tuple[Any, ...]] = []
    for raw in lines:
        rec = raw[:6]
        if (raw.startswith("MODEL") and (len(raw) == 5 or raw[5] in " \t\r\n")) or raw.startswith("ENDMDL"):
            if current:
                models.append(current)
            current = []
        elif rec in ("ATOM  ", "HETATM"):
            line = raw.rstrip("\r\n").ljust(80)
            try:
                serial = int(line[6:11].strip())
            except ValueError:
                serial = 0
            raw_atom = line[12:16]
            occ_s, bf_s = line[54:60].strip(), line[60:66].strip()
            current.append(
                (
                    rec == "HETATM",
                    serial,
                    raw_atom.strip(),
                    line[16].strip(),
                    line[17:20].strip(),
                    line[21].strip(),
                    int(line[22:26].strip()),
                    line[26].strip(),
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                    float(occ_s) if occ_s else 1.0,
                    float(bf_s) if bf_s else 0.0,
                    _infer_element(raw_atom, line[76:78]),
                    _parse_charge(line[78:80]),
                )
            )
    if current:
        models.append(current)
    return models or [[]]


def _build_pdb_model(
    rows: list[tuple[Any, ...]],
    *,
    altloc: Literal["first", "occupancy", "all"],
    extra_fields: Sequence[str],
) -> AtomArray:
    if altloc != "all" and rows and any(r[3] for r in rows):
        chosen: dict[tuple[Any, ...], tuple[int, float]] = {}
        for i, r in enumerate(rows):
            key = (r[0], r[5], r[6], r[7], r[4], r[2])
            prev = chosen.get(key)
            if prev is None or (altloc == "occupancy" and r[11] > prev[1]):
                chosen[key] = (i, r[11])
        keep = {idx for idx, _ in chosen.values()}
        rows = [r for i, r in enumerate(rows) if i in keep]

    atoms = AtomArray(len(rows))
    if not rows:
        for field in extra_fields:
            if field not in _EXTRA_FIELDS:
                raise KeyError(f"Unsupported PDB extra_field {field!r}")
            _, dtype = _EXTRA_FIELDS[field]
            atoms.set_annotation(field, np.empty(0, dtype="U1" if dtype is str else dtype))
        return atoms
    atoms.hetero = np.array([r[0] for r in rows], dtype=bool)
    atoms.atom_name = np.array([r[2] for r in rows], dtype=str)
    atoms.res_name = np.array([r[4] for r in rows], dtype=str)
    atoms.chain_id = np.array([r[5] for r in rows], dtype=str)
    atoms.res_id = np.array([r[6] for r in rows], dtype=np.int64)
    atoms.ins_code = np.array([r[7] for r in rows], dtype=str)
    atoms.coord = np.array([(r[8], r[9], r[10]) for r in rows], dtype=np.float32)
    atoms.element = np.array([r[13] for r in rows], dtype=str)
    for field in extra_fields:
        if field not in _EXTRA_FIELDS:
            raise KeyError(f"Unsupported PDB extra_field {field!r}")
        col_idx, dtype = _EXTRA_FIELDS[field]
        atoms.set_annotation(field, np.array([r[col_idx] for r in rows], dtype=dtype))
    return atoms


def read_pdb(
    source: PathLike[str] | str | IO[str],
    *,
    model: int | None = 1,
    altloc: Literal["first", "occupancy", "all"] = "occupancy",
    extra_fields: Sequence[str] = (),
) -> AtomArray | AtomArrayStack:
    """Read an ``AtomArray`` (or ``AtomArrayStack`` when ``model=None``) from a PDB file or stream."""
    if isinstance(source, (str, PathLike)):
        with Path(source).open("rt", encoding="utf-8") as handle:
            models = _parse_pdb_models(handle)
    else:
        models = _parse_pdb_models(source)
    if model is not None:
        if model == 0:
            raise ValueError("PDB model index is 1-based; model=0 is invalid")
        idx = model - 1 if model > 0 else len(models) + model
        if not (0 <= idx < len(models)):
            raise ValueError(f"PDB model {model} out of range (1..{len(models)})")
        return _build_pdb_model(models[idx], altloc=altloc, extra_fields=extra_fields)
    return AtomArrayStack.from_arrays([_build_pdb_model(m, altloc=altloc, extra_fields=extra_fields) for m in models])


def write_pdb(atoms: AtomArray, target: PathLike[str] | str | IO[str]) -> None:
    """Write an ``AtomArray`` in standard fixed-width PDB format."""
    cats = frozenset(atoms.get_annotation_categories())
    occ = atoms.get_annotation("occupancy") if "occupancy" in cats else np.ones(len(atoms))
    bf = atoms.get_annotation("b_factor") if "b_factor" in cats else np.zeros(len(atoms))
    charges = atoms.get_annotation("charge") if "charge" in cats else None

    lines: list[str] = []
    for i in range(len(atoms)):
        rec = "HETATM" if bool(atoms.hetero[i]) else "ATOM  "
        elem = str(atoms.element[i]).strip().upper()
        raw_name = str(atoms.atom_name[i]).strip()
        name = raw_name[:4] if len(raw_name) >= 4 else (raw_name.ljust(4) if len(elem) == 2 else f" {raw_name:<3}")
        res_name = str(atoms.res_name[i]).strip()[:3].rjust(3)
        chain = (str(atoms.chain_id[i]).strip() or " ")[0]
        res_id = int(atoms.res_id[i])
        if res_id < -999 or res_id > 9999:
            res_id = res_id % 10000
        ins = (str(atoms.ins_code[i]).strip() or " ")[0]
        x, y, z = (float(v) for v in atoms.coord[i])
        if not all(np.isfinite(v) and -999.999 <= v <= 9999.999 for v in (x, y, z)):
            raise ValueError(f"PDB coordinate out of fixed-width range [-999.999, 9999.999]: ({x}, {y}, {z})")
        q = int(charges[i]) if charges is not None else 0
        charge_s = (f"{abs(q)}{'+' if q > 0 else '-'}"[:2]) if q else "  "
        lines.append(
            f"{rec}{(i + 1) % 100000:5d} {name} {res_name} {chain}{res_id:4d}{ins}   "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{float(np.clip(occ[i], -99.99, 999.99)):6.2f}"
            f"{float(np.clip(bf[i], -99.99, 999.99)):6.2f}          {elem:>2}{charge_s:>2}\n"
        )
    text = "".join((*lines, "END\n"))
    if isinstance(target, (str, PathLike)):
        Path(target).write_text(text, encoding="utf-8")
    else:
        target.write(text)
