import contextlib
import functools
import itertools
from collections import Counter
from dataclasses import dataclass

import biotite.structure.info as info
import numpy as np
from biotite.structure.info.ccd import get_ccd
from rdkit import Chem, rdBase
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers

from mufold.ccd import (
    _CIF_BOND_ORDER,
    BOND_ORDER_AROMATIC,
    BOND_ORDER_SINGLE,
    Component,
    _bond_order_from_rdkit,
)

__all__ = [
    "CCDEntry",
    "ccd_code_exists",
    "ccd_entry",
    "ccd_entry_from_component",
    "component_from_smiles",
    "one_letter_for_ccd",
    "smiles_to_ccd_code",
]

_HYDROGENS = ("H", "D", "T")
_TETRA = (Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW)


@dataclass(frozen=True, slots=True)
class CCDEntry:
    """Heavy-atom ``Component`` paired with RDKit tetrahedral R/S stereocenters."""

    component: Component
    chiral_centers: tuple[tuple[str, bool], ...]  # (atom_name, is_r)


def _extract_chiral_centers(mol: Chem.Mol | None, atom_names: np.ndarray) -> tuple[tuple[str, bool], ...]:
    """Detect tetrahedral R/S centers, excluding P/S bonded to >=2 oxygens (matching atomworks)."""
    if mol is None:
        return ()
    try:
        if mol.GetNumConformers() > 0:
            Chem.AssignAtomChiralTagsFromStructure(mol)
        centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    except Exception:
        return ()
    out: list[tuple[str, bool]] = []
    for idx, label in centers:
        if label not in ("R", "S") or not (0 <= idx < len(atom_names)):
            continue
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetChiralTag() not in _TETRA:
            continue
        if (
            atom.GetAtomicNum() in (15, 16)
            and sum(b.GetOtherAtom(atom).GetAtomicNum() == 8 for b in atom.GetBonds()) >= 2
        ):
            continue
        out.append((str(atom_names[idx]), label == "R"))
    return tuple(out)


def _slice_index(comp_ids: np.ndarray) -> dict[str, tuple[int, int]]:
    bounds = np.flatnonzero(np.r_[True, comp_ids[1:] != comp_ids[:-1], True])
    return {str(comp_ids[lo]): (int(lo), int(hi)) for lo, hi in itertools.pairwise(bounds)}


@functools.lru_cache(maxsize=1)
def _ccd_tables() -> tuple[
    dict[str, tuple[int, int]],
    dict[str, tuple[int, int]],
    dict[str, tuple[str, str | None, str]],
    dict[str, np.ndarray],
]:
    """Decode biotite's bundled CCD columns once per process and build O(1) slice indices."""
    block = get_ccd()
    comp, atoms, bonds = block["chem_comp"], block["chem_comp_atom"], block["chem_comp_bond"]
    meta = {
        str(cid): (str(ct).upper(), None if str(ol) in ("?", ".", "") else str(ol), str(st))
        for cid, ct, ol, st in zip(
            comp["id"].as_array(str),
            comp["type"].as_array(str),
            comp["one_letter_code"].as_array(str),
            comp["pdbx_release_status"].as_array(str),
            strict=True,
        )
    }
    cols = {
        k: tbl[col].as_array(str)
        for tbl, pairs in (
            (
                atoms,
                (
                    ("id", "atom_id"),
                    ("elem", "type_symbol"),
                    ("charge", "charge"),
                    ("leaving", "pdbx_leaving_atom_flag"),
                    ("ix", "pdbx_model_Cartn_x_ideal"),
                    ("iy", "pdbx_model_Cartn_y_ideal"),
                    ("iz", "pdbx_model_Cartn_z_ideal"),
                    ("mx", "model_Cartn_x"),
                    ("my", "model_Cartn_y"),
                    ("mz", "model_Cartn_z"),
                ),
            ),
            (
                bonds,
                (("a1", "atom_id_1"), ("a2", "atom_id_2"), ("order", "value_order"), ("arom", "pdbx_aromatic_flag")),
            ),
        )
        for k, col in pairs
    }
    return _slice_index(atoms["comp_id"].as_array(str)), _slice_index(bonds["comp_id"].as_array(str)), meta, cols


def ccd_code_exists(code: str) -> bool:
    return code in _ccd_tables()[0]


def _parse_xyz(
    cols: dict[str, np.ndarray], keys: tuple[str, str, str], lo: int, hi: int, keep: np.ndarray
) -> np.ndarray:
    out = np.full((int(keep.sum()), 3), np.nan, dtype=np.float32)
    for axis, k in enumerate(keys):
        for i, val in enumerate(cols[k][lo:hi][keep]):
            if (s := str(val)) not in ("?", ".", ""):
                with contextlib.suppress(ValueError):
                    out[i, axis] = float(s)
    return out


@functools.lru_cache(maxsize=4096)
def ccd_entry(code: str) -> CCDEntry:
    """Load one heavy-atom CCD entry from biotite's bundled CCD."""
    atom_slices, bond_slices, meta, cols = _ccd_tables()
    if code not in atom_slices:
        raise ValueError(f"CCD component {code!r} is not in biotite's bundled CCD")
    lo, hi = atom_slices[code]
    raw_elems = np.char.upper(cols["elem"][lo:hi])
    keep = ~np.isin(raw_elems, _HYDROGENS)
    names, elems = cols["id"][lo:hi][keep], raw_elems[keep]

    charges = np.zeros(len(names), dtype=np.int16)
    for i, q in enumerate(cols["charge"][lo:hi][keep]):
        if (s := str(q)) not in ("?", ".", ""):
            with contextlib.suppress(ValueError):
                charges[i] = int(float(s))
    leaving = np.char.upper(cols["leaving"][lo:hi][keep]) == "Y"

    ideal = _parse_xyz(cols, ("ix", "iy", "iz"), lo, hi, keep)
    model = _parse_xyz(cols, ("mx", "my", "mz"), lo, hi, keep)
    ideal_ok, model_ok = np.isfinite(ideal).all(axis=-1), np.isfinite(model).all(axis=-1)
    if bool(ideal_ok.all()) and (len(names) > 1 or not np.allclose(ideal, 0.0)):
        coords, ref_mask = ideal, ideal_ok
    elif bool(model_ok.all()) and (len(names) > 1 or not np.allclose(model, 0.0)):
        coords, ref_mask = model, model_ok
    elif bool(ideal_ok.any()) and len(names) > 1:
        coords, ref_mask = (
            np.where(ideal_ok[:, None], ideal, np.where(model_ok[:, None], model, 0.0)),
            ideal_ok | model_ok,
        )
    elif bool(model_ok.any()) and len(names) > 1:
        coords, ref_mask = np.where(model_ok[:, None], model, 0.0), model_ok
    else:
        coords, ref_mask = np.zeros((len(names), 3), dtype=np.float32), np.zeros(len(names), dtype=bool)
    coords = np.nan_to_num(coords, nan=0.0).astype(np.float32)

    name_to_idx = {str(n): i for i, n in enumerate(names)}
    pairs, orders = [], []
    if code in bond_slices:
        blo, bhi = bond_slices[code]
        for u, v, o, ar in zip(
            cols["a1"][blo:bhi], cols["a2"][blo:bhi], cols["order"][blo:bhi], cols["arom"][blo:bhi], strict=True
        ):
            if (iu := name_to_idx.get(str(u))) is not None and (iv := name_to_idx.get(str(v))) is not None and iu != iv:
                pairs.append((iu, iv))
                orders.append(
                    BOND_ORDER_AROMATIC
                    if str(ar).upper() == "Y"
                    else _CIF_BOND_ORDER.get(str(o).upper(), BOND_ORDER_SINGLE)
                )
    ctype, olc, _ = meta.get(code, ("NON-POLYMER", None, "REL"))
    comp = Component(
        code=code,
        atom_name=names,
        element=elems,
        charge=charges,
        coord=coords,
        mask=ref_mask,
        leaving=leaving,
        bonds=np.array(pairs, dtype=np.int32).reshape(-1, 2),
        bond_order=np.array(orders, dtype=np.int8),
        comp_type=ctype,
        one_letter_code=olc,
    )
    return CCDEntry(comp, _extract_chiral_centers(comp.to_rdkit(conformer=bool(ref_mask.all())), comp.atom_name))


def _heavy_formula(elements: list[str] | np.ndarray) -> str:
    counts = Counter(str(e).upper() for e in elements if str(e).upper() not in _HYDROGENS)
    return " ".join(f"{e}{counts[e]}" for e in sorted(counts))


@functools.lru_cache(maxsize=1)
def _ccd_codes_by_heavy_formula() -> dict[str, list[str]]:
    atom_slices, _, meta, cols = _ccd_tables()
    index: dict[str, list[str]] = {}
    for code, (lo, hi) in atom_slices.items():
        if meta.get(code, ("", None, "REL"))[2] != "OBS":
            index.setdefault(_heavy_formula(cols["elem"][lo:hi]), []).append(code)
    return index


@functools.lru_cache(maxsize=4096)
def _ccd_inchikey(code: str) -> str | None:
    comp = ccd_entry(code).component
    with contextlib.suppress(Exception):
        return Chem.MolToInchiKey(comp.to_rdkit(conformer=bool(comp.mask.all()))) or None
    return None


def smiles_to_ccd_code(smiles: str) -> str | None:
    """Match ``smiles`` to a released CCD code by InChIKey (ignoring protonation layer)."""
    _ = rdBase.BlockLogs()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    if not (key := Chem.MolToInchiKey(mol)):
        return None
    candidates = sorted(_ccd_codes_by_heavy_formula().get(_heavy_formula([a.GetSymbol() for a in mol.GetAtoms()]), []))
    matches = [c for c in candidates if (k := _ccd_inchikey(c)) is not None and k[:25] == key[:25]]
    if not matches:
        return None
    meta = _ccd_tables()[2]
    matches.sort(key=lambda c: ("LINKING" in meta.get(c, ("", None, ""))[0], len(c), c))
    return matches[0]


def component_from_smiles(smiles: str, *, code: str, seed: int = 0, attempts: int = 5) -> CCDEntry:
    """Embed a SMILES string in 3D (ETKDGv3 + MMFF) preserving stereochemistry, with 0-based atom names."""
    _ = rdBase.BlockLogs()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    cip = lambda m: dict(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False))  # noqa: E731
    want = {i: lbl for i, lbl in cip(mol).items() if lbl != "?"}
    mol_h, heavy = Chem.AddHs(mol), None
    for attempt in range(attempts):
        params = rdDistGeom.ETKDGv3()
        params.randomSeed, params.enforceChirality, params.useRandomCoords = int(seed) + attempt, True, attempt > 0
        if rdDistGeom.EmbedMolecule(mol_h, params) != 0:
            continue
        with contextlib.suppress(Exception):
            rdForceFieldHelpers.MMFFOptimizeMolecule(mol_h, maxIters=500)
        cand = Chem.RemoveHs(mol_h)
        check = Chem.Mol(cand)
        Chem.AssignStereochemistryFrom3D(check)
        if not any(cip(check).get(i) != lbl for i, lbl in want.items()):
            heavy = cand
            break
    if heavy is None:
        raise RuntimeError(f"Could not embed SMILES {smiles!r} in 3D with stereochemistry intact")

    counts: Counter[str] = Counter()
    names, elems, charges = [], [], []
    for atom in heavy.GetAtoms():
        el = atom.GetSymbol().upper()
        names.append(f"{el}{counts[el]}")
        counts[el] += 1
        elems.append(el)
        charges.append(int(atom.GetFormalCharge()))
    n = len(names)
    comp = Component(
        code=code,
        atom_name=np.array(names, str),
        element=np.array(elems, str),
        charge=np.array(charges, np.int16),
        coord=np.asarray(heavy.GetConformer(0).GetPositions(), dtype=np.float32),
        mask=np.ones(n, bool),
        leaving=np.zeros(n, bool),
        bonds=np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in heavy.GetBonds()], np.int32).reshape(-1, 2),
        bond_order=np.array([_bond_order_from_rdkit(b) for b in heavy.GetBonds()], np.int8),
        comp_type="NON-POLYMER",
    )
    check = Chem.Mol(heavy)
    Chem.AssignStereochemistryFrom3D(check)
    return CCDEntry(comp, _extract_chiral_centers(check, comp.atom_name))


def ccd_entry_from_component(comp: Component) -> CCDEntry:
    """Convert a custom ``mufold.ccd.Component`` into a heavy-atom ``CCDEntry``."""
    heavy = comp.without_hydrogens()
    return CCDEntry(heavy, _extract_chiral_centers(heavy.to_rdkit(conformer=bool(heavy.mask.all())), heavy.atom_name))


def one_letter_for_ccd(code: str) -> str | None:
    return info.one_letter_code(code)
