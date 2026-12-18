import contextlib
import functools
from collections import Counter
from dataclasses import dataclass

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers

from mufold.atom_array import ccd_one_letter_code
from mufold.ccd import (
    BOND_ORDER_AROMATIC,
    Component,
    _bond_order_from_rdkit,
)
from mufold.ccd_store import shared_store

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
_HYDROGENS_BYTES = frozenset((b"H", b"D", b"T"))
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


def ccd_code_exists(code: str) -> bool:
    return code in shared_store()


@functools.lru_cache(maxsize=4096)
def ccd_entry(code: str) -> CCDEntry:
    """Load one heavy-atom CCD entry from the shared CCD store using CCD ideal/model coordinates."""
    store = shared_store()
    if code not in store:
        raise ValueError(f"CCD component {code!r} is not in the shared CCD store")
    comp = store.component(code)
    ccd_coord, ccd_mask = store.ccd_coordinates(code)
    bond_span = store._span("bond_offsets", code)
    arom = store._a["bond_aromatic"][bond_span]
    orders = np.where(arom, BOND_ORDER_AROMATIC, comp.bond_order) if comp.bond_order is not None else None
    heavy = Component(
        code=code,
        atom_name=comp.atom_name,
        element=comp.element,
        charge=comp.charge,
        coord=np.nan_to_num(ccd_coord, nan=0.0).astype(np.float32),
        mask=ccd_mask,
        leaving=comp.leaving,
        bonds=comp.bonds,
        bond_order=orders,
        comp_type=comp.comp_type.upper(),
        name=comp.name,
        formula=comp.formula,
        one_letter_code=comp.one_letter_code,
    ).without_hydrogens()
    if len(heavy) == 1 and np.allclose(heavy.coord, 0.0):
        heavy = Component(
            code=heavy.code,
            atom_name=heavy.atom_name,
            element=heavy.element,
            charge=heavy.charge,
            coord=heavy.coord,
            mask=np.zeros(1, dtype=bool),
            leaving=heavy.leaving,
            bonds=heavy.bonds,
            bond_order=heavy.bond_order,
            comp_type=heavy.comp_type,
            name=heavy.name,
            formula=heavy.formula,
            one_letter_code=heavy.one_letter_code,
        )
    return CCDEntry(heavy, _extract_chiral_centers(heavy.to_rdkit(conformer=bool(heavy.mask.all())), heavy.atom_name))


def _heavy_formula(elements: list[str] | np.ndarray) -> str:
    counts = Counter(str(e).upper() for e in elements if str(e).upper() not in _HYDROGENS)
    return " ".join(f"{e}{counts[e]}" for e in sorted(counts))


@functools.lru_cache(maxsize=1)
def _ccd_codes_by_heavy_formula() -> dict[str, list[str]]:
    store = shared_store()
    codes = store._a["codes"]
    offsets = store._a["atom_offsets"]
    elems = store._a["element"]
    statuses = store._a["release_status"]
    index: dict[str, list[str]] = {}
    for i, raw_code in enumerate(codes):
        if statuses[i] == b"OBS":
            continue
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        counts = Counter(e for e in elems[lo:hi].tolist() if e not in _HYDROGENS_BYTES)
        key = " ".join(f"{e.decode()}{counts[e]}" for e in sorted(counts))
        index.setdefault(key, []).append(store._decode(raw_code))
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
    store = shared_store()
    matches.sort(key=lambda c: ("LINKING" in store.comp_type(c).upper(), len(c), c))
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
    return ccd_one_letter_code(code)
