"""Build a NumPy conformer store from Chemical Component Dictionary records."""

import argparse
import contextlib
import gzip
import hashlib
import io
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from mufold._cif_io import iter_cif_blocks

__all__ = [
    "ATOMIC_NUMBERS",
    "BOND_ORDER_AROMATIC",
    "BOND_ORDER_DOUBLE",
    "BOND_ORDER_OTHER",
    "BOND_ORDER_QUADRUPLE",
    "BOND_ORDER_SINGLE",
    "BOND_ORDER_TRIPLE",
    "Component",
    "ComponentRecord",
    "ConformerStore",
    "components_from_cif",
    "conformer_cli_main",
    "convert_heavy_conformers",
    "ideal_conformer_store",
    "parse_components",
    "read_components",
    "read_conformer_pickle",
]

BOND_ORDER_OTHER = 0
BOND_ORDER_SINGLE = 1
BOND_ORDER_DOUBLE = 2
BOND_ORDER_TRIPLE = 3
BOND_ORDER_AROMATIC = 4
BOND_ORDER_QUADRUPLE = 5

_CIF_BOND_ORDER: dict[str, int] = {
    "SING": BOND_ORDER_SINGLE,
    "SINGLE": BOND_ORDER_SINGLE,
    "DOUB": BOND_ORDER_DOUBLE,
    "DOUBLE": BOND_ORDER_DOUBLE,
    "TRIP": BOND_ORDER_TRIPLE,
    "TRIPLE": BOND_ORDER_TRIPLE,
    "QUAD": BOND_ORDER_QUADRUPLE,
    "QUADRUPLE": BOND_ORDER_QUADRUPLE,
    "AROM": BOND_ORDER_AROMATIC,
    "AROMATIC": BOND_ORDER_AROMATIC,
}

_SYMBOLS = (  # noqa: SIM905  (a periodic table reads better as text)
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As "
    "Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd "
    "Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am "
    "Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()
# Upper-case element symbol -> atomic number, for H (1) through Og (118).
ATOMIC_NUMBERS: dict[str, int] = {s.upper(): z for z, s in enumerate(_SYMBOLS, start=1)}


class ConformerStore:
    __slots__ = (
        "_index",
        "atom_names",
        "bond_i",
        "bond_j",
        "bond_offsets",
        "charges",
        "codes",
        "coords",
        "elements",
        "leaving",
        "mask",
        "offsets",
    )

    def __init__(self, **arrays: np.ndarray) -> None:
        for name, value in arrays.items():
            setattr(self, name, value)
        self._index = {str(code): i for i, code in enumerate(self.codes)}

    def __contains__(self, code: str) -> bool:
        return code in self._index

    def __len__(self) -> int:
        return len(self.codes)

    def get(self, code: str) -> dict[str, np.ndarray] | None:
        """Atom names, coordinates, charges, elements and mask for one component."""
        position = self._index.get(code)
        if position is None:
            return None
        start, stop = int(self.offsets[position]), int(self.offsets[position + 1])
        bond_start, bond_stop = (
            int(self.bond_offsets[position]),
            int(self.bond_offsets[position + 1]),
        )
        return {
            "atom_name": self.atom_names[start:stop],
            "coord": self.coords[start:stop],
            "charge": self.charges[start:stop],
            "element": self.elements[start:stop],
            "mask": self.mask[start:stop],
            "leaving": self.leaving[start:stop],
            "bonds": np.stack([self.bond_i[bond_start:bond_stop], self.bond_j[bond_start:bond_stop]], axis=-1),
        }

    @classmethod
    def from_components(cls, components: Mapping[str, Mapping[str, np.ndarray]]) -> "ConformerStore":
        """The inverse of `get`: a store of `components`, in the order given."""
        parts = list(components.values())
        n_atoms = [len(part["atom_name"]) for part in parts]
        bonds = np.concatenate([np.asarray(part["bonds"], np.int32).reshape(-1, 2) for part in parts])
        masks = [np.asarray(part.get("mask", np.ones(n, bool)), bool) for part, n in zip(parts, n_atoms, strict=True)]

        def stacked(key: str) -> np.ndarray:
            return np.concatenate([np.asarray(part[key]) for part in parts])

        return cls(
            codes=np.asarray(list(components)),
            offsets=np.concatenate([[0], np.cumsum(n_atoms)]).astype(np.int64),
            atom_names=stacked("atom_name"),
            elements=stacked("element"),
            coords=stacked("coord"),
            charges=stacked("charge").astype(np.int16),
            mask=np.concatenate(masks),
            leaving=stacked("leaving").astype(bool),
            bond_offsets=np.concatenate([[0], np.cumsum([len(part["bonds"]) for part in parts])]).astype(np.int64),
            bond_i=np.ascontiguousarray(bonds[:, 0]),
            bond_j=np.ascontiguousarray(bonds[:, 1]),
        )

    @classmethod
    def load(cls, path: Path | str) -> "ConformerStore":
        from tensorferry import load_arrays

        return cls(**load_arrays(path).result())

    def save(self, path: Path | str, **extra: np.ndarray) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {
            "codes": self.codes,
            "offsets": self.offsets,
            "atom_names": self.atom_names,
            "elements": self.elements,
            "coords": self.coords,
            "charges": self.charges,
            "mask": self.mask,
            "leaving": self.leaving,
            "bond_offsets": self.bond_offsets,
            "bond_i": self.bond_i,
            "bond_j": self.bond_j,
            **extra,
        }
        np.savez_compressed(path, **arrays)


@dataclass(frozen=True, slots=True)
class ComponentRecord:
    """One component's `chem_comp_atom` and `chem_comp_bond` tables, in CIF order."""

    atom_name: np.ndarray  # str
    element: np.ndarray  # upper-case symbol
    charge: np.ndarray  # int; unparsable -> 0
    leaving: np.ndarray  # bool
    ideal: np.ndarray  # [n, 3] float64 (pdbx_model_Cartn_*_ideal)
    model: np.ndarray  # [n, 3] float64 (model_Cartn_*)
    bonds: tuple[tuple[str, str], ...]
    bond_orders: tuple[str, ...] = ()
    bond_aromatic: tuple[bool, ...] = ()
    comp_type: str = "non-polymer"
    name: str | None = None
    synonyms: str | None = None
    formula: str | None = None
    formula_weight: str | None = None
    one_letter_code: str | None = None
    release_status: str | None = None


def _freeze(array: np.ndarray) -> np.ndarray:
    copy = np.array(array, copy=True)
    copy.setflags(write=False)
    return copy


def _hill_formula(elements: np.ndarray) -> str:
    counts = Counter(str(el).strip().capitalize() for el in elements if str(el).strip())
    if not counts:
        return "?"
    order: list[str] = []
    if "C" in counts:
        order.append("C")
        if "H" in counts:
            order.append("H")
    order.extend(sorted(el for el in counts if el not in order))
    return " ".join(f"{el}{counts[el]}" if counts[el] > 1 else el for el in order)


def _rdkit_bond_type(order: int) -> Any:
    from rdkit import Chem

    return {
        BOND_ORDER_SINGLE: Chem.BondType.SINGLE,
        BOND_ORDER_DOUBLE: Chem.BondType.DOUBLE,
        BOND_ORDER_TRIPLE: Chem.BondType.TRIPLE,
        BOND_ORDER_QUADRUPLE: Chem.BondType.QUADRUPLE,
        BOND_ORDER_AROMATIC: Chem.BondType.AROMATIC,
    }.get(order, Chem.BondType.UNSPECIFIED)


def _bond_order_from_rdkit(bond: Any) -> int:
    from rdkit import Chem

    return {
        Chem.BondType.SINGLE: BOND_ORDER_SINGLE,
        Chem.BondType.DOUBLE: BOND_ORDER_DOUBLE,
        Chem.BondType.TRIPLE: BOND_ORDER_TRIPLE,
        Chem.BondType.QUADRUPLE: BOND_ORDER_QUADRUPLE,
        Chem.BondType.AROMATIC: BOND_ORDER_AROMATIC,
    }.get(bond.GetBondType(), BOND_ORDER_OTHER)


def _embed_conformer(mol: Any, *, seed: int) -> bool:
    """Embed a deterministic 3D conformer onto `mol` with ETKDGv3 and UFF cleanup."""
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdDistGeom, rdForceFieldHelpers
    from rdkit.Geometry import Point3D

    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    if mol.GetNumAtoms() == 1:
        conf = Chem.Conformer(1)
        conf.SetId(0)
        conf.SetAtomPosition(0, Point3D(0.0, 0.0, 0.0))
        conf.SetProp("name", "Computed")
        mol.AddConformer(conf, assignId=False)
        return True

    blocker = rdBase.BlockLogs()  # noqa: F841
    options = rdDistGeom.ETKDGv3()
    options.clearConfs = False
    options.randomSeed = int(seed)
    conf_id = rdDistGeom.EmbedMolecule(mol, options)
    if conf_id == -1:
        options.useRandomCoords = True
        conf_id = rdDistGeom.EmbedMolecule(mol, options)
    if conf_id == -1:
        return False
    with contextlib.suppress(RuntimeError, ValueError):
        rdForceFieldHelpers.UFFOptimizeMolecule(mol, confId=conf_id, maxIters=1000)
    mol.GetConformer(conf_id).SetProp("name", "Computed")
    return True


def _assign_atom_names(mol: Any) -> list[str]:
    atoms = list(mol.GetAtoms())
    existing = [atom.GetProp("name").strip() if atom.HasProp("name") else "" for atom in atoms]
    if all(existing) and len(set(existing)) == len(existing):
        for atom, name in zip(atoms, existing, strict=True):
            atom.SetProp("name", name)
        return existing
    counts: Counter[str] = Counter()
    names = [""] * len(atoms)
    for is_hydrogen in (False, True):
        for i, atom in enumerate(atoms):
            if (atom.GetAtomicNum() == 1) != is_hydrogen:
                continue
            symbol = atom.GetSymbol().upper() or "X"
            counts[symbol] += 1
            names[i] = f"{symbol}{counts[symbol]}"
            atom.SetProp("name", names[i])
    return names


def _rdkit_atom(symbol: str, formal_charge: int, name: str, is_leaving: bool) -> Any:
    from rdkit import Chem

    upper = symbol.upper()
    if upper == "D":
        atom = Chem.Atom(1)
        atom.SetIsotope(2)
    else:
        atom = Chem.Atom(ATOMIC_NUMBERS.get(upper, 0))
    atom.SetFormalCharge(int(formal_charge))
    atom.SetProp("name", name)
    atom.SetProp("leaving_atom", "1" if is_leaving else "0")
    return atom


def _sanitize_best_effort(mol: Any) -> None:
    from rdkit import Chem

    try:
        Chem.SanitizeMol(mol)
    except Exception:
        mol.UpdatePropertyCache(strict=False)
        with contextlib.suppress(Exception):
            Chem.GetSymmSSSR(mol)


def _attach_conformer(mol: Any, coord: np.ndarray, *, name: str) -> None:
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.SetId(0)
    for i, (x, y, z) in enumerate(np.asarray(coord, np.float64).tolist()):
        conf.SetAtomPosition(i, Point3D(x, y, z))
    conf.SetProp("name", name)
    mol.AddConformer(conf, assignId=False)


def _has_conformer_coords(element: np.ndarray, mask: np.ndarray | None) -> bool:
    if not len(element):
        return False
    if mask is None:
        return True
    heavy = ~np.isin(element, ("H", "D"))
    return bool(mask[heavy].all()) if bool(heavy.any()) else bool(mask.all())


def _mol_from_tables(
    atom_name: np.ndarray,
    element: np.ndarray,
    charge: np.ndarray,
    leaving: np.ndarray,
    bonds: np.ndarray,
    bond_order: np.ndarray | None,
    *,
    coord: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> Any:
    from rdkit import Chem, rdBase

    blocker = rdBase.BlockLogs()  # noqa: F841
    rw = Chem.RWMol()
    for name, symbol, formal_charge, is_leaving in zip(atom_name, element, charge, leaving, strict=True):
        rw.AddAtom(_rdkit_atom(str(symbol), int(formal_charge), str(name), bool(is_leaving)))
    orders = bond_order if bond_order is not None else np.full(len(bonds), BOND_ORDER_SINGLE, np.int8)
    seen_bonds: set[tuple[int, int]] = set()
    unique_bonds: list[tuple[int, int, int]] = []
    for (i, j), order in zip(bonds.tolist(), orders.tolist(), strict=True):
        pair = (min(i, j), max(i, j))
        if i == j or pair in seen_bonds:
            continue
        seen_bonds.add(pair)
        rw.AddBond(pair[0], pair[1], _rdkit_bond_type(int(order)))
        unique_bonds.append((pair[0], pair[1], int(order)))
    mol = rw.GetMol()
    _sanitize_best_effort(mol)

    effective_mask = np.ones(len(atom_name), bool) if mask is None else np.asarray(mask, bool)
    if coord is not None and _has_conformer_coords(element, effective_mask):
        if bool(effective_mask.all()):
            _attach_conformer(mol, coord, name="Ideal")
            with contextlib.suppress(Exception):
                Chem.AssignStereochemistryFrom3D(mol)
        else:
            # Assign 3D stereochemistry from atoms with real coordinates only, avoiding unmasked Hs at (0, 0, 0).
            kept = np.flatnonzero(effective_mask)
            remap = {int(old): new for new, old in enumerate(kept.tolist())}
            sub_rw = Chem.RWMol()
            for idx in kept.tolist():
                sub_rw.AddAtom(
                    _rdkit_atom(str(element[idx]), int(charge[idx]), str(atom_name[idx]), bool(leaving[idx]))
                )
            for i, j, order in unique_bonds:
                if i in remap and j in remap:
                    sub_rw.AddBond(remap[i], remap[j], _rdkit_bond_type(order))
            sub = sub_rw.GetMol()
            _sanitize_best_effort(sub)
            _attach_conformer(sub, coord[kept], name="Ideal")
            with contextlib.suppress(Exception):
                Chem.AssignStereochemistryFrom3D(sub)
                for old, new in remap.items():
                    mol.GetAtomWithIdx(old).SetChiralTag(sub.GetAtomWithIdx(new).GetChiralTag())
            _attach_conformer(mol, coord, name="Ideal")
    with contextlib.suppress(Exception):
        Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    return mol


@dataclass(frozen=True, slots=True, eq=False)
class Component:
    code: str
    atom_name: np.ndarray  # [n] str, unique non-empty names
    element: np.ndarray  # [n] str, upper-case element symbol
    charge: np.ndarray  # [n] int16
    coord: np.ndarray  # [n, 3] float32
    mask: np.ndarray  # [n] bool
    leaving: np.ndarray  # [n] bool
    bonds: np.ndarray  # [k, 2] int32
    bond_order: np.ndarray | None = None  # [k] int8
    rdkit_binary: bytes | None = None
    comp_type: str = "non-polymer"
    name: str | None = None
    formula: str | None = None
    one_letter_code: str | None = None
    _digest: bytes = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or not self.code or any(c.isspace() for c in self.code):
            raise ValueError(f"component code must be a non-empty string without whitespace, got {self.code!r}")
        atom_name = _freeze(np.asarray(self.atom_name, dtype=str))
        element = _freeze(np.char.upper(np.char.strip(np.asarray(self.element, dtype=str))))
        charge = _freeze(np.asarray(self.charge, dtype=np.int16))
        coord = _freeze(np.asarray(self.coord, dtype=np.float32))
        mask = _freeze(np.asarray(self.mask, dtype=bool))
        leaving = _freeze(np.asarray(self.leaving, dtype=bool))
        raw_bonds = np.asarray(self.bonds, dtype=np.int32)
        if raw_bonds.size == 0 and raw_bonds.ndim in (1, 2) and (raw_bonds.ndim == 1 or raw_bonds.shape[1] == 2):
            bonds = _freeze(np.zeros((0, 2), dtype=np.int32))
        elif raw_bonds.ndim == 2 and raw_bonds.shape[1] == 2:
            bonds = _freeze(raw_bonds)
        else:
            raise ValueError(f"{self.code}: bonds must have shape (k, 2), got {raw_bonds.shape}")
        n = len(atom_name)
        if n == 0 or atom_name.ndim != 1:
            raise ValueError(f"{self.code}: component must have a 1D non-empty atom table")
        names = atom_name.tolist()
        if any(not s or s.isspace() for s in names) or len(set(names)) != n:
            raise ValueError(f"{self.code}: atom names must be non-empty and unique")
        if element.shape != (n,) or charge.shape != (n,) or mask.shape != (n,) or leaving.shape != (n,):
            raise ValueError(f"{self.code}: per-atom arrays must all have shape ({n},)")
        if any(not e for e in element.tolist()):
            raise ValueError(f"{self.code}: element symbols must be non-empty")
        if coord.shape != (n, 3):
            raise ValueError(f"{self.code}: coord must have shape ({n}, 3), got {coord.shape}")
        if not bool(np.isfinite(coord).all()):
            raise ValueError(f"{self.code}: coord values must be finite")
        if len(bonds) and (bonds.min() < 0 or bonds.max() >= n):
            raise ValueError(f"{self.code}: bond atom index outside [0, {n})")
        if len(bonds) and bool((bonds[:, 0] == bonds[:, 1]).any()):
            raise ValueError(f"{self.code}: self-loop bonds are not allowed")
        bond_order: np.ndarray | None = None
        if self.bond_order is not None:
            bond_order = _freeze(np.asarray(self.bond_order, dtype=np.int8))
            if bond_order.shape != (len(bonds),):
                raise ValueError(f"{self.code}: bond_order shape {bond_order.shape} does not match {len(bonds)} bonds")

        formula = self.formula if self.formula else _hill_formula(element)
        object.__setattr__(self, "atom_name", atom_name)
        object.__setattr__(self, "element", element)
        object.__setattr__(self, "charge", charge)
        object.__setattr__(self, "coord", coord)
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "leaving", leaving)
        object.__setattr__(self, "bonds", bonds)
        object.__setattr__(self, "bond_order", bond_order)
        object.__setattr__(self, "formula", formula)

        digest = hashlib.sha256()
        for part in (
            self.code.encode(),
            self.comp_type.encode(),
            (self.name or "").encode(),
            formula.encode(),
            (self.one_letter_code or "").encode(),
            "\0".join(names).encode(),
            "\0".join(element.tolist()).encode(),
            charge.tobytes(),
            coord.tobytes(),
            mask.tobytes(),
            leaving.tobytes(),
            bonds.tobytes(),
            b"" if bond_order is None else bond_order.tobytes(),
            b"" if self.rdkit_binary is None else self.rdkit_binary,
        ):
            digest.update(len(part).to_bytes(8, "little"))
            digest.update(part)
        object.__setattr__(self, "_digest", digest.digest())

    def __len__(self) -> int:
        return len(self.atom_name)

    def __hash__(self) -> int:
        return hash(self._digest)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Component) or self._digest != other._digest:
            return False
        return (
            self.code == other.code
            and self.comp_type == other.comp_type
            and self.name == other.name
            and self.formula == other.formula
            and self.one_letter_code == other.one_letter_code
            and self.rdkit_binary == other.rdkit_binary
            and np.array_equal(self.atom_name, other.atom_name)
            and np.array_equal(self.element, other.element)
            and np.array_equal(self.charge, other.charge)
            and np.array_equal(self.coord, other.coord)
            and np.array_equal(self.mask, other.mask)
            and np.array_equal(self.leaving, other.leaving)
            and np.array_equal(self.bonds, other.bonds)
            and (
                (self.bond_order is None and other.bond_order is None)
                or (
                    self.bond_order is not None
                    and other.bond_order is not None
                    and np.array_equal(self.bond_order, other.bond_order)
                )
            )
        )

    def heavy_mask(self) -> np.ndarray:
        """Boolean mask selecting non-hydrogen atoms."""
        return ~np.isin(self.element, ("H", "D"))

    def without_hydrogens(self) -> "Component":
        """A copy holding only heavy atoms, with intra-component bonds reindexed."""
        keep = self.heavy_mask()
        if bool(keep.all()):
            return self
        if not bool(keep.any()):
            raise ValueError(f"{self.code}: component has no heavy atoms")
        renumber = np.full(len(self), -1, np.int32)
        renumber[keep] = np.arange(int(np.count_nonzero(keep)), dtype=np.int32)
        kept_bonds = keep[self.bonds].all(axis=-1) if len(self.bonds) else np.zeros(0, bool)
        bonds = renumber[self.bonds[kept_bonds]] if len(self.bonds) else np.zeros((0, 2), np.int32)
        bond_order = None if self.bond_order is None else self.bond_order[kept_bonds]
        return Component(
            code=self.code,
            atom_name=self.atom_name[keep],
            element=self.element[keep],
            charge=self.charge[keep],
            coord=self.coord[keep],
            mask=self.mask[keep],
            leaving=self.leaving[keep],
            bonds=bonds,
            bond_order=bond_order,
            rdkit_binary=None,
            comp_type=self.comp_type,
            name=self.name,
            formula=None,
            one_letter_code=self.one_letter_code,
        )

    def to_store_entry(self, *, keep_hydrogens: bool = True) -> dict[str, np.ndarray]:
        target = self if keep_hydrogens else self.without_hydrogens()
        return {
            "atom_name": target.atom_name,
            "element": target.element,
            "charge": target.charge,
            "coord": target.coord,
            "mask": target.mask,
            "leaving": target.leaving,
            "bonds": target.bonds,
        }

    def mol_type(self) -> str:
        upper = self.comp_type.upper()
        if "PEPTIDE" in upper and upper != "PEPTIDE-LIKE":
            return "protein"
        if "DNA" in upper:
            return "dna"
        if "RNA" in upper:
            return "rna"
        return "ligand"

    def formula_weight(self) -> float | None:
        """Molecular weight in Daltons computed from element atomic weights, or None if unknown."""
        from rdkit import Chem

        table = Chem.GetPeriodicTable()
        total = 0.0
        for symbol in self.element.tolist():
            upper = str(symbol).upper()
            if upper == "D":
                total += float(table.GetMassForIsotope(1, 2))
                continue
            z = ATOMIC_NUMBERS.get(upper)
            if z is None:
                return None
            total += float(table.GetAtomicWeight(z))
        return total

    def to_rdkit(self, *, conformer: bool = True) -> Any:
        from rdkit import Chem

        if self.rdkit_binary is not None:
            mol = Chem.Mol(self.rdkit_binary)  # ty: ignore[no-matching-overload]
            if conformer and _has_conformer_coords(self.element, self.mask):
                _attach_conformer(mol, self.coord, name="Computed")
            return mol
        return _mol_from_tables(
            self.atom_name,
            self.element,
            self.charge,
            self.leaving,
            self.bonds,
            self.bond_order,
            coord=self.coord if conformer else None,
            mask=self.mask if conformer else None,
        )

    @classmethod
    def from_mol(
        cls,
        mol: Any,
        *,
        code: str = "LIG",
        seed: int | None = 0,
        name: str | None = None,
        comp_type: str = "non-polymer",
    ) -> "Component":
        from rdkit import Chem

        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"{code}: RDKit molecule must have at least one atom")
        copy = Chem.Mol(mol)
        if copy.GetNumConformers() == 0:
            if seed is None:
                raise ValueError(f"{code}: RDKit molecule has no conformer and seed is None")
            if any(atom.GetTotalNumHs(includeNeighbors=False) > 0 for atom in copy.GetAtoms()):
                copy = Chem.AddHs(copy)
            if not _embed_conformer(copy, seed=seed):
                raise ValueError(f"{code}: failed to generate 3D conformer")
        Chem.AssignStereochemistry(copy, force=True, cleanIt=True)
        names = _assign_atom_names(copy)
        atoms = list(copy.GetAtoms())
        leaving = []
        for atom in atoms:
            flag = atom.GetProp("leaving_atom").strip().upper() if atom.HasProp("leaving_atom") else "0"
            is_leaving = flag in ("1", "Y", "TRUE")
            atom.SetProp("leaving_atom", "1" if is_leaving else "0")
            leaving.append(is_leaving)
        coords = np.asarray(copy.GetConformer().GetPositions(), np.float32)
        mask = np.isfinite(coords).all(axis=-1)
        bonds = np.asarray(
            [
                (min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
                for b in copy.GetBonds()
            ],
            dtype=np.int32,
        ).reshape(-1, 2)
        orders = np.asarray([_bond_order_from_rdkit(b) for b in copy.GetBonds()], dtype=np.int8)
        bare = Chem.Mol(copy)
        bare.RemoveAllConformers()
        binary = bare.ToBinary(Chem.PropertyPickleOptions.AllProps)
        return cls(
            code=code,
            atom_name=np.asarray(names, dtype=str),
            element=np.asarray([atom.GetSymbol().upper() for atom in atoms], dtype=str),
            charge=np.asarray([atom.GetFormalCharge() for atom in atoms], dtype=np.int16),
            coord=np.nan_to_num(coords),
            mask=mask,
            leaving=np.asarray(leaving, dtype=bool),
            bonds=bonds,
            bond_order=orders,
            rdkit_binary=binary,
            comp_type=comp_type,
            name=name,
        )

    @classmethod
    def from_smiles(cls, smiles: str, *, code: str = "LIG", seed: int = 0) -> "Component":
        from rdkit import Chem

        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("SMILES must be a non-empty string")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"could not parse SMILES {smiles!r}")
        mol = Chem.AddHs(mol)
        return cls.from_mol(mol, code=code, seed=seed, name=smiles)

    @classmethod
    def from_record(
        cls,
        code: str,
        record: ComponentRecord,
        *,
        generate_conformer: bool = True,
        seed: int = 0,
    ) -> "Component":
        from rdkit import Chem

        if not len(record.atom_name):
            raise ValueError(f"{code}: CIF component has no atoms")
        xyz = np.where(np.isfinite(record.ideal).all(axis=-1)[:, None], record.ideal, record.model)
        mask = np.isfinite(xyz).all(axis=-1)
        coord = np.nan_to_num(xyz).astype(np.float32)
        position = {str(atom): i for i, atom in enumerate(record.atom_name)}
        bond_pairs: list[tuple[int, int]] = []
        bond_orders: list[int] = []
        seen_pairs: set[tuple[int, int]] = set()
        raw_orders = record.bond_orders or ("SING",) * len(record.bonds)
        for (a, b), raw_order in zip(record.bonds, raw_orders, strict=True):
            if a in position and b in position:
                i, j = position[a], position[b]
                pair = (min(i, j), max(i, j))
                if i == j or pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                bond_pairs.append(pair)
                bond_orders.append(_CIF_BOND_ORDER.get(raw_order.upper(), BOND_ORDER_OTHER))
        bonds = np.asarray(bond_pairs, dtype=np.int32).reshape(-1, 2)
        orders = np.asarray(bond_orders, dtype=np.int8)

        mol = _mol_from_tables(
            record.atom_name,
            record.element,
            record.charge,
            record.leaving,
            bonds,
            orders,
            coord=coord,
            mask=mask,
        )
        heavy = ~np.isin(record.element, ("H", "D"))
        needs_embed = not bool(mask[heavy].all()) if bool(heavy.any()) else not bool(mask.all())
        if generate_conformer and needs_embed and _embed_conformer(mol, seed=seed):
            coord = np.asarray(mol.GetConformer().GetPositions(), np.float32)
            mask = np.isfinite(coord).all(axis=-1)
            with contextlib.suppress(Exception):
                Chem.AssignStereochemistryFrom3D(mol)
                Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
        bare = Chem.Mol(mol)
        bare.RemoveAllConformers()
        binary = bare.ToBinary(Chem.PropertyPickleOptions.AllProps)
        return cls(
            code=code,
            atom_name=record.atom_name,
            element=record.element,
            charge=record.charge,
            coord=coord,
            mask=mask,
            leaving=record.leaving,
            bonds=bonds,
            bond_order=orders,
            rdkit_binary=binary,
            comp_type=record.comp_type,
            name=record.name,
            formula=record.formula,
            one_letter_code=record.one_letter_code,
        )

    @classmethod
    def from_cif(
        cls,
        source: str | Path,
        *,
        code: str | None = None,
        generate_conformer: bool = True,
        seed: int = 0,
    ) -> "Component":
        records = read_components(source) if isinstance(source, Path) else parse_components(source)
        if not records:
            raise ValueError("CIF contains no chem_comp_atom blocks")
        if code is None:
            if len(records) != 1:
                raise ValueError(f"CIF contains {len(records)} components ({sorted(records)[:5]}); pass code=")
            code = next(iter(records))
        if code not in records:
            raise ValueError(f"CIF does not contain component {code!r}")
        return cls.from_record(code, records[code], generate_conformer=generate_conformer, seed=seed)


def components_from_cif(
    source: str | Path,
    *,
    generate_conformer: bool = True,
    seed: int = 0,
) -> dict[str, Component]:
    records = read_components(source) if isinstance(source, Path) else parse_components(source)
    return {
        code: Component.from_record(code, record, generate_conformer=generate_conformer, seed=seed)
        for code, record in records.items()
        if len(record.atom_name)
    }


_WANTED_CIF_FIELDS: dict[str, frozenset[str]] = {
    "chem_comp": frozenset(
        {"type", "name", "pdbx_synonyms", "formula", "formula_weight", "one_letter_code", "pdbx_release_status"}
    ),
    "chem_comp_atom": frozenset(
        {
            "atom_id",
            "type_symbol",
            "charge",
            "pdbx_leaving_atom_flag",
            "pdbx_model_cartn_x_ideal",
            "pdbx_model_cartn_y_ideal",
            "pdbx_model_cartn_z_ideal",
            "model_cartn_x",
            "model_cartn_y",
            "model_cartn_z",
        }
    ),
    "chem_comp_bond": frozenset({"atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag"}),
}


def _meta(category: Mapping[str, list[str]], field_name: str) -> str | None:
    values = category.get(field_name)
    if not values:
        return None
    raw = values[0].strip()
    return None if not raw or raw in ("?", ".") else raw


def _column(category: Mapping[str, list[str]], name: str, n: int, default: str) -> np.ndarray:
    values = category.get(name)
    return np.full(n, default) if values is None else np.asarray(values, dtype=str)


def _floats(values: Sequence[str] | None, n: int) -> np.ndarray:
    out = np.full(n, np.nan)
    if values is None:
        return out
    for i, value in enumerate(values):
        try:
            out[i] = float(value)
        except ValueError:
            continue
    return out


def _charge(value: str) -> int:
    try:
        return int(value.strip())
    except ValueError:
        return 0


def read_components(path: Path | str) -> dict[str, ComponentRecord]:
    """Parse every component with an atom table in ``components.cif[.gz]``."""
    path = Path(path)
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return _parse_component_lines(handle)
    with path.open("rt", encoding="utf-8") as handle:
        return _parse_component_lines(handle)


def parse_components(text: str) -> dict[str, ComponentRecord]:
    """:func:`read_components` on CIF text: one or more ``data_<code>`` blocks."""
    return _parse_component_lines(io.StringIO(text))


def _parse_component_lines(lines: Iterable[str]) -> dict[str, ComponentRecord]:
    out: dict[str, ComponentRecord] = {}
    for code, block in iter_cif_blocks(lines, _WANTED_CIF_FIELDS, lowercase_names=True):
        atoms = block.get("chem_comp_atom")
        if atoms is None:
            continue
        atom_ids = atoms.get("atom_id", [])
        names = np.asarray(atom_ids, dtype=str)
        n = len(names)
        xyz = {
            kind: np.stack(
                [_floats(atoms.get(f"{prefix}{a}{suffix}"), n) for a in "xyz"],
                -1,
            )
            for kind, prefix, suffix in (
                ("ideal", "pdbx_model_cartn_", "_ideal"),
                ("model", "model_cartn_", ""),
            )
        }
        bonds: tuple[tuple[str, str], ...] = ()
        bond_orders: tuple[str, ...] = ()
        bond_aromatic: tuple[bool, ...] = ()
        table = block.get("chem_comp_bond")
        if table is not None and "atom_id_1" in table and "atom_id_2" in table:
            bonds = tuple(zip(table["atom_id_1"], table["atom_id_2"], strict=True))
            nb = len(bonds)
            bond_orders = (
                tuple(o.strip().upper() for o in table["value_order"]) if "value_order" in table else ("SING",) * nb
            )
            bond_aromatic = (
                tuple(f.strip().upper() == "Y" for f in table["pdbx_aromatic_flag"])
                if "pdbx_aromatic_flag" in table
                else (False,) * nb
            )
        comp_type = "non-polymer"
        comp_name = comp_synonyms = comp_formula = comp_weight = one_letter = release_status = None
        meta = block.get("chem_comp")
        if meta is not None:
            comp_type = _meta(meta, "type") or "non-polymer"
            comp_name = _meta(meta, "name")
            comp_synonyms = _meta(meta, "pdbx_synonyms")
            comp_formula = _meta(meta, "formula")
            comp_weight = _meta(meta, "formula_weight")
            one_letter = _meta(meta, "one_letter_code")
            release_status = _meta(meta, "pdbx_release_status")
        charges = atoms.get("charge")
        out[code] = ComponentRecord(
            atom_name=names,
            element=np.char.upper(np.char.strip(_column(atoms, "type_symbol", n, ""))),
            charge=np.asarray([_charge(c) for c in charges] if charges is not None else [0] * n, np.int16),
            leaving=np.char.upper(np.char.strip(_column(atoms, "pdbx_leaving_atom_flag", n, "N"))) == "Y",
            ideal=xyz["ideal"],
            model=xyz["model"],
            bonds=bonds,
            bond_orders=bond_orders,
            bond_aromatic=bond_aromatic,
            comp_type=comp_type,
            name=comp_name,
            synonyms=comp_synonyms,
            formula=comp_formula,
            formula_weight=comp_weight,
            one_letter_code=one_letter,
            release_status=release_status,
        )
    return out


def ideal_conformer_store(records: dict[str, ComponentRecord]) -> ConformerStore:
    components = {}
    for code in sorted(records):
        record = records[code]
        if not len(record.atom_name):
            continue
        xyz = np.where(np.isfinite(record.ideal).all(axis=-1)[:, None], record.ideal, record.model)
        position = {str(name): i for i, name in enumerate(record.atom_name)}
        components[code] = {
            "atom_name": record.atom_name,
            "element": record.element,
            "charge": record.charge,
            "coord": np.nan_to_num(xyz),
            "mask": np.isfinite(xyz).all(axis=-1),
            "leaving": record.leaving,
            "bonds": np.array([(position[a], position[b]) for a, b in record.bonds if a in position and b in position]),
        }
    return ConformerStore.from_components(components)


def read_conformer_pickle(path: Path | str) -> dict[str, Any]:
    """Load a trusted offline CCD RDKit conformer pickle."""
    import pickle

    with Path(path).open("rb") as handle:
        return pickle.load(handle) or {}


def _heavy_component(record: ComponentRecord) -> dict[str, np.ndarray] | None:
    """Heavy-atom arrays matching ``get_component_atom_array(keep_leaving_atoms=True, keep_hydrogens=False)``."""
    heavy = ~np.isin(record.element, ("H", "D"))
    if not heavy.any():
        return None
    names = np.asarray(record.atom_name[heavy], str)
    pos = {str(name): i for i, name in enumerate(names)}
    bonds = sorted(
        {(min(pos[a], pos[b]), max(pos[a], pos[b])) for a, b in record.bonds if a in pos and b in pos and a != b}
    )
    return {
        "atom_name": names,
        "element": np.asarray(record.element[heavy], str),
        "leaving": np.asarray(record.leaving[heavy], bool),
        "bonds": np.asarray(bonds, np.int32).reshape(-1, 2),
    }


def _lookup_conformer(mol: Any, names: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Coordinates, formal charges and mask for `names`, looked up by name on a pickled RDKit molecule."""
    n = len(names)
    coords, charges, mask = np.zeros((n, 3), np.float32), np.zeros(n, np.int16), np.zeros(n, bool)
    if mol is None or mol.GetNumAtoms() == 0:
        return coords, charges, mask, False
    positions = mol.GetConformer(mol.ref_conf_id).GetPositions()
    formal = np.array([atom.GetFormalCharge() for atom in mol.GetAtoms()])
    ref_mask = np.asarray(mol.ref_mask, bool)
    for i, name in enumerate(names):
        index = mol.atom_map.get(str(name))
        if index is None:  # Leave residues with missing records masked.
            continue
        coords[i], charges[i], mask[i] = positions[index], formal[index], ref_mask[index]
    return coords, charges, mask, True


def convert_heavy_conformers(
    source: Path,
    destination: Path,
    *,
    components_cif: Path,
    expected_source_sha256: str | None = None,
    expected_cif_sha256: str | None = None,
) -> ConformerStore:
    """Combine CIF heavy-atom tables and a trusted RDKit conformer pickle into a compressed NPZ store."""
    if expected_source_sha256 is not None or expected_cif_sha256 is not None:
        from mufold.convert.dump import verify_sha256

        if expected_source_sha256 is not None:
            verify_sha256(source, expected_source_sha256)
        if expected_cif_sha256 is not None:
            verify_sha256(components_cif, expected_cif_sha256)

    molecules = read_conformer_pickle(source)
    records = read_components(components_cif)

    components: dict[str, dict[str, np.ndarray]] = {}
    chem_types, one_letter, has_conformer = [], [], []
    for code in sorted(records):
        record = records[code]
        parts = _heavy_component(record)
        if parts is None:
            continue
        coords, charges, mask, found = _lookup_conformer(molecules.get(code), parts["atom_name"])
        components[code] = {**parts, "coord": coords, "charge": charges, "mask": mask}
        chem_types.append((record.comp_type or "?").upper())
        one_letter.append(record.one_letter_code or "?")
        has_conformer.append(found)

    store = ConformerStore.from_components(components)
    store.save(
        destination,
        chem_types=np.asarray(chem_types),
        one_letter_codes=np.asarray(one_letter),
        has_conformer=np.asarray(has_conformer, bool),
    )
    return store


def conformer_cli_main(
    convert: Callable[..., ConformerStore],
    description: str | None,
    *,
    cif_required: bool = True,
    atom_label: str = "heavy atoms",
) -> None:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="components.cif.rdkit_mol.pkl")
    parser.add_argument("destination", type=Path, help="path to write the .npz store")
    if cif_required:
        parser.add_argument("--components-cif", type=Path, required=True, help="components.cif")
    else:
        parser.add_argument(
            "--components-cif",
            type=Path,
            default=None,
            help="components.cif, for leaving-atom flags and bonds",
        )
    args = parser.parse_args()
    store = convert(args.source, args.destination, components_cif=args.components_cif)
    size_mb = args.destination.stat().st_size / 1e6
    print(f"wrote {args.destination}: {len(store)} components, {len(store.coords)} {atom_label}, {size_mb:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("components", type=Path, help="components.cif or components.cif.gz")
    parser.add_argument("destination", type=Path, help="path to write the .npz store")
    args = parser.parse_args()
    store = ideal_conformer_store(read_components(args.components))
    store.save(args.destination)
    size_mb = args.destination.stat().st_size / 1e6
    atoms = len(store.coords)
    print(f"wrote {args.destination}: {len(store)} components, {atoms} atoms, {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
