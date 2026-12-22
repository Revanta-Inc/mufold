"""Native NumPy structure containers (``AtomArray``, ``AtomArrayStack``, ``BondList``) with optional Biotite interop."""

from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from enum import IntEnum
from typing import Any, Self

import numpy as np

from mufold._standard_ccd import STANDARD_CCD
from mufold.ccd import ATOMIC_NUMBERS

__all__ = [
    "Atom",
    "AtomArray",
    "AtomArrayStack",
    "BondList",
    "BondType",
    "array",
    "ccd_bonds",
    "ccd_chemistry",
    "ccd_meta",
    "ccd_one_letter_code",
    "ccd_residue",
    "ccd_type",
    "concatenate",
    "connect_via_residue_names",
    "filter_amino_acids",
    "filter_polymer",
    "find_connected",
    "get_chain_starts",
    "get_residue_count",
    "get_residue_starts",
    "mse_to_met",
    "to_rdkit_mol",
]

_STANDARD_ANNOTATIONS: dict[str, Any] = {
    "chain_id": "U4",
    "res_id": np.int64,
    "ins_code": "U1",
    "res_name": "U5",
    "hetero": bool,
    "atom_name": "U6",
    "element": "U2",
}
_AMINO_ACID_TYPES = frozenset(
    {
        "D-BETA-PEPTIDE, C-GAMMA LINKING",
        "D-GAMMA-PEPTIDE, C-DELTA LINKING",
        "D-PEPTIDE LINKING",
        "D-PEPTIDE NH3 AMINO TERMINUS",
        "L-BETA-PEPTIDE, C-GAMMA LINKING",
        "L-GAMMA-PEPTIDE, C-DELTA LINKING",
        "L-PEPTIDE COOH CARBOXY TERMINUS",
        "L-PEPTIDE LINKING",
        "L-PEPTIDE NH3 AMINO TERMINUS",
        "PEPTIDE LINKING",
    }
)
_NUCLEOTIDE_TYPES = frozenset(
    {
        "DNA LINKING",
        "DNA OH 3 PRIME TERMINUS",
        "DNA OH 5 PRIME TERMINUS",
        "L-DNA LINKING",
        "L-RNA LINKING",
        "RNA LINKING",
        "RNA OH 3 PRIME TERMINUS",
        "RNA OH 5 PRIME TERMINUS",
    }
)
_POLYMER_TYPES = {"p": _AMINO_ACID_TYPES, "n": _NUCLEOTIDE_TYPES}


class BondType(IntEnum):
    """Bond type codes matching Biotite's ``BondType`` enum."""

    ANY = 0
    SINGLE = 1
    DOUBLE = 2
    TRIPLE = 3
    QUADRUPLE = 4
    AROMATIC_SINGLE = 5
    AROMATIC_DOUBLE = 6
    AROMATIC_TRIPLE = 7
    COORDINATION = 8
    AROMATIC = 9


_AROMATIC_BONDS = frozenset(
    {BondType.AROMATIC_SINGLE, BondType.AROMATIC_DOUBLE, BondType.AROMATIC_TRIPLE, BondType.AROMATIC}
)


def _import_biotite_structure() -> Any:
    try:
        import biotite.structure as bs
    except ImportError as exc:
        raise ImportError("biotite is not installed; install biotite to use to_biotite()") from exc
    return bs


def _canonical_bonds(atom_count: int, raw: np.ndarray | None) -> np.ndarray:
    if raw is None or len(raw) == 0:
        return np.empty((0, 3), dtype=np.int64)
    arr = np.asarray(raw, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] not in (2, 3):
        raise ValueError(f"bonds must have shape (n, 2) or (n, 3), got {arr.shape}")
    if arr.shape[1] == 2:
        arr = np.column_stack((arr, np.zeros(len(arr), dtype=np.int64)))
    if (arr[:, :2] < 0).any() or (arr[:, :2] >= atom_count).any():
        raise IndexError(f"bond atom index out of range [0, {atom_count})")
    by_pair: dict[tuple[int, int], int] = {}
    for i, j, kind in zip(
        np.minimum(arr[:, 0], arr[:, 1]).tolist(),
        np.maximum(arr[:, 0], arr[:, 1]).tolist(),
        arr[:, 2].tolist(),
        strict=True,
    ):
        if i != j:
            prev = by_pair.get((i, j))
            if prev is None or kind != BondType.ANY or prev == BondType.ANY:
                by_pair[(i, j)] = kind
    if not by_pair:
        return np.empty((0, 3), dtype=np.int64)
    return np.asarray([(i, j, by_pair[(i, j)]) for i, j in sorted(by_pair)], dtype=np.int64)


class BondList:
    """Undirected bond list over ``atom_count`` atoms storing ``(atom1, atom2, BondType)`` rows."""

    __slots__ = ("_atom_count", "_bonds")

    def __init__(self, atom_count: int, bonds: np.ndarray | None = None) -> None:
        if atom_count < 0:
            raise ValueError(f"atom_count must be non-negative, got {atom_count}")
        self._atom_count = int(atom_count)
        self._bonds = _canonical_bonds(self._atom_count, bonds)

    @property
    def atom_count(self) -> int:
        return self._atom_count

    def as_array(self) -> np.ndarray:
        return self._bonds.copy()

    def get_bond_count(self) -> int:
        return len(self._bonds)

    def copy(self) -> Self:
        out = type(self).__new__(type(self))
        out._atom_count, out._bonds = self._atom_count, self._bonds.copy()
        return out

    def add_bond(self, atom_i: int, atom_j: int, bond_type: int = BondType.ANY) -> None:
        i, j = int(atom_i), int(atom_j)
        if not (0 <= i < self._atom_count and 0 <= j < self._atom_count):
            raise IndexError(f"bond ({i}, {j}) out of range [0, {self._atom_count})")
        if i == j:
            return
        if i > j:
            i, j = j, i
        if len(self._bonds):
            mask = (self._bonds[:, 0] == i) & (self._bonds[:, 1] == j)
            if mask.any():
                self._bonds[mask, 2] = int(bond_type)
                return
        row = np.array([[i, j, int(bond_type)]], dtype=np.int64)
        combined = np.vstack((self._bonds, row)) if len(self._bonds) else row
        self._bonds = combined[np.lexsort((combined[:, 1], combined[:, 0]))]

    def remove_bond(self, atom_i: int, atom_j: int) -> None:
        if not len(self._bonds):
            return
        i, j = sorted((int(atom_i), int(atom_j)))
        self._bonds = self._bonds[~((self._bonds[:, 0] == i) & (self._bonds[:, 1] == j))]

    def get_bonds(self, atom_index: int) -> tuple[np.ndarray, np.ndarray]:
        idx = int(atom_index)
        if not (0 <= idx < self._atom_count):
            raise IndexError(f"atom_index {idx} out of range [0, {self._atom_count})")
        if not len(self._bonds):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        left, right = self._bonds[:, 0] == idx, self._bonds[:, 1] == idx
        return (
            np.concatenate((self._bonds[left, 1], self._bonds[right, 0])),
            np.concatenate((self._bonds[left, 2], self._bonds[right, 2])),
        )

    def merge(self, other: "BondList") -> "BondList":
        if other._atom_count != self._atom_count:
            raise ValueError(f"cannot merge BondList of {self._atom_count} and {other._atom_count} atoms")
        if not len(self._bonds):
            return other.copy()
        if not len(other._bonds):
            return self.copy()
        return BondList(self._atom_count, np.vstack((self._bonds, other._bonds)))

    def __getitem__(self, index: Any) -> "BondList":
        if isinstance(index, slice):
            selected = np.arange(*index.indices(self._atom_count), dtype=np.int64)
        else:
            idx = np.asarray(index)
            if idx.dtype == bool:
                if idx.shape != (self._atom_count,):
                    raise IndexError(f"boolean mask shape {idx.shape} != ({self._atom_count},)")
                selected = np.flatnonzero(idx).astype(np.int64)
            else:
                selected = np.asarray(idx, dtype=np.int64).reshape(-1)
                selected = np.where(selected < 0, selected + self._atom_count, selected)
                if (selected < 0).any() or (selected >= self._atom_count).any():
                    raise IndexError(f"BondList index out of range [0, {self._atom_count})")
        new_count = len(selected)
        if not len(self._bonds) or not new_count:
            return BondList(new_count)
        old_to_new = np.full(self._atom_count, -1, dtype=np.int64)
        old_to_new[selected] = np.arange(new_count, dtype=np.int64)
        if int(np.count_nonzero(old_to_new >= 0)) == new_count:
            a, b = old_to_new[self._bonds[:, 0]], old_to_new[self._bonds[:, 1]]
            keep = (a >= 0) & (b >= 0)
            return BondList(
                new_count, np.column_stack((a[keep], b[keep], self._bonds[keep, 2])) if keep.any() else None
            )
        positions: dict[int, list[int]] = {}
        for new_i, old_i in enumerate(selected.tolist()):
            positions.setdefault(old_i, []).append(new_i)
        rows = [
            (na, nb, int(t))
            for oa, ob, t in self._bonds.tolist()
            if oa in positions and ob in positions
            for na in positions[oa]
            for nb in positions[ob]
        ]
        return BondList(new_count, np.asarray(rows, dtype=np.int64) if rows else None)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BondList):
            return NotImplemented
        return self._atom_count == other._atom_count and np.array_equal(self._bonds, other._bonds)

    def to_biotite(self) -> Any:
        bs = _import_biotite_structure()
        return (
            bs.BondList(self._atom_count, self._bonds.astype(np.uint32))
            if len(self._bonds)
            else bs.BondList(self._atom_count)
        )

    @classmethod
    def from_biotite(cls, bond_list: Any) -> "BondList":
        return cls(int(bond_list.get_atom_count()), bond_list.as_array())


class Atom:
    """Single-atom record supporting Biotite-style attribute access."""

    __slots__ = ("_annotations", "coord")

    def __init__(
        self,
        coord: Sequence[float] | np.ndarray,
        *,
        chain_id: str = "",
        res_id: int = 0,
        ins_code: str = "",
        res_name: str = "",
        hetero: bool = False,
        atom_name: str = "",
        element: str = "",
        **extra: Any,
    ) -> None:
        self.coord = np.asarray(coord, dtype=np.float32)
        if self.coord.shape != (3,):
            raise ValueError(f"Atom coord must have shape (3,), got {self.coord.shape}")
        self._annotations: dict[str, Any] = {
            "chain_id": str(chain_id),
            "res_id": int(res_id),
            "ins_code": str(ins_code),
            "res_name": str(res_name),
            "hetero": bool(hetero),
            "atom_name": str(atom_name),
            "element": str(element),
            **extra,
        }

    def __getattr__(self, name: str) -> Any:
        annotations = object.__getattribute__(self, "_annotations")
        if name in annotations:
            return annotations[name]
        raise AttributeError(f"'Atom' object has no attribute {name!r}")

    def get_annotation_categories(self) -> list[str]:
        return list(self._annotations)


def _normalize_annotation(length: int, value: Any, category: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim == 0:
        arr = np.full(length, arr.item(), dtype=arr.dtype)
    if arr.shape[0] != length:
        raise ValueError(f"annotation length {arr.shape[0]} does not match atom count {length}")
    std_dtype = _STANDARD_ANNOTATIONS.get(category)
    if std_dtype is not None:
        target = np.dtype(std_dtype)
        if np.issubdtype(target, np.str_):
            wider = np.result_type(arr.astype(str).dtype, target)
            if arr.dtype != wider:
                arr = arr.astype(wider)
        elif arr.dtype != target:
            arr = arr.astype(target)
    return arr


class _AtomContainer:
    """Shared annotation, bond, attribute, and Biotite-interop logic for ``AtomArray`` and ``AtomArrayStack``."""

    __slots__ = ("_annotations", "_bonds", "_box", "_coord", "_length")
    _length: int
    _coord: np.ndarray
    _box: np.ndarray | None
    _bonds: BondList | None
    _annotations: dict[str, np.ndarray]

    def _init_common(self, length: int, coord_shape: tuple[int, ...]) -> None:
        self._length = length
        self._coord = np.full(coord_shape, np.nan, dtype=np.float32)
        self._box = None
        self._bonds = None
        self._annotations = {name: np.zeros(length, dtype=dtype) for name, dtype in _STANDARD_ANNOTATIONS.items()}

    def _expected_coord_shape(self) -> tuple[int, ...]:
        raise NotImplementedError

    def _expected_box_shape(self) -> tuple[int, ...]:
        raise NotImplementedError

    @property
    def coord(self) -> np.ndarray:
        return self._coord

    @coord.setter
    def coord(self, value: np.ndarray | Sequence[Any]) -> None:
        arr = np.asarray(value, dtype=np.float32)
        expected = self._expected_coord_shape()
        if arr.shape != expected:
            raise ValueError(f"coord shape {arr.shape} != {expected}")
        self._coord = arr

    @property
    def box(self) -> np.ndarray | None:
        return self._box

    @box.setter
    def box(self, value: np.ndarray | None) -> None:
        if value is None:
            self._box = None
            return
        arr = np.asarray(value, dtype=np.float32)
        expected = self._expected_box_shape()
        if arr.shape != expected:
            raise ValueError(f"box shape {arr.shape} != {expected}")
        self._box = arr

    @property
    def bonds(self) -> BondList | None:
        return self._bonds

    @bonds.setter
    def bonds(self, value: BondList | None) -> None:
        if value is not None:
            if not isinstance(value, BondList):
                raise TypeError(f"bonds must be a BondList or None, got {type(value).__name__}")
            if value.atom_count != self._length:
                raise ValueError(f"BondList has {value.atom_count} atoms, expected {self._length}")
        self._bonds = value

    def array_length(self) -> int:
        return self._length

    def get_annotation_categories(self) -> list[str]:
        return list(self._annotations)

    def get_annotation(self, category: str) -> np.ndarray:
        if category not in self._annotations:
            raise KeyError(f"Annotation category {category!r} does not exist")
        return self._annotations[category]

    def set_annotation(self, category: str, array: Any) -> None:
        self._annotations[category] = _normalize_annotation(self._length, array, category)

    def add_annotation(self, category: str, dtype: Any) -> None:
        if category not in self._annotations:
            self._annotations[category] = np.zeros(self._length, dtype=dtype)

    def del_annotation(self, category: str) -> None:
        if category in _STANDARD_ANNOTATIONS:
            raise ValueError(f"Cannot delete standard annotation {category!r}")
        del self._annotations[category]

    def __getattr__(self, name: str) -> Any:
        annotations = object.__getattribute__(self, "_annotations")
        if name in annotations:
            return annotations[name]
        raise AttributeError(f"'{type(self).__name__}' object has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        if name in ("coord", "box", "bonds"):
            getattr(type(self), name).fset(self, value)
            return
        annotations = object.__getattribute__(self, "_annotations")
        if name in annotations:
            self.set_annotation(name, value)
            return
        raise AttributeError(f"'{type(self).__name__}' object has no attribute {name!r}")

    def _copy_into_biotite(self, bio: Any) -> Any:
        bio.coord = self._coord.copy()
        for k, v in self._annotations.items():
            bio.set_annotation(k, v.copy())
        if self._box is not None:
            bio.box = self._box.copy()
        if self._bonds is not None:
            bio.bonds = self._bonds.to_biotite()
        return bio

    def _populate_from_biotite(self, bio: Any) -> Self:
        self.coord = bio.coord.copy()
        for k in bio.get_annotation_categories():
            self.set_annotation(k, bio.get_annotation(k).copy())
        if bio.box is not None:
            self.box = bio.box.copy()
        if bio.bonds is not None:
            self.bonds = BondList.from_biotite(bio.bonds)
        return self


class AtomArray(_AtomContainer):
    """NumPy-backed structure container with Biotite-compatible API and optional ``to_biotite()``."""

    __slots__ = ()

    def __init__(self, length: int) -> None:
        if length < 0:
            raise ValueError(f"AtomArray length must be non-negative, got {length}")
        self._init_common(int(length), (int(length), 3))

    def _expected_coord_shape(self) -> tuple[int, ...]:
        return (self._length, 3)

    def _expected_box_shape(self) -> tuple[int, ...]:
        return (3, 3)

    @classmethod
    def _from_parts(
        cls,
        coord: np.ndarray,
        annotations: dict[str, np.ndarray],
        box: np.ndarray | None,
        bonds: BondList | None,
    ) -> "AtomArray":
        out = cls.__new__(cls)
        out._length = len(coord)
        out._coord = coord
        out._annotations = annotations
        out._box = box
        out._bonds = bonds
        return out

    def __len__(self) -> int:
        return self._length

    def copy(self) -> "AtomArray":
        return self._from_parts(
            self._coord.copy(),
            {k: v.copy() for k, v in self._annotations.items()},
            None if self._box is None else self._box.copy(),
            None if self._bonds is None else self._bonds.copy(),
        )

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, (bool, np.bool_)):
            raise IndexError("boolean scalar indexing is not supported")
        if isinstance(index, (int, np.integer)):
            idx = int(index) + (self._length if int(index) < 0 else 0)
            if not (0 <= idx < self._length):
                raise IndexError(f"AtomArray index {index} out of range")
            return Atom(self._coord[idx].copy(), **{k: v[idx].item() for k, v in self._annotations.items()})
        return self._from_parts(
            self._coord[index].copy(),
            {k: v[index].copy() for k, v in self._annotations.items()},
            None if self._box is None else self._box.copy(),
            None if self._bonds is None else self._bonds[index],
        )

    def __iter__(self) -> Iterator[Atom]:
        for i in range(self._length):
            yield self[i]

    def __setitem__(self, index: Any, value: Any) -> None:
        if not isinstance(value, Atom):
            raise TypeError(f"Cannot assign {type(value).__name__} to AtomArray")
        self._coord[index] = value.coord
        for k, arr in self._annotations.items():
            if k in value._annotations:
                v = value._annotations[k]
                if np.issubdtype(arr.dtype, np.str_) and len(str(v)) > arr.dtype.itemsize // 4:
                    arr = arr.astype(f"U{len(str(v))}")
                    self._annotations[k] = arr
                arr[index] = v

    def __add__(self, other: Any) -> "AtomArray":
        if isinstance(other, AtomArray):
            return concatenate([self, other])
        if isinstance(other, Atom):
            return concatenate([self, array([other])])
        return NotImplemented

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AtomArray) or self._length != other._length or self._bonds != other._bonds:
            return False if isinstance(other, AtomArray) else NotImplemented
        if not np.array_equal(self._coord, other._coord, equal_nan=True):
            return False
        if (self._box is None) != (other._box is None):
            return False
        if (
            self._box is not None
            and other._box is not None
            and not np.array_equal(self._box, other._box, equal_nan=True)
        ):
            return False
        if set(self._annotations) != set(other._annotations):
            return False
        for k, v in self._annotations.items():
            ov = other._annotations[k]
            both_float = np.issubdtype(v.dtype, np.floating) and np.issubdtype(ov.dtype, np.floating)
            if both_float:
                if not np.array_equal(v, ov, equal_nan=True):
                    return False
            elif (
                np.issubdtype(v.dtype, np.floating) or np.issubdtype(ov.dtype, np.floating) or not np.array_equal(v, ov)
            ):
                return False
        return True

    def to_biotite(self) -> Any:
        """Convert to a ``biotite.structure.AtomArray`` (requires ``biotite`` to be installed)."""
        return self._copy_into_biotite(_import_biotite_structure().AtomArray(self._length))

    @classmethod
    def from_biotite(cls, bio: Any) -> "AtomArray":
        """Convert a ``biotite.structure.AtomArray`` into a native ``AtomArray``."""
        return cls(len(bio))._populate_from_biotite(bio)


class AtomArrayStack(_AtomContainer):
    """Multi-model stack sharing annotations and bonds with ``coord`` of shape ``(depth, n, 3)``."""

    __slots__ = ("_depth",)
    _depth: int

    def __init__(self, depth: int, length: int) -> None:
        if depth < 0 or length < 0:
            raise ValueError(f"AtomArrayStack dimensions must be non-negative, got ({depth}, {length})")
        self._depth = int(depth)
        self._init_common(int(length), (int(depth), int(length), 3))

    def _expected_coord_shape(self) -> tuple[int, ...]:
        return (self._depth, self._length, 3)

    def _expected_box_shape(self) -> tuple[int, ...]:
        return (self._depth, 3, 3)

    @classmethod
    def _from_parts(
        cls,
        coord: np.ndarray,
        annotations: dict[str, np.ndarray],
        box: np.ndarray | None,
        bonds: BondList | None,
    ) -> "AtomArrayStack":
        out = cls.__new__(cls)
        out._depth, out._length = coord.shape[0], coord.shape[1]
        out._coord = coord
        out._annotations = annotations
        out._box = box
        out._bonds = bonds
        return out

    @classmethod
    def from_arrays(cls, arrays: Sequence[AtomArray]) -> "AtomArrayStack":
        """Stack equal-length ``AtomArray`` models sharing the first model's annotations and bonds."""
        if not arrays:
            return cls(0, 0)
        first = arrays[0]
        has_box = [a.box is not None for a in arrays]
        if any(has_box) and not all(has_box):
            raise ValueError("Cannot stack AtomArrays with mixed box presence")
        box = np.stack([a.box for a in arrays if a.box is not None], axis=0) if all(has_box) else None
        return cls._from_parts(
            np.stack([a.coord for a in arrays], axis=0),
            {k: v.copy() for k, v in first._annotations.items()},
            box,
            None if first.bonds is None else first.bonds.copy(),
        )

    def __len__(self) -> int:
        return self._depth

    def stack_depth(self) -> int:
        return self._depth

    def copy(self) -> "AtomArrayStack":
        return self._from_parts(
            self._coord.copy(),
            {k: v.copy() for k, v in self._annotations.items()},
            None if self._box is None else self._box.copy(),
            None if self._bonds is None else self._bonds.copy(),
        )

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, (bool, np.bool_)):
            raise IndexError("boolean scalar indexing is not supported")
        if isinstance(index, (int, np.integer)):
            idx = int(index) + (self._depth if int(index) < 0 else 0)
            if not (0 <= idx < self._depth):
                raise IndexError(f"AtomArrayStack index {index} out of range")
            return AtomArray._from_parts(
                self._coord[idx].copy(),
                {k: v.copy() for k, v in self._annotations.items()},
                None if self._box is None else self._box[idx].copy(),
                None if self._bonds is None else self._bonds.copy(),
            )
        if isinstance(index, tuple) and len(index) == 2:
            model_idx, atom_idx = index
            if isinstance(model_idx, (bool, np.bool_)) or isinstance(atom_idx, (bool, np.bool_)):
                raise IndexError("boolean scalar indexing is not supported")
            if isinstance(model_idx, (int, np.integer)):
                return self[int(model_idx)][atom_idx]
            if isinstance(atom_idx, (int, np.integer)):
                raise IndexError("AtomArrayStack[:, int] is not supported; pass a slice or index sequence")
            return self._from_parts(
                self._coord[model_idx][:, atom_idx].copy(),
                {k: v[atom_idx].copy() for k, v in self._annotations.items()},
                None if self._box is None else self._box[model_idx].copy(),
                None if self._bonds is None else self._bonds[atom_idx],
            )
        return self._from_parts(
            self._coord[index].copy(),
            {k: v.copy() for k, v in self._annotations.items()},
            None if self._box is None else self._box[index].copy(),
            None if self._bonds is None else self._bonds.copy(),
        )

    def to_biotite(self) -> Any:
        """Convert to a ``biotite.structure.AtomArrayStack`` (requires ``biotite`` to be installed)."""
        return self._copy_into_biotite(_import_biotite_structure().AtomArrayStack(self._depth, self._length))

    @classmethod
    def from_biotite(cls, bio: Any) -> "AtomArrayStack":
        """Convert a ``biotite.structure.AtomArrayStack`` into a native ``AtomArrayStack``."""
        return cls(int(bio.stack_depth()), int(bio.array_length()))._populate_from_biotite(bio)


def array(atoms: Sequence[Atom]) -> AtomArray:
    """Create an ``AtomArray`` from a sequence of ``Atom`` objects."""
    items = list(atoms)
    out = AtomArray(len(items))
    if not items:
        return out
    out.coord = np.stack([a.coord for a in items], axis=0)
    common = [k for k in items[0].get_annotation_categories() if all(k in a._annotations for a in items[1:])]
    for k in common:
        out.set_annotation(k, [a._annotations[k] for a in items])
    return out


def concatenate(arrays: Sequence[AtomArray]) -> AtomArray:
    """Concatenate ``AtomArray`` objects, keeping shared annotations and offsetting bonds."""
    parts = list(arrays)
    if not parts:
        return AtomArray(0)
    total = sum(len(a) for a in parts)
    out = AtomArray(total)
    out.coord = np.concatenate([a.coord for a in parts], axis=0)
    common = [k for k in parts[0].get_annotation_categories() if all(k in a._annotations for a in parts[1:])]
    for k in common:
        out.set_annotation(k, np.concatenate([a.get_annotation(k) for a in parts], axis=0))
    if any(a.bonds is not None for a in parts):
        chunks, offset = [], 0
        for a in parts:
            if a.bonds is not None and a.bonds.get_bond_count():
                shifted = a.bonds.as_array()
                shifted[:, :2] += offset
                chunks.append(shifted)
            offset += len(a)
        out.bonds = BondList(total, np.vstack(chunks) if chunks else None)
    return out


def _starts(atoms: _AtomContainer, categories: Sequence[str], *, add_exclusive_stop: bool = False) -> np.ndarray:
    n = atoms.array_length()
    if n == 0:
        return np.array([0], dtype=np.int64) if add_exclusive_stop else np.empty(0, dtype=np.int64)
    changed = np.zeros(n - 1, dtype=bool)
    for cat in categories:
        vals = atoms.get_annotation(cat)
        changed |= vals[1:] != vals[:-1]
    starts = np.concatenate(([0], np.flatnonzero(changed) + 1)).astype(np.int64)
    return np.concatenate((starts, [n])) if add_exclusive_stop else starts


def get_residue_starts(
    atoms: AtomArray | AtomArrayStack,
    add_exclusive_stop: bool = False,
    extra_categories: Sequence[str] = (),
) -> np.ndarray:
    return _starts(
        atoms, ["chain_id", "res_id", "ins_code", "res_name", *extra_categories], add_exclusive_stop=add_exclusive_stop
    )


def get_chain_starts(
    atoms: AtomArray | AtomArrayStack,
    add_exclusive_stop: bool = False,
    extra_categories: Sequence[str] = (),
) -> np.ndarray:
    return _starts(atoms, ["chain_id", *extra_categories], add_exclusive_stop=add_exclusive_stop)


def get_residue_count(atoms: AtomArray | AtomArrayStack) -> int:
    return len(get_residue_starts(atoms))


# ---------------------------------------------------------------------------
# CCD lookups (built-in standard table -> mufold.ccd_store.shared_store)
# ---------------------------------------------------------------------------


def _store() -> Any:
    from mufold.ccd_store import shared_store

    return shared_store()


def ccd_meta(code: str) -> dict[str, str]:
    std = STANDARD_CCD.get(code)
    return dict(std["meta"]) if std is not None else _store().chem_comp_meta(code)


def ccd_type(code: str) -> str:
    std = STANDARD_CCD.get(code)
    return str(std["meta"]["type"]) if std is not None else _store().comp_type(code)


def ccd_bonds(code: str) -> dict[tuple[str, str], int]:
    std = STANDARD_CCD.get(code)
    return {(a, b): t for a, b, t in std["bonds"]} if std is not None else _store().residue_bonds(code)


def ccd_chemistry(code: str) -> dict[str, tuple[int, int]]:
    std = STANDARD_CCD.get(code)
    if std is None:
        return _store().residue_chemistry(code)
    return {
        name: (1 if el.upper() in ("D", "T") else ATOMIC_NUMBERS.get(el.upper(), 0), int(q))
        for name, el, q in std["atoms"]
    }


def ccd_one_letter_code(code: str) -> str | None:
    std = STANDARD_CCD.get(code)
    if std is not None:
        return std["one_letter_code"]
    store = _store()
    return store.component(code).one_letter_code if code in store else None


def ccd_residue(code: str, *, allow_missing_coord: bool = False) -> AtomArray:
    """Return an ``AtomArray`` for a CCD component with CCD coordinates, charges, and bonds."""
    store = _store()
    if code not in store:
        raise KeyError(f"CCD component {code!r} not found")
    comp = store.component(code)
    ccd_coord, ccd_mask = store.ccd_coordinates(code)
    if not ccd_mask.all():
        if not allow_missing_coord:
            raise ValueError(f"CCD component {code!r} is missing coordinates")
        ccd_coord = np.where(ccd_mask[:, None], ccd_coord, np.nan)
    n = len(comp)
    atoms = AtomArray(n)
    atoms.coord = ccd_coord
    atoms.res_name = code
    atoms.atom_name = comp.atom_name
    atoms.element = comp.element
    atoms.hetero = code not in STANDARD_CCD or code == "HOH"
    atoms.set_annotation("charge", comp.charge.astype(np.int64))
    by_name = {str(name): i for i, name in enumerate(comp.atom_name)}
    rows = [
        (by_name[a], by_name[b], t) for (a, b), t in store.residue_bonds(code).items() if a in by_name and b in by_name
    ]
    atoms.bonds = BondList(n, np.asarray(rows, dtype=np.int64) if rows else None)
    return atoms


# ---------------------------------------------------------------------------
# Polymer filters, graph connectivity, and RDKit conversion
# ---------------------------------------------------------------------------


def _filter_by_ccd_types(atoms: AtomArray | AtomArrayStack, allowed: frozenset[str]) -> np.ndarray:
    res_names = atoms.res_name
    if not len(res_names):
        return np.zeros(0, dtype=bool)
    matches = [str(code) for code in np.unique(res_names) if ccd_type(str(code)).upper() in allowed]
    return np.isin(res_names, matches) if matches else np.zeros(len(res_names), dtype=bool)


def filter_amino_acids(atoms: AtomArray | AtomArrayStack) -> np.ndarray:
    return _filter_by_ccd_types(atoms, _AMINO_ACID_TYPES)


def filter_polymer(atoms: AtomArray | AtomArrayStack, min_size: int = 2, pol_type: str = "peptide") -> np.ndarray:
    allowed = _POLYMER_TYPES.get(pol_type[:1].lower())
    if allowed is None:
        raise ValueError(f"Unsupported polymer type {pol_type!r}")
    n_atoms = atoms.array_length()
    if n_atoms == 0:
        return np.zeros(0, dtype=bool)
    starts = get_residue_starts(atoms, add_exclusive_stop=True)
    res_ok = _filter_by_ccd_types(atoms, allowed)[starts[:-1]]
    mask = np.zeros(n_atoms, dtype=bool)
    n_res, r = len(res_ok), 0
    while r < n_res:
        if not res_ok[r]:
            r += 1
            continue
        end = r + 1
        while end < n_res and res_ok[end]:
            p, c = int(starts[end - 1]), int(starts[end])
            if atoms.chain_id[p] != atoms.chain_id[c] or not (0 <= int(atoms.res_id[c]) - int(atoms.res_id[p]) <= 1):
                break
            end += 1
        if end - r >= min_size:
            mask[int(starts[r]) : int(starts[end])] = True
        r = end
    return mask


def mse_to_met(atoms: AtomArray) -> AtomArray:
    """Selenomethionine as methionine; the input is not modified."""
    mse = atoms.res_name == "MSE"
    if not mse.any():
        return atoms
    atoms = atoms.copy()
    selenium = mse & (atoms.atom_name == "SE")
    atoms.res_name[mse] = "MET"
    atoms.hetero[mse] = False
    atoms.atom_name[selenium] = "SD"
    atoms.element[selenium] = "S"
    return atoms


def find_connected(bond_list: BondList, root: int) -> np.ndarray:
    start = int(root)
    if not (0 <= start < bond_list.atom_count):
        raise IndexError(f"root {start} out of range [0, {bond_list.atom_count})")
    adj: dict[int, list[int]] = {}
    for a, b, _ in bond_list.as_array().tolist():
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    visited, queue = {start}, deque([start])
    while queue:
        for nxt in adj.get(queue.popleft(), ()):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return np.asarray(sorted(visited), dtype=np.int64)


def connect_via_residue_names(
    atoms: AtomArray | AtomArrayStack,
    inter_residue: bool = True,
    custom_bond_dict: Mapping[str, Mapping[tuple[str, str], int]] | None = None,
) -> BondList:
    """Infer intra-residue CCD bonds and inter-residue peptide/nucleotide backbone links."""
    n = atoms.array_length()
    if n == 0:
        return BondList(0)
    starts = get_residue_starts(atoms, add_exclusive_stop=True)
    res_names, atom_names, chain_ids, res_ids = atoms.res_name, atoms.atom_name, atoms.chain_id, atoms.res_id
    bond_cache = {
        str(c): dict(custom_bond_dict[str(c)]) if custom_bond_dict and str(c) in custom_bond_dict else ccd_bonds(str(c))
        for c in np.unique(res_names)
    }

    rows: list[tuple[int, int, int]] = []
    res_maps: list[dict[str, int]] = []
    res_codes: list[str] = []
    for s, e in zip(starts[:-1].tolist(), starts[1:].tolist(), strict=True):
        code = str(res_names[s])
        res_codes.append(code)
        amap: dict[str, int] = {}
        for idx in range(s, e):
            amap.setdefault(str(atom_names[idx]), idx)
        res_maps.append(amap)
        for (a, b), kind in bond_cache[code].items():
            ia, ib = amap.get(a), amap.get(b)
            if ia is not None and ib is not None and ia != ib:
                rows.append((ia, ib, int(kind)))

    if inter_residue and len(res_codes) > 1:
        type_cache = {code: ccd_type(code).upper() for code in set(res_codes)}
        for r in range(len(res_codes) - 1):
            s0, s1 = int(starts[r]), int(starts[r + 1])
            if chain_ids[s0] != chain_ids[s1] or not (0 <= int(res_ids[s1]) - int(res_ids[s0]) <= 1):
                continue
            t0, t1 = type_cache[res_codes[r]], type_cache[res_codes[r + 1]]
            if t0 in _AMINO_ACID_TYPES and t1 in _AMINO_ACID_TYPES:
                pair = (res_maps[r].get("C"), res_maps[r + 1].get("N"))
            elif t0 in _NUCLEOTIDE_TYPES and t1 in _NUCLEOTIDE_TYPES:
                pair = (res_maps[r].get("O3'"), res_maps[r + 1].get("P"))
            else:
                continue
            if pair[0] is not None and pair[1] is not None:
                rows.append((pair[0], pair[1], int(BondType.SINGLE)))
    return BondList(n, np.asarray(rows, dtype=np.int64) if rows else None)


def to_rdkit_mol(atoms: AtomArray | AtomArrayStack, *, kekulize: bool = False, use_dative_bonds: bool = False) -> Any:
    """Build an RDKit ``Mol`` with 3D conformer(s), PDB residue info, formal charges, and bonds."""
    from rdkit import Chem

    if atoms.bonds is None:
        raise ValueError("An AtomArray with associated BondList is required")
    bt = Chem.BondType
    bond_map = {
        BondType.ANY: bt.UNSPECIFIED,
        BondType.SINGLE: bt.SINGLE,
        BondType.DOUBLE: bt.DOUBLE,
        BondType.TRIPLE: bt.TRIPLE,
        BondType.QUADRUPLE: bt.QUADRUPLE,
        BondType.AROMATIC_SINGLE: bt.SINGLE if kekulize else bt.AROMATIC,
        BondType.AROMATIC_DOUBLE: bt.DOUBLE if kekulize else bt.AROMATIC,
        BondType.AROMATIC_TRIPLE: bt.TRIPLE if kekulize else bt.AROMATIC,
        BondType.AROMATIC: bt.AROMATIC,
        BondType.COORDINATION: bt.DATIVE if use_dative_bonds else bt.SINGLE,
    }
    cats = frozenset(atoms.get_annotation_categories())
    charges = atoms.get_annotation("charge") if "charge" in cats else None
    has_h = bool(np.isin(np.char.upper(np.char.strip(atoms.element.astype(str))), ("H", "D", "T")).any())
    isotopes = {"D": 2, "T": 3}

    rw = Chem.RWMol()
    for i in range(atoms.array_length()):
        elem = str(atoms.element[i]).strip()
        sym = elem.capitalize() if elem else "*"
        atom = Chem.Atom("H" if sym in isotopes else sym)
        if sym in isotopes:
            atom.SetIsotope(isotopes[sym])
        if has_h:
            atom.SetNoImplicit(True)
        if charges is not None:
            atom.SetFormalCharge(int(charges[i]))
        info = Chem.AtomPDBResidueInfo(
            atomName=str(atoms.atom_name[i]),
            residueName=str(atoms.res_name[i]),
            chainId=str(atoms.chain_id[i]),
            residueNumber=int(atoms.res_id[i]),
            isHeteroAtom=bool(atoms.hetero[i]),
            insertionCode=str(atoms.ins_code[i]),
        )
        if "occupancy" in cats:
            info.SetOccupancy(float(atoms.get_annotation("occupancy")[i]))
        if "b_factor" in cats:
            info.SetTempFactor(float(atoms.get_annotation("b_factor")[i]))
        atom.SetPDBResidueInfo(info)
        rw.AddAtom(atom)

    for i, j, kind in atoms.bonds.as_array().tolist():
        rw.AddBond(i, j, bond_map.get(BondType(kind), bt.UNSPECIFIED))
        if not kekulize and kind in _AROMATIC_BONDS:
            rw.GetBondBetweenAtoms(i, j).SetIsAromatic(True)
            rw.GetAtomWithIdx(i).SetIsAromatic(True)
            rw.GetAtomWithIdx(j).SetIsAromatic(True)

    mol = rw.GetMol()
    for model_coord in atoms.coord[None] if atoms.coord.ndim == 2 else atoms.coord:
        conf = Chem.Conformer(mol.GetNumAtoms())
        conf.SetPositions(np.ascontiguousarray(model_coord, dtype=np.float64))
        conf.Set3D(True)
        mol.AddConformer(conf, assignId=True)
    return mol
