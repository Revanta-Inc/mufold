from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import count, product
from string import ascii_uppercase
from typing import TypedDict, overload

from mufold.ccd import Component

type ComponentRef = str | Component


@overload
def normalize_chain_ids(value: str | Sequence[str]) -> tuple[str, ...]: ...


@overload
def normalize_chain_ids(value: None) -> None: ...


def normalize_chain_ids(value: str | Sequence[str] | None) -> tuple[str, ...] | None:
    if value is None:
        return None
    ids = (value,) if isinstance(value, str) else tuple(value)
    if not ids or not all(isinstance(name, str) and name for name in ids):
        raise ValueError("chain ids must be non-empty strings")
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate chain id (used twice within one entity): {ids}")
    return ids


def expand_chain_ids(copies: Iterable[tuple[Sequence[str] | None, int]]) -> list[tuple[str, ...]]:
    """Reserve explicit IDs first, then name copies A, B, ... Z, AA, AB, ... in entry order."""
    copies = list(copies)
    reserved = [name for ids, _ in copies if ids is not None for name in ids]
    if len(set(reserved)) != len(reserved):
        raise ValueError(f"duplicate chain id (used twice across entities): {reserved}")
    used = set(reserved)
    names = ("".join(letters) for width in count(1) for letters in product(ascii_uppercase, repeat=width))
    result = []
    for ids, size in copies:
        assigned = (
            tuple(ids) if ids is not None else tuple(next(n for n in names if n not in used) for _ in range(size))
        )
        used.update(assigned)
        result.append(assigned)
    return result


chain_ids = normalize_chain_ids


class ChainOptions(TypedDict, total=False):
    chain_ids: str | Sequence[str] | None
    copies: int | None
    ids: str | Sequence[str] | None


@dataclass(frozen=True, slots=True, init=False)
class Entity:
    """Optional chain IDs and copy counts shared by in-memory components."""

    chain_ids: tuple[str, ...] | None
    copies: int | None

    def __init__(
        self,
        *,
        chain_ids: str | Sequence[str] | None = None,
        ids: str | Sequence[str] | None = None,
        copies: int | None = None,
    ) -> None:
        names = normalize_chain_ids(chain_ids)
        legacy = normalize_chain_ids(ids)
        if names and legacy and names != legacy:
            raise ValueError("conflicting chain_ids and ids")
        names = names or legacy
        if copies is not None and (type(copies) is not int or copies < 1):
            raise ValueError("copies must be a positive integer")
        if names is not None and copies is not None and len(names) != copies:
            raise ValueError(f"entity lists {len(names)} ids for copies={copies}")
        object.__setattr__(self, "chain_ids", names)
        object.__setattr__(self, "copies", copies)

    @property
    def ids(self) -> tuple[str, ...] | None:
        return self.chain_ids

    @property
    def copy_count(self) -> int:
        return self.copies if self.copies is not None else len(self.chain_ids) if self.chain_ids else 1


@dataclass(frozen=True, slots=True, init=False)
class Modification:
    """Replace a 1-based polymer position with a CCD code or in-memory :class:`~mufold.ccd.Component`."""

    position: int
    ccd: ComponentRef

    def __init__(self, position: int, ccd: ComponentRef | None = None, *, ccd_code: str | None = None) -> None:
        if (ccd is None) == (ccd_code is None):
            raise ValueError("supply exactly one of ccd_code or ccd")
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "ccd", ccd if ccd_code is None else ccd_code)
        if not isinstance(self.position, int) or isinstance(self.position, bool) or self.position < 1:
            raise ValueError("a modification needs a positive position and a CCD code")
        if isinstance(self.ccd, Component):
            return
        if not isinstance(self.ccd, str):
            raise ValueError("a modification needs a positive position and a CCD code")
        code = ccd_code if ccd_code is not None else self.ccd.removeprefix("CCD_")
        if not code:
            raise ValueError("a modification needs a positive position and a CCD code")
        object.__setattr__(self, "ccd", code)

    @property
    def ccd_code(self) -> str:
        return self.code

    @property
    def code(self) -> str:
        return self.ccd.code if isinstance(self.ccd, Component) else self.ccd

    @property
    def component(self) -> Component | None:
        return self.ccd if isinstance(self.ccd, Component) else None


def collect_components(sequences: Sequence[object]) -> dict[str, Component]:
    components: dict[str, Component] = {}

    def register(comp: Component) -> None:
        existing = components.get(comp.code)
        if existing is not None and existing != comp:
            raise ValueError(f"conflicting custom components share CCD code {comp.code!r}; assign distinct codes")
        components[comp.code] = comp

    for entry in sequences:
        for comp in getattr(entry, "custom_components", ()):
            register(comp)
        for mod in getattr(entry, "modifications", ()):
            if isinstance(mod, Modification) and mod.component is not None:
                register(mod.component)
    return components


def used_component_codes(sequences: Sequence[object]) -> set[str]:
    used: set[str] = set()
    for entry in sequences:
        for code in getattr(entry, "ccd_codes", ()):
            used.add(str(code))
        for code in getattr(entry, "residues", ()):
            used.add(str(code))
        for comp in getattr(entry, "custom_components", ()):
            used.add(comp.code)
        for mod in getattr(entry, "modifications", ()):
            if isinstance(mod, Modification):
                used.add(mod.code)
    return used


def auto_ligand_code(used: Iterable[str], *, prefix: str = "LIG", start: int = 1) -> str:
    """Return the first ``f"{prefix}{k}"`` (``k >= start``) not present in `used`."""
    taken = set(used)
    for k in count(start):
        candidate = f"{prefix}{k}"
        if candidate not in taken:
            return candidate
    raise AssertionError("unreachable")


def polymer_modifications(sequence: str, modifications: Sequence[Modification]) -> tuple[Modification, ...]:
    if not sequence:
        raise ValueError("polymer sequence must be non-empty")
    modifications = tuple(modifications)
    seen_positions: set[int] = set()
    for mod in modifications:
        if not isinstance(mod, Modification):
            raise TypeError(f"modifications must be Modification objects, not {type(mod).__name__}")
        if not 1 <= mod.position <= len(sequence):
            raise ValueError(f"modification at position {mod.position} is outside the sequence")
        if mod.position in seen_positions:
            raise ValueError(f"duplicate modification at position {mod.position}")
        seen_positions.add(mod.position)
    return modifications


type AtomName = tuple[str, int, str]
type AtomTuple = tuple[str, int, str | int]
type NamedBond = tuple[AtomName, AtomName]


class AtomRef(tuple[str, int, str | int]):
    """A named atom or a SMILES atom map. Remains unpackable as (chain, residue, atom)."""

    __slots__ = ()

    def __new__(
        cls, chain_id: str, residue: int, *, atom_name: str | None = None, atom_map: int | None = None
    ) -> "AtomRef":
        if (atom_name is None) == (atom_map is None):
            raise ValueError("supply exactly one of atom_name or atom_map")
        if not isinstance(chain_id, str) or not chain_id or type(residue) is not int or residue < 1:
            raise ValueError("bond atoms require a chain ID and a positive 1-based residue")
        if atom_name is not None:
            if not isinstance(atom_name, str) or not atom_name:
                raise ValueError("atom_name must be a non-empty string")
            return tuple.__new__(cls, (chain_id, residue, atom_name))
        if type(atom_map) is not int or atom_map < 1:
            raise ValueError("atom_map must be a positive integer")
        return tuple.__new__(cls, (chain_id, residue, atom_map))

    @property
    def chain_id(self) -> str:
        return self[0]

    @property
    def residue(self) -> int:
        return self[1]

    @property
    def atom_name(self) -> str | None:
        return self[2] if isinstance(self[2], str) else None

    @property
    def atom_map(self) -> int | None:
        return self[2] if isinstance(self[2], int) else None

    def document(self) -> dict[str, str | int]:
        key = "atom_name" if self.atom_name is not None else "atom_map"
        return {"chain_id": self.chain_id, "residue": self.residue, key: self[2]}

    def __getnewargs_ex__(self) -> tuple[tuple[()], dict[str, str | int]]:
        return (), self.document()


def atom_ref(ref: AtomTuple) -> AtomRef:
    if isinstance(ref, AtomRef):
        return ref
    chain, residue, atom = ref
    if isinstance(atom, str):
        return AtomRef(chain, residue, atom_name=atom)
    return AtomRef(chain, residue, atom_map=atom)


@dataclass(frozen=True, slots=True, init=False)
class Bond:
    """A covalent bond with 1-based residues. Accepts AtomRef or (chain, residue, name or map)."""

    atom1: AtomRef
    atom2: AtomRef

    def __init__(self, atom1: AtomTuple, atom2: AtomTuple) -> None:
        object.__setattr__(self, "atom1", atom_ref(atom1))
        object.__setattr__(self, "atom2", atom_ref(atom2))


@dataclass(frozen=True, slots=True)
class InputCapabilities:
    """Inputs a port can prepare, checked before structure or model resources are loaded."""

    molecule_types: frozenset[str] = frozenset(("protein", "dna", "rna", "ligand"))
    smiles: bool = False
    templates: bool = False
    conditioning: bool = False
    cyclic: bool = False
    modifications: bool = True
    bonds: bool = True
    chain_breaks: bool = False
    rna_msa: bool = False

    def validate(
        self,
        sequences: Sequence[object],
        *,
        bonds: Sequence[object] = (),
        templates: Sequence[object] = (),
        conditioning: object = None,
    ) -> None:
        if not sequences:
            raise ValueError("a job needs at least one sequence")
        for entry in sequences:
            kind = getattr(entry, "mol_type", getattr(entry, "entity_type", None))
            if kind not in self.molecule_types:
                raise ValueError(f"molecule type {kind!r} is not supported; supported: {sorted(self.molecule_types)}")
            for feature in ("smiles", "templates"):
                if getattr(entry, feature, None) and not getattr(self, feature):
                    raise ValueError(f"{feature.upper() if feature == 'smiles' else feature} inputs are not supported")
            if getattr(entry, "cyclic", False) and not self.cyclic:
                raise ValueError("cyclic polymers are not supported")
            if getattr(entry, "modifications", ()) and not self.modifications:
                raise ValueError("residue modifications are not supported")
            if (
                kind == "protein"
                and isinstance(seq := getattr(entry, "sequence", None), str)
                and (":" in seq or "|" in seq)
                and not self.chain_breaks
            ):
                raise ValueError("chain breaks (':'/'|') are not supported; pass separate Protein entries")
            if (
                kind == "rna"
                and isinstance(msa := getattr(entry, "unpaired_msa", None), str)
                and bool(msa.strip())
                and not self.rna_msa
            ):
                raise ValueError("RNA MSA inputs are not supported")
        if bonds and not self.bonds:
            raise ValueError("covalent bonds are not supported")
        if templates and not self.templates:
            raise ValueError("templates are not supported")
        if conditioning is not None and not self.conditioning:
            raise ValueError("conditioning is not supported")
