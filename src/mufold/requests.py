from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import count, product
from string import ascii_lowercase, ascii_uppercase
from typing import overload

from mufold.alphabet import AMINO_ACIDS_WITH_X
from mufold.ccd import Component
from mufold.msa import parse_fasta

type ComponentRef = str | Component


@overload
def chain_ids(value: str | Sequence[str]) -> tuple[str, ...]: ...


@overload
def chain_ids(value: None) -> None: ...


def chain_ids(value: str | Sequence[str] | None) -> tuple[str, ...] | None:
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


@dataclass(frozen=True, slots=True, kw_only=True)
class Entity:
    """Optional chain IDs and copy counts, shared by ports that name chains automatically."""

    ids: str | Sequence[str] | None = None
    copies: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "ids", chain_ids(self.ids))
        if self.copies is not None and (
            not isinstance(self.copies, int) or isinstance(self.copies, bool) or self.copies < 1
        ):
            raise ValueError("copies must be a positive integer")
        if self.ids is not None and self.copies is not None and len(self.ids) != self.copies:
            raise ValueError(f"entity lists {len(self.ids)} ids for copies={self.copies}")

    @property
    def chain_ids(self) -> tuple[str, ...] | None:
        return chain_ids(self.ids)

    @property
    def copy_count(self) -> int:
        return self.copies if self.copies is not None else len(self.ids) if self.ids is not None else 1


@dataclass(frozen=True, slots=True)
class Modification:
    """Replace a 1-based polymer position with a CCD code or in-memory :class:`~mufold.ccd.Component`."""

    position: int
    ccd: ComponentRef

    def __post_init__(self) -> None:
        if not isinstance(self.position, int) or isinstance(self.position, bool) or self.position < 1:
            raise ValueError("a modification needs a positive position and a CCD code")
        if isinstance(self.ccd, Component):
            return
        if not isinstance(self.ccd, str):
            raise ValueError("a modification needs a positive position and a CCD code")
        code = self.ccd.removeprefix("CCD_")
        if not code:
            raise ValueError("a modification needs a positive position and a CCD code")
        object.__setattr__(self, "ccd", code)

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
            raise ValueError(
                f"conflicting custom components share CCD code {comp.code!r}; assign distinct codes"
            )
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
type AtomRef = tuple[str, int, str | int]
type NamedBond = tuple[AtomName, AtomName]


def atom_ref(ref: AtomRef) -> AtomRef:
    """Validate a chain ID, 1-based residue number, and atom: a CCD atom name, or the atom map number that marks
    an atom in a SMILES ligand, such as 1 for ``[CH2:1]``."""
    chain, residue, atom = ref
    if not (
        isinstance(chain, str)
        and chain
        and isinstance(residue, int)
        and not isinstance(residue, bool)
        and residue >= 1
        and (
            (isinstance(atom, str) and bool(atom))
            or (isinstance(atom, int) and not isinstance(atom, bool) and atom >= 1)
        )
    ):
        raise ValueError(f"bond atoms are (chain id, 1-based residue, atom name or atom map), got {ref!r}")
    return chain, residue, atom


@dataclass(frozen=True, slots=True)
class Bond:
    """A covalent bond between two atoms, each named or, in a SMILES ligand, marked by an atom map, with 1-based
    residue numbers within each chain."""

    atom1: AtomRef
    atom2: AtomRef

    def __post_init__(self) -> None:
        object.__setattr__(self, "atom1", atom_ref(self.atom1))
        object.__setattr__(self, "atom2", atom_ref(self.atom2))


_WILDCARDS = {"protein": frozenset("XBJOUZ:|"), "rna": frozenset("XNI")}
_INSERTIONS = str.maketrans("", "", ascii_lowercase + ".")


def check_msa_rows(sequence: str, rows: Sequence[str], mol_type: str = "protein") -> None:
    """Aligned rows must span the sequence, and the first must spell it. Unknown letters match anything."""
    for i, row in enumerate(rows, start=1):
        if len(row) != len(sequence):
            raise ValueError(f"MSA row {i} has {len(row)} columns but the sequence has {len(sequence)} residues")
    wildcards = _WILDCARDS[mol_type]
    pairs = enumerate(zip(sequence, rows[0], strict=True), start=1)
    differs = [(i, a, b) for i, (a, b) in pairs if a != b and wildcards.isdisjoint((a, b))]
    if differs:
        position, expected, found = differs[0]
        raise ValueError(
            f"the MSA's first row must be the chain's own sequence, but {len(differs)} of {len(sequence)} positions "
            f"differ (position {position}: {found!r} in the MSA, {expected!r} in the sequence)"
        )


def _check_a3m(sequence: str, a3m: str, mol_type: str) -> None:
    rows = [row.translate(_INSERTIONS) for row in parse_fasta(a3m)[0]]
    if not rows:
        raise ValueError("the MSA has no A3M records; pass the file's text, not its path")
    if mol_type == "rna":
        rows[0] = rows[0].replace("T", "U")
    check_msa_rows(sequence, rows, mol_type)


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
    msa: bool = True
    rna_msa: bool = False
    dna_letters: str = "ACGTN"
    rna_letters: str = "ACGUN"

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
            if isinstance(sequence := getattr(entry, "sequence", None), str):
                self._check_letters(sequence, kind)
                for name in ("unpaired_msa", "paired_msa"):
                    if (a3m := getattr(entry, name, None) or "").strip():
                        if not (self.rna_msa if kind == "rna" else self.msa):
                            raise ValueError(f"{'RNA ' if kind == 'rna' else ''}MSA inputs are not supported")
                        _check_a3m(sequence, a3m, kind)
        if bonds and not self.bonds:
            raise ValueError("covalent bonds are not supported")
        if templates and not self.templates:
            raise ValueError("templates are not supported")
        if conditioning is not None and not self.conditioning:
            raise ValueError("conditioning is not supported")

    def _check_letters(self, sequence: str, kind: str) -> None:
        letters = {"protein": AMINO_ACIDS_WITH_X, "dna": self.dna_letters, "rna": self.rna_letters}[kind]
        unknown = set(sequence) - set(letters)
        if kind == "protein" and unknown & set(":|"):
            if not self.chain_breaks:
                raise ValueError("chain breaks (':'/'|') are not supported; pass separate Protein entries")
            unknown -= set(":|")
        if unknown:
            raise ValueError(
                f"{kind} sequence has unsupported letters {''.join(sorted(unknown))!r}: use uppercase codes, "
                f"with {'X' if kind == 'protein' else 'N'} or a Modification for other residues"
            )
