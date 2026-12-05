from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar, Literal

from mufold.ccd import Component
from mufold.requests import (
    AtomRef,
    Bond,
    ComponentRef,
    Entity,
    Modification,
    collect_components,
    expand_chain_ids,
    polymer_modifications,
)
from mufold.templates import Template, place_residues

__all__ = [
    "DNA",
    "RNA",
    "AtomRef",
    "Bond",
    "ComponentRef",
    "Entry",
    "Job",
    "Ligand",
    "Modification",
    "MolType",
    "Polymer",
    "Protein",
    "Template",
    "has_chain_break",
    "resolved_chain_ids",
]

type MolType = Literal["protein", "dna", "rna", "ligand"]
_CCD_PREFIX = "CCD_"


@dataclass(frozen=True, slots=True)
class Polymer(Entity):
    """A polymer entity: uppercase one-letter ``sequence``, optional chain IDs/copies, modifications, and ``cyclic``."""

    sequence: str
    modifications: Sequence[Modification] = field(default=(), kw_only=True)
    cyclic: bool = field(default=False, kw_only=True)

    mol_type: ClassVar[MolType] = "protein"

    def __post_init__(self) -> None:
        super(Polymer, self).__post_init__()  # slots=True rebuilds the class, which breaks zero-arg super()
        if not isinstance(self.sequence, str):
            raise TypeError(f"polymer sequence must be a string, not {type(self.sequence).__name__}")
        object.__setattr__(self, "modifications", polymer_modifications(self.sequence, self.modifications))
        if self.cyclic:
            if ":" in self.sequence or "|" in self.sequence:
                raise ValueError("cyclic polymers cannot use chain breaks (':'/'|'); pass separate Protein entries")
            if len(self.sequence) < 3:
                raise ValueError(f"cyclic polymer must have at least 3 residues, got {len(self.sequence)}")

    @property
    def entity_type(self) -> str:
        return self.mol_type

    def has_msa(self) -> bool:
        """Whether any alignment was supplied, including an explicit empty alignment."""
        return False


@dataclass(frozen=True, slots=True)
class Protein(Polymer):
    unpaired_msa: str | None = field(default=None, kw_only=True)
    paired_msa: str | None = field(default=None, kw_only=True)
    templates: Sequence[Template] = field(default=(), kw_only=True)

    mol_type: ClassVar[MolType] = "protein"

    def __post_init__(self) -> None:
        super(Protein, self).__post_init__()
        for field_name in ("unpaired_msa", "paired_msa"):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"Protein.{field_name} must be A3M text (str) or None, not {type(value).__name__}")
        templates = tuple(self.templates)
        for template in templates:
            if not isinstance(template, Template):
                raise TypeError(f"templates must be Template objects, not {type(template).__name__}")
            place_residues(template.atoms, template.chain_id, len(self.sequence), residue_map=template.residue_map)
        object.__setattr__(self, "templates", templates)

    def has_msa(self) -> bool:
        return self.unpaired_msa is not None or self.paired_msa is not None


@dataclass(frozen=True, slots=True)
class DNA(Polymer):
    mol_type: ClassVar[MolType] = "dna"


@dataclass(frozen=True, slots=True)
class RNA(Polymer):
    unpaired_msa: str | None = field(default=None, kw_only=True)

    mol_type: ClassVar[MolType] = "rna"

    def __post_init__(self) -> None:
        super(RNA, self).__post_init__()
        if self.unpaired_msa is not None and not isinstance(self.unpaired_msa, str):
            raise TypeError(f"RNA.unpaired_msa must be A3M text (str) or None, not {type(self.unpaired_msa).__name__}")

    def has_msa(self) -> bool:
        return self.unpaired_msa is not None


def _normalize_ccd_code(value: str, raw: object) -> str:
    code = value.removeprefix(_CCD_PREFIX)
    if not code or not code.isalnum():
        raise ValueError(
            f"invalid ligand CCD code {raw!r} (expected alphanumeric CCD code such as 'ATP'; pass SMILES via smiles=)"
        )
    return code


def _expand_ccd_string(value: str, raw: object) -> tuple[str, ...]:
    if value.startswith(_CCD_PREFIX):
        tokens = value.removeprefix(_CCD_PREFIX).split("_")
        return tuple(_normalize_ccd_code(tok, raw) for tok in tokens)
    return (_normalize_ccd_code(value, raw),)


@dataclass(frozen=True, slots=True)
class Ligand(Entity):
    ccd: ComponentRef | Sequence[ComponentRef] | None = None
    smiles: str | None = field(default=None, kw_only=True)
    seed: int = field(default=0, kw_only=True)
    branched: bool = field(default=False, kw_only=True)

    mol_type: ClassVar[MolType] = "ligand"

    def __post_init__(self) -> None:
        super(Ligand, self).__post_init__()
        if self.branched and self.smiles is not None:
            raise ValueError("branched ligands require CCD codes or Components, not SMILES")
        if (self.ccd is None) == (self.smiles is None):
            raise ValueError("a ligand needs exactly one of a CCD code and a SMILES string")
        if self.ccd is not None:
            if isinstance(self.ccd, Component):
                parts: tuple[ComponentRef, ...] = (self.ccd,)
            elif isinstance(self.ccd, str):
                parts = _expand_ccd_string(self.ccd, self.ccd)
            else:
                normalized: list[ComponentRef] = []
                for item in self.ccd:
                    if isinstance(item, Component):
                        normalized.append(item)
                    elif isinstance(item, str):
                        normalized.extend(_expand_ccd_string(item, self.ccd))
                    else:
                        raise ValueError(f"invalid ligand CCD code {self.ccd!r}")
                if not normalized:
                    raise ValueError(f"invalid ligand CCD code {self.ccd!r}")
                parts = tuple(normalized)
            object.__setattr__(self, "ccd", parts)
        elif not isinstance(self.smiles, str) or not self.smiles.strip():
            raise ValueError("ligand SMILES must be non-empty")

    @property
    def entity_type(self) -> str:
        return "branched" if self.branched else self.mol_type

    @property
    def ccd_parts(self) -> tuple[ComponentRef, ...]:
        """The CCD codes or custom components, in order (empty for a SMILES ligand)."""
        return self.ccd if isinstance(self.ccd, tuple) else ()

    @property
    def ccd_codes(self) -> tuple[str, ...]:
        """The CCD residue codes, in order (empty for a SMILES ligand)."""
        return tuple(part.code if isinstance(part, Component) else part for part in self.ccd_parts)

    @property
    def residues(self) -> tuple[str, ...]:
        return self.ccd_codes

    @property
    def custom_components(self) -> tuple[Component, ...]:
        return tuple(part for part in self.ccd_parts if isinstance(part, Component))


type Entry = Protein | DNA | RNA | Ligand


def has_chain_break(entry: Entry) -> bool:
    return isinstance(entry, Protein) and (":" in entry.sequence or "|" in entry.sequence)


@dataclass(frozen=True, slots=True)
class Job:
    """One in-memory prediction request, shared across every folding port."""

    name: str
    sequences: Sequence[Entry]
    bonds: Sequence[Bond] = ()

    def __post_init__(self) -> None:
        sequences = tuple(self.sequences)
        bonds = tuple(self.bonds)
        if not sequences:
            raise ValueError("a job needs at least one sequence")
        for entry in sequences:
            if not isinstance(entry, (Protein, DNA, RNA, Ligand)):
                raise TypeError(f"job sequences must be Protein, DNA, RNA, or Ligand, not {type(entry).__name__}")
        for bond in bonds:
            if not isinstance(bond, Bond):
                raise TypeError(f"job bonds must be Bond objects, not {type(bond).__name__}")
        object.__setattr__(self, "sequences", sequences)
        object.__setattr__(self, "bonds", bonds)
        collect_components(sequences)
        assigned = expand_chain_ids((entry.chain_ids, entry.copy_count) for entry in sequences)
        breaking = any(has_chain_break(entry) for entry in sequences)
        if breaking and bonds:
            raise ValueError(
                "Covalent bonds are not supported when using chainbreaks. "
                "Chains must be separated into multiple Protein entries."
            )
        if not breaking and bonds:
            seen = {cid for ids in assigned for cid in ids}
            for bond in bonds:
                for chain_id, _, _ in (bond.atom1, bond.atom2):
                    if chain_id not in seen:
                        raise ValueError(f"bond names unknown chain {chain_id!r}")


def resolved_chain_ids(job: Job) -> list[tuple[str, ...]]:
    """Expand explicit and automatic chain IDs for every entry of `job`, in entry order."""
    return expand_chain_ids((entry.chain_ids, entry.copy_count) for entry in job.sequences)
