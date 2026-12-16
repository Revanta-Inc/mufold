import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

from mufold.ccd import Component

if TYPE_CHECKING:
    import httpx

    from mufold.sequences import ResiduesLike
from mufold.requests import (
    AtomName,
    AtomRef,
    Bond,
    ComponentRef,
    Entity,
    Modification,
    NamedBond,
    collect_components,
    expand_chain_ids,
    polymer_modifications,
)
from mufold.templates import Template, place_residues

__all__ = [
    "DNA",
    "RNA",
    "Assembly",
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
_MAPPED_ATOM = re.compile(r"\[([^\]:]*):\d+\]")
_PLAIN_ATOM = re.compile(r"\[(Br|Cl|[BCNOPSFIbcnops])(?:H\d?)?\]")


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

    @classmethod
    def from_uniprot(
        cls,
        accession: str,
        *,
        residues: "ResiduesLike | None" = None,
        client: "httpx.Client | None" = None,
        **kwargs: Any,
    ) -> Self:
        """Build a `Protein` from a canonical UniProt sequence with optional 1-based slicing."""
        from mufold.sequences import fetch_uniprot

        return cls(fetch_uniprot(accession, residues=residues, client=client), **kwargs)

    @classmethod
    def from_pdb(
        cls,
        pdb_id: str,
        chain: str | None = None,
        *,
        residues: "ResiduesLike | None" = None,
        client: "httpx.Client | None" = None,
        **kwargs: Any,
    ) -> Self:
        """Build a `Protein` from a canonical RCSB PDB chain sequence with optional 1-based slicing."""
        from mufold.sequences import fetch_pdb

        if chain is not None and "," in chain:
            raise ValueError("Protein.from_pdb expects a single chain; use Job.from_pdb for multiple chains")
        seqs = fetch_pdb(pdb_id, chains=None if chain is None else (chain,), residues=residues, client=client)
        if len(seqs) != 1:
            chains = ", ".join(seqs)
            raise ValueError(f"PDB {pdb_id.strip().upper()!r} has multiple protein chains ({chains}); pass chain=...")
        return cls(next(iter(seqs.values())), **kwargs)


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


def _without_atom_maps(smiles: str) -> tuple[str, dict[int, int]]:
    """`smiles` as written without its atom map numbers, and the index of the atom each number marks.

    A marked atom loses its brackets where the plain symbol means the same atom, so ``[CH2:1]=C`` becomes ``C=C``
    and prepares exactly like it.
    """
    if not _MAPPED_ATOM.search(smiles):
        return smiles, {}
    from rdkit import Chem, rdBase

    blocker = rdBase.BlockLogs()  # noqa: F841
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"could not parse SMILES {smiles!r}")
    atom_maps: dict[int, int] = {}
    for atom in mol.GetAtoms():
        if number := atom.GetAtomMapNum():
            if number in atom_maps:
                raise ValueError(f"atom map {number} marks more than one atom in SMILES {smiles!r}")
            atom_maps[number] = atom.GetIdx()
            atom.SetAtomMapNum(0)
    expected = Chem.MolToSmiles(mol)

    def same(candidate: str) -> bool:
        parsed = Chem.MolFromSmiles(candidate)
        return parsed is not None and Chem.MolToSmiles(parsed) == expected

    # Text and marked atoms alternate, the atoms at odd indices.
    parts = _MAPPED_ATOM.split(smiles)
    parts[1::2] = [f"[{atom}]" for atom in parts[1::2]]
    for i in range(1, len(parts), 2):
        plain = _PLAIN_ATOM.fullmatch(parts[i])
        if plain is not None and same("".join([*parts[:i], plain.group(1), *parts[i + 1 :]])):
            parts[i] = plain.group(1)
    return "".join(parts), atom_maps


@dataclass(frozen=True, slots=True)
class Ligand(Entity):
    ccd: ComponentRef | Sequence[ComponentRef] | None = None
    smiles: str | None = field(default=None, kw_only=True)
    seed: int = field(default=0, kw_only=True)
    branched: bool = field(default=False, kw_only=True)
    atom_maps: Mapping[int, int] = field(init=False, default_factory=dict, repr=False, compare=False)
    """The SMILES atom map numbers, which `smiles` drops, and the index of the atom each one marks."""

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
        else:
            smiles, atom_maps = _without_atom_maps(self.smiles)
            object.__setattr__(self, "smiles", smiles)
            object.__setattr__(self, "atom_maps", atom_maps)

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


@dataclass(frozen=True, slots=True, init=False)
class Assembly:
    """Components and covalent bonds shared across the folding ports."""

    name: str
    components: Sequence[Entry]
    bonds: Sequence[Bond]

    def __init__(
        self,
        name: str = "assembly",
        components: Sequence[Entry] = (),
        bonds: Sequence[Bond] = (),
        *,
        sequences: Sequence[Entry] | None = None,
    ) -> None:
        if sequences is not None and components:
            raise ValueError("supply either components or sequences")
        sequences = tuple(components if sequences is None else sequences)
        bonds = tuple(bonds)
        if not sequences:
            raise ValueError("a job needs at least one sequence")
        for entry in sequences:
            if not isinstance(entry, (Protein, DNA, RNA, Ligand)):
                raise TypeError(f"job sequences must be Protein, DNA, RNA, or Ligand, not {type(entry).__name__}")
        for bond in bonds:
            if not isinstance(bond, Bond):
                raise TypeError(f"job bonds must be Bond objects, not {type(bond).__name__}")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "components", sequences)
        object.__setattr__(self, "bonds", bonds)
        collect_components(sequences)
        assigned = expand_chain_ids((entry.ids, entry.copy_count) for entry in sequences)
        breaking = any(has_chain_break(entry) for entry in sequences)
        if breaking and bonds:
            raise ValueError(
                "Covalent bonds are not supported when using chainbreaks. "
                "Chains must be separated into multiple Protein entries."
            )
        if not breaking and bonds:
            entries = {cid: entry for entry, ids in zip(sequences, assigned, strict=True) for cid in ids}
            for bond in bonds:
                for chain_id, residue, atom in (bond.atom1, bond.atom2):
                    entry = entries.get(chain_id)
                    if entry is None:
                        raise ValueError(f"bond names unknown chain {chain_id!r}")
                    if isinstance(atom, str):
                        continue
                    if not isinstance(entry, Ligand) or entry.smiles is None:
                        raise ValueError(f"atom map {atom} addresses chain {chain_id!r}, which is not a SMILES ligand")
                    if atom not in entry.atom_maps:
                        raise ValueError(f"no atom of the SMILES of chain {chain_id!r} has atom map {atom}")
                    if residue != 1:
                        raise ValueError(
                            f"atom map {atom} of chain {chain_id!r} needs residue 1, the SMILES ligand's only one"
                        )

    @property
    def sequences(self) -> Sequence[Entry]:
        """Legacy spelling for components."""
        return self.components

    def named_bonds(self, atom_names: Mapping[str, Sequence[str | None]]) -> tuple[NamedBond, ...]:
        """The bonds with each atom map replaced by the atom's name, where `atom_names` lists the atom names of each
        SMILES ligand chain in SMILES atom order, as a port names them, None for an atom the port drops."""
        ligands = {
            cid: entry
            for entry, ids in zip(self.components, resolved_chain_ids(self), strict=True)
            for cid in ids
            if isinstance(entry, Ligand)
        }

        def named(ref: AtomRef) -> AtomName:
            chain_id, residue, atom = ref
            if isinstance(atom, str):
                return chain_id, residue, atom
            if chain_id not in atom_names:
                raise ValueError(f"this model cannot address chain {chain_id!r} by atom map")
            name = atom_names[chain_id][ligands[chain_id].atom_maps[atom]]
            if name is None:
                raise ValueError(f"this model drops the atom that atom map {atom} marks in chain {chain_id!r}")
            return chain_id, residue, name

        return tuple((named(bond.atom1), named(bond.atom2)) for bond in self.bonds)

    @classmethod
    def from_pdb(
        cls,
        pdb_id: str,
        *,
        chains: str | Sequence[str] | None = None,
        residues: "ResiduesLike | None" = None,
        name: str | None = None,
        client: "httpx.Client | None" = None,
    ) -> Self:
        """Build an `Assembly` from canonical protein chains in an RCSB PDB entry."""
        from mufold.sequences import fetch_pdb

        seqs = fetch_pdb(pdb_id, chains=chains, residues=residues, client=client)
        return cls(
            name=pdb_id.strip().upper() if name is None else name,
            components=tuple(Protein(seq, ids=cid) for cid, seq in seqs.items()),
        )


Job = Assembly  # Preserve Job(name, sequences, bonds) and isinstance checks.


def resolved_chain_ids(job: Assembly) -> list[tuple[str, ...]]:
    """Expand explicit and automatic chain IDs for every entry of `job`, in entry order."""
    return expand_chain_ids((entry.ids, entry.copy_count) for entry in job.components)
