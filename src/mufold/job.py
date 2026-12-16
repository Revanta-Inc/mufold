import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, Unpack

from mufold.ccd import Component

if TYPE_CHECKING:
    import httpx

    from mufold.sequences import ResiduesLike
from mufold.requests import (
    AtomName,
    AtomRef,
    Bond,
    ChainOptions,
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
    "MSA",
    "RNA",
    "Assembly",
    "AssemblyComponent",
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


class _PolymerOptions(ChainOptions, total=False):
    modifications: Sequence[Modification]
    cyclic: bool


@dataclass(frozen=True, slots=True, init=False)
class Polymer(Entity):
    """A polymer with a one-letter sequence, optional modifications and chain assignments."""

    sequence: str
    modifications: tuple[Modification, ...]
    cyclic: bool

    mol_type: ClassVar[MolType] = "protein"

    def __init__(
        self,
        sequence: str,
        *,
        modifications: Sequence[Modification] = (),
        cyclic: bool = False,
        **chains: Unpack[ChainOptions],
    ) -> None:
        super(Polymer, self).__init__(**chains)
        if not isinstance(sequence, str):
            raise TypeError(f"polymer sequence must be a string, not {type(sequence).__name__}")
        object.__setattr__(self, "sequence", sequence)
        object.__setattr__(self, "modifications", polymer_modifications(sequence, modifications))
        object.__setattr__(self, "cyclic", cyclic)
        if self.cyclic:
            if ":" in self.sequence or "|" in self.sequence:
                raise ValueError("cyclic polymers cannot use chain breaks (':'/'|'); pass separate Protein entries")
            if len(self.sequence) < 3:
                raise ValueError(f"cyclic polymer must have at least 3 residues, got {len(self.sequence)}")

    @property
    def kind(self) -> MolType:
        return self.mol_type

    @property
    def entity_type(self) -> str:
        return self.mol_type

    def has_msa(self) -> bool:
        """Whether any alignment was supplied, including an explicit empty alignment."""
        return False


@dataclass(frozen=True, slots=True)
class MSA:
    """In-memory A3M alignments. Portable documents refer to files instead."""

    unpaired: str | None = None
    paired: str | None = None

    def __post_init__(self) -> None:
        if self.unpaired is None and self.paired is None:
            raise ValueError("supply an unpaired or paired MSA")
        if any(x is not None and not isinstance(x, str) for x in (self.unpaired, self.paired)):
            raise TypeError("MSA must contain A3M text")


def _normalize_msa(msa: MSA | None, unpaired: str | None, paired: str | None = None) -> MSA | None:
    if msa is not None and not isinstance(msa, MSA):
        raise TypeError("msa must be an MSA")
    if unpaired is None and paired is None:
        return msa
    if msa is not None:
        raise ValueError("conflicting msa and unpaired_msa/paired_msa")
    return MSA(unpaired, paired)


@dataclass(frozen=True, slots=True, init=False)
class Protein(Polymer):
    msa: MSA | None
    soft_sequence: Mapping[str, Any] | None
    templates: tuple[Template, ...]

    def __init__(
        self,
        sequence: str,
        *,
        msa: MSA | None = None,
        templates: Sequence[Template] = (),
        soft_sequence: Mapping[str, Any] | None = None,
        unpaired_msa: str | None = None,
        paired_msa: str | None = None,
        **options: Unpack[_PolymerOptions],
    ) -> None:
        super(Protein, self).__init__(sequence, **options)
        object.__setattr__(self, "msa", _normalize_msa(msa, unpaired_msa, paired_msa))
        object.__setattr__(self, "soft_sequence", soft_sequence)
        templates = tuple(templates)
        for template in templates:
            if not isinstance(template, Template):
                raise TypeError(f"templates must be Template objects, not {type(template).__name__}")
            place_residues(template.atoms, template.chain_id, len(self.sequence), residue_map=template.residue_map)
        object.__setattr__(self, "templates", templates)

    @property
    def unpaired_msa(self) -> str | None:
        return self.msa.unpaired if self.msa else None

    @property
    def paired_msa(self) -> str | None:
        return self.msa.paired if self.msa else None

    def has_msa(self) -> bool:
        return self.msa is not None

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
            raise ValueError("Protein.from_pdb expects a single chain; use Assembly.from_pdb for multiple chains")
        seqs = fetch_pdb(pdb_id, chains=None if chain is None else (chain,), residues=residues, client=client)
        if len(seqs) != 1:
            chains = ", ".join(seqs)
            raise ValueError(f"PDB {pdb_id.strip().upper()!r} has multiple protein chains ({chains}); pass chain=...")
        return cls(next(iter(seqs.values())), **kwargs)


@dataclass(frozen=True, slots=True, init=False)
class DNA(Polymer):
    mol_type: ClassVar[MolType] = "dna"


@dataclass(frozen=True, slots=True, init=False)
class RNA(Polymer):
    msa: MSA | None
    mol_type: ClassVar[MolType] = "rna"

    def __init__(
        self,
        sequence: str,
        *,
        msa: MSA | None = None,
        unpaired_msa: str | None = None,
        **options: Unpack[_PolymerOptions],
    ) -> None:
        super(RNA, self).__init__(sequence, **options)
        msa = _normalize_msa(msa, unpaired_msa)
        if msa is not None and msa.paired is not None:
            raise ValueError("RNA supports only an unpaired MSA")
        object.__setattr__(self, "msa", msa)

    @property
    def unpaired_msa(self) -> str | None:
        return self.msa.unpaired if self.msa else None

    def has_msa(self) -> bool:
        return self.msa is not None


def _normalize_ccd_code(value: str, raw: object) -> str:
    code = value.removeprefix(_CCD_PREFIX)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,15}", code):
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


@dataclass(frozen=True, slots=True, init=False)
class Ligand(Entity):
    ccd: tuple[ComponentRef, ...] | None = field(init=False)
    smiles: str | None = field(init=False)
    seed: int
    branched: bool
    input_smiles: str | None = field(repr=False)
    ccd_parts: tuple[ComponentRef, ...] = field(repr=False)
    atom_maps: Mapping[int, int] = field(init=False, repr=False, compare=False)

    mol_type: ClassVar[MolType] = "ligand"

    def __init__(
        self,
        ccd: ComponentRef | Sequence[ComponentRef] | None = None,
        *,
        ccd_codes: Sequence[ComponentRef] | None = None,
        smiles: str | None = None,
        chain_ids: str | Sequence[str] | None = None,
        copies: int | None = None,
        seed: int = 0,
        branched: bool = False,
        ids: str | Sequence[str] | None = None,
        input_smiles: str | None = None,
        ccd_parts: Sequence[ComponentRef] = (),
    ) -> None:
        super(Ligand, self).__init__(chain_ids=chain_ids, ids=ids, copies=copies)
        if smiles is None:
            smiles = input_smiles
        if ccd is None and ccd_codes is None and ccd_parts:
            ccd_codes = ccd_parts
        if sum(x is not None for x in (ccd, ccd_codes, smiles)) != 1:
            raise ValueError("a ligand needs exactly one of ccd_codes and smiles")
        parts: list[ComponentRef] = []
        if ccd is not None:
            # Only the legacy spelling interprets CCD_NAG_BMA as two codes.
            for part in (ccd,) if isinstance(ccd, (str, Component)) else ccd:
                if isinstance(part, Component):
                    parts.append(part)
                elif isinstance(part, str):
                    parts.extend(_expand_ccd_string(part, ccd))
                else:
                    raise ValueError(f"invalid ligand CCD code {part!r}")
        elif ccd_codes is not None:
            if isinstance(ccd_codes, str):
                raise TypeError("ccd_codes must be a sequence of codes")
            for part in ccd_codes:
                if not isinstance(part, Component) and (
                    not isinstance(part, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,15}", part)
                ):
                    raise ValueError(f"invalid ligand CCD code {part!r}")
                parts.append(part)
        if branched and smiles is not None:
            raise ValueError("branched ligands require CCD codes or Components, not SMILES")
        if branched and len(parts) < 2:
            raise ValueError("branched ligands require at least two ccd_codes")
        if smiles is None and not parts:
            raise ValueError("invalid ligand CCD codes")
        if smiles is not None and (not isinstance(smiles, str) or not smiles.strip()):
            raise ValueError("ligand SMILES must be non-empty")
        plain, maps = _without_atom_maps(smiles) if smiles is not None else (None, {})
        object.__setattr__(self, "ccd_parts", tuple(parts))
        object.__setattr__(self, "ccd", tuple(parts) or None)
        object.__setattr__(self, "input_smiles", smiles)
        object.__setattr__(self, "smiles", plain)
        object.__setattr__(self, "atom_maps", maps)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "branched", branched)

    @property
    def kind(self) -> MolType:
        return self.mol_type

    @property
    def entity_type(self) -> str:
        return "branched" if self.branched else self.mol_type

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


type AssemblyComponent = Protein | DNA | RNA | Ligand
type Entry = AssemblyComponent


def has_chain_break(entry: Entry) -> bool:
    return isinstance(entry, Protein) and (":" in entry.sequence or "|" in entry.sequence)


@dataclass(frozen=True, slots=True)
class Assembly:
    """Components and covalent bonds shared by predictions and trajectories."""

    components: Sequence[AssemblyComponent]
    bonds: Sequence[Bond] = ()
    custom_components: Sequence[Component] = ()
    name: str = field(default="assembly", kw_only=True, compare=False)

    @property
    def sequences(self) -> Sequence[AssemblyComponent]:
        """Compatibility spelling for components."""
        return self.components

    def __post_init__(self) -> None:
        sequences = tuple(self.components)
        bonds = tuple(self.bonds)
        if not sequences:
            raise ValueError("a job needs at least one sequence")
        for entry in sequences:
            if not isinstance(entry, (Protein, DNA, RNA, Ligand)):
                raise TypeError(f"job sequences must be Protein, DNA, RNA, or Ligand, not {type(entry).__name__}")
        for bond in bonds:
            if not isinstance(bond, Bond):
                raise TypeError(f"job bonds must be Bond objects, not {type(bond).__name__}")
        custom = collect_components(sequences)
        if self.custom_components:
            supplied = {c.code: c for c in self.custom_components}
            if len(supplied) != len(self.custom_components):
                raise ValueError("duplicate custom component code")
            for code, component in supplied.items():
                if code in custom and custom[code] != component:
                    raise ValueError(f"conflicting custom components share CCD code {code!r}")
            custom.update(supplied)
            sequences = tuple(_apply_custom(entry, custom) for entry in sequences)
            if unused := custom.keys() - collect_components(sequences).keys():
                raise ValueError(f"unused custom components: {sorted(unused)}")
        object.__setattr__(self, "components", sequences)
        object.__setattr__(self, "custom_components", tuple(custom.values()))
        object.__setattr__(self, "bonds", bonds)
        assigned = expand_chain_ids((entry.chain_ids, entry.copy_count) for entry in sequences)
        breaking = any(has_chain_break(entry) for entry in sequences)
        if breaking and bonds:
            raise ValueError(
                "Covalent bonds are not supported when using chainbreaks. "
                "Chains must be separated into multiple Protein entries."
            )
        if not breaking and bonds:
            entries = {cid: entry for entry, ids in zip(sequences, assigned, strict=True) for cid in ids}
            seen: set[frozenset[AtomRef]] = set()
            for bond in bonds:
                key = frozenset((bond.atom1, bond.atom2))
                if len(key) == 1:
                    raise ValueError("bond cannot link an atom to itself")
                if key in seen:
                    raise ValueError("duplicate covalent bond")
                seen.add(key)
                for chain_id, residue, atom in (bond.atom1, bond.atom2):
                    entry = entries.get(chain_id)
                    if entry is None:
                        raise ValueError(f"bond names unknown chain {chain_id!r}")
                    if isinstance(atom, str):
                        length = (len(entry.ccd_codes) or 1) if isinstance(entry, Ligand) else len(entry.sequence)
                        if residue > length:
                            raise ValueError(f"bond residue {residue} exceeds chain {chain_id!r} length {length}")
                        continue
                    if not isinstance(entry, Ligand) or entry.smiles is None:
                        raise ValueError(f"atom map {atom} addresses chain {chain_id!r}, which is not a SMILES ligand")
                    if atom not in entry.atom_maps:
                        raise ValueError(f"no atom of the SMILES of chain {chain_id!r} has atom map {atom}")
                    if residue != 1:
                        raise ValueError(
                            f"atom map {atom} of chain {chain_id!r} needs residue 1, the SMILES ligand's only one"
                        )

    def document(self, *, file_ref: Callable[[str | Template | Component], str] | None = None) -> dict[str, Any]:
        """Serialize an assembly. file_ref supplies references for A3M text, templates and custom CCDs."""

        def ref(value: str | Template | Component) -> str:
            if file_ref is None:
                raise ValueError(
                    "pass file_ref to Assembly.document() for in-memory MSAs, templates or custom components"
                )
            return file_ref(value)

        components = []
        for entry in self.components:
            component: dict[str, Any] = {"kind": entry.kind}
            if entry.chain_ids is not None:
                component["chain_ids"] = list(entry.chain_ids)
            if entry.copies is not None:
                component["copies"] = entry.copies
            if isinstance(entry, Ligand):
                if entry.input_smiles is not None:
                    if entry.seed != 0:
                        raise ValueError("ligand seed is local only and cannot be serialized")
                    component["smiles"] = entry.input_smiles
                else:
                    component["ccd_codes"] = list(entry.ccd_codes)
                    component["branched"] = entry.branched
            else:
                component.update(
                    sequence=entry.sequence,
                    cyclic=entry.cyclic,
                    modifications=[{"position": m.position, "ccd_code": m.ccd_code} for m in entry.modifications],
                )
                if isinstance(entry, (Protein, RNA)) and entry.msa is not None:
                    component["msa"] = {
                        key: ref(text)
                        for key, text in (("unpaired", entry.msa.unpaired), ("paired", entry.msa.paired))
                        if text is not None
                    }
                if isinstance(entry, Protein):
                    if entry.soft_sequence is not None:
                        component["soft_sequence"] = dict(entry.soft_sequence)
                    templates = []
                    for t in entry.templates:
                        if t.force or t.threshold is not None:
                            raise ValueError("template force and threshold are local only and cannot be serialized")
                        spec: dict[str, Any] = {
                            "file": ref(t),
                            "template_chain_id": t.chain_id,
                            "numbering": t.numbering,
                        }
                        if t.residue_map is not None:
                            spec["residue_map"] = [
                                {"template_residue": k, "position": v + 1} for k, v in t.residue_map.items()
                            ]
                        templates.append(spec)
                    component["templates"] = templates
            components.append(component)
        return {
            "components": components,
            "bonds": [{"atom1": b.atom1.document(), "atom2": b.atom2.document()} for b in self.bonds],
            "custom_components": [{"ccd_code": c.code, "file": ref(c)} for c in self.custom_components],
        }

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
            components=tuple(Protein(seq, chain_ids=cid) for cid, seq in seqs.items()),
        )


def _apply_custom(entry: AssemblyComponent, custom: Mapping[str, Component]) -> AssemblyComponent:
    if isinstance(entry, Ligand):
        if not entry.ccd_parts:
            return entry
        return replace(entry, ccd_parts=tuple(custom.get(code, code) for code in entry.ccd_codes))
    return replace(
        entry,
        modifications=tuple(
            Modification(m.position, custom[m.code]) if m.code in custom else m for m in entry.modifications
        ),
    )


class Job(Assembly):
    """Compatibility constructor for Job(name, sequences, bonds). Use Assembly(components=...)."""

    __slots__ = ()

    def __init__(
        self,
        name: str,
        sequences: Sequence[AssemblyComponent] | None = None,
        bonds: Sequence[Bond] = (),
        *,
        components: Sequence[AssemblyComponent] | None = None,
        custom_components: Sequence[Component] = (),
    ) -> None:
        super().__init__(sequences if sequences is not None else components or (), bonds, custom_components, name=name)


def resolved_chain_ids(job: Assembly) -> list[tuple[str, ...]]:
    """Expand explicit and automatic chain IDs for every entry of `job`, in entry order."""
    return expand_chain_ids((entry.chain_ids, entry.copy_count) for entry in job.components)
