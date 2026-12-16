from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from biotite.structure import AtomArray

from mufold.ccd import Component
from mufold.job import Assembly, Entry, Ligand, resolved_chain_ids
from mufold.models.promera.data.ccd import (
    BRANCHED,
    DNA,
    LIGAND,
    PROTEIN,
    RNA,
    ResidueTemplate,
    is_std,
    letter_to_rname,
    residue_template,
    residue_template_from_component,
    rname_to_letter,
)
from mufold.requests import InputCapabilities, auto_ligand_code, collect_components, used_component_codes

__all__ = ["CAPABILITIES", "Chain", "Connection", "Residue", "Structure", "build_structure", "to_atom_array"]

CAPABILITIES = InputCapabilities(smiles=True, templates=False, conditioning=True, cyclic=True, rna_msa=True)
ENTITY_TYPES = {"protein": PROTEIN, "rna": RNA, "dna": DNA, "ligand": LIGAND, "branched": BRANCHED}
_MOL_TYPE = {PROTEIN: "protein", RNA: "rna", DNA: "dna"}


@dataclass(frozen=True, slots=True)
class Residue:
    name: str
    index: int  # 1-based
    template: ResidueTemplate


@dataclass(frozen=True, slots=True)
class Chain:
    asym_id: str
    entity_id: Any
    type: str
    residues: tuple[Residue, ...]
    cyclic: bool = False

    @property
    def is_polymer(self) -> bool:
        return self.type.startswith("polymer")

    @property
    def seq(self) -> str:
        """One letter per residue, as used to find and encode the chain's MSA."""
        return "".join(rname_to_letter(r.name, self.type) for r in self.residues)

    def is_std(self, residue: Residue) -> bool:
        return is_std(residue.name, self.type)


@dataclass(frozen=True, slots=True)
class Connection:
    chain1: str
    ridx1: int
    aname1: str
    chain2: str
    ridx2: int
    aname2: str


@dataclass(frozen=True, slots=True)
class Structure:
    chains: tuple[Chain, ...]
    connections: tuple[Connection, ...] = ()
    components: Mapping[str, Component] = field(default_factory=dict)

    def atoms(self) -> Iterator[tuple[Chain, Residue, int]]:
        """Every atom in feature order: chain by chain, residue by residue."""
        for chain in self.chains:
            for residue in chain.residues:
                for k in range(len(residue.template)):
                    yield chain, residue, k


def _residue_names(entry: Entry, mol_type: str) -> list[str]:
    if isinstance(entry, Ligand):
        return list(entry.ccd_codes)
    mods = {mod.position - 1: mod.code for mod in entry.modifications}
    return [mods[i] if i in mods else letter_to_rname(letter, mol_type) for i, letter in enumerate(entry.sequence)]


def build_structure(job: Assembly) -> Structure:
    """The job's chains, entry by entry and copy by copy, with its bonds as connections."""
    CAPABILITIES.validate(job.components, bonds=job.bonds)
    custom = collect_components(job.components)
    components: dict[str, Component] = dict(custom)
    used = used_component_codes(job.components)
    assigned_ids = resolved_chain_ids(job)
    chains = []
    smiles_atom_names = {}
    for entity_id, (entry, entry_ids) in enumerate(zip(job.components, assigned_ids, strict=True), start=1):
        mol_type = ENTITY_TYPES[entry.entity_type]
        keep_leaving = not mol_type.startswith("polymer")
        if isinstance(entry, Ligand) and entry.smiles is not None:
            code = auto_ligand_code(used, prefix="LIG")
            used.add(code)
            comp = Component.from_smiles(entry.smiles, code=code, seed=entry.seed)
            components[code] = comp
            smiles_atom_names.update(dict.fromkeys(entry_ids, comp.atom_name.tolist()))
            residues = (Residue(code, 1, residue_template_from_component(comp, keep_leaving)),)
        else:
            residues = tuple(
                Residue(
                    name,
                    index,
                    residue_template_from_component(custom[name], keep_leaving)
                    if name in custom
                    else residue_template(name, keep_leaving),
                )
                for index, name in enumerate(_residue_names(entry, mol_type), start=1)
            )
        is_cyclic = not isinstance(entry, Ligand) and entry.cyclic
        chains.extend(Chain(chain_id, entity_id, mol_type, residues, cyclic=is_cyclic) for chain_id in entry_ids)
    connections = tuple(Connection(*atom1, *atom2) for atom1, atom2 in job.named_bonds(smiles_atom_names))
    return Structure(tuple(chains), connections, components)


def to_atom_array(structure: Structure, coords: np.ndarray) -> AtomArray:
    """The structure's atoms at `coords` (`[n_atom, 3]`, feature order), as the writer writes them."""
    atoms = AtomArray(len(coords))
    atoms.coord = np.asarray(coords, np.float32)
    entity_index = {e: i + 1 for i, e in enumerate(dict.fromkeys(c.entity_id for c in structure.chains))}
    rows = [
        (
            chain.asym_id,
            residue.index,
            residue.name,
            str(residue.template.atom_name[k]),
            str(residue.template.symbol[k]).upper(),
            not chain.is_polymer,
            str(entity_index[chain.entity_id]),
            _MOL_TYPE.get(chain.type, "ligand"),
        )
        for chain, residue, k in structure.atoms()
    ]
    names = (
        "chain_id",
        "res_id",
        "res_name",
        "atom_name",
        "element",
        "hetero",
        "entity_id",
        "mol_type",
    )
    for name, column in zip(names, zip(*rows, strict=True), strict=True):
        values = np.asarray(column)  # typed: pdbx rejects object arrays
        if name not in atoms.get_annotation_categories():
            atoms.add_annotation(name, dtype=values.dtype)
        atoms.set_annotation(name, values)
    atoms.set_annotation("b_factor", np.zeros(len(atoms)))
    atoms.set_annotation("occupancy", np.ones(len(atoms)))
    return atoms
