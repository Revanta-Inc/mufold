import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from mufold import atom_array as struc
from mufold.atom_array import AtomArray, BondList, BondType
from mufold.ccd import Component as CustomComponent
from mufold.ccd_store import shared_store
from mufold.job import Assembly, Ligand, MolType, resolved_chain_ids
from mufold.models.opendde.data.ccd import Component, get_component, leaving_groups
from mufold.models.opendde.data.constants import (
    PROTEIN_ONE_TO_CCD,
    RES_ATOM_ORDER,
    STD_RESIDUES,
)
from mufold.nn.alphafold3.constants import DNA_ONE_TO_CCD, RNA_ONE_TO_CCD
from mufold.requests import InputCapabilities, NamedBond, auto_ligand_code, collect_components, used_component_codes

__all__ = [
    "CAPABILITIES",
    "Chain",
    "MolType",
    "build_atom_array",
    "chains_for_job",
    "residues_for_sequence",
    "resolve_components",
]

CAPABILITIES = InputCapabilities(smiles=True, templates=True, cyclic=True, rna_msa=True)

_SEQUENCE_TABLES: dict[str, dict[str, str]] = {
    "protein": PROTEIN_ONE_TO_CCD,
    "dna": DNA_ONE_TO_CCD,
    "rna": RNA_ONE_TO_CCD,
}
_SEQUENCE_CODES = {
    code: (mol_type, letter) for mol_type, table in _SEQUENCE_TABLES.items() for letter, code in table.items()
}
_UNKNOWN_RESIDUE = {"protein": "UNK", "dna": "DN", "rna": "N", "ligand": "UNK"}
# How consecutive residues of a polymer are joined: the atom on residue i that
# bonds forward, and the atom on residue i+1 that bonds back. Forming the bond
# displaces the leaving group hanging off each -- the carboxyl OXT of a residue
# that is not the chain's last, the 5' phosphate OP3 of one that is not its first.
_LINKAGE: dict[str, tuple[str, str]] = {
    "protein": ("C", "N"),
    "dna": ("O3'", "P"),
    "rna": ("O3'", "P"),
}

# Residue names of length 3 are amino acids; nucleotides are 1-2 characters.
_PROTEIN_NAME_LENGTH = 3
_PURINES = ("DA", "DG", "A", "G")
_PYRIMIDINES = ("DC", "DT", "C", "U")
_UNKNOWN_NUCLEOTIDES = ("DN", "N")


@dataclass(frozen=True, slots=True)
class Chain:
    """One copy of one entity: its residues, and where it sits in the assembly."""

    chain_id: str
    entity_id: int
    mol_type: MolType
    residues: tuple[str, ...]
    copy_index: int = 0
    cyclic: bool = False


def residues_for_sequence(sequence: str, mol_type: MolType) -> tuple[str, ...]:
    try:
        table = _SEQUENCE_TABLES[mol_type]
    except KeyError:
        raise ValueError(f"{mol_type!r} has no one-letter sequence alphabet") from None
    unknown = sorted(set(sequence) - set(table))
    if unknown:
        raise ValueError(f"{mol_type} sequence has unsupported letters {''.join(unknown)!r}")
    return tuple(table[letter] for letter in sequence)


def _lookup_component(
    code: str,
    *,
    keep_hydrogens: bool,
    components: Mapping[str, CustomComponent] | None = None,
) -> Component | None:
    custom = components.get(code) if components is not None else None
    if custom is not None:
        return Component(code, **custom.to_store_entry(keep_hydrogens=keep_hydrogens))
    return get_component(code, keep_hydrogens=keep_hydrogens)


def _residue_identity(code: str, components: Mapping[str, CustomComponent] | None = None) -> tuple[str, str]:
    """A polymer residue's own molecule type, and the standard residue that `restype` one-hots."""
    custom = components.get(code) if components is not None else None
    if custom is None and code in _SEQUENCE_CODES:
        mol_type, letter = _SEQUENCE_CODES[code]
    else:
        component = shared_store().component(code) if custom is None else custom
        mol_type, letter = component.mol_type(), component.one_letter_code
    parent = _SEQUENCE_TABLES.get(mol_type, {}).get(letter or "")
    return mol_type, parent if parent in STD_RESIDUES else _UNKNOWN_RESIDUE[mol_type]


def _residue_component(
    code: str,
    mol_type: MolType,
    *,
    is_first: bool,
    is_last: bool,
    components: Mapping[str, CustomComponent] | None = None,
) -> Component:
    component = _lookup_component(code, keep_hydrogens=True, components=components)
    if component is None:
        raise ValueError(f"CCD component {code!r} is not in the conformer store")

    linkage = _LINKAGE.get(mol_type)
    if linkage is not None:
        groups = leaving_groups(component)
        forward, backward = linkage
        displaced: set[str] = set()
        if not is_last:
            displaced.update(name for g in groups.get(forward, []) for name in g)
        if not is_first:
            displaced.update(name for g in groups.get(backward, []) for name in g)
        if displaced:
            component = component.select(~np.isin(component.atom_name, list(displaced)))

    heavy = component.without_hydrogens()
    if len(heavy) == 0:
        raise ValueError(f"CCD component {code!r} has no heavy atoms")
    return heavy


def build_atom_array(
    chains: Sequence[Chain],
    *,
    components: Mapping[str, CustomComponent] | None = None,
    covalent_bonds: Sequence[NamedBond] = (),
) -> AtomArray:
    if not chains:
        raise ValueError("no chains to build")

    bonds: list[np.ndarray] = []
    columns: dict[str, list] = {
        k: []
        for k in (
            "atom_name",
            "element",
            "res_name",
            "res_id",
            "chain_id",
            "mol_type",
            "entity_mol_type",
            "cano_seq_resname",
            "ref_pos",
            "ref_charge",
            "ref_mask",
            "ref_space_uid",
            "asym_id_int",
            "entity_id_int",
            "sym_id_int",
            "cyclic_period",
        )
    }
    space_uid = itertools.count()
    n_atoms_so_far = 0

    for asym_id, chain in enumerate(chains):
        n_residues = len(chain.residues)
        if chain.cyclic and n_residues < 3:
            raise ValueError(f"cyclic chain {chain.chain_id!r} must have at least 3 residues, got {n_residues}")
        period = n_residues if chain.cyclic else 0
        first_link: int | None = None
        previous_link: int | None = None
        for residue_index, code in enumerate(chain.residues, start=1):
            component = _residue_component(
                code,
                chain.mol_type,
                is_first=residue_index == 1 and not chain.cyclic,
                is_last=residue_index == n_residues and not chain.cyclic,
                components=components,
            )
            mol_type, canonical = (
                ("ligand", "UNK") if chain.mol_type == "ligand" else _residue_identity(code, components)
            )
            names = component.atom_name
            elements, coords = component.element, component.coord
            charges, mask = component.charge, component.mask
            n = len(names)
            base = n_atoms_so_far
            uid = next(space_uid)
            columns["atom_name"].append(names)
            columns["element"].append(elements)
            columns["res_name"].append(np.full(n, code))
            columns["res_id"].append(np.full(n, residue_index))
            columns["chain_id"].append(np.full(n, chain.chain_id))
            columns["mol_type"].append(np.full(n, mol_type))
            columns["entity_mol_type"].append(np.full(n, chain.mol_type))
            columns["cano_seq_resname"].append(np.full(n, canonical))
            columns["ref_pos"].append(coords)
            columns["ref_charge"].append(charges)
            columns["ref_mask"].append(mask)
            columns["ref_space_uid"].append(np.full(n, uid))
            columns["asym_id_int"].append(np.full(n, asym_id))
            columns["entity_id_int"].append(np.full(n, chain.entity_id))
            columns["sym_id_int"].append(np.full(n, chain.copy_index))
            columns["cyclic_period"].append(np.full(n, period, np.int64))

            if len(component.bonds):
                bonds.append(component.bonds + base)
            # Join this residue to the previous one along the polymer backbone.
            linkage = _LINKAGE.get(chain.mol_type)
            if linkage is not None:
                forward, backward = linkage
                here = _find_atom(names, backward)
                if residue_index == 1 and here is not None:
                    first_link = base + here
                if previous_link is not None and here is not None:
                    bonds.append(np.array([[previous_link, base + here]]))
                nxt = _find_atom(names, forward)
                previous_link = None if nxt is None else base + nxt

            n_atoms_so_far += n

        if chain.cyclic:
            if previous_link is None or first_link is None:
                raise ValueError(
                    f"cannot cyclize {chain.mol_type} chain {chain.chain_id!r}: missing terminal backbone atom"
                )
            bonds.append(np.array([[previous_link, first_link]]))

    joined = {k: np.concatenate(v) for k, v in columns.items()}
    # Masks travel as int64 alongside the other integer annotations.
    joined["ref_mask"] = joined["ref_mask"].astype(np.int64)
    n_atoms = len(joined["atom_name"])

    atom_array = AtomArray(n_atoms)
    atom_array.coord = np.zeros((n_atoms, 3), np.float32)
    for name, values in joined.items():
        atom_array.set_annotation(name, values)

    if bonds:
        pairs = np.concatenate(bonds).astype(np.uint32)
        # Single bonds throughout: only connectivity reaches the model.
        orders = np.ones((len(pairs), 1), np.uint32)
        atom_array.bonds = BondList(n_atoms, np.hstack([pairs, orders]))
    else:
        atom_array.bonds = BondList(n_atoms)

    atom_array = _apply_covalent_bonds(atom_array, covalent_bonds, components=components)
    return _annotate(struc.mse_to_met(atom_array))


def _smiles_codes(job: Assembly) -> dict[int, str]:
    """Assign deterministic, collision-free residue codes (``LIG1``, ``LIG2``, ...) to SMILES ligands."""
    used = used_component_codes(job.components)
    assigned: dict[int, str] = {}
    for entity_id, entity in enumerate(job.components):
        if isinstance(entity, Ligand) and entity.smiles is not None:
            code = auto_ligand_code(used, prefix="LIG")
            used.add(code)
            assigned[entity_id] = code
    return assigned


def resolve_components(job: Assembly) -> dict[str, CustomComponent]:
    components = collect_components(job.components)
    for entity_id, code in _smiles_codes(job).items():
        entity = job.components[entity_id]
        assert isinstance(entity, Ligand)
        assert entity.smiles is not None
        components[code] = CustomComponent.from_smiles(entity.smiles, code=code, seed=entity.seed)
    return components


def chains_for_job(job: Assembly) -> list[Chain]:
    """Expand entities to chains, preserving shared entity IDs for copies."""
    ids = resolved_chain_ids(job)
    smiles_codes = _smiles_codes(job)
    chains: list[Chain] = []
    for entity_id, entity in enumerate(job.components):
        if isinstance(entity, Ligand):
            mol_type: MolType = "ligand"
            residues = (smiles_codes[entity_id],) if entity_id in smiles_codes else entity.residues
            cyclic = False
        else:
            mol_type = entity.mol_type
            modified = list(residues_for_sequence(entity.sequence, mol_type))
            for mod in entity.modifications:
                modified[mod.position - 1] = mod.code
            residues = tuple(modified)
            cyclic = entity.cyclic
        for copy_index, chain_id in enumerate(ids[entity_id]):
            chains.append(Chain(chain_id, entity_id, mol_type, residues, copy_index, cyclic=cyclic))
    return chains


def _apply_covalent_bonds(
    atom_array: AtomArray,
    bonds: Sequence[NamedBond],
    *,
    components: Mapping[str, CustomComponent] | None = None,
) -> AtomArray:
    if not bonds:
        return atom_array

    assert atom_array.bonds is not None
    existing = {(min(int(i), int(j)), max(int(i), int(j))) for i, j, _ in atom_array.bonds.as_array()}
    added: dict[int, int] = {}
    for atom1, atom2 in bonds:
        left = _endpoint_atom(atom_array, *atom1)
        right = _endpoint_atom(atom_array, *atom2)
        pair = (min(left, right), max(left, right))
        if pair in existing:
            continue
        existing.add(pair)
        atom_array.bonds.add_bond(left, right, BondType.SINGLE)
        added[left] = added.get(left, 0) + 1
        added[right] = added.get(right, 0) + 1
    if not added:
        return atom_array
    return _remove_bond_leaving_atoms(atom_array, added, components=components)


def _endpoint_atom(atom_array: AtomArray, chain_id: str, position: int, atom_name: str) -> int:
    mask = (atom_array.chain_id == chain_id) & (atom_array.res_id == position) & (atom_array.atom_name == atom_name)
    found = np.flatnonzero(mask)
    if not len(found):
        raise ValueError(f"covalent bond endpoint not found: chain {chain_id} position {position} atom {atom_name}")
    return int(found[0])


def _remove_bond_leaving_atoms(
    atom_array: AtomArray,
    bond_count: dict[int, int],
    *,
    components: Mapping[str, CustomComponent] | None = None,
) -> AtomArray:
    remove: list[int] = []
    res_id = atom_array.res_id
    asym = atom_array.get_annotation("asym_id_int")
    names = atom_array.atom_name
    for center, count in bond_count.items():
        component = _lookup_component(str(atom_array.res_name[center]), keep_hydrogens=False, components=components)
        if component is None:
            continue
        groups = leaving_groups(component).get(str(names[center]), [])
        residue = (asym == asym[center]) & (res_id == res_id[center])
        for group in groups[:count]:
            for name in group:
                hits = np.flatnonzero(residue & (names == name))
                remove.extend(int(i) for i in hits)
    if not remove:
        return atom_array
    keep = np.ones(len(atom_array), bool)
    keep[remove] = False
    return atom_array[keep]


def _find_atom(names: np.ndarray, target: str) -> int | None:
    """Index of `target` within a residue's atoms, or None if it was displaced."""
    found = np.flatnonzero(names == target)
    return int(found[0]) if len(found) else None


def _annotate(atom_array: AtomArray) -> AtomArray:
    """Derive the token-level masks and per-residue indices."""
    res_name = atom_array.get_annotation("res_name")
    atom_name = atom_array.get_annotation("atom_name")
    mol_type = atom_array.get_annotation("mol_type")
    entity_mol_type = atom_array.get_annotation("entity_mol_type")

    standard = np.isin(res_name, list(STD_RESIDUES)) & (mol_type != "ligand")
    is_protein_res = np.char.str_len(res_name.astype(str)) == _PROTEIN_NAME_LENGTH

    # A standard residue is one token, centered on CA (protein) or C1' (nucleic);
    # everything else is tokenized per atom, so every atom is its own center.
    center = (
        standard & ((is_protein_res & (atom_name == "CA")) | (~is_protein_res & (atom_name == "C1'")))
    ) | ~standard
    atom_array.set_annotation("center_atom_mask", center.astype(np.int64))

    # The distogram scores between representative atoms: CB (CA for glycine),
    # C4 for purines, C2 for pyrimidines, C1' where the base is unknown.
    glycine = res_name == "GLY"
    distogram = (
        (standard & is_protein_res & ~glycine & (atom_name == "CB"))
        | (glycine & (atom_name == "CA"))
        | (np.isin(res_name, _PURINES) & (atom_name == "C4"))
        | (np.isin(res_name, _PYRIMIDINES) & (atom_name == "C2"))
        | (np.isin(res_name, _UNKNOWN_NUCLEOTIDES) & (atom_name == "C1'"))
        | ~standard
    )
    distogram = _ensure_one_per_residue(atom_array, distogram)
    atom_array.set_annotation("distogram_rep_atom_mask", distogram.astype(np.int64))
    # PAE is scored between token *centers*, which for a standard residue is the
    # backbone CA or C1' rather than the distogram's CB or base atom.
    atom_array.set_annotation("pae_rep_atom_mask", center.astype(np.int64))

    backbone_center = standard & ((atom_name == "CA") | (atom_name == "C1'"))
    atom_array.set_annotation("plddt_m_rep_atom_mask", backbone_center.astype(np.int64))

    for name, kind in (
        ("is_protein", "protein"),
        ("is_dna", "dna"),
        ("is_rna", "rna"),
        ("is_ligand", "ligand"),
    ):
        atom_array.set_annotation(name, (entity_mol_type == kind).astype(np.int64))

    atom_array.set_annotation("modified_res_mask", ((mol_type != "ligand") & ~standard).astype(np.int64))

    # Position of each atom within its residue's canonical atom order; the
    # confidence head indexes a per-position projection by this.
    order = np.zeros(len(atom_array), np.int64)
    for i, (residue, atom, is_std) in enumerate(zip(res_name, atom_name, standard, strict=True)):
        if is_std:
            order[i] = RES_ATOM_ORDER.get(str(residue), {}).get(str(atom), 0)
    atom_array.set_annotation("tokatom_idx", order)

    return atom_array


def _ensure_one_per_residue(atom_array: AtomArray, mask: np.ndarray) -> np.ndarray:
    bounds = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
    for begin, end in itertools.pairwise(bounds):
        if not mask[begin:end].any():
            mask[begin] = True
    return mask
