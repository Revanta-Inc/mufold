from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from mufold.atom_array import AtomArray, BondList
from mufold.ccd import Component
from mufold.job import DNA, RNA, Assembly, Ligand, MolType, Polymer, Protein, resolved_chain_ids
from mufold.models.simplefold2.data.ccd import (
    CCDEntry,
    ccd_code_exists,
    ccd_entry,
    ccd_entry_from_component,
    component_from_smiles,
    smiles_to_ccd_code,
)
from mufold.models.simplefold2.data.constants import (
    AF3_EXCLUDED_LIGANDS,
    DNA_1TO3,
    DNA_STANDARD,
    PROTEIN_1TO3,
    PROTEIN_STANDARD,
    RNA_1TO3,
    RNA_STANDARD,
    STANDARD_POLYMER_RESIDUES,
)
from mufold.requests import InputCapabilities, NamedBond, collect_components

__all__ = ["CAPABILITIES", "ChainSpec", "StructureBundle", "build_structure"]

CAPABILITIES = InputCapabilities(smiles=True, templates=False, cyclic=True, rna_msa=False)

_SEQ_TABLE: dict[str, dict[str, str]] = {"protein": PROTEIN_1TO3, "dna": DNA_1TO3, "rna": RNA_1TO3}
_POLYMER_LINK: dict[str, tuple[str, str]] = {"protein": ("C", "N"), "dna": ("O3'", "P"), "rna": ("O3'", "P")}
_STANDARD_BY_TYPE: dict[str, frozenset[str]] = {"protein": PROTEIN_STANDARD, "dna": DNA_STANDARD, "rna": RNA_STANDARD}


@dataclass(frozen=True, slots=True)
class ChainSpec:
    chain_id: str
    entity_id: int
    mol_type: MolType
    residues: tuple[str, ...]
    entry_index: int
    cyclic: bool = False


@dataclass(frozen=True, slots=True)
class StructureBundle:
    atom_array: AtomArray
    chains: tuple[ChainSpec, ...]
    entries: Mapping[str, CCDEntry]
    components: Mapping[str, Component]
    ref_pos: np.ndarray
    ref_mask: np.ndarray
    ref_charge: np.ndarray
    ref_space_uid: np.ndarray
    is_atomized: np.ndarray
    atom_entity_id: np.ndarray
    atom_asym_id: np.ndarray
    atom_sym_id: np.ndarray
    within_chain_res_idx: np.ndarray
    atom_mol_type: np.ndarray
    user_bonds: tuple[NamedBond, ...]


def _next_ligand_codes(n_needed: int, used: set[str]) -> list[str]:
    names: list[str] = []
    i = 1
    while len(names) < n_needed:
        name = f"LIG{i}" if i < 10 else f"LG{i:02d}"
        if name not in used and not ccd_code_exists(name):
            names.append(name)
            used.add(name)
        i += 1
    return names


def _polymer_residues(entity: Polymer) -> tuple[str, ...]:
    table = _SEQ_TABLE[entity.mol_type]
    if unknown := sorted(set(entity.sequence) - set(table)):
        raise ValueError(f"{entity.mol_type} sequence has unsupported letters: {''.join(unknown)}")
    codes = [table[c] for c in entity.sequence]
    for mod in entity.modifications:
        codes[mod.position - 1] = mod.code
    return tuple(codes)


def _keep_mask(comp: Component, mol_type: MolType, bonded_names: set[str] | None) -> np.ndarray:
    """Drop leaving terminal oxygens (OXT/OP3) and leaving atoms displaced by user covalent bonds."""
    if mol_type == "protein":
        keep = comp.atom_name != "OXT"
    elif mol_type in ("dna", "rna"):
        keep = comp.atom_name != "OP3"
    else:
        keep = np.ones(len(comp.atom_name), dtype=bool)
    if bonded_names and bool(comp.leaving.any()):
        keep = keep.copy()
        name_to_local = {str(nm): i for i, nm in enumerate(comp.atom_name)}
        for bname in bonded_names:
            if (center := name_to_local.get(bname)) is None:
                continue
            for u, v in comp.bonds:
                other = int(v) if int(u) == center else (int(u) if int(v) == center else -1)
                if other >= 0 and bool(comp.leaving[other]):
                    keep[other] = False
    return keep


def build_structure(
    job: Assembly,
    *,
    smiles_seed: int = 0,
    smiles_to_ccd: bool = True,
) -> StructureBundle:
    """Build an all-heavy-atom ``AtomArray`` and reference annotations from an ``Assembly``."""
    CAPABILITIES.validate(job.components, bonds=job.bonds)
    for entry in job.components:
        if isinstance(entry, Protein) and (entry.paired_msa or "").strip() and not (entry.unpaired_msa or "").strip():
            raise ValueError("SimpleFold2 does not support paired_msa alone; provide unpaired_msa")
    custom_components = collect_components(job.components)
    entries: dict[str, CCDEntry] = {code: ccd_entry_from_component(comp) for code, comp in custom_components.items()}
    exported_components: dict[str, Component] = dict(custom_components)
    used_codes = set(entries)

    smiles_code_by_entry: dict[int, str] = {}
    unresolved: dict[tuple[str, int], list[int]] = {}
    for idx, comp in enumerate(job.components):
        if isinstance(comp, Ligand) and comp.smiles is not None:
            matched = smiles_to_ccd_code(comp.smiles) if smiles_to_ccd else None
            if matched is not None:
                smiles_code_by_entry[idx] = matched
                entries.setdefault(matched, ccd_entry(matched))
            else:
                unresolved.setdefault((comp.smiles, comp.seed or smiles_seed), []).append(idx)

    for ((smiles, seed), indices), code in zip(
        unresolved.items(), _next_ligand_codes(len(unresolved), used_codes), strict=True
    ):
        entry = component_from_smiles(smiles, code=code, seed=seed)
        entries[code], exported_components[code] = entry, entry.component
        smiles_code_by_entry.update(dict.fromkeys(indices, code))

    chain_ids = resolved_chain_ids(job)
    smiles_atom_names = {
        cid: entries[code].component.atom_name.tolist()
        for idx, code in smiles_code_by_entry.items()
        if code in exported_components
        for cid in chain_ids[idx]
    }
    user_bonds = job.named_bonds(smiles_atom_names)
    bonded_atoms_by_res: dict[tuple[str, int], set[str]] = defaultdict(set)
    chain_links: dict[str, set[frozenset[tuple[int, str]]]] = defaultdict(set)
    for (c1, r1, a1), (c2, r2, a2) in user_bonds:
        bonded_atoms_by_res[(c1, r1)].add(a1)
        bonded_atoms_by_res[(c2, r2)].add(a2)
        if c1 == c2:
            chain_links[c1].add(frozenset(((r1, a1), (r2, a2))))

    chains: list[ChainSpec] = []
    entity_ids: dict[tuple, int] = {}
    for idx, (comp, cids) in enumerate(zip(job.components, chain_ids, strict=True)):
        if isinstance(comp, (Protein, DNA, RNA)):
            residues, cyclic = _polymer_residues(comp), comp.cyclic
        else:
            assert isinstance(comp, Ligand)
            residues, cyclic = (smiles_code_by_entry[idx],) if comp.smiles is not None else comp.ccd_codes, False
        for code in residues:
            if code not in entries:
                entries[code] = ccd_entry(code)
        for cid in cids:
            key = (comp.mol_type, residues, cyclic, frozenset(chain_links[cid]))
            entity_id = entity_ids.setdefault(key, len(entity_ids))
            chains.append(ChainSpec(cid, entity_id, comp.mol_type, residues, idx, cyclic))

    cols: dict[str, list[np.ndarray]] = defaultdict(list)
    bond_chunks: list[np.ndarray] = []
    atom_offset, uid_counter = 0, 0
    atom_lookup: dict[tuple[str, int, str], int] = {}
    res_atom_span: dict[tuple[str, int], tuple[int, int]] = {}
    chain_asym_map = {c.chain_id: i for i, c in enumerate(chains)}

    for asym_idx, chain in enumerate(chains):
        is_poly = chain.mol_type != "ligand"
        prev_atoms: dict[str, int] | None = None
        first_atoms: dict[str, int] | None = None
        for res_idx, code in enumerate(chain.residues):
            comp = entries[code].component
            res_id = res_idx + 1
            keep = _keep_mask(comp, chain.mol_type, bonded_atoms_by_res.get((chain.chain_id, res_id)))
            n = int(keep.sum())
            remap = np.full(len(comp.atom_name), -1, dtype=np.int64)
            remap[keep] = np.arange(n, dtype=np.int64)
            local_bonds = remap[comp.bonds] if len(comp.bonds) else np.zeros((0, 2), dtype=np.int64)
            local_bonds = local_bonds[(local_bonds >= 0).all(axis=-1)] if len(local_bonds) else local_bonds

            anames = comp.atom_name[keep]
            atomized = (
                (not is_poly) or (code in AF3_EXCLUDED_LIGANDS) or (code not in _STANDARD_BY_TYPE[chain.mol_type])
            )

            cols["chain"].append(np.full(n, chain.chain_id))
            cols["res_id"].append(np.full(n, res_id, dtype=np.int64))
            cols["res_name"].append(np.full(n, code))
            cols["atom_name"].append(anames)
            cols["element"].append(comp.element[keep])
            cols["charge"].append(comp.charge[keep].astype(np.int64))
            cols["ref_pos"].append(comp.coord[keep])
            cols["ref_mask"].append(comp.mask[keep])
            cols["ref_uid"].append(np.full(n, uid_counter, dtype=np.int64))
            cols["atomize"].append(np.full(n, atomized, dtype=bool))
            cols["entity"].append(np.full(n, chain.entity_id, dtype=np.int64))
            cols["asym"].append(np.full(n, asym_idx, dtype=np.int64))
            cols["within_res"].append(np.full(n, res_idx, dtype=np.int32))
            cols["mol_type"].append(np.full(n, chain.mol_type))
            if len(local_bonds):
                bond_chunks.append(local_bonds + atom_offset)

            cur_atoms = {str(nm): atom_offset + k for k, nm in enumerate(anames)}
            for nm, gidx in cur_atoms.items():
                atom_lookup[(chain.chain_id, res_id, nm)] = gidx
            res_atom_span[(chain.chain_id, res_id)] = (atom_offset, atom_offset + n)

            if is_poly and prev_atoms is not None:
                fwd, bwd = _POLYMER_LINK[chain.mol_type]
                if fwd in prev_atoms and bwd in cur_atoms:
                    bond_chunks.append(np.array([[prev_atoms[fwd], cur_atoms[bwd]]], dtype=np.int64))
            first_atoms = first_atoms or cur_atoms
            prev_atoms = cur_atoms
            atom_offset += n
            uid_counter += 1

        if is_poly and chain.cyclic and first_atoms and prev_atoms and len(chain.residues) >= 3:
            fwd, bwd = _POLYMER_LINK[chain.mol_type]
            if fwd in prev_atoms and bwd in first_atoms:
                bond_chunks.append(np.array([[prev_atoms[fwd], first_atoms[bwd]]], dtype=np.int64))

    merged = {k: np.concatenate(v, axis=0) for k, v in cols.items()}
    is_atomized, entity_arr, asym_arr = merged["atomize"], merged["entity"], merged["asym"]

    # FlagAndReassignCovalentModifications: a polymer residue bonded to a ligand is atomized
    # and takes the ligand's asym_id.
    chain_mol_type = {c.chain_id: c.mol_type for c in chains}

    extra_bonds: list[tuple[int, int]] = []
    for a, b in user_bonds:
        if a not in atom_lookup or b not in atom_lookup:
            raise ValueError(f"covalent bond references unknown atom {a if a not in atom_lookup else b}")
        extra_bonds.append((atom_lookup[a], atom_lookup[b]))
        t1, t2 = chain_mol_type[a[0]], chain_mol_type[b[0]]
        if (t1 != "ligand") != (t2 != "ligand"):
            (poly_cid, poly_rid), lig_cid = ((a[0], a[1]), b[0]) if t1 != "ligand" else ((b[0], b[1]), a[0])
            lo, hi = res_atom_span[(poly_cid, poly_rid)]
            is_atomized[lo:hi] = True
            asym_arr[lo:hi] = chain_asym_map[lig_cid]
        elif t1 != "ligand" and t2 != "ligand":
            for pc, pr in ((a[0], a[1]), (b[0], b[1])):
                lo, hi = res_atom_span[(pc, pr)]
                if str(merged["res_name"][lo]) not in STANDARD_POLYMER_RESIDUES:
                    is_atomized[lo:hi] = True

    sym_arr = np.empty_like(asym_arr)
    for entity_id in range(len(entity_ids)):
        members = entity_arr == entity_id
        sym_arr[members] = np.unique(asym_arr[members], return_inverse=True)[1]

    if extra_bonds:
        bond_chunks.append(np.array(extra_bonds, dtype=np.int64))
    all_bonds = np.concatenate(bond_chunks, axis=0) if bond_chunks else np.zeros((0, 2), dtype=np.int64)

    n_atoms = len(merged["atom_name"])
    aa = AtomArray(n_atoms)
    aa.coord = np.zeros((n_atoms, 3), dtype=np.float32)
    aa.chain_id, aa.res_id, aa.res_name = merged["chain"], merged["res_id"], merged["res_name"]
    aa.atom_name, aa.element = merged["atom_name"], merged["element"]
    aa.hetero = merged["mol_type"] == "ligand"
    aa.set_annotation("mol_type", merged["mol_type"])
    aa.set_annotation("entity_id", (entity_arr + 1).astype(str))
    aa.set_annotation("charge", merged["charge"].astype(np.int64))
    aa.set_annotation("occupancy", np.ones(n_atoms, dtype=np.float32))
    aa.bonds = (
        BondList(n_atoms, np.column_stack([all_bonds, np.ones(len(all_bonds), np.int64)]))
        if len(all_bonds)
        else BondList(n_atoms)
    )

    return StructureBundle(
        atom_array=aa,
        chains=tuple(chains),
        entries=entries,
        components=exported_components,
        ref_pos=merged["ref_pos"].astype(np.float32),
        ref_mask=merged["ref_mask"],
        ref_charge=merged["charge"],
        ref_space_uid=merged["ref_uid"],
        is_atomized=is_atomized,
        atom_entity_id=entity_arr,
        atom_asym_id=asym_arr,
        atom_sym_id=sym_arr,
        within_chain_res_idx=merged["within_res"],
        atom_mol_type=merged["mol_type"],
        user_bonds=user_bonds,
    )
