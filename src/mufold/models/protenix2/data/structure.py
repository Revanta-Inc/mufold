import itertools
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from mufold import atom_array as struc
from mufold.atom_array import AtomArray, BondList
from mufold.ccd import Component as CustomComponent
from mufold.job import DNA, RNA, Assembly, Ligand, MolType, Polymer, Protein, resolved_chain_ids
from mufold.models.protenix2.data import ccd
from mufold.models.protenix2.data.constants import (
    DNA_ONE_TO_CCD,
    DNA_STD_RESIDUES,
    PROTEIN_ONE_TO_CCD,
    PROTEIN_STD_ONE_TO_THREE,
    RES_ATOMS,
    RNA_ONE_TO_CCD,
    RNA_STD_RESIDUES,
    STD_RESIDUES,
)
from mufold.requests import InputCapabilities, NamedBond, collect_components, used_component_codes

__all__ = [
    "CAPABILITIES",
    "Chain",
    "build_atom_array",
    "build_atom_array_and_components",
    "chains_for_job",
    "polymer_residues",
    "residue_starts",
]

CAPABILITIES = InputCapabilities(smiles=True, templates=True, cyclic=True, rna_msa=True)

_ONE_TO_CCD: dict[str, dict[str, str]] = {
    "protein": PROTEIN_ONE_TO_CCD,
    "dna": DNA_ONE_TO_CCD,
    "rna": RNA_ONE_TO_CCD,
}
_NUCLEIC = ("dna", "rna")
_PURINES = ("DA", "DG", "A", "G")
_PYRIMIDINES = ("DC", "DT", "C", "U")
_UNKNOWN_NUCLEOTIDES = ("DN", "N")
_MAX_SMILES_LIGANDS = 99


@dataclass(frozen=True, slots=True)
class Chain:
    """One copy of one entity: its chain name, entity index (0-based) and copy (0-based)."""

    chain_id: str
    entity_id: int
    copy_index: int
    mol_type: MolType


def chains_for_job(job: Assembly) -> list[Chain]:
    ids = resolved_chain_ids(job)
    chains: list[Chain] = []
    for entity_id, entity in enumerate(job.components):
        for copy_index, chain_id in enumerate(ids[entity_id]):
            chains.append(Chain(chain_id, entity_id, copy_index, entity.mol_type))
    return chains


def polymer_residues(entity: Polymer) -> tuple[str, ...]:
    table = _ONE_TO_CCD[entity.mol_type]
    unknown = sorted(set(entity.sequence) - set(table))
    if unknown:
        raise ValueError(f"{entity.mol_type} sequence has letters outside {''.join(table)}: {''.join(unknown)}")
    codes = [table[letter] for letter in entity.sequence]
    for mod in entity.modifications:
        codes[mod.position - 1] = mod.code
    return tuple(codes)


@dataclass(slots=True)
class _Atoms:
    """Atom columns and bonds for part of the structure, before it becomes an `AtomArray`."""

    atom_name: np.ndarray
    element: np.ndarray
    res_name: np.ndarray
    res_id: np.ndarray
    ref_pos: np.ndarray  # [n, 3] float32
    ref_charge: np.ndarray
    ref_mask: np.ndarray
    bonds: np.ndarray  # [k, 2]

    def __len__(self) -> int:
        return len(self.atom_name)

    def select(self, keep: np.ndarray) -> "_Atoms":
        renumber = np.full(len(self), -1, np.int64)
        renumber[keep] = np.arange(int(np.count_nonzero(keep)))
        bonds = renumber[self.bonds]
        return _Atoms(
            self.atom_name[keep],
            self.element[keep],
            self.res_name[keep],
            self.res_id[keep],
            self.ref_pos[keep],
            self.ref_charge[keep],
            self.ref_mask[keep],
            bonds[(bonds >= 0).all(axis=-1)],
        )

    @staticmethod
    def concat(parts: Sequence["_Atoms"]) -> "_Atoms":
        offsets = np.cumsum([0, *(len(p) for p in parts)])
        return _Atoms(
            **{f: np.concatenate([getattr(p, f) for p in parts]) for f in _COLUMNS},
            bonds=np.concatenate([p.bonds + o for p, o in zip(parts, offsets, strict=False)]).reshape(-1, 2),
        )


_COLUMNS = ("atom_name", "element", "res_name", "res_id", "ref_pos", "ref_charge", "ref_mask")


def _component(code: str, namespace: str, custom: Mapping[str, CustomComponent]) -> ccd.Component:
    entry = custom.get(code)
    if entry is not None:
        heavy = entry.without_hydrogens()
        return ccd.Component(
            code=heavy.code,
            atom_name=heavy.atom_name,
            element=heavy.element,
            leaving=heavy.leaving,
            bonds=heavy.bonds.astype(np.int64),
            coord=heavy.coord.astype(np.float32),
            charge=heavy.charge.astype(np.int64),
            mask=heavy.mask.astype(bool),
            has_conformer=bool(heavy.mask.any()),
        )
    comp = ccd.component(code, namespace=namespace)
    if comp is None:
        raise ValueError(f"CCD component {code!r} is not in the CCD (or has no atoms)")
    return comp


def _mol_type(
    code: str,
    namespace: str,
    custom: Mapping[str, CustomComponent],
    smiles_codes: frozenset[str] | set[str] = frozenset(),
) -> str:
    if code in smiles_codes:
        return "ligand"
    entry = custom.get(code)
    if entry is not None:
        return entry.mol_type()
    return ccd.mol_type(code, namespace=namespace)


def _one_letter_code(
    code: str,
    namespace: str,
    custom: Mapping[str, CustomComponent],
    smiles_codes: frozenset[str] | set[str] = frozenset(),
) -> str | None:
    if code in smiles_codes:
        return None
    entry = custom.get(code)
    if entry is not None:
        return entry.one_letter_code
    return ccd.one_letter_code(code, namespace=namespace)


def _leaving_groups(
    code: str,
    namespace: str,
    custom: Mapping[str, CustomComponent],
    smiles_codes: frozenset[str] | set[str] = frozenset(),
) -> dict[str, list[list[str]]] | None:
    if code in smiles_codes:
        return {}
    entry = custom.get(code)
    if entry is None:
        return ccd.leaving_groups(code, namespace=namespace)
    comp = _component(code, namespace, custom)
    bonds = struc.BondList(len(comp), np.column_stack([comp.bonds, np.ones(len(comp.bonds), np.int64)]))
    groups: dict[str, list[list[str]]] = defaultdict(list)
    for center in np.flatnonzero(~comp.leaving):
        neighbors, _ = bonds.get_bonds(int(center))
        for leaving in neighbors:
            if not comp.leaving[leaving]:
                continue
            bonds.remove_bond(int(center), int(leaving))
            group = struc.find_connected(bonds, int(leaving))
            if not np.all(comp.leaving[group]):
                return None
            groups[str(comp.atom_name[center])].append(comp.atom_name[group].tolist())
    return dict(groups)


def _residue(code: str, res_id: int, namespace: str, custom: Mapping[str, CustomComponent]) -> _Atoms:
    """``get_component_atom_array(code, keep_leaving_atoms=True)`` plus ``add_reference_features``."""
    comp = _component(code, namespace, custom)
    n = len(comp)
    return _Atoms(
        comp.atom_name,
        comp.element,
        np.full(n, code, dtype=object).astype(str),
        np.full(n, res_id, np.int64),
        comp.coord,
        comp.charge,
        comp.mask.astype(np.int64),
        comp.bonds,
    )


def residue_starts(*columns: np.ndarray) -> np.ndarray:
    """Start of every run of atoms equal in all `columns`, with the exclusive stop appended."""
    n = len(columns[0])
    change = np.zeros(n, bool)
    if n:
        change[0] = True
    for column in columns:
        change[1:] |= column[1:] != column[:-1]
    return np.append(np.flatnonzero(change), n)


def _first(atoms: _Atoms, res_id: int, name: str) -> int | None:
    found = np.flatnonzero((atoms.res_id == res_id) & (atoms.atom_name == name))
    return int(found[0]) if len(found) else None


def _displaced(
    atoms: _Atoms,
    bond_count: dict[int, int],
    starts: np.ndarray,
    namespace: str,
    custom: Mapping[str, CustomComponent],
    smiles_codes: frozenset[str] | set[str] = frozenset(),
) -> np.ndarray:
    """Which atoms to keep once new bonds displace their leaving groups."""
    keep = np.ones(len(atoms), bool)
    for center, count in bond_count.items():
        groups = _leaving_groups(str(atoms.res_name[center]), namespace, custom, smiles_codes)
        if groups is None:
            raise ValueError(
                f"CCD {atoms.res_name[center]} has a leaving group bonded to more than one atom; "
                "the reference cannot bond it either"
            )
        options = groups.get(str(atoms.atom_name[center]))
        if options is None:
            continue
        chosen = options if count > len(options) else options[:count]
        k = int(np.searchsorted(starts, center, side="right"))
        start, stop = int(starts[k - 1]), int(starts[k])
        for group in chosen:
            for name in group:
                hits = np.flatnonzero(atoms.atom_name[start:stop] == name)
                if len(hits):
                    keep[start + int(hits[0])] = False
    return keep


def _polymer(
    codes: Sequence[str],
    namespace: str,
    custom: Mapping[str, CustomComponent],
    *,
    mol_type: str = "protein",
    cyclic: bool = False,
) -> _Atoms:
    atoms = _Atoms.concat([_residue(code, i + 1, namespace, custom) for i, code in enumerate(codes)])
    # ``ccd._connect_inter_residue``: C-N between protein residues, O3'-P between nucleotides.
    links = []
    for i in range(len(codes) - 1):
        here, there = _mol_type(codes[i], namespace, custom), _mol_type(codes[i + 1], namespace, custom)
        if here == "protein" and there == "protein":
            names = ("C", "N")
        elif here in _NUCLEIC and there in _NUCLEIC:
            names = ("O3'", "P")
        else:
            continue
        a, b = _first(atoms, i + 1, names[0]), _first(atoms, i + 2, names[1])
        if a is not None and b is not None:
            links.append((a, b))
    if cyclic:
        names = ("C", "N") if mol_type == "protein" else ("O3'", "P")
        a, b = _first(atoms, len(codes), names[0]), _first(atoms, 1, names[1])
        if a is None or b is None:
            raise ValueError(
                f"cannot cyclize {mol_type} chain: missing terminal atom {names[0]!r} on residue {len(codes)} "
                f"or {names[1]!r} on residue 1"
            )
        links.append((a, b))
    # ``_add_bonds_to_terminal_residues``: caps the CCD types as ligands.
    caps = []
    if codes[0] == "ACE":
        a, b = _first(atoms, 1, "C"), _first(atoms, 2, "N")
        if a is not None and b is not None:
            caps.append((a, b))
    if codes[-1] == "NME":
        a, b = _first(atoms, len(codes) - 1, "C"), _first(atoms, len(codes), "N")
        if a is not None and b is not None:
            caps.append((a, b))
    atoms.bonds = np.concatenate([atoms.bonds, np.array(links + caps, np.int64).reshape(-1, 2)])

    bond_count: dict[int, int] = {}
    for a, b in links:
        bond_count[a] = bond_count.get(a, 0) + 1
        bond_count[b] = bond_count.get(b, 0) + 1
    atoms = atoms.select(_displaced(atoms, bond_count, residue_starts(atoms.res_id), namespace, custom))
    return _remove_unlinked_leaving_atoms(atoms, codes, namespace, custom, cyclic=cyclic)


def _remove_unlinked_leaving_atoms(
    atoms: _Atoms,
    codes: Sequence[str],
    namespace: str,
    custom: Mapping[str, CustomComponent],
    *,
    cyclic: bool = False,
) -> _Atoms:
    n = len(codes)
    connected = np.zeros(n, bool)
    for i, j in atoms.bonds:
        if abs(int(atoms.res_id[i]) - int(atoms.res_id[j])) == 1:
            connected[min(int(atoms.res_id[i]), int(atoms.res_id[j]))] = True
    leaving = np.zeros(len(atoms), bool)
    for res_id in range(1, n):
        if connected[res_id]:
            continue
        for index in (res_id, res_id + 1):
            code = codes[index - 1]
            comp = _component(code, namespace, custom)
            staying = comp.atom_name[~comp.leaving]
            if not cyclic and index == 1 and _mol_type(code, namespace, custom) in _NUCLEIC:
                staying = np.append(staying, "OP3")
            if not cyclic and index == n and _mol_type(code, namespace, custom) == "protein":
                staying = np.append(staying, "OXT")
            leaving |= (atoms.res_id == index) & ~np.isin(atoms.atom_name, staying)
    return atoms.select(~leaving)


def _ccd_ligand(codes: Sequence[str], namespace: str, custom: Mapping[str, CustomComponent]) -> _Atoms:
    return _Atoms.concat([_residue(code, i + 1, namespace, custom) for i, code in enumerate(codes)])


def _smiles_ligand(smiles: str, seed: int, res_name: str) -> tuple[_Atoms, CustomComponent]:
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom  # ``AllChem.EmbedMolecule`` is this function

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"could not parse SMILES {smiles!r}")
    mol = Chem.AddHs(mol)
    if rdDistGeom.EmbedMolecule(mol, randomSeed=seed) != 0 and (
        rdDistGeom.EmbedMolecule(mol, useRandomCoords=True, randomSeed=seed) != 0
    ):
        raise ValueError(f"conformer generation failed for SMILES {smiles!r}")

    counts: Counter[str] = Counter()
    names, elements = [], []
    for atom in mol.GetAtoms():
        element = atom.GetSymbol().upper()
        counts[element] += 1
        name = f"{element}{counts[element]}"
        atom.SetProp("name", name)
        names.append(name)
        elements.append(element)
    component = CustomComponent.from_mol(mol, code=res_name, name=smiles)
    n = mol.GetNumAtoms()
    atoms = _Atoms(
        np.asarray(names, str),
        np.asarray(elements, str),
        np.full(n, res_name, dtype=object).astype(str),
        np.ones(n, np.int64),
        mol.GetConformer().GetPositions().astype(np.float32),
        np.array([atom.GetFormalCharge() for atom in mol.GetAtoms()], np.int64),
        np.ones(n, np.int64),
        np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()], np.int64).reshape(-1, 2),
    )
    return atoms.select(atoms.element != "H"), component


def _entity_atoms(
    job: Assembly,
    namespace: str,
    custom: Mapping[str, CustomComponent],
    used_codes: set[str],
) -> tuple[list[_Atoms], set[str], dict[str, CustomComponent]]:
    out: list[_Atoms] = []
    smiles_codes: set[str] = set()
    components: dict[str, CustomComponent] = dict(custom)
    smiles_count = 0
    for entity in job.components:
        if isinstance(entity, Protein | DNA | RNA):
            out.append(
                _polymer(polymer_residues(entity), namespace, custom, mol_type=entity.mol_type, cyclic=entity.cyclic)
            )
        elif isinstance(entity, Ligand) and entity.smiles is not None:
            smiles_count += 1
            while f"l{smiles_count:02d}" in used_codes or f"l{smiles_count:02d}" in smiles_codes:
                smiles_count += 1
            if smiles_count > _MAX_SMILES_LIGANDS:
                raise ValueError("too many SMILES ligands")
            # Lower case, so it cannot collide with a CCD code.
            code = f"l{smiles_count:02d}"
            smiles_codes.add(code)
            atoms, comp = _smiles_ligand(entity.smiles, entity.seed, code)
            components[code] = comp
            out.append(atoms)
        else:
            assert isinstance(entity, Ligand)
            out.append(_ccd_ligand(entity.residues, namespace, custom))
    return out, smiles_codes, components


def build_atom_array_and_components(
    job: Assembly, *, conformer_namespace: str = "protenix2"
) -> tuple[AtomArray, dict[str, CustomComponent]]:
    CAPABILITIES.validate(job.components, bonds=job.bonds)
    custom = collect_components(job.components)
    used_codes = used_component_codes(job.components)
    chains = chains_for_job(job)
    per_entity, smiles_codes, components = _entity_atoms(job, conformer_namespace, custom, used_codes)

    parts, chain_ids, entity_ids, copy_ids, hetero, kinds, cyclic_periods = [], [], [], [], [], [], []
    for chain in chains:
        atoms = per_entity[chain.entity_id]
        entity = job.components[chain.entity_id]
        period = len(entity.sequence) if isinstance(entity, Polymer) and entity.cyclic else 0
        n = len(atoms)
        parts.append(atoms)
        chain_ids.append(np.full(n, chain.chain_id, dtype=object))
        entity_ids.append(np.full(n, str(chain.entity_id + 1), dtype=object))
        copy_ids.append(np.full(n, chain.copy_index + 1, np.int64))
        hetero.append(np.full(n, chain.mol_type not in ("protein", "dna", "rna")))
        kinds.append(np.full(n, chain.mol_type, dtype=object))
        cyclic_periods.append(np.full(n, period, np.int64))
    atoms = _Atoms.concat(parts)
    chain_id = np.concatenate(chain_ids).astype(str)
    entity_id = np.concatenate(entity_ids).astype(str)
    copy_id = np.concatenate(copy_ids)
    is_hetero = np.concatenate(hetero)
    entity_mol_type = np.concatenate(kinds).astype(str)
    cyclic_period = np.concatenate(cyclic_periods)

    if job.bonds:
        smiles_atom_names = {
            chain.chain_id: per_entity[chain.entity_id].atom_name.tolist()
            for chain in chains
            if isinstance(entity := job.components[chain.entity_id], Ligand) and entity.smiles is not None
        }
        bonds = job.named_bonds(smiles_atom_names)
        atoms, kept = _add_covalent_bonds(bonds, atoms, chain_id, conformer_namespace, custom, smiles_codes)
        chain_id, entity_id, copy_id, is_hetero = chain_id[kept], entity_id[kept], copy_id[kept], is_hetero[kept]
        entity_mol_type = entity_mol_type[kept]
        cyclic_period = cyclic_period[kept]

    # ``mse_to_met`` (AlphaFold3 SI 2.1): selenomethionine is read as methionine.
    mse = atoms.res_name == "MSE"
    selenium = mse & (atoms.atom_name == "SE")
    atoms.atom_name = np.where(selenium, "SD", atoms.atom_name)
    atoms.element = np.where(selenium, "S", atoms.element)
    atoms.res_name = np.where(mse, "MET", atoms.res_name)
    is_hetero = is_hetero & ~mse

    array = AtomArray(len(atoms))
    array.coord = np.zeros((len(atoms), 3), np.float32)
    array.chain_id = chain_id
    array.res_id = atoms.res_id
    array.res_name = atoms.res_name
    array.atom_name = atoms.atom_name
    array.element = atoms.element
    array.hetero = is_hetero
    for name, values in (
        ("label_asym_id", chain_id),
        ("auth_asym_id", chain_id),
        ("label_seq_id", atoms.res_id),
        ("label_entity_id", entity_id),
        ("copy_id", copy_id),
        ("entity_mol_type", entity_mol_type),
        ("cyclic_period", cyclic_period),
        ("ref_pos", atoms.ref_pos.astype(np.float32)),
        ("ref_charge", atoms.ref_charge.astype(np.int64)),
        ("ref_mask", atoms.ref_mask.astype(np.int64)),
    ):
        array.set_annotation(name, values)
    pairs = np.unique(np.sort(atoms.bonds, axis=-1), axis=0).astype(np.int64).reshape(-1, 2)
    array.bonds = BondList(len(atoms), np.column_stack([pairs, np.ones(len(pairs), np.int64)]))
    return _annotate(array, conformer_namespace, custom, smiles_codes), components


def build_atom_array(job: Assembly, *, conformer_namespace: str = "protenix2") -> AtomArray:
    return build_atom_array_and_components(job, conformer_namespace=conformer_namespace)[0]


def _add_covalent_bonds(
    bonds: Sequence[NamedBond],
    atoms: _Atoms,
    chain_id: np.ndarray,
    namespace: str,
    custom: Mapping[str, CustomComponent],
    smiles_codes: set[str],
) -> tuple[_Atoms, np.ndarray]:
    existing = {(min(int(i), int(j)), max(int(i), int(j))) for i, j in atoms.bonds}
    bond_count: dict[int, int] = {}
    new = []
    for atom1, atom2 in bonds:
        ends = []
        for c_id, position, atom in (atom1, atom2):
            found = np.flatnonzero((chain_id == c_id) & (atoms.res_id == position) & (atoms.atom_name == atom))
            if not len(found):
                raise ValueError(f"no atom {atom} in chain {c_id} at position {position}")
            ends.append(int(found[0]))
        a, b = ends
        pair = (min(a, b), max(a, b))
        if pair in existing:
            continue
        existing.add(pair)
        new.append((a, b))
        bond_count[a] = bond_count.get(a, 0) + 1
        bond_count[b] = bond_count.get(b, 0) + 1
    if not new:
        return atoms, np.ones(len(atoms), bool)
    atoms.bonds = np.concatenate([atoms.bonds, np.array(new, np.int64).reshape(-1, 2)])
    keep = _displaced(
        atoms, bond_count, residue_starts(chain_id, atoms.res_id, atoms.res_name), namespace, custom, smiles_codes
    )
    return atoms.select(keep), keep


def _annotate(
    array: AtomArray, namespace: str, custom: Mapping[str, CustomComponent], smiles_codes: set[str]
) -> AtomArray:
    res_name, atom_name = array.res_name, array.atom_name
    starts = residue_starts(array.chain_id, array.res_id, array.res_name)

    # Residue type comes from the CCD entry, including for ligands.
    mol_type = np.empty(len(array), dtype="<U7")
    for start, stop in itertools.pairwise(starts):
        mol_type[start:stop] = _mol_type(str(res_name[start]), namespace, custom, smiles_codes)
    array.set_annotation("mol_type", mol_type)

    standard = np.isin(res_name, list(STD_RESIDUES)) & (mol_type != "ligand")
    amino = np.char.str_len(res_name.astype(str)) == 3
    center = (standard & ((amino & (atom_name == "CA")) | (~amino & (atom_name == "C1'")))) | ~standard
    array.set_annotation("center_atom_mask", center.astype(np.int64))

    # ``add_atom_mol_type_mask``: a chain's most common residue type, ties to the larger name.
    chain_starts = residue_starts(array.chain_id)
    chain_type = np.empty(len(array), dtype=object)
    for start, stop in itertools.pairwise(chain_starts):
        counts = sorted(sorted(Counter(mol_type[start:stop].tolist()).items()), key=lambda kv: kv[1])
        chain_type[start:stop] = counts[-1][0]
    array.set_annotation("chain_mol_type", chain_type)
    for kind in ("ligand", "dna", "rna", "protein"):
        array.set_annotation(f"is_{kind}", (chain_type == kind).astype(np.int64))

    glycine = res_name == "GLY"
    distogram = (
        (standard & amino & ~glycine & (atom_name == "CB"))
        | (glycine & (atom_name == "CA"))
        | (np.isin(res_name, _PURINES) & (atom_name == "C4"))
        | (np.isin(res_name, _PYRIMIDINES) & (atom_name == "C2"))
        | (np.isin(res_name, _UNKNOWN_NUCLEOTIDES) & (atom_name == "C1'"))
        | ~standard
    )
    if distogram.sum() != center.sum():
        for start, stop in itertools.pairwise(starts):
            if not distogram[start:stop].any():
                distogram[start] = True
    array.set_annotation("distogram_rep_atom_mask", distogram.astype(np.int64))
    plddt = standard & ((atom_name == "CA") | (atom_name == "C1'"))
    array.set_annotation("plddt_m_rep_atom_mask", plddt.astype(np.int64))

    canonical = np.empty(len(array), dtype="<U3")
    for start, stop in itertools.pairwise(starts):
        canonical[start:stop] = _canonical(str(res_name[start]), str(mol_type[start]), namespace, custom, smiles_codes)
    array.set_annotation("cano_seq_resname", canonical)

    tokatom = np.zeros(len(array), np.int64)
    for i in range(len(array)):
        order = RES_ATOMS.get(str(res_name[i]))
        if mol_type[i] != "ligand" and order is not None:
            if str(atom_name[i]) not in order:
                raise ValueError(f"atom {atom_name[i]} is not a {res_name[i]} atom")
            tokatom[i] = order[str(atom_name[i])]
    array.set_annotation("tokatom_idx", tokatom)
    modified = ~np.isin(res_name, list(STD_RESIDUES)) & (mol_type != "ligand")
    array.set_annotation("modified_res_mask", modified.astype(np.int64))

    # Assign chain IDs in input order and sort entity IDs as strings before counting copies.
    entity = array.get_annotation("label_entity_id")
    entity_rank = {e: i for i, e in enumerate(np.sort(np.unique(entity)))}
    asym = np.zeros(len(array), np.int64)
    entity_int = np.zeros(len(array), np.int64)
    sym = np.zeros(len(array), np.int64)
    seen: Counter[str] = Counter()
    for index, (start, stop) in enumerate(itertools.pairwise(chain_starts)):
        asym[start:stop] = index
        entity_int[start:stop] = entity_rank[entity[start]]
        sym[start:stop] = seen[entity[start]]
        seen[entity[start]] += 1
    array.set_annotation("asym_id_int", asym)
    array.set_annotation("entity_id_int", entity_int)
    array.set_annotation("sym_id_int", sym)

    # ``add_ref_space_uid``: one conformer per (chain, residue), numbered in sorted order.
    pairs = np.stack([asym, array.res_id.astype(np.int64)], axis=-1)
    _, uid = np.unique(pairs, axis=0, return_inverse=True)
    array.set_annotation("ref_space_uid", uid.reshape(-1).astype(np.int64))
    return array


def _canonical(
    res_name: str,
    mol_type: str,
    namespace: str,
    custom: Mapping[str, CustomComponent],
    smiles_codes: set[str],
) -> str:
    letter = _one_letter_code(res_name, namespace, custom, smiles_codes)
    if letter is None or len(letter) != 1:
        letter = "X" if mol_type == "protein" else "N"
    if mol_type == "protein":
        return PROTEIN_STD_ONE_TO_THREE.get(letter, "UNK")
    if mol_type == "dna":
        name = "D" + letter
        return name if name in DNA_STD_RESIDUES else "DN"
    if mol_type == "rna":
        return letter if letter in RNA_STD_RESIDUES else "N"
    return "UNK"
