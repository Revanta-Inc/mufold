from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from mufold.ccd import Component
from mufold.job import DNA, RNA, Assembly, Bond, Entry, Ligand, Protein, resolved_chain_ids
from mufold.models.boltz2.data import const
from mufold.models.boltz2.data.constraints import (
    CONSTRAINT_DTYPES,
    Affinity,
    Constraint,
    Contact,
    Pocket,
    residue_constraints,
)
from mufold.models.boltz2.data.mols import CCDMol, MolStore, mol_store
from mufold.models.boltz2.data.msa import ChainMSA, chain_msa_from_a3m
from mufold.models.boltz2.data.templates import Template as BoltzTemplate
from mufold.requests import InputCapabilities, auto_ligand_code, collect_components, used_component_codes
from mufold.templates import query_positions, template_chain

if TYPE_CHECKING:
    from mufold import AtomArray

__all__ = [
    "ATOM",
    "BOND",
    "CAPABILITIES",
    "CHAIN",
    "RESIDUE",
    "AffinityInfo",
    "ChainInfo",
    "Structure",
    "Target",
    "build_target",
    "smiles_to_mol",
    "to_atom_array",
    "with_coords",
]

CAPABILITIES = InputCapabilities(smiles=True, templates=True, conditioning=True, cyclic=True, rna_msa=False)

# boltz/data/types.py record dtypes (StructureV2).
ATOM = np.dtype(
    [
        ("name", "<U4"),
        ("coords", "3f4"),
        ("is_present", "?"),
        ("bfactor", "f4"),
        ("plddt", "f4"),
    ]
)
BOND = np.dtype(
    [
        ("chain_1", "i4"),
        ("chain_2", "i4"),
        ("res_1", "i4"),
        ("res_2", "i4"),
        ("atom_1", "i4"),
        ("atom_2", "i4"),
        ("type", "i1"),
    ]
)
RESIDUE = np.dtype(
    [
        ("name", "<U5"),
        ("res_type", "i1"),
        ("res_idx", "i4"),
        ("atom_idx", "i4"),
        ("atom_num", "i4"),
        ("atom_center", "i4"),
        ("atom_disto", "i4"),
        ("is_standard", "?"),
        ("is_present", "?"),
    ]
)
CHAIN = np.dtype(
    [
        ("name", "<U5"),
        ("mol_type", "i1"),
        ("entity_id", "i4"),
        ("sym_id", "i4"),
        ("asym_id", "i4"),
        ("atom_idx", "i4"),
        ("atom_num", "i4"),
        ("res_idx", "i4"),
        ("res_num", "i4"),
        ("cyclic_period", "i4"),
    ]
)

type PocketConstraint = tuple[int, list[tuple[int, int]], float, bool]
type ContactConstraint = tuple[tuple[int, int], tuple[int, int], float, bool]


@dataclass(frozen=True, slots=True)
class Structure:
    """``StructureV2`` for a single conformer: the coords table is ``atoms["coords"]``."""

    atoms: np.ndarray  # ATOM
    bonds: np.ndarray  # BOND
    residues: np.ndarray  # RESIDUE
    chains: np.ndarray  # CHAIN


@dataclass(frozen=True, slots=True)
class ChainInfo:
    asym_id: int
    name: str
    mol_type: int
    entity_id: int
    num_residues: int
    msa: "ChainMSA | None"


@dataclass(frozen=True, slots=True)
class AffinityInfo:
    chain_id: int
    mw: float


@dataclass(frozen=True)
class Target:
    structure: Structure
    residue_constraints: dict[str, np.ndarray]
    chains: tuple[ChainInfo, ...]
    sequences: dict[int, str]  # entity id -> raw polymer sequence
    pocket_constraints: list[PocketConstraint] = field(default_factory=list)
    contact_constraints: list[ContactConstraint] = field(default_factory=list)
    affinity: AffinityInfo | None = None
    extra_mols: dict[str, CCDMol] = field(default_factory=dict)
    components: Mapping[str, Component] = field(default_factory=dict)
    templates: tuple[BoltzTemplate, ...] = ()  # the job's, for D2's template features
    method: str | None = None

    @property
    def chain_names(self) -> dict[str, int]:
        return {c.name: c.asym_id for c in self.chains}


# Parsing, one residue / chain at a time ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Residue:
    name: str
    type: int
    idx: int
    atom_names: list[str]
    bonds: list[tuple[int, int, int]]
    atom_center: int
    atom_disto: int
    is_standard: bool
    constraints: dict[str, np.ndarray] | None = None


@dataclass(frozen=True, slots=True)
class _Chain:
    entity: int
    type: int
    residues: list[_Residue]
    cyclic_period: int
    sequence: str | None = None
    affinity: bool = False
    affinity_mw: float | None = None


def _remove_hs(mol: Any) -> Any:
    from rdkit import Chem

    params = Chem.RemoveHsParameters()
    params.removeIsotopes = True
    return Chem.RemoveHs(mol, params, sanitize=False)


def parse_ccd_residue(name: str, ref_mol: Any, res_idx: int, *, drop_leaving_atoms: bool = False) -> _Residue:
    from rdkit.Chem.rdMolDescriptors import CalcNumHeavyAtoms

    unk_prot_id = const.unk_token_ids["PROTEIN"]
    n_heavy = CalcNumHeavyAtoms(ref_mol)
    if n_heavy == 0:
        raise ValueError(f"CCD component {name!r} has no heavy atoms")
    # A single heavy atom (an ion, water): no bonds, no constraints.
    if n_heavy == 1:
        atom = next(a for a in ref_mol.GetAtoms() if a.GetAtomicNum() != 1)
        return _Residue(name, unk_prot_id, res_idx, [atom.GetProp("name")], [], 0, 0, False)

    atom_names: list[str] = []
    idx_map: dict[int, int] = {}
    for i, atom in enumerate(ref_mol.GetAtoms()):
        if atom.GetAtomicNum() == 1:
            continue
        if drop_leaving_atoms and int(atom.GetProp("leaving_atom")):
            continue
        idx_map[i] = len(atom_names)
        atom_names.append(atom.GetProp("name"))

    unk_bond = const.bond_type_ids[const.unk_bond_type]
    bonds = []
    for bond in ref_mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i not in idx_map or j not in idx_map:
            continue
        i, j = idx_map[i], idx_map[j]
        bond_type = const.bond_type_ids.get(bond.GetBondType().name, unk_bond)
        bonds.append((min(i, j), max(i, j), bond_type))

    constraints = residue_constraints(ref_mol, idx_map)
    return _Residue(name, unk_prot_id, res_idx, atom_names, bonds, 0, 0, False, constraints)


def parse_polymer(
    sequence: Sequence[str],
    raw_sequence: str,
    entity: int,
    chain_type: int,
    cyclic: bool,
    store: MolStore | Callable[[], MolStore],
    *,
    custom: Mapping[str, Component] | None = None,
    extra_mols: dict[str, CCDMol] | None = None,
) -> _Chain:
    resolve_store: Callable[[], MolStore] = (lambda: store) if isinstance(store, MolStore) else store
    custom = custom or {}
    residues = []
    for res_idx, res_name in enumerate(sequence):
        res_corrected = res_name if res_name != "MSE" else "MET"  # map MSE to MET
        if res_corrected not in const.token_ids:
            if res_corrected in custom:
                ref_mol = custom[res_corrected].to_rdkit(conformer=True)
                if ref_mol.GetNumConformers() == 0:
                    raise ValueError(f"CCD component {res_corrected!r} has atoms without coordinates")
                if extra_mols is not None:
                    extra_mols[res_corrected] = CCDMol.from_rdkit(res_corrected, _remove_hs(ref_mol), keep_binary=False)
            else:
                ref_mol = resolve_store()[res_corrected].rdkit()
            residues.append(
                parse_ccd_residue(
                    res_corrected,
                    ref_mol,
                    res_idx,
                    drop_leaving_atoms=True,
                )
            )
            continue
        active_store = resolve_store()
        if res_corrected not in active_store:
            raise ValueError(f"CCD component {res_corrected} not found!")
        residues.append(
            _Residue(
                name=res_corrected,
                type=const.token_ids[res_corrected],
                idx=res_idx,
                atom_names=list(const.ref_atoms[res_corrected]),
                bonds=[],
                atom_center=const.res_to_center_atom_id[res_corrected],
                atom_disto=const.res_to_disto_atom_id[res_corrected],
                is_standard=True,
            )
        )
    return _Chain(
        entity=entity,
        type=chain_type,
        residues=residues,
        cyclic_period=len(sequence) if cyclic else 0,
        sequence=raw_sequence,
    )


def compute_3d_conformer(mol: Any, seed: int, version: str = "v3") -> bool:
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom, rdForceFieldHelpers

    options = rdDistGeom.ETKDGv3() if version == "v3" else rdDistGeom.ETKDGv2()
    options.clearConfs = False
    options.randomSeed = seed
    conf_id = -1
    try:
        conf_id = rdDistGeom.EmbedMolecule(mol, options)
        if conf_id == -1:
            smiles = Chem.MolToSmiles(Chem.RemoveHs(mol))
            print(
                f"WARNING: RDKit ETKDGv3 failed to generate a conformer for molecule "
                f"{smiles}, so the program will start with random coordinates. "
                f"Note that the performance of the model under this behavior was not tested."
            )
            options.useRandomCoords = True
            conf_id = rdDistGeom.EmbedMolecule(mol, options)
        rdForceFieldHelpers.UFFOptimizeMolecule(mol, confId=conf_id, maxIters=1000)
    except (RuntimeError, ValueError):  # force-field or sanitization issue
        pass
    if conf_id != -1:
        conformer = mol.GetConformer(conf_id)
        conformer.SetProp("name", "Computed")
        conformer.SetProp("coord_generation", f"ETKDG{version}")
        return True
    return False


def smiles_to_mol(smiles: str, *, seed: int) -> Any:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"could not parse SMILES {smiles!r}")
    mol = Chem.AddHs(mol)
    canonical_order = Chem.CanonicalRankAtoms(mol)
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    for atom, can_idx in zip(mol.GetAtoms(), canonical_order, strict=True):
        atom_name = atom.GetSymbol().upper() + str(can_idx + 1)
        if len(atom_name) > 4:
            raise ValueError(f"{smiles} has an atom with a name longer than 4 characters: {atom_name}.")
        atom.SetProp("name", atom_name)
    if not compute_3d_conformer(mol, seed):
        raise ValueError(f"Failed to compute 3D conformer for {smiles}")
    return mol


def standardize(smiles: str) -> tuple[str, list[int | None]]:
    """`smiles` standardized as the reference does, and the index each atom of ``Chem.MolFromSmiles(smiles)`` has
    in the result, None where standardizing drops it."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    try:
        from chembl_structure_pipeline.exclude_flag import (  # ty: ignore[import-not-found]
            exclude_flag,
        )
        from chembl_structure_pipeline.standardizer import (  # ty: ignore[import-not-found]
            standardize_mol,
        )
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError(
            "affinity for a SMILES ligand standardizes it with chembl_structure_pipeline, "
            "as the reference does; install it (pip install chembl_structure_pipeline)"
        ) from err

    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    for atom in mol.GetAtoms():
        atom.SetIntProp("origin", atom.GetIdx())
    source = Chem.RemoveHs(Chem.Mol(mol))
    if exclude_flag(mol, includeRDKitSanitization=False):
        raise ValueError("Molecule is excluded")
    mol.UpdatePropertyCache(strict=False)  # The fragment chooser reads implicit valences, which sanitize=False skips.
    mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
    mol = standardize_mol(mol)
    smiles = Chem.MolToSmiles(mol)
    if Chem.MolFromSmiles(smiles) is None:
        raise ValueError("Molecule is broken")
    written = [mol.GetAtomWithIdx(i) for i in mol.GetPropsAsDict(True, True)["_smilesAtomOutputOrder"]]
    index = {atom.GetIntProp("origin"): i for i, atom in enumerate(written) if atom.HasProp("origin")}
    return smiles, [index.get(atom.GetIntProp("origin")) for atom in source.GetAtoms()]


def _mol_weight(mol: Any) -> float:
    from rdkit.Chem import Descriptors

    return float(Descriptors.MolWt(mol))  # ty: ignore[missing-attribute]


def _check_affinity_size(num_atoms: int) -> None:
    if num_atoms > 128:
        raise ValueError(
            "The ligand for affinity is too large, ligands with more than 128 atoms are not "
            "supported in the affinity prediction module"
        )
    if num_atoms > 56:
        print(
            "WARNING: the ligand used for affinity calculation is larger than 56 heavy-atoms, "
            "which was the maximum during training, therefore the affinity output might be "
            "inaccurate."
        )


# The job -----------------------------------------------------------------------------------------


def _validate_component(comp: Component) -> None:
    if len(comp.code) > 5:
        raise ValueError(f"component code {comp.code!r} exceeds Boltz-2's 5-char limit")
    heavy_names = comp.atom_name[comp.heavy_mask()].tolist()
    too_long = [name for name in heavy_names if len(name) > 4]
    if too_long:
        raise ValueError(f"component {comp.code!r} has atom names exceeding 4 chars: {too_long[:3]}")


def _group_key(entry: Entry, *, seed_override: int | None = None) -> tuple[Any, ...]:
    if isinstance(entry, Ligand):
        if entry.smiles is not None:
            return ("ligand", entry.smiles) if seed_override is not None else ("ligand", entry.smiles, entry.seed)
        codes = entry.ccd_codes
        return ("ligand", codes[0] if len(codes) == 1 else str(list(codes)))
    mods = tuple((m.position, m.code) for m in entry.modifications)
    return (entry.mol_type, entry.sequence, mods, entry.cyclic)


def _protein_templates(
    job: Assembly,
    assigned_ids: Sequence[tuple[str, ...]],
    explicit_names: set[str],
) -> list[BoltzTemplate]:
    from mufold.atom_array import get_residue_starts

    out: list[BoltzTemplate] = []
    taken = set(explicit_names)
    for entry, entry_ids in zip(job.components, assigned_ids, strict=True):
        if not isinstance(entry, Protein) or not entry.templates:
            continue
        for idx, tmpl in enumerate(entry.templates):
            clean = template_chain(tmpl.atoms, tmpl.chain_id)
            starts = get_residue_starts(clean)
            numbers = clean.res_id[starts]
            positions = query_positions(numbers, len(entry.sequence), residue_map=tmpl.residue_map)
            rmap = {int(n): int(p) + 1 for n, p in zip(numbers, positions, strict=True) if p >= 0}
            for cid in entry_ids:
                base = tmpl.name or f"template_{cid}_{idx}"
                name = base
                suffix = 0
                while name in taken:
                    suffix += 1
                    name = f"{base}_{cid}_{idx}_{suffix}"
                taken.add(name)
                out.append(
                    BoltzTemplate(
                        structure=clean,
                        chain_id=cid,
                        template_id=tmpl.chain_id,
                        force=tmpl.force,
                        threshold=tmpl.threshold,
                        name=name,
                        residue_map=rmap,
                    )
                )
    return out


def build_target(
    job: Assembly,
    *,
    constraints: Sequence[Constraint] = (),
    templates: Sequence[BoltzTemplate] = (),
    affinity: Affinity | str | None = None,
    method: str | None = None,
    store: MolStore | None = None,
    seed: int | None = None,
) -> Target:
    """`parse_boltz_schema(..., boltz_2=True)` for a typed job."""
    from rdkit import rdBase
    from rdkit.Chem.rdMolDescriptors import CalcNumHeavyAtoms

    CAPABILITIES.validate(
        job.components, bonds=job.bonds, templates=templates, conditioning=constraints or method or None
    )
    if method is not None and method.lower() not in const.method_types_ids:
        raise ValueError(f"Method {method} not supported. Supported: {list(const.method_types_ids)}")
    custom = collect_components(job.components)
    for comp in custom.values():
        _validate_component(comp)
    used_codes = used_component_codes(job.components)
    assigned_ids = resolved_chain_ids(job)
    for entry_ids in assigned_ids:
        for cid in entry_ids:
            if len(cid) > 5:
                raise ValueError(f"chain id {cid!r} exceeds Boltz-2's 5-char limit")

    loaded_store: MolStore | None = store

    def get_store() -> MolStore:
        nonlocal loaded_store
        if loaded_store is None:
            loaded_store = mol_store()
        return loaded_store

    blocker = rdBase.BlockLogs()  # noqa: F841

    # Group entries that share type and sequence into entities, in first-seen order.
    groups: dict[tuple[str, Any], list[tuple[Entry, tuple[str, ...]]]] = {}
    chain_type_of: dict[str, str] = {}
    for entry, entry_ids in zip(job.components, assigned_ids, strict=True):
        groups.setdefault(_group_key(entry, seed_override=seed), []).append((entry, entry_ids))
        for chain_id in entry_ids:
            chain_type_of[chain_id] = entry.mol_type

    affinity_ligands = set()
    if affinity is not None:
        binder = affinity if isinstance(affinity, str) else affinity.binder
        if binder not in chain_type_of:
            raise ValueError(f"Could not find binder with name {binder} in the input!")
        if chain_type_of[binder] != "ligand":
            raise ValueError(f"Chain {binder} is not a ligand! Affinity is currently only supported for ligands.")
        affinity_ligands.add(binder)

    extra_mols: dict[str, CCDMol] = {}
    components: dict[str, Component] = dict(custom)
    chains: dict[str, _Chain] = {}
    smiles_atom_names: dict[str, Sequence[str | None]] = {}
    chain_to_msa: dict[str, ChainMSA | None] = {}
    entity_to_seq: dict[int, str] = {}
    species_ids: dict[str, int] = {}
    ligand_id = 1
    for entity_id, items in enumerate(groups.values()):
        first = items[0][0]
        ids = [chain_id for _, entry_ids in items for chain_id in entry_ids]
        if len(ids) == 1:
            is_affinity = ids[0] in affinity_ligands
        elif any(x in affinity_ligands for x in ids):
            raise ValueError("Cannot compute affinity for a ligand that has multiple copies!")
        else:
            is_affinity = False

        msa: ChainMSA | None = None
        if isinstance(first, Protein):
            for item, _ in items:
                assert isinstance(item, Protein)
                if (item.unpaired_msa, item.paired_msa) != (first.unpaired_msa, first.paired_msa):
                    raise ValueError("All proteins with the same sequence must share the same MSA!")
            msa = chain_msa_from_a3m(first.unpaired_msa, first.paired_msa, species_ids=species_ids)

        if isinstance(first, Protein | DNA | RNA):
            token_map = {
                "protein": const.prot_letter_to_token,
                "dna": const.dna_letter_to_token,
                "rna": const.rna_letter_to_token,
            }[first.mol_type]
            unk_token = const.unk_token[first.mol_type.upper()]
            entity_to_seq[entity_id] = first.sequence
            seq = [token_map.get(c, unk_token) for c in first.sequence]
            for mod in first.modifications:
                seq[mod.position - 1] = mod.code
            parsed = parse_polymer(
                seq,
                first.sequence,
                entity_id,
                const.chain_type_ids[first.mol_type.upper()],
                first.cyclic,
                get_store,
                custom=custom,
                extra_mols=extra_mols,
            )
        elif first.smiles is None:
            parts = first.ccd_parts
            if is_affinity and len(parts) > 1:
                raise ValueError("Cannot compute affinity for multi residue ligands!")
            residues, affinity_mw = [], None
            for res_idx, part in enumerate(parts):
                comp = part if isinstance(part, Component) else custom.get(part)
                if comp is not None:
                    ref_mol = comp.to_rdkit(conformer=True)
                    if ref_mol.GetNumConformers() == 0:
                        raise ValueError(f"CCD component {comp.code!r} has atoms without coordinates")
                    mol_no_h = _remove_hs(ref_mol)
                    if is_affinity:
                        affinity_mw = _mol_weight(ref_mol)
                        _check_affinity_size(CalcNumHeavyAtoms(ref_mol))
                    extra_mols[comp.code] = CCDMol.from_rdkit(comp.code, mol_no_h, keep_binary=False)
                    residues.append(parse_ccd_residue(comp.code, ref_mol, res_idx))
                    continue
                assert isinstance(part, str)
                active_store = get_store()
                if part not in active_store:
                    raise ValueError(f"CCD component {part} not found!")
                ref_mol = active_store[part].rdkit()
                if is_affinity:
                    affinity_mw = _mol_weight(ref_mol)
                    _check_affinity_size(ref_mol.GetNumAtoms())
                residues.append(parse_ccd_residue(part, ref_mol, res_idx))
            parsed = _Chain(
                entity_id,
                const.chain_type_ids["NONPOLYMER"],
                residues,
                0,
                None,
                is_affinity,
                affinity_mw,
            )
        else:
            smiles, moved = standardize(first.smiles) if is_affinity else (first.smiles, None)
            mol = smiles_to_mol(smiles, seed=first.seed if seed is None else seed)
            mol_no_h = _remove_hs(mol)
            if is_affinity:
                _check_affinity_size(CalcNumHeavyAtoms(mol))
            affinity_mw = _mol_weight(mol) if is_affinity else None
            name = auto_ligand_code((*extra_mols, *used_codes), prefix="LIG", start=ligand_id)
            if len(name) > 5:
                name = auto_ligand_code((*extra_mols, *used_codes), prefix="L", start=1)
            if len(name) > 5:
                raise ValueError(f"SMILES ligand code {name!r} exceeds Boltz-2's 5-char limit")
            extra_mols[name] = CCDMol.from_rdkit(name, mol_no_h, keep_binary=False)
            components[name] = Component.from_mol(mol, code=name, name=smiles)
            residue = parse_ccd_residue(name, mol, 0)
            names: Sequence[str | None] = residue.atom_names
            if moved is not None:
                names = [None if index is None else residue.atom_names[index] for index in moved]
            smiles_atom_names.update(dict.fromkeys(ids, names))
            ligand_id += 1
            parsed = _Chain(
                entity_id,
                const.chain_type_ids["NONPOLYMER"],
                [residue],
                0,
                None,
                is_affinity,
                affinity_mw,
            )

        for chain_id in ids:
            chains[chain_id] = parsed
            chain_to_msa[chain_id] = msa

    structure, residue_cons, atom_idx_map, affinity_info = _tables(chains)
    chain_to_idx = {name: i for i, name in enumerate(chains)}

    connections, pockets, contacts = [], [], []
    for (c1, r1, a1), (c2, r2, a2) in job.named_bonds(smiles_atom_names):
        i_c1, i_r1, i_a1 = _lookup(atom_idx_map, (c1, r1 - 1, a1))  # 1-indexed
        i_c2, i_r2, i_a2 = _lookup(atom_idx_map, (c2, r2 - 1, a2))
        connections.append((i_c1, i_c2, i_r1, i_r2, i_a1, i_a2, const.bond_type_ids["COVALENT"]))
    for constraint in constraints:
        if isinstance(constraint, Bond):
            raise TypeError("pass covalent Bond objects on Assembly.bonds, not constraints=")
        if isinstance(constraint, Pocket):
            if constraint.binder not in chain_to_idx:
                raise ValueError(f"pocket binder {constraint.binder} is not a chain of the job")
            token_ids = [_token_spec(c, r, chain_to_idx, atom_idx_map, chains) for c, r in constraint.contacts]
            pockets.append(
                (
                    chain_to_idx[constraint.binder],
                    token_ids,
                    float(constraint.max_distance),
                    bool(constraint.force),
                )
            )
        elif isinstance(constraint, Contact):
            contacts.append(
                (
                    _token_spec(*constraint.token1, chain_to_idx, atom_idx_map, chains),
                    _token_spec(*constraint.token2, chain_to_idx, atom_idx_map, chains),
                    float(constraint.max_distance),
                    bool(constraint.force),
                )
            )
        else:
            raise ValueError(f"Invalid constraint: {constraint}")

    if connections:  # bond constraints follow the residues' own bonds, as in schema.py
        extra = np.array(connections, dtype=BOND)
        structure = replace(structure, bonds=np.concatenate([structure.bonds, extra]))

    chain_infos = tuple(
        ChainInfo(
            asym_id=int(row["asym_id"]),
            name=str(row["name"]),
            mol_type=int(row["mol_type"]),
            entity_id=int(row["entity_id"]),
            num_residues=int(row["res_num"]),
            msa=chain_to_msa[str(row["name"])],
        )
        for row in structure.chains
    )
    for tmpl in templates:
        if not isinstance(tmpl, BoltzTemplate):
            raise TypeError(
                f"templates= expects mufold.models.boltz2.data.templates.Template objects, not {type(tmpl).__name__}; "
                "pass mufold.Template objects on Protein(..., templates=[...])"
            )
    n_protein_templates = sum(
        len(entry.templates) * len(entry_ids)
        for entry, entry_ids in zip(job.components, assigned_ids, strict=True)
        if isinstance(entry, Protein)
    )
    explicit_names = {t.resolved_name(i) for i, t in enumerate(templates, start=n_protein_templates)}
    all_templates = (*_protein_templates(job, assigned_ids, explicit_names), *templates)
    return Target(
        structure=structure,
        residue_constraints=residue_cons,
        chains=chain_infos,
        sequences=entity_to_seq,
        pocket_constraints=pockets,
        contact_constraints=contacts,
        affinity=affinity_info,
        extra_mols=extra_mols,
        components=components,
        templates=all_templates,
        method=method,
    )


def _lookup(atom_idx_map: Mapping[tuple[str, int, str], tuple[int, int, int]], key: tuple) -> tuple:
    try:
        return atom_idx_map[key]
    except KeyError:
        chain, res, atom = key
        raise ValueError(f"no atom {atom} in residue {res + 1} of chain {chain}") from None


def _token_spec(
    chain_name: str,
    residue_index_or_atom_name: int | str,
    chain_to_idx: Mapping[str, int],
    atom_idx_map: Mapping[tuple[str, int, str], tuple[int, int, int]],
    chains: Mapping[str, _Chain],
) -> tuple[int, int]:
    """(asym, atom index) for a ligand, (asym, 0-based residue) else."""
    if chain_name not in chains:
        raise ValueError(f"no chain {chain_name} in the job")
    if chains[chain_name].type == const.chain_type_ids["NONPOLYMER"]:
        # Non-polymer chains are indexed by atom name, in their first residue.
        _, _, atom_idx = _lookup(atom_idx_map, (chain_name, 0, residue_index_or_atom_name))
        return (chain_to_idx[chain_name], atom_idx)
    length = len(chains[chain_name].residues)
    if residue_index_or_atom_name not in range(1, length + 1):
        raise ValueError(
            f"no residue {residue_index_or_atom_name!r} in chain {chain_name}, whose residues are 1 to {length}"
        )
    return chain_to_idx[chain_name], int(residue_index_or_atom_name) - 1


def _tables(
    chains: Mapping[str, _Chain],
) -> tuple[Structure, dict[str, np.ndarray], dict, AffinityInfo | None]:
    atom_data, bond_data, res_data, chain_data = [], [], [], []
    constraint_data: dict[str, list] = {name: [] for name in CONSTRAINT_DTYPES}
    atom_idx = res_idx = 0
    sym_count: dict[int, int] = {}
    atom_idx_map: dict[tuple[str, int, str], tuple[int, int, int]] = {}
    affinity_info = None

    for asym_id, (chain_name, chain) in enumerate(chains.items()):
        atom_num = sum(len(res.atom_names) for res in chain.residues)
        if chain.affinity and affinity_info is not None:
            raise ValueError("Cannot compute affinity for multiple ligands!")
        if chain.affinity:
            affinity_info = AffinityInfo(chain_id=asym_id, mw=float(chain.affinity_mw or 0.0))

        sym_id = sym_count.get(chain.entity, 0)
        chain_data.append(
            (
                chain_name,
                chain.type,
                chain.entity,
                sym_id,
                asym_id,
                atom_idx,
                atom_num,
                res_idx,
                len(chain.residues),
                chain.cyclic_period,
            )
        )
        sym_count[chain.entity] = sym_id + 1

        for res in chain.residues:
            res_data.append(
                (
                    res.name,
                    res.type,
                    res.idx,
                    atom_idx,
                    len(res.atom_names),
                    atom_idx + res.atom_center,
                    atom_idx + res.atom_disto,
                    res.is_standard,
                    True,
                )
            )
            for name, table in (res.constraints or {}).items():
                for row in table:
                    shifted = row.copy()
                    shifted["atom_idxs"] = row["atom_idxs"] + atom_idx
                    constraint_data[name].append(shifted)
            for a1, a2, bond_type in res.bonds:
                bond_data.append((asym_id, asym_id, res_idx, res_idx, atom_idx + a1, atom_idx + a2, bond_type))
            for atom_name in res.atom_names:
                atom_idx_map[(chain_name, res.idx, atom_name)] = (asym_id, res_idx, atom_idx)
                atom_data.append((atom_name, (0.0, 0.0, 0.0), True, 0.0, 1.0))
                atom_idx += 1
            res_idx += 1

    constraints = {
        name: np.array(rows, dtype=CONSTRAINT_DTYPES[name]) if rows else np.zeros(0, CONSTRAINT_DTYPES[name])
        for name, rows in constraint_data.items()
    }
    structure = Structure(
        atoms=np.array(atom_data, dtype=ATOM),
        bonds=np.array(bond_data, dtype=BOND),
        residues=np.array(res_data, dtype=RESIDUE),
        chains=np.array(chain_data, dtype=CHAIN),
    )
    return structure, constraints, atom_idx_map, affinity_info


# After prediction --------------------------------------------------------------------------------


def with_coords(target: Target, coords: np.ndarray) -> Target:
    structure = target.structure
    atoms = structure.atoms.copy()
    atoms["coords"] = np.asarray(coords, np.float32).reshape(len(atoms), 3)
    atoms["is_present"] = True
    residues = structure.residues.copy()
    residues["is_present"] = True
    return replace(target, structure=replace(structure, atoms=atoms, residues=residues))


def to_atom_array(target: Target, coords: np.ndarray | None = None, *, store: MolStore | None = None) -> "AtomArray":
    from mufold import AtomArray

    s = target.structure
    atoms = AtomArray(len(s.atoms))
    atoms.coord = s.atoms["coords"] if coords is None else np.asarray(coords, np.float32)
    kinds = {v: k.lower() for k, v in const.chain_type_ids.items()}
    chain_id = np.empty(len(s.atoms), dtype="U5")
    res_id = np.zeros(len(s.atoms), int)
    res_name = np.empty(len(s.atoms), dtype="U5")
    element = np.empty(len(s.atoms), dtype="U2")
    entity_id = np.empty(len(s.atoms), dtype="U8")
    mol_type = np.empty(len(s.atoms), dtype="U10")
    hetero = np.zeros(len(s.atoms), bool)
    from rdkit.Chem import GetPeriodicTable

    table = GetPeriodicTable()
    for chain in s.chains:
        for res in s.residues[chain["res_idx"] : chain["res_idx"] + chain["res_num"]]:
            sl = slice(res["atom_idx"], res["atom_idx"] + res["atom_num"])
            name = str(res["name"])
            mol = target.extra_mols.get(name)
            if mol is None:
                if store is None:
                    store = mol_store()
                mol = store[name]
            chain_id[sl] = chain["name"]
            res_id[sl] = res["res_idx"] + 1
            res_name[sl] = name
            entity_id[sl] = str(chain["entity_id"])
            mol_type[sl] = kinds[int(chain["mol_type"])]
            hetero[sl] = chain["mol_type"] == const.chain_type_ids["NONPOLYMER"]
            for k, atom_name in enumerate(s.atoms["name"][sl], start=sl.start):
                z = int(mol.element[mol.name_to_index[str(atom_name)]])
                element[k] = table.GetElementSymbol(z).upper()
    atoms.chain_id = chain_id
    atoms.res_id = res_id
    atoms.res_name = res_name
    atoms.atom_name = s.atoms["name"]
    atoms.element = element
    atoms.hetero = hetero
    atoms.set_annotation("entity_id", entity_id)
    atoms.set_annotation("mol_type", mol_type)
    return atoms
