import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from mufold.ccd import Component
from mufold.job import Assembly, Entry, Ligand, Protein, resolved_chain_ids
from mufold.models.nesso1.data import const
from mufold.models.nesso1.data.ccd import CCDMol, CCDStore, ccd_store
from mufold.requests import InputCapabilities

__all__ = [
    "CAPABILITIES",
    "CONFORMER_SEED",
    "Atom",
    "Bond",
    "Chain",
    "ChainInfo",
    "Coords",
    "Ensemble",
    "Interface",
    "Record",
    "Residue",
    "Structure",
    "Target",
    "build_structure",
    "ligand_mol",
    "standard_residue_atoms",
]

CAPABILITIES = InputCapabilities(
    frozenset(("protein", "ligand")), smiles=True, templates=False, cyclic=False, modifications=False, bonds=False
)

# ETKDG seed for SMILES ligands.
CONFORMER_SEED = 42

# ``types.py``'s structured dtypes, unchanged.
Atom = [
    ("name", np.dtype("<U4")),
    ("coords", np.dtype("3f4")),
    ("is_present", np.dtype("?")),
    ("element", np.dtype("i1")),
    ("charge", np.dtype("f4")),
]
Bond = [
    ("chain_1", np.dtype("i4")),
    ("chain_2", np.dtype("i4")),
    ("res_1", np.dtype("i4")),
    ("res_2", np.dtype("i4")),
    ("atom_1", np.dtype("i4")),
    ("atom_2", np.dtype("i4")),
    ("type", np.dtype("i1")),
]
Residue = [
    ("name", np.dtype("<U5")),
    ("res_type", np.dtype("i1")),
    ("res_idx", np.dtype("i4")),
    ("atom_idx", np.dtype("i4")),
    ("atom_num", np.dtype("i4")),
    ("atom_center", np.dtype("i4")),
    ("atom_disto", np.dtype("i4")),
    ("is_standard", np.dtype("?")),
    ("is_present", np.dtype("?")),
]
Chain = [
    ("name", np.dtype("<U5")),
    ("mol_type", np.dtype("i1")),
    ("entity_id", np.dtype("i4")),
    ("sym_id", np.dtype("i4")),
    ("asym_id", np.dtype("i4")),
    ("atom_idx", np.dtype("i4")),
    ("atom_num", np.dtype("i4")),
    ("res_idx", np.dtype("i4")),
    ("res_num", np.dtype("i4")),
]
Interface = [("chain_1", np.dtype("i4")), ("chain_2", np.dtype("i4"))]
Coords = [("coords", np.dtype("3f4"))]
Ensemble = [("atom_coord_idx", np.dtype("i4")), ("atom_num", np.dtype("i4"))]


@dataclass(frozen=True)
class ChainInfo:
    chain_name: str
    msa_id: str | int


@dataclass(frozen=True)
class Record:
    chains: list[ChainInfo]
    binder_asym_id: int | None = None


@dataclass(frozen=True)
class Structure:
    atoms: np.ndarray
    bonds: np.ndarray
    residues: np.ndarray
    chains: np.ndarray
    interfaces: np.ndarray
    mask: np.ndarray
    coords: np.ndarray
    ensemble: np.ndarray

    def remove_invalid_chains(self, mask: np.ndarray | None = None) -> "Structure":
        entity_counter: dict[int, int] = {}
        atom_idx, res_idx, chain_idx = 0, 0, 0
        atoms: list[np.ndarray] = []
        residues: list[np.ndarray] = []
        chains: list[np.ndarray] = []
        atom_map: dict[int, int] = {}
        res_map: dict[int, int] = {}
        chain_map: dict[int, int] = {}

        mask_to_use = mask if mask is not None else self.mask
        for i, chain in enumerate(self.chains):
            if not mask_to_use[i]:
                continue
            entity_id = int(chain["entity_id"])
            if entity_id not in entity_counter:
                entity_counter[entity_id] = 0
            else:
                entity_counter[entity_id] += 1

            new_chain = chain.copy()
            new_chain["atom_idx"] = atom_idx
            new_chain["res_idx"] = res_idx
            new_chain["asym_id"] = chain_idx
            new_chain["sym_id"] = entity_counter[entity_id]
            chains.append(new_chain)
            chain_map[i] = chain_idx
            chain_idx += 1

            res_start = int(chain["res_idx"])
            res_end = res_start + int(chain["res_num"])
            for j, res in enumerate(self.residues[res_start:res_end]):
                new_res = res.copy()
                new_res["atom_idx"] = atom_idx
                new_res["atom_center"] = atom_idx + new_res["atom_center"] - res["atom_idx"]
                new_res["atom_disto"] = atom_idx + new_res["atom_disto"] - res["atom_idx"]
                residues.append(new_res)
                res_map[res_start + j] = res_idx
                res_idx += 1

                start = int(res["atom_idx"])
                end = start + int(res["atom_num"])
                atoms.append(self.atoms[start:end])
                atom_map.update({k: atom_idx + k - start for k in range(start, end)})
                atom_idx += int(res["atom_num"])

        atoms_arr = np.concatenate(atoms, dtype=Atom)
        residues_arr = np.array(residues, dtype=Residue)
        chains_arr = np.array(chains, dtype=Chain)

        bonds = []
        for bond in self.bonds:
            atom_1, atom_2 = int(bond["atom_1"]), int(bond["atom_2"])
            if (atom_1 in atom_map) and (atom_2 in atom_map):
                new_bond = bond.copy()
                new_bond["chain_1"] = chain_map[int(bond["chain_1"])]
                new_bond["chain_2"] = chain_map[int(bond["chain_2"])]
                new_bond["res_1"] = res_map[int(bond["res_1"])]
                new_bond["res_2"] = res_map[int(bond["res_2"])]
                new_bond["atom_1"] = atom_map[atom_1]
                new_bond["atom_2"] = atom_map[atom_2]
                bonds.append(new_bond)
        bonds_arr = np.array(bonds, dtype=Bond)

        interfaces = np.array(
            [
                (chain_map[int(i["chain_1"])], chain_map[int(i["chain_2"])])
                for i in self.interfaces
                if int(i["chain_1"]) in chain_map and int(i["chain_2"]) in chain_map
            ],
            dtype=Interface,
        )
        coords = np.array([(x,) for x in atoms_arr["coords"]], dtype=Coords)
        return Structure(
            atoms=atoms_arr,
            bonds=bonds_arr,
            residues=residues_arr,
            chains=chains_arr,
            interfaces=interfaces,
            mask=np.ones(len(chains_arr), dtype=bool),
            coords=coords,
            ensemble=np.array([(0, len(coords))], dtype=Ensemble),
        )


@dataclass(frozen=True)
class Target:
    structure: Structure
    record: Record
    entity_to_seq: dict[int, str]
    entity_to_esm: dict[int, np.ndarray]
    molecules: dict[str, CCDMol]
    chain_to_entity: dict[str, int]


# Chemistry ---------------------------------------------------------------------------------------


def _embed_conformer(mol: Any, seed: int) -> None:
    from rdkit.Chem import rdDistGeom

    if mol.GetNumConformers() != 0:
        return
    options = rdDistGeom.ETKDGv3()
    options.clearConfs = False
    options.randomSeed = seed
    if rdDistGeom.EmbedMolecule(mol, options) < 0:
        options.useRandomCoords = True
        rdDistGeom.EmbedMolecule(mol, options)
    if mol.GetNumConformers() == 0:
        raise ValueError("RDKit could not embed a conformer")


def _assign_ligand_atom_names(mol: Any, *, overwrite: bool = False) -> None:
    """`<SYMBOL><canonical rank + 1>`, truncated to 4 characters."""
    from rdkit.Chem import CanonicalRankAtoms

    for atom, rank in zip(mol.GetAtoms(), CanonicalRankAtoms(mol), strict=True):
        if atom.HasProp("name") and not overwrite:
            continue
        atom.SetProp("name", f"{atom.GetSymbol().upper()}{int(rank) + 1}"[:4])


def _single_ccd_code(entry: Ligand) -> str:
    if len(entry.ccd_parts) != 1 or isinstance(entry.ccd_parts[0], Component):
        raise ValueError("Nesso-1 only supports single-residue CCD or SMILES ligands")
    return entry.ccd_parts[0]


def _esm_array(esm: Any, seq_len: int) -> np.ndarray:
    array = np.asarray(esm, dtype=np.float32)
    array = array[0] if array.ndim == 3 and array.shape[0] == 1 else array
    if array.ndim != 2 or array.shape[0] != seq_len + 2:
        raise ValueError(f"esm must have shape [{seq_len + 2} (sequence + BOS + EOS), dim], got {array.shape}")
    return array


def ligand_mol(entry: Ligand, *, ccd: CCDStore, chain_id: str | None = None, seed: int = CONFORMER_SEED) -> CCDMol:
    from rdkit import Chem

    if entry.smiles is None:
        code = _single_ccd_code(entry)
        if code not in ccd:
            raise KeyError(f"CCD component {code} not found!")
        return ccd[code]

    mol = Chem.MolFromSmiles(entry.smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {entry.smiles!r}")
    mol = Chem.AddHs(mol)
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    _embed_conformer(mol, entry.seed if entry.seed != 0 else seed)
    mol = Chem.RemoveHs(mol, sanitize=False)
    _assign_ligand_atom_names(mol)
    return CCDMol.from_rdkit(_ligand_residue_name(entry, chain_id), mol)


def _ligand_residue_name(entry: Ligand, chain_id: str | None = None) -> str:
    return (
        _single_ccd_code(entry)[:5]
        if entry.smiles is None
        else (chain_id or (entry.ids[0] if entry.ids else "LIG"))[:5]
    )


def standard_residue_atoms(name: str, mol: CCDMol) -> list[dict[str, Any]]:
    """`const.ref_atoms[name]`, in that order, from conformer 0."""
    by_name = mol.name_to_index
    out = []
    for atom_name in const.ref_atoms[name]:
        i = by_name[atom_name]
        x, y, z = mol.conformers[0][i]
        out.append(
            {
                "name": atom_name[:4],
                "element": int(mol.element[i]),
                "charge": float(mol.charge[i]),
                "coord": (float(x), float(y), float(z)),
            }
        )
    return out


def _protein_residues(sequence: str, ccd: CCDStore) -> list[dict[str, Any]]:
    unk = const.unk_token["PROTEIN"]
    residues = []
    for j, letter in enumerate(sequence):
        name = const.prot_letter_to_token.get(letter, unk)
        name = "MET" if name == "MSE" else name
        if name not in const.ref_atoms or not const.ref_atoms[name]:
            raise ValueError(f"Unsupported or unknown residue token {name!r}")
        residues.append(
            {
                "name": name[:5],
                "type": int(const.token_ids[name]),
                "idx": j,
                "is_standard": True,
                "atoms": standard_residue_atoms(name, ccd[name]),
                "bonds": [],
                "atom_center": int(const.res_to_center_atom_id[name]),
                "atom_disto": int(const.res_to_disto_atom_id[name]),
            }
        )
    return residues


def _ligand_residue(mol: CCDMol, res_name: str) -> dict[str, Any]:
    atoms = [
        {
            "name": str(mol.atom_name[i])[:4],
            "element": int(mol.element[i]),
            "charge": float(mol.charge[i]),
            "coord": tuple(float(v) for v in mol.conformers[0][i]),
        }
        for i in range(mol.num_atoms)
    ]
    bonds = [(int(a), int(b), int(t)) for (a, b), t in zip(mol.bond_atoms, mol.bond_type, strict=True)]
    atom_disto = min(1, len(atoms) - 1) if len(atoms) > 1 else 0
    return {
        "name": res_name[:5],
        "type": int(const.unk_token_ids["PROTEIN"]),
        "idx": 0,
        "is_standard": False,
        "atoms": atoms,
        "bonds": bonds,
        "atom_center": 0,
        "atom_disto": atom_disto,
    }


# Assembly ----------------------------------------------------------------------------------------


@dataclass
class _ChainData:
    mol_type: int
    entity_id: int
    residues: list[dict[str, Any]]


def _entity_key(entry: Entry) -> tuple:
    if isinstance(entry, Protein):
        return ("protein", entry.sequence)
    assert isinstance(entry, Ligand)
    return (
        ("ligand", "smiles", entry.smiles) if entry.smiles is not None else ("ligand", "ccd", _single_ccd_code(entry))
    )


def _group_entities(
    job: Assembly, assigned: list[tuple[str, ...]]
) -> list[tuple[Entry, list[tuple[Entry, tuple[str, ...]]]]]:
    """``parse_schema``'s ``defaultdict`` grouping: entity order is first-appearance order."""
    groups: dict[tuple, list[tuple[Entry, tuple[str, ...]]]] = {}
    for entry, cids in zip(job.components, assigned, strict=True):
        groups.setdefault(_entity_key(entry), []).append((entry, cids))
    return [(items[0][0], items) for items in groups.values()]


def _structure_from_chains(chains_map: dict[str, _ChainData], chain_order: list[str]) -> Structure:
    atom_rows: list[tuple] = []
    bond_rows: list[tuple] = []
    res_rows: list[tuple] = []
    coord_rows: list[tuple] = []
    chain_rows: list[tuple] = []
    atom_idx = 0
    res_g = 0
    sym_count: dict[int, int] = {}

    for asym_id, cname in enumerate(chain_order):
        chain = chains_map[cname]
        eid = chain.entity_id
        sid = sym_count.get(eid, 0)
        sym_count[eid] = sid + 1
        chain_rows.append(
            (
                str(cname)[:5],
                chain.mol_type,
                eid,
                sid,
                asym_id,
                atom_idx,
                sum(len(r["atoms"]) for r in chain.residues),
                res_g,
                len(chain.residues),
            )
        )
        for res in chain.residues:
            res_atom_0 = atom_idx
            res_rows.append(
                (
                    res["name"],
                    int(res["type"]),
                    int(res["idx"]),
                    atom_idx,
                    len(res["atoms"]),
                    atom_idx + int(res["atom_center"]),
                    atom_idx + int(res["atom_disto"]),
                    bool(res["is_standard"]),
                    True,
                )
            )
            for at in res["atoms"]:
                # The coordinate table and the atoms table have separate coordinate fields.
                atom_rows.append(
                    (
                        str(at["name"])[:4],
                        (0.0, 0.0, 0.0),
                        True,
                        int(at["element"]),
                        float(at["charge"]),
                    )
                )
                coord_rows.append((at["coord"],))
                atom_idx += 1
            for b1, b2, bt in res["bonds"]:
                bond_rows.append((asym_id, asym_id, res_g, res_g, res_atom_0 + b1, res_atom_0 + b2, int(bt)))
            res_g += 1

    return Structure(
        atoms=np.array(atom_rows, dtype=Atom),
        bonds=np.array(bond_rows, dtype=Bond) if bond_rows else np.array([], dtype=Bond),
        residues=np.array(res_rows, dtype=Residue),
        chains=np.array(chain_rows, dtype=Chain),
        interfaces=np.array([], dtype=Interface),
        mask=np.ones(len(chain_rows), dtype=bool),
        coords=np.array(coord_rows, dtype=Coords),
        ensemble=np.array([(0, len(coord_rows))], dtype=Ensemble),
    )


def _validate_job(job: Assembly, affinity_binder: str | None) -> list[tuple[str, ...]]:
    if not isinstance(job, Assembly):
        raise TypeError(f"expected mufold.Assembly, got {type(job).__name__}")
    CAPABILITIES.validate(job.components, bonds=job.bonds)
    assigned = resolved_chain_ids(job)
    for entry in job.components:
        if isinstance(entry, Ligand) and entry.smiles is None:
            _single_ccd_code(entry)
    if affinity_binder is not None:
        by_chain = {cid: entry for entry, cids in zip(job.components, assigned, strict=True) for cid in cids}
        if affinity_binder not in by_chain:
            raise ValueError(f"affinity_binder {affinity_binder!r} does not match any chain id")
        if not isinstance(by_chain[affinity_binder], Ligand):
            raise ValueError(f"affinity_binder {affinity_binder!r} refers to a protein chain; must be a ligand chain")
    return assigned


def build_structure(
    job: Assembly,
    *,
    ccd: CCDStore | None = None,
    esm: Mapping[str, np.ndarray] | None = None,
    conformer_seed: int = CONFORMER_SEED,
    affinity_binder: str | None = None,
) -> Target:
    assigned = _validate_job(job, affinity_binder)
    ccd = ccd if ccd is not None else ccd_store()

    chains_map: dict[str, _ChainData] = {}
    chain_order: list[str] = []
    chain_to_entity: dict[str, int] = {}
    entity_to_seq: dict[int, str] = {}
    entity_to_esm: dict[int, np.ndarray] = {}
    molecules: dict[str, CCDMol] = {aa: ccd[aa] for aa in const.canonical_tokens}

    for entity_id, (first, items) in enumerate(_group_entities(job, assigned)):
        if isinstance(first, Protein):
            data = _ChainData(
                mol_type=const.chain_type_ids["PROTEIN"],
                entity_id=entity_id,
                residues=_protein_residues(first.sequence, ccd),
            )
            entity_to_seq[entity_id] = first.sequence
            if esm is not None and first.sequence in esm:
                entity_to_esm[entity_id] = _esm_array(esm[first.sequence], len(first.sequence))
        else:
            assert isinstance(first, Ligand)
            first_cid = items[0][1][0]
            mol = ligand_mol(first, ccd=ccd, chain_id=first_cid, seed=conformer_seed)
            res_name = _ligand_residue_name(first, first_cid)
            molecules.setdefault(res_name, mol)
            data = _ChainData(
                mol_type=const.chain_type_ids["NONPOLYMER"],
                entity_id=entity_id,
                residues=[_ligand_residue(mol, res_name)],
            )
        for _, cids in items:
            for chain_id in cids:
                if chain_id not in chains_map:
                    chain_order.append(chain_id)
                chains_map[chain_id] = data
                chain_to_entity[chain_id] = entity_id

    structure = _structure_from_chains(chains_map, chain_order)
    binder_asym_id = chain_order.index(affinity_binder) if affinity_binder is not None else None
    record = _record(structure, entity_to_seq, binder_asym_id)

    # ``InferenceDataset.__getitem__``, in order: drop invalid chains (which
    # zeroes `coords`), then name the single protein-ligand interface.
    structure = structure.remove_invalid_chains(structure.mask.copy())
    ligand = const.chain_type_ids["NONPOLYMER"]
    if (
        len(structure.chains) == 2
        and len(structure.interfaces) == 0
        and int(structure.chains[-1]["mol_type"]) == ligand
    ):
        structure = replace(structure, interfaces=np.array([(0, 1)], dtype=Interface))

    return Target(
        structure=structure,
        record=record,
        entity_to_seq=entity_to_seq,
        entity_to_esm=entity_to_esm,
        molecules=molecules,
        chain_to_entity=chain_to_entity,
    )


def _record(
    structure: Structure,
    entity_to_seq: dict[int, str],
    binder_asym_id: int | None,
) -> Record:
    protein = const.chain_type_ids["PROTEIN"]
    chains: list[ChainInfo] = []
    for i in range(len(structure.chains)):
        if not structure.mask[i]:
            continue
        chain = structure.chains[i]
        entity_id, mol_type = int(chain["entity_id"]), int(chain["mol_type"])
        msa_id: str | int = -1
        if mol_type == protein and entity_id in entity_to_seq:
            msa_id = hashlib.md5(entity_to_seq[entity_id].encode("utf-8")).hexdigest()
        chains.append(ChainInfo(chain_name=str(chain["name"]).strip(), msa_id=msa_id))
    return Record(chains=chains, binder_asym_id=binder_asym_id)


def sequences_by_msa_id(job: Assembly) -> dict[str, str]:
    out: dict[str, str] = {}
    for entry in job.components:
        if isinstance(entry, Protein):
            out[hashlib.md5(entry.sequence.encode("utf-8")).hexdigest()] = entry.sequence
    return out
