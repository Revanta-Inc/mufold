from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
from biotite.structure import AtomArray, BondList, connect_via_residue_names
from jaxtyping import PRNGKeyArray
from tensorferry import Pending

from mufold.cif import cif_file, write_cif
from mufold.design.conditions import Condition
from mufold.models.rfd4.config import SamplerConfig
from mufold.models.rfd4.constants import ATOM_NAMES, RESIDUE_TOKEN_TYPE, RESIDUES
from mufold.models.rfd4.data import features_from_backbone, features_from_partial_structure
from mufold.models.rfd4.guidance import Guidance
from mufold.models.rfd4.inference import sample as sample_trajectory
from mufold.models.rfd4.model import RFD4, load_model
from mufold.models.rfd4.molecules import decode_names, molecule_type, residue_chemistry
from mufold.models.rfd4.search import RFD4Sample, RFD4Trajectory, trajectory
from mufold.models.rfd4.spatial import SpatialSampling
from mufold.nn.precision import Precision

__all__ = ["generate", "inverse_fold", "load_model", "partial_diffuse", "to_atom_array", "to_cif"]


def _generate(
    run: RFD4Trajectory,
    initial_key: PRNGKeyArray,
    step_key: PRNGKeyArray,
    *,
    precision: Precision | None = None,
    staged: bool = True,
) -> RFD4Sample:
    return sample_trajectory(run, initial_key, step_key, precision=precision, staged=staged)


def generate(
    model: RFD4 | Pending[RFD4],
    condition: int | Condition | Mapping[str, Any] | AtomArray,
    *,
    key: PRNGKeyArray,
    cfg: SamplerConfig | None = None,
    pad_to: int | None = None,
    guidance: Guidance | None = None,
    spatial: SpatialSampling | None = None,
    precision: Precision | None = None,
    staged: bool = True,
) -> RFD4Sample:
    layout, initial, steps = jax.random.split(key, 3)
    run = trajectory(model, condition, key=layout, cfg=cfg, pad_to=pad_to, guidance=guidance, spatial=spatial)
    return _generate(run, initial, steps, precision=precision, staged=staged)


def inverse_fold(
    model: RFD4 | Pending[RFD4],
    backbone: AtomArray | RFD4Sample,
    *,
    key: PRNGKeyArray,
    design_rows: Sequence[int] | np.ndarray | None = None,
    fixed_mask: np.ndarray | None = None,
    cfg: SamplerConfig | None = None,
    pad_to: int | None = None,
    guidance: Guidance | None = None,
    spatial: SpatialSampling | None = None,
    precision: Precision | None = None,
    staged: bool = True,
) -> RFD4Sample:
    """Cα anchors stay fixed. All input residues are redesigned unless design_rows or fixed_mask restricts them."""
    atoms = to_atom_array(backbone) if isinstance(backbone, RFD4Sample) else backbone
    features = features_from_backbone(atoms, design_rows=design_rows, fixed_mask=fixed_mask)
    cfg = replace(SamplerConfig() if cfg is None else cfg, inverse_folding=True)
    return generate(
        model,
        features,
        key=key,
        cfg=cfg,
        pad_to=pad_to,
        guidance=guidance,
        spatial=spatial,
        precision=precision,
        staged=staged,
    )


def partial_diffuse(
    model: RFD4 | Pending[RFD4],
    structure: AtomArray | RFD4Sample,
    *,
    key: PRNGKeyArray,
    fraction: float | None = None,
    design_rows: Sequence[int] | np.ndarray | None = None,
    fixed_mask: np.ndarray | None = None,
    cfg: SamplerConfig | None = None,
    pad_to: int | None = None,
    guidance: Guidance | None = None,
    spatial: SpatialSampling | None = None,
    precision: Precision | None = None,
    staged: bool = True,
) -> RFD4Sample:
    """Redesigns the first protein chain by default. Explicit design rows select protein tokens."""
    atoms = to_atom_array(structure) if isinstance(structure, RFD4Sample) else structure
    features = features_from_partial_structure(atoms, design_rows=design_rows, fixed_mask=fixed_mask)
    cfg = SamplerConfig() if cfg is None else cfg
    selected = cfg.partial_trajectory_fraction_steps if fraction is None else fraction
    default_fraction = 1.0 if spatial is not None and spatial.requires_seed else 0.5
    cfg = replace(cfg, partial_trajectory_fraction_steps=default_fraction if selected is None else selected)
    return generate(
        model,
        features,
        key=key,
        cfg=cfg,
        pad_to=pad_to,
        guidance=guidance,
        spatial=spatial,
        precision=precision,
        staged=staged,
    )


def to_atom_array(sample: RFD4Sample, run: RFD4Trajectory | None = None) -> AtomArray:
    residue = np.asarray(sample.residue_type)
    mask = np.asarray(sample.atom_mask).copy()
    present = mask.any(-1)
    if np.any(residue[present] >= len(RESIDUES)):
        raise ValueError("sample contains a residue outside the RFD4 vocabulary")
    metadata = sample.molecular_metadata if run is None else run.features
    types = np.asarray(metadata["token_type"]) if metadata is not None else RESIDUE_TOKEN_TYPE[np.maximum(residue, 0)]
    atomized = types == 3
    if np.any(present & ~atomized & (residue < 1)):
        raise ValueError("emitted tokens lack a native residue identity")
    names = np.asarray(RESIDUES)[np.maximum(residue, 0)].astype("U32")
    atom_names = ATOM_NAMES[np.maximum(residue, 0)].astype("U32")
    kinds = np.array(
        [molecule_type(str(name)) if native else 0 for name, native in zip(names, ~atomized, strict=True)], np.int32
    )
    residue_iid = np.arange(len(residue), dtype=np.int32)
    if metadata is not None:
        source_names = decode_names(np.asarray(metadata["source_res_name"]))
        source_atoms = decode_names(np.asarray(metadata["source_atom_name"]))
        if np.any(present & atomized & ((source_names == "") | (source_atoms == ""))):
            raise ValueError("atomized export requires source residue and atom names from features_from_structure")
        names[atomized] = source_names[atomized]
        atom_names[atomized] = ""
        atom_names[atomized, 1] = source_atoms[atomized]
        supplied_kind = np.asarray(metadata["source_mol_type"])
        kinds = np.where(atomized & (supplied_kind >= 0), supplied_kind, kinds)
        residue_iid = np.asarray(metadata["source_residue_iid"])
    elif np.any(atomized & present):
        raise ValueError("atomized export requires source metadata from features_from_structure")
    if np.any(mask & (atom_names == "")):
        raise ValueError("sample atom mask selects an empty atom slot")
    chain = np.asarray(sample.chain_iid if run is None else run.features["chain_iid"])
    chains = np.unique(chain[present])
    multiple = np.array([len(set(residue_iid[present & (chain == c)])) > 1 for c in chain])
    terminal = ((atom_names == "OXT") & (kinds[:, None] == 1)) | (
        (atom_names == "OP3") & np.isin(kinds[:, None], (2, 3))
    )
    mask &= ~(terminal & multiple[:, None] & ~atomized[:, None])
    rows, slots = np.nonzero(mask)
    atoms = AtomArray(len(rows))
    atoms.coord = np.asarray(sample.coordinates)[rows, slots]
    if not len(atoms) or not np.isfinite(atoms.coord).all():
        raise ValueError("export requires at least one atom and finite coordinates in every emitted slot")
    atoms.res_name = names[rows]
    atoms.atom_name = atom_names[rows, slots]
    numbers = np.zeros(len(rows), np.int32)
    charges = np.zeros(len(rows), np.int32)
    for i, (name, atom) in enumerate(zip(atoms.res_name, atoms.atom_name, strict=True)):
        numbers[i], charges[i] = residue_chemistry(str(name)).get(str(atom), (0, 0))
    if metadata is not None:
        source_residue = np.asarray(metadata["residue_type"])
        same = (residue[rows] == source_residue[rows]) | atomized[rows]
        supplied = same & np.asarray(metadata["atom37_mask"])[rows, slots]
        source_numbers = np.asarray(metadata["ground_truth_element"])[rows, slots]
        numbers = np.where(supplied & (source_numbers > 0), source_numbers, numbers)
        charges = np.where(supplied, np.asarray(metadata["charge"])[rows, slots], charges)
    # Unknown native residues still have recognizable vocabulary atom names.
    from rdkit import Chem

    table = Chem.GetPeriodicTable()
    numbers = np.array(
        [
            int(z) if z else table.GetAtomicNumber(str(a).lstrip("0123456789")[0])
            for z, a in zip(numbers, atoms.atom_name, strict=True)
        ]
    )
    atoms.element = np.array([table.GetElementSymbol(int(z)).upper() for z in numbers])
    atoms.set_annotation("charge", charges)
    res_id = np.asarray(sample.residue_index if run is None else run.features["residue_index"])
    codes = np.asarray(sample.insertion_code if run is None else run.features["insertion_code"])
    labels = {value: _chain_name(i) for i, value in enumerate(dict.fromkeys(chain.tolist()))}
    chain_names = np.array([labels[value] for value in chain], dtype="U64")
    if metadata is not None:
        original = decode_names(np.asarray(metadata["source_chain_id"]))
        chain_names = np.where(original != "", original, chain_names)
    atoms.chain_id = chain_names[rows]
    atoms.res_id = res_id[rows]
    atoms.ins_code = np.array([chr(int(code)) if code else "" for code in codes[rows]])
    label_seq_id = np.zeros(len(residue), np.int32)
    for value in chains:
        for kind in (1, 2, 3):
            selected = np.flatnonzero((chain == value) & mask.any(-1) & (kinds == kind))
            ids: dict[int, int] = {}
            for row in selected:
                ids.setdefault(int(residue_iid[row]), len(ids) + 1)
                label_seq_id[row] = ids[int(residue_iid[row])]
    atoms.set_annotation("label_seq_id", label_seq_id[rows])
    atoms.set_annotation("mol_type", np.array(["ligand", "protein", "rna", "dna", "glycan"])[kinds[rows]])
    atoms.hetero = (kinds[rows] == 0) | (kinds[rows] == 4) | (types[rows] == 6) | atomized[rows]
    if metadata is not None:
        atoms.hetero |= np.asarray(metadata["source_hetero"])[rows]
    # Distinct components sharing an author chain get distinct label asym IDs.
    entities: dict[tuple[int, ...], int] = {}
    entity_ids = []
    asym_ids = []
    used_asym: set[str] = set()
    asym_names: dict[tuple[int, ...], str] = {}
    for row in rows:
        identity = (
            (int(chain[row]), int(kinds[row]))
            if kinds[row] in (1, 2, 3)
            else (int(chain[row]), int(kinds[row]), int(residue_iid[row]))
        )
        if identity not in entities:
            entities[identity] = len(entities) + 1
            candidate = str(chain_names[row])
            if candidate in used_asym:
                index = 0
                while _chain_name(index) in used_asym or _chain_name(index) in chain_names:
                    index += 1
                candidate = _chain_name(index)
            used_asym.add(candidate)
            asym_names[identity] = candidate
        entity_ids.append(str(entities[identity]))
        asym_ids.append(asym_names[identity])
    atoms.set_annotation("entity_id", np.array(entity_ids))
    atoms.set_annotation("label_asym_id", np.array(asym_ids))
    inferred = connect_via_residue_names(atoms)
    source_edges = []
    if metadata is not None:
        lookup = np.full(mask.size, -1, np.int32)
        lookup[rows * 37 + slots] = np.arange(len(rows))
        old_types = np.maximum(np.asarray(metadata["residue_type"]), 0)
        for a, b, kind in np.asarray(metadata["source_bonds"]):
            endpoints = np.array([a, b], np.int32)
            erows, eslots = np.divmod(endpoints, 37)
            unchanged = atomized[erows] | (ATOM_NAMES[old_types[erows], eslots] == atom_names[erows, eslots])
            if np.all(lookup[endpoints] >= 0) and unchanged.all():
                source_edges.append((int(lookup[a]), int(lookup[b]), int(kind)))
    atoms.bonds = inferred.merge(BondList(len(atoms), np.asarray(source_edges, np.int32).reshape(-1, 3)))
    return atoms


def _chain_name(index: int) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    result = ""
    while True:
        result = letters[index % 26] + result
        index = index // 26 - 1
        if index < 0:
            return result


def to_cif(
    sample: RFD4Sample, path: str | Path | None = None, *, run: RFD4Trajectory | None = None, name: str = "rfd4"
) -> str:
    atoms = to_atom_array(sample, run)
    if path is not None:
        write_cif(atoms, path, name=name)
    from io import StringIO

    stream = StringIO()
    cif_file(atoms, name=name).write(stream)
    return stream.getvalue()
