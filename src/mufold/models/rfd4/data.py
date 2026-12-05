from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any

import numpy as np
from biotite.structure import AtomArray, get_residue_starts
from scipy.spatial.transform import Rotation

from mufold.design.conditions import BinderDesign, Condition, MotifScaffolding, Place, sample_layout
from mufold.models.rfd4.annotations import ATOM_CONDITION_LIMITS, atom_condition_values, import_atom_conditions
from mufold.models.rfd4.bonds import add_protein_bonds
from mufold.models.rfd4.constants import (
    ATOM_NAMES,
    C_CATH,
    C_CENTROID,
    C_CRD,
    C_CRDGRP,
    C_HOT,
    C_IDXGRP,
    C_INTCRD,
    C_SEC,
    C_SEQ,
    PROBABILITY_KEYS,
    PROBABILITY_RESIDUES,
    RESIDUE_INDEX,
    RESIDUES,
)


def _empty(n: int) -> dict[str, np.ndarray]:
    f = {
        "padding_mask": np.ones(n, bool),
        "is_in_context_conditioning": np.zeros(n, bool),
        "supports_local_latent": np.ones(n, bool),
        "token_type": np.zeros(n, np.int32),
        "residue_type": np.zeros(n, np.int32),
        "chain_iid": np.zeros(n, np.int32),
        "molecule_iid": np.zeros(n, np.int32),
        "molecule_entity_id": np.zeros(n, np.int32),
        "residue_index": np.arange(1, n + 1, dtype=np.int32),
        "insertion_code": np.zeros(n, np.int32),
        "atom37_mask": np.zeros((n, 37), bool),
        "coords": np.zeros((n, 37, 3), np.float32),
        "charge": np.zeros((n, 37), np.int32),
        "element": np.full((n, 37), -1, np.int32),
        "ground_truth_element": np.zeros((n, 37), np.int32),
        "incident_bond_type_counts": np.zeros((n, 37, 10), np.int32),
        C_SEQ: np.zeros(n, np.int32),
        C_IDXGRP: np.zeros(n, np.int32),
        C_CATH: np.full((n, 3), -1, np.int32),
        C_SEC: np.zeros(n, np.int32),
        C_CENTROID: np.full((n, 3), np.nan, np.float32),
        C_CRDGRP: np.full((n, 37), -1, np.int32),
        C_CRD: np.full((n, 37, 3), np.nan, np.float32),
        C_INTCRD: np.full((n, 37, 3), np.nan, np.float32),
        "chirality": np.zeros((n, 18), np.float32),
        "chiral_frame_atoms": np.full((n, 6, 8), -1, np.int32),
        "chiral_slot_owner": np.full((n, 6), -1, np.int32),
        "na_ss_state": np.zeros(n, np.int32),
        "na_ss_state_mask": np.zeros(n, bool),
        "coord_cond_mask": np.zeros(n, bool),
        # UTF-8 bytes and numeric topology keep export metadata JIT-compatible.
        "source_res_name": np.zeros((n, 32), np.uint8),
        "source_atom_name": np.zeros((n, 32), np.uint8),
        "source_chain_id": np.zeros((n, 64), np.uint8),
        "source_residue_iid": np.arange(n, dtype=np.int32),
        "source_mol_type": np.full(n, -1, np.int32),
        "source_hetero": np.zeros(n, bool),
    }
    for name in ATOM_CONDITION_LIMITS:
        f[name] = np.zeros((n, 37), bool if name == C_HOT else np.int32)
    for name in (
        "bond_mask",
        "bond_order",
        "is_aromatic",
        "na_ss_pair",
        "na_ss_pair_mask",
        "token_bond_path_length",
        "canonical_polymer_ordering",
    ):
        f[name] = np.zeros((n, n), np.int32)
    for name in PROBABILITY_KEYS:
        f[name] = np.full(n, np.nan, np.float32)
    return f


def prepare_features(features: Mapping[str, Any], *, pad_to: int | None = None) -> dict[str, np.ndarray]:
    """Validate and pad an unbatched native RFD4 feature dictionary."""
    present = np.asarray(features["padding_mask"])
    if present.ndim != 1 or present.dtype != np.bool_ or not present.any():
        raise ValueError("padding_mask must be a nonempty bool vector with at least one real token")
    n = len(present)
    f = _empty(n)
    for name in f:
        if name in features:
            value = np.asarray(features[name])
            if value.shape != f[name].shape:
                raise ValueError(f"{name} must have shape {f[name].shape}, got {value.shape}")
            if name in ATOM_CONDITION_LIMITS:
                value = atom_condition_values(name, value, f[name].shape)
            f[name] = value.astype(f[name].dtype, copy=True)
    bonds = np.asarray(features.get("source_bonds", np.empty((0, 3), np.int32)))
    if (
        bonds.ndim != 2
        or bonds.shape[1] != 3
        or not np.issubdtype(bonds.dtype, np.integer)
        or np.any((bonds[:, :2] < 0) | (bonds[:, :2] >= n * 37))
        or np.any((bonds[:, 2] < 0) | (bonds[:, 2] >= 10))
    ):
        raise ValueError("source_bonds must be integer [E,3] slot-index edges with Biotite bond types")
    token_type = f["token_type"]
    if np.any((token_type < 0) | (token_type > 6)):
        raise ValueError("token_type must be in [0, 6]")
    if np.any((f[C_SEQ] < 0) | (f[C_SEQ] >= len(RESIDUES))):
        raise ValueError("C_SEQ must contain unified residue indices in [0, 147)")
    codes = f["insertion_code"]
    if np.any((codes < 0) | (codes > 0x10FFFF) | ((codes >= 0xD800) & (codes <= 0xDFFF))):
        raise ValueError("insertion_code must contain Unicode code points, with 0 for an empty code")
    groups = f[C_CRDGRP]
    if np.any(groups < -1):
        raise ValueError("coordinate groups must be -1 (unknown), 0 (absolute), or positive (internal)")
    absolute = np.isfinite(f[C_CRD]).all(-1)
    if np.any(~absolute & ~np.isnan(f[C_CRD]).all(-1)):
        raise ValueError("absolute coordinates must be finite triples or entirely NaN")
    if np.any(absolute != (groups == 0)):
        raise ValueError("absolute coordinate conditioning must agree with coordinate group 0")
    if np.any(~np.isfinite(f[C_INTCRD][groups > 0])):
        raise ValueError("internal coordinates must be finite in each conditioned group")
    f["coord_cond_mask"] = absolute.any(-1)
    # C_SEQ is authoritative and fully specifies all 28 probability channels.
    fixed = f[C_SEQ] != 0
    for name, residue in zip(PROBABILITY_KEYS, PROBABILITY_RESIDUES, strict=True):
        expected = (f[C_SEQ] == RESIDUE_INDEX[residue]).astype(np.float32)
        conflict = fixed & ~np.isnan(f[name]) & ~np.isclose(f[name], expected)
        if conflict.any():
            raise ValueError("sequence probabilities conflict with C_SEQ")
        f[name][fixed] = expected[fixed]
        if np.any((~np.isnan(f[name])) & (~np.isfinite(f[name]) | (f[name] < 0) | (f[name] > 1))):
            raise ValueError("sequence probabilities must be NaN or finite values in [0, 1]")
    if pad_to is not None:
        if isinstance(pad_to, bool) or not isinstance(pad_to, int) or pad_to < n:
            raise ValueError("pad_to must be an integer covering every input token")
        if pad_to > n:
            padded = _empty(pad_to)
            padded["padding_mask"][:] = False
            padded["supports_local_latent"][:] = False
            padded["token_type"][:] = 4
            for name, value in f.items():
                if (
                    value.ndim >= 2
                    and value.shape == (n, n)
                    and name
                    in (
                        "bond_mask",
                        "bond_order",
                        "is_aromatic",
                        "na_ss_pair",
                        "na_ss_pair_mask",
                        "token_bond_path_length",
                        "canonical_polymer_ordering",
                    )
                ):
                    padded[name][:n, :n] = value
                else:
                    padded[name][:n] = value
            f = padded
    f["source_bonds"] = bonds.astype(np.int32, copy=True)
    ids = np.unique(f[C_CRDGRP][f[C_CRDGRP] >= 0])
    f["coord_group_ids"] = ids.astype(np.int32)
    f["coord_group_index"] = np.where(f[C_CRDGRP] >= 0, np.searchsorted(ids, f[C_CRDGRP]), -1).astype(np.int32)
    f["coords_nm"] = f["coords"] / 10
    f["reference_coordinates"] = np.nan_to_num(
        np.asarray(features.get("reference_coordinates", f["coords"]), np.float32)
    )
    if f["reference_coordinates"].shape != f["coords"].shape:
        ref = np.zeros_like(f["coords"])
        ref[:n] = f["reference_coordinates"]
        f["reference_coordinates"] = ref
    return f


def _residues(atoms: AtomArray) -> list[AtomArray]:
    starts = get_residue_starts(atoms, add_exclusive_stop=True)
    residues = [atoms[a:b] for a, b in pairwise(starts)]
    if not residues:
        raise ValueError("condition contains no residues")
    for residue in residues:
        name = str(residue.res_name[0])
        if name not in RESIDUE_INDEX or not 1 <= RESIDUE_INDEX[name] <= 21:
            raise ValueError(f"The protein condition builder cannot represent residue {name!r}")
        if np.sum(residue.atom_name == "CA") != 1:
            raise ValueError("each input residue must contain exactly one resolved C-alpha")
        if not np.isfinite(residue.coord[residue.atom_name == "CA"]).all():
            raise ValueError("each input residue must contain a finite C-alpha")
    return residues


def _put(
    f: dict,
    row: int,
    residue: AtomArray,
    group: int,
    *,
    backbone_only: bool = False,
    hotspot: bool = False,
    remove_oxt: bool = False,
) -> None:
    index = RESIDUE_INDEX[str(residue.res_name[0])]
    f[C_SEQ][row] = f["residue_type"][row] = index
    layout = ATOM_NAMES[index].tolist()
    retained, slots = [], []
    for i, atom in enumerate(residue):
        name = str(atom.atom_name)
        if remove_oxt and name == "OXT":
            continue
        if name not in layout:
            if str(atom.element).upper() in ("H", "D"):
                continue
            raise ValueError(f"atom {name!r} has no RFD4 slot in {RESIDUES[index]}")
        slot = layout.index(name)
        retained.append(i)
        slots.append(slot)
        if f["atom37_mask"][row, slot]:
            raise ValueError("duplicate atom names in an input residue; select one alternate location first")
        f["atom37_mask"][row, slot] = True
        f["coords"][row, slot] = atom.coord
        element = {"C": 6, "N": 7, "O": 8, "S": 16, "P": 15, "H": 1}.get(str(atom.element).upper(), 0)
        f["element"][row, slot] = element
        f["ground_truth_element"][row, slot] = element
        if group >= 0 and np.isfinite(atom.coord).all() and (not backbone_only or name in ("N", "CA", "C", "O")):
            f[C_CRDGRP][row, slot] = group
            f[C_INTCRD][row, slot] = atom.coord
        f[C_HOT][row, slot] = hotspot
    retained = np.asarray(retained, np.int32)
    import_atom_conditions(f, residue[retained], np.full(len(retained), row, np.int32), np.asarray(slots, np.int32))


def features_from_backbone(
    backbone: AtomArray,
    *,
    design_rows: Sequence[int] | np.ndarray | None = None,
    fixed_mask: np.ndarray | None = None,
    pad_to: int | None = None,
) -> dict[str, np.ndarray]:
    residues = _residues(backbone)
    n = len(residues)
    rows = np.arange(n, dtype=np.int32) if design_rows is None else np.asarray(design_rows)
    if (
        rows.ndim != 1
        or not len(rows)
        or not np.issubdtype(rows.dtype, np.integer)
        or np.any((rows < 0) | (rows >= n))
        or len(np.unique(rows)) != len(rows)
    ):
        raise ValueError("design_rows must select distinct input residues")
    fixed = np.zeros(n, bool) if fixed_mask is None else np.asarray(fixed_mask)
    if fixed.shape != (n,) or fixed.dtype != np.bool_:
        raise ValueError("fixed_mask must be a bool vector with one entry per input residue")
    chains = list(dict.fromkeys(str(residue.chain_id[0]) for residue in residues))
    f = _empty(n)
    for i, residue in enumerate(residues):
        _put(f, i, residue, -1)
        f["chain_iid"][i] = chains.index(str(residue.chain_id[0]))
        f["residue_index"][i] = int(residue.res_id[0])
        code = str(residue.ins_code[0])
        f["insertion_code"][i] = ord(code) if code else 0
    f[C_IDXGRP] = f["chain_iid"].copy()
    entities: dict[tuple[int, ...], int] = {}
    for chain in np.unique(f["chain_iid"]):
        selected = f["chain_iid"] == chain
        signature = tuple(f["residue_type"][selected].tolist())
        if signature not in entities:
            entities[signature] = len(entities) + 1
        f["molecule_entity_id"][selected] = entities[signature]
    add_protein_bonds(f, [(backbone, np.repeat(np.arange(n), [len(residue) for residue in residues]))])
    f[C_SEQ][rows[~fixed[rows]]] = 0
    # Discard source sequence relationships on any chain being redesigned,
    # while retaining shared entities between fully sequence-conditioned chains.
    next_entity = len(entities) + 1
    for chain in np.unique(f["chain_iid"][f[C_SEQ] == 0]):
        f["molecule_entity_id"][f["chain_iid"] == chain] = next_entity
        next_entity += 1
    result = prepare_features(f, pad_to=pad_to)
    result["design_rows"] = rows.astype(np.int32)
    return result


def prepare_inverse_folding(
    features: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    emit = features["padding_mask"] & ~features["is_in_context_conditioning"]
    valid = features["atom37_mask"][:, 1] & np.isfinite(features["coords"][:, 1]).all(-1)
    if np.any(emit & ~valid):
        raise ValueError("native inverse folding requires a resolved finite CA/reference atom for every emitted token")
    if not np.any(emit & features["supports_local_latent"]):
        raise ValueError("native inverse folding requires at least one emitted latent token")
    ca = np.nan_to_num(features["coords"][:, 1]).copy()
    resolved = features["padding_mask"][:, None] & features["atom37_mask"] & np.isfinite(features["coords"]).all(-1)
    conditioned = resolved & (features[C_CRDGRP] == 0)
    origin = features["coords"][conditioned if conditioned.any() else resolved].mean(0)
    coords = np.where(resolved[..., None], features["coords"] - origin, 0)
    return (
        {
            **features,
            "coords": coords,
            "coords_nm": coords / 10,
            C_CRD: features[C_CRD] - origin,
            C_CENTROID: features[C_CENTROID] - origin,
        },
        ca,
        origin,
    )


def features_from_partial_structure(
    atoms: AtomArray,
    *,
    design_rows: Sequence[int] | np.ndarray | None = None,
    fixed_mask: np.ndarray | None = None,
    pad_to: int | None = None,
) -> dict[str, np.ndarray]:
    from mufold.models.rfd4.molecules import features_from_structure

    f = features_from_structure(atoms, coordinate_groups=-1, design_rows=design_rows)
    rows = f.pop("design_rows")
    n = len(f["padding_mask"])
    if not len(rows):
        raise ValueError("partial structure refinement requires protein design rows")
    fixed = np.zeros(n, bool) if fixed_mask is None else np.asarray(fixed_mask)
    if fixed.shape != (n,) or fixed.dtype != np.bool_:
        raise ValueError("fixed_mask must be a bool vector with one entry per input token")
    free = rows[~fixed[rows]]
    if np.any((f["residue_type"][free] < 1) | (f["residue_type"][free] > 20)):
        raise ValueError("partial structure refinement redesigns standard amino acids only")
    f[C_SEQ][free] = 0
    for name in PROBABILITY_KEYS:
        f[name][free] = np.nan
    next_entity = int(f["molecule_entity_id"].max()) + 1
    for chain in np.unique(f["chain_iid"][free]):
        f["molecule_entity_id"][f["chain_iid"] == chain] = next_entity
        next_entity += 1
    target = ~np.isin(np.arange(n), rows)
    backbone = np.isin(np.arange(37), (0, 1, 2, 4))
    condition = target[:, None] & ((f["token_type"] != 0)[:, None] | backbone) & f["atom37_mask"]
    f[C_CRDGRP][condition] = 1
    if condition.any():
        f[C_INTCRD][condition] = f["coords"][condition] - f["coords"][condition].mean(0)
    result = prepare_features(f, pad_to=pad_to)
    result["design_rows"] = rows
    return result


def prepare_partial_diffusion(features: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    present = features["padding_mask"]
    emit = present & ~features["is_in_context_conditioning"]
    valid = present[:, None] & features["atom37_mask"] & np.isfinite(features["coords"]).all(-1)
    if np.any(emit & ~valid[:, 1]):
        raise ValueError("partial diffusion requires a resolved finite CA/reference atom for every emitted token")
    latent = emit & features["supports_local_latent"]
    if np.any(latent & ((features["residue_type"] < 1) | (features["residue_type"] >= len(RESIDUES)))):
        raise ValueError("partial diffusion requires known source residue identities for latent tokens")
    if not emit.any():
        raise ValueError("partial diffusion requires at least one emitted token")
    if np.any(present[:, None] & features["atom37_mask"] & ~valid):
        raise ValueError("partial diffusion requires finite coordinates for every supplied atom")
    absolute = valid & (features[C_CRDGRP] == 0)
    origin = features["coords"][absolute if absolute.any() else valid].mean(0)
    # Structure builders may have already centered their source coordinates.
    shift = (features["reference_coordinates"] - features["coords"])[valid].mean(0) + origin
    coords = np.where(valid[..., None], features["coords"] - origin, 0)
    return (
        {
            **features,
            "coords": coords,
            "coords_nm": coords / 10,
            C_CRD: features[C_CRD] - origin,
            C_CENTROID: features[C_CENTROID] - origin,
        },
        shift,
    )


def features_from_condition(
    condition: int | Condition, *, rng: np.random.Generator | None = None, pad_to: int | None = None
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng() if rng is None else rng
    placed: list[tuple[int, AtomArray, int, bool, bool]] = []
    sources: list[tuple[AtomArray, np.ndarray]] = []
    if isinstance(condition, int) and not isinstance(condition, bool):
        if condition < 1:
            raise ValueError("length must be positive")
        n, design_length = condition, condition
        chains = np.zeros(n, np.int32)
        residue_index = np.arange(1, n + 1, dtype=np.int32)
    elif isinstance(condition, BinderDesign):
        design_length = int(rng.integers(condition.binder_length.minimum, condition.binder_length.maximum + 1))
        if design_length < 1:
            raise ValueError("binder length must be positive")
        atoms = condition.target
        if condition.target_chain is not None:
            atoms = atoms[atoms.chain_id == condition.target_chain]
        if np.any(~np.isin(atoms.res_name, RESIDUES[1:22])) or (
            "atomize" in atoms.get_annotation_categories() and atoms.get_annotation("atomize").any()
        ):
            from mufold.models.rfd4.molecules import features_for_molecular_binder

            return features_for_molecular_binder(atoms, design_length, condition.contacts(), rng=rng, pad_to=pad_to)
        residues = _residues(atoms)
        target_chains = list(dict.fromkeys(str(r.chain_id[0]) for r in residues))
        chains = np.array(
            [0] * design_length + [target_chains.index(str(r.chain_id[0])) + 1 for r in residues], np.int32
        )
        residue_index = np.array([*range(1, design_length + 1), *(int(r.res_id[0]) for r in residues)], np.int32)
        n = len(chains)
        sources.append((atoms, np.repeat(np.arange(design_length, n), [len(r) for r in residues])))
        contacts = condition.contacts()
        selected_contacts = {(str(r.chain_id[0]), int(r.res_id[0])) for r in residues}
        if not contacts <= selected_contacts:
            raise ValueError("interface references residues absent from the selected target")
        for i, residue in enumerate(residues):
            hot = (str(residue.chain_id[0]), int(residue.res_id[0])) in contacts
            placed.append((design_length + i, residue, 1, True, hot))
    elif isinstance(condition, MotifScaffolding):
        n = 0
        motif_sources: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
        for item in sample_layout(condition, rng):
            if isinstance(item, int):
                n += item
            elif isinstance(item, Place):
                motif = condition.motifs[item.motif]
                span = motif.spans[item.span]
                structure = motif.structure
                indices = np.flatnonzero(
                    (structure.chain_id == span.chain)
                    & (structure.res_id >= span.start)
                    & (structure.res_id <= span.end)
                )
                atoms = structure[indices]
                residues = _residues(atoms)
                if [int(r.res_id[0]) for r in residues] != list(range(span.start, span.end + 1)):
                    raise ValueError("motif span must contain every requested residue exactly once")
                parts, rows = motif_sources.setdefault(item.motif, ([], []))
                parts.append(indices)
                rows.append(np.repeat(np.arange(n, n + len(residues)), [len(r) for r in residues]))
                for residue in residues:
                    placed.append((n, residue, item.motif + 1, False, False))
                    n += 1
        for motif_index, (parts, rows) in motif_sources.items():
            sources.append((condition.motifs[motif_index].structure[np.concatenate(parts)], np.concatenate(rows)))
        design_length = n
        chains, residue_index = np.zeros(n, np.int32), np.arange(1, n + 1, dtype=np.int32)
    else:
        raise TypeError("condition must be a length, BinderDesign, or MotifScaffolding")
    f = _empty(n)
    f["chain_iid"], f[C_IDXGRP] = chains.copy(), chains.copy()
    f["residue_index"] = residue_index
    for row, residue, group, backbone, hotspot in placed:
        _put(
            f,
            row,
            residue,
            group,
            backbone_only=backbone,
            hotspot=hotspot,
            remove_oxt=bool(np.sum(chains == chains[row]) > 1),
        )
        if isinstance(condition, BinderDesign):
            code = str(residue.ins_code[0])
            f["insertion_code"][row] = ord(code) if code else 0
    entities: dict[tuple[int, ...], int] = {}
    for chain in np.unique(chains):
        selected = chains == chain
        signature = tuple(f[C_SEQ][selected].tolist())
        if signature not in entities:
            entities[signature] = len(entities) + 1
        f["molecule_entity_id"][selected] = entities[signature]
    add_protein_bonds(f, sources)
    f["reference_coordinates"] = np.nan_to_num(f["coords"])
    resolved_atoms = f["atom37_mask"] & np.isfinite(f["coords"]).all(-1)
    placeholders = (~f["atom37_mask"].any(-1)).sum()
    centroid = f["coords"][resolved_atoms].sum(0) / max(int(resolved_atoms.sum() + placeholders), 1)
    f["coords"][f["atom37_mask"]] -= centroid
    for group in np.unique(f[C_CRDGRP][f[C_CRDGRP] > 0]):
        mask = f[C_CRDGRP] == group
        f[C_INTCRD][mask] -= f[C_INTCRD][mask].mean(axis=0)
        f[C_INTCRD][mask] = f[C_INTCRD][mask] @ Rotation.random(random_state=rng).as_matrix().T
    result = prepare_features(f, pad_to=pad_to)
    result["design_rows"] = np.arange(design_length, dtype=np.int32)
    return result
