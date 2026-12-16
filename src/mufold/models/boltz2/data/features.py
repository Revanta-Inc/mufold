from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mufold.job import Assembly
from mufold.models.boltz2.data import const
from mufold.models.boltz2.data.constraints import Affinity, Constraint
from mufold.models.boltz2.data.mols import CCDMol, MolStore, mol_store
from mufold.models.boltz2.data.msa import ChainMSA
from mufold.models.boltz2.data.structure import Target, build_target, to_atom_array, with_coords
from mufold.models.boltz2.data.templates import Template as BoltzTemplate
from mufold.models.boltz2.data.tokenize import tokenize_structure
from mufold.prepared import PreparedJob

__all__ = [
    "ATOMS_PER_WINDOW",
    "CONFORMER_SEED",
    "JobFeatures",
    "affinity_features",
    "atom_features",
    "augment_ref_pos",
    "chain_constraint_features",
    "contact_constraint_features",
    "features_for_job",
    "featurize",
    "molecules_for",
    "pad_features",
    "residue_constraint_features",
    "token_features",
]

CONFORMER_SEED = 42  # PredictionDataset.__getitem__: np.random.default_rng(42) per item
ATOMS_PER_WINDOW = 32
NONPOLYMER = const.chain_type_ids["NONPOLYMER"]


def _one_hot(index: np.ndarray, num_classes: int) -> np.ndarray:
    index = np.asarray(index, np.int64)
    if index.size and (index.min() < 0 or index.max() >= num_classes):
        raise ValueError(f"one-hot index out of range [0, {num_classes})")
    out = np.zeros((*index.shape, num_classes), np.int64)
    np.put_along_axis(out, index[..., None], 1, axis=-1)
    return out


def _pad(x: np.ndarray, axis: int, pad_len: int, value: float = 0) -> np.ndarray:
    if pad_len <= 0:
        return x
    widths = [(0, 0)] * x.ndim
    widths[axis] = (0, pad_len)
    return np.pad(x, widths, constant_values=value)


def _token_matches(token: np.void, spec: tuple[int, int]) -> bool:
    """A polymer token is named by (asym, res_idx), a ligand token by (asym, atom_idx)."""
    key = token["atom_idx"] if token["mol_type"] == NONPOLYMER else token["res_idx"]
    return (int(token["asym_id"]), int(key)) == (int(spec[0]), int(spec[1]))


# Token features ----------------------------------------------------------------------------------


def token_features(
    tokens: np.ndarray,
    token_bonds: np.ndarray,
    target: Target,
    *,
    method: str | None = None,
) -> dict[str, np.ndarray]:
    n = len(tokens)
    method_id = const.method_types_ids["x-ray diffraction" if method is None else method.lower()]

    tok_to_idx = {int(t): i for i, t in enumerate(tokens["token_idx"])}
    bonds = np.zeros((n, n), np.float32)
    bonds_type = np.zeros((n, n), np.int64)
    for bond in token_bonds:
        i, j = tok_to_idx[int(bond["token_1"])], tok_to_idx[int(bond["token_2"])]
        bonds[i, j] = bonds[j, i] = 1
        bonds_type[i, j] = bonds_type[j, i] = bond["type"]

    info = const.contact_conditioning_info
    contact_conditioning = np.full((n, n), info["UNSELECTED"], np.int64)
    contact_threshold = np.zeros((n, n), np.float32)
    for binder, contacts, max_distance, _force in target.pocket_constraints:
        binder_mask = tokens["asym_id"] == binder
        for idx, token in enumerate(tokens):
            if any(_token_matches(token, c) for c in contacts):
                contact_conditioning[binder_mask, idx] = info["BINDER>POCKET"]
                contact_conditioning[idx, binder_mask] = info["POCKET>BINDER"]
                contact_threshold[binder_mask, idx] = max_distance
                contact_threshold[idx, binder_mask] = max_distance
    for token1, token2, max_distance, _force in target.contact_constraints:
        # First token matching token1, paired with the first matching token2.
        idx1 = next((i for i, t in enumerate(tokens) if _token_matches(t, token1)), None)
        if idx1 is None:
            continue
        idx2 = next((i for i, t in enumerate(tokens) if _token_matches(t, token2)), None)
        if idx2 is None:
            continue
        contact_conditioning[idx1, idx2] = contact_conditioning[idx2, idx1] = info["CONTACT"]
        contact_threshold[idx1, idx2] = contact_threshold[idx2, idx1] = max_distance
    if np.all(contact_conditioning == info["UNSELECTED"]):
        contact_conditioning[:] = info["UNSPECIFIED"]

    # Bond endpoints are global indices. Automatic head-to-tail detection therefore applies only to the first chain.
    # Set the cyclic flag explicitly for later chains.
    chains, b = target.structure.chains, target.structure.bonds
    res_num = chains["res_num"][b["chain_1"]]
    head_to_tail = ((res_num == b["res_2"] + 1) & (b["res_1"] == 0)) | ((res_num == b["res_1"] + 1) & (b["res_2"] == 0))
    hit = (b["chain_1"] == b["chain_2"]) & (res_num > 2) & (b["res_1"] != b["res_2"]) & head_to_tail
    cyclic_ids = {int(chains["asym_id"][c]): int(chains["res_num"][c]) for c in b["chain_1"][hit]}
    cyclic = np.array([cyclic_ids.get(int(a), 0) for a in tokens["asym_id"]], np.float32)

    return {
        "token_index": np.arange(n, dtype=np.int64),
        "residue_index": tokens["res_idx"].astype(np.int64),
        "asym_id": tokens["asym_id"].astype(np.int64),
        "entity_id": tokens["entity_id"].astype(np.int64),
        "sym_id": tokens["sym_id"].astype(np.int64),
        "mol_type": tokens["mol_type"].astype(np.int64),
        "res_type": _one_hot(tokens["res_type"], const.num_tokens),
        "disto_center": tokens["disto_coords"].astype(np.float32),
        "token_bonds": bonds[..., None],
        "type_bonds": bonds_type,
        "token_pad_mask": np.ones(n, np.float32),
        "token_resolved_mask": tokens["resolved_mask"].astype(np.float32),
        "token_disto_mask": tokens["disto_mask"].astype(np.float32),
        "contact_conditioning": _one_hot(contact_conditioning, len(info)),
        "contact_threshold": contact_threshold,
        "method_feature": np.full(n, method_id, np.int64),
        "modified": tokens["modified"].astype(np.int64),
        "cyclic_period": np.maximum(cyclic, tokens["cyclic_period"].astype(np.float32)),
        "affinity_token_mask": tokens["affinity_mask"].astype(np.float32),
    }


# Atom features -----------------------------------------------------------------------------------


def _atom_name_chars(name: str) -> list[int]:
    chars = [ord(c) - 32 for c in str(name).strip()]
    return chars + [0] * (4 - len(chars))


def _collinear_mask(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    norm1 = np.linalg.norm(v1, axis=1, keepdims=True)
    norm2 = np.linalg.norm(v2, axis=1, keepdims=True)
    v1 = v1 / (norm1 + 1e-6)
    v2 = v2 / (norm2 + 1e-6)
    mask_angle = np.abs(np.sum(v1 * v2, axis=1)) < 0.9063
    return mask_angle & (norm1.reshape(-1) > 1e-2) & (norm2.reshape(-1) > 1e-2)


def _frames_nonpolymer(
    tokens: np.ndarray,
    coords: np.ndarray,
    resolved: np.ndarray,
    atom_to_token: np.ndarray,
    frame_data: list,
    resolved_frame_data: list,
) -> tuple[np.ndarray, np.ndarray]:
    frame_data_arr = np.array(frame_data)
    resolved_frame = np.array(resolved_frame_data)
    asym_token = tokens["asym_id"]
    asym_atom = tokens["asym_id"][atom_to_token]
    token_idx = atom_idx = 0
    flat = coords.reshape(-1, 3)
    for chain_id in np.unique(tokens["asym_id"]):
        num_tokens = int((asym_token == chain_id).sum())
        chain_atoms = asym_atom == chain_id
        num_atoms = int(chain_atoms.sum())
        if tokens[token_idx]["mol_type"] != NONPOLYMER or num_atoms < 3:
            token_idx += num_tokens
            atom_idx += num_atoms
            continue
        xyz = flat[chain_atoms]
        dist = ((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(-1) ** 0.5
        pair = 1 - (resolved[chain_atoms][None, :] * resolved[chain_atoms][:, None]).astype(np.float32)
        pair[pair == 1] = np.inf
        indices = np.argsort(dist + pair, axis=1)
        frames = np.concatenate([indices[:, 1:2], indices[:, 0:1], indices[:, 2:3]], 1) + atom_idx
        frame_data_arr[token_idx : token_idx + num_atoms, :] = frames
        resolved_frame[token_idx : token_idx + num_atoms] = resolved[frames].all(axis=1)
        token_idx += num_tokens
        atom_idx += num_atoms
    expanded = flat[frame_data_arr]
    collinear = _collinear_mask(expanded[:, 1] - expanded[:, 0], expanded[:, 1] - expanded[:, 2])
    return frame_data_arr, resolved_frame & collinear


def _token_frame(token: np.void, token_atoms: np.ndarray) -> tuple[int, int, int, bool]:
    """The per-token frame atoms of ``process_atom_features(compute_frames=True)``."""
    res_type = const.tokens[token["res_type"]]
    res_name = str(token["res_name"])
    present = token_atoms["is_present"]
    names = token_atoms["name"]
    polymer = {
        const.chain_type_ids["PROTEIN"]: ("N", "CA", "C"),
        const.chain_type_ids["DNA"]: ("C1'", "C3'", "C4'"),
        const.chain_type_ids["RNA"]: ("C1'", "C3'", "C4'"),
    }
    if token["atom_num"] < 3 or res_type in ("PAD", "UNK", "-"):
        return 0, 0, 0, False
    frame_names = polymer.get(int(token["mol_type"]))
    if frame_names is None:
        return 0, 0, 0, False
    if res_name in const.ref_atoms:
        a, b, c = (const.ref_atoms[res_name].index(x) for x in frame_names)
        return a, b, c, bool(present[a] and present[b] and present[c])
    # Modified protein residues use CA, N, C order. Standard residues use N, CA, C.
    if int(token["mol_type"]) == const.chain_type_ids["PROTEIN"]:
        frame_names = ("CA", "N", "C")
    idx, ok = [], True
    for x in frame_names:
        hit = names == x
        idx.append(int(hit.argmax()))
        ok = ok and bool(hit.any() and present[idx[-1]])
    return idx[0], idx[1], idx[2], ok


def augment_ref_pos(
    ref_pos: np.ndarray,
    ref_space_uid: np.ndarray,
    resolved: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    out = ref_pos.copy()
    for i in range(int(ref_space_uid.max(initial=0))):
        included = ref_space_uid == i
        if not included.any() or not resolved[included].any():
            continue
        x, m = out[included], resolved[included].astype(np.float32)
        x = x - (x * m[:, None]).sum(0, keepdims=True) / m.sum()
        q = rng.standard_normal(4).astype(np.float32)
        q = q / np.copysign(np.sqrt((q * q).sum()), q[0])
        r, qi, qj, qk = q
        two_s = 2.0 / (q * q).sum()
        rot = np.array(
            [
                [
                    1 - two_s * (qj * qj + qk * qk),
                    two_s * (qi * qj - qk * r),
                    two_s * (qi * qk + qj * r),
                ],
                [
                    two_s * (qi * qj + qk * r),
                    1 - two_s * (qi * qi + qk * qk),
                    two_s * (qj * qk - qi * r),
                ],
                [
                    two_s * (qi * qk - qj * r),
                    two_s * (qj * qk + qi * r),
                    1 - two_s * (qi * qi + qj * qj),
                ],
            ],
            np.float32,
        )
        shift = rng.standard_normal((1, 3)).astype(np.float32)
        out[included] = x @ rot + shift
    return out


def atom_features(
    tokens: np.ndarray,
    target: Target,
    molecules: Mapping[str, CCDMol],
    *,
    rng: np.random.Generator | None = None,
    augment: bool = True,
    disto_target: bool = False,
    atoms_per_window_queries: int = ATOMS_PER_WINDOW,
    min_dist: float = 2.0,
    max_dist: float = 22.0,
    num_bins: int = 64,
) -> dict[str, np.ndarray]:
    structure = target.structure
    conformer_rng = np.random.default_rng(CONFORMER_SEED)
    chain_res_ids: dict[tuple[int, int], int] = {}
    conf_ids: dict[tuple[int, int], int] = {}

    names, elements, charges, conformer, chirality = [], [], [], [], []
    ref_space_uid, atom_to_token, backbone = [], [], []
    token_to_rep_atom, token_to_center_atom, r_set_to_rep_atom = [], [], []
    frame_data, resolved_frame_data = [], []
    atom_rows = []
    atom_idx = 0
    for token_id, token in enumerate(tokens):
        chain_idx, res_id = int(token["asym_id"]), int(token["res_idx"])
        chain = structure.chains[chain_idx]
        key = (chain_idx, res_id)
        new_idx = chain_res_ids.setdefault(key, len(chain_res_ids))

        mol = molecules[str(token["res_name"])]
        if key not in conf_ids:
            conf_ids[key] = int(conformer_rng.choice(list(range(len(mol.conformers)))))
        xyz = mol.conformers[conf_ids[key]]

        start, num = int(token["atom_idx"]), int(token["atom_num"])
        token_atoms = structure.atoms[start : start + num]
        ref = [mol.name_to_index[str(a)] for a in token_atoms["name"]]
        atom_rows.append(token_atoms)
        ref_space_uid += [new_idx] * num
        atom_to_token += [token_id] * num
        names += [_atom_name_chars(a) for a in token_atoms["name"]]
        elements.append(mol.element[ref])
        charges.append(mol.charge[ref])
        conformer.append(xyz[ref])
        chirality.append(mol.chirality[ref])

        token_to_rep_atom.append(atom_idx + int(token["disto_idx"]) - start)
        token_to_center_atom.append(atom_idx + int(token["center_idx"]) - start)
        if chain["mol_type"] != NONPOLYMER and token["resolved_mask"]:
            r_set_to_rep_atom.append(atom_idx + int(token["center_idx"]) - start)

        if chain["mol_type"] == const.chain_type_ids["PROTEIN"]:
            index = const.protein_backbone_atom_index
            backbone += [index[a] + 1 if a in index else 0 for a in token_atoms["name"]]
        elif chain["mol_type"] in (const.chain_type_ids["DNA"], const.chain_type_ids["RNA"]):
            index, offset = (
                const.nucleic_backbone_atom_index,
                len(const.protein_backbone_atom_index),
            )
            backbone += [index[a] + 1 + offset if a in index else 0 for a in token_atoms["name"]]
        else:
            backbone += [0] * num

        a, b, c, ok = _token_frame(token, token_atoms)
        frame_data.append([a + atom_idx, b + atom_idx, c + atom_idx])
        resolved_frame_data.append(ok)
        atom_idx += num

    atoms = np.concatenate(atom_rows)
    n_atoms, n_tokens = len(atoms), len(tokens)
    resolved = atoms["is_present"].copy()
    coords = atoms["coords"].astype(np.float32)[None]  # [1, A, 3]
    atom_to_token_idx = np.asarray(atom_to_token, np.int64)

    frames, frame_mask = _frames_nonpolymer(
        tokens, coords[0], resolved, atom_to_token_idx, frame_data, resolved_frame_data
    )

    # Center the (ground truth / predicted) coordinates on the resolved atoms.
    m = resolved.astype(np.float32)
    center = (coords * m[None, :, None]).sum(axis=1) / max(float(m.sum()), 1.0)
    coords = coords - center[:, None]

    uid = np.asarray(ref_space_uid, np.int64)
    ref_pos = np.concatenate(conformer).astype(np.float32)
    if augment:
        ref_pos = augment_ref_pos(ref_pos, uid, resolved, rng or np.random.default_rng())

    disto_coords = tokens["disto_coords"].astype(np.float32)  # disto atom coords, [N, 3]
    out = {
        "ref_pos": ref_pos,
        "atom_resolved_mask": resolved,
        "ref_atom_name_chars": _one_hot(np.asarray(names, np.int64), 64),
        "ref_element": _one_hot(np.concatenate(elements), const.num_elements),
        "ref_charge": np.concatenate(charges).astype(np.float32),
        "ref_chirality": np.concatenate(chirality).astype(np.int64),
        "atom_backbone_feat": _one_hot(
            np.asarray(backbone, np.int64),
            1 + len(const.protein_backbone_atom_index) + len(const.nucleic_backbone_atom_index),
        ),
        "ref_space_uid": uid,
        "coords": coords.astype(np.float32),
        "atom_pad_mask": np.ones(n_atoms, np.float32),
        "atom_to_token": _one_hot(atom_to_token_idx, n_tokens),
        "token_to_rep_atom": _one_hot(np.asarray(token_to_rep_atom, np.int64), n_atoms),
        "r_set_to_rep_atom": _one_hot(np.asarray(r_set_to_rep_atom, np.int64), n_atoms).reshape(-1, n_atoms),
        "token_to_center_atom": _one_hot(np.asarray(token_to_center_atom, np.int64), n_atoms),
        "disto_coords_ensemble": disto_coords[None],
        "bfactor": atoms["bfactor"].astype(np.float32),
        "plddt": atoms["plddt"].astype(np.float32),
        "frames_idx": frames.astype(np.int64)[None],
        "frame_resolved_mask": frame_mask.astype(bool)[None],
    }
    if disto_target:
        dists = np.sqrt(((disto_coords[:, None] - disto_coords[None]) ** 2).sum(-1))
        boundaries = np.linspace(min_dist, max_dist, num_bins - 1, dtype=np.float32)
        bins = (dists[..., None] > boundaries).sum(-1)
        out["disto_target"] = _one_hot(bins, num_bins).astype(np.float32)[:, :, None]

    pad_len = ((n_atoms - 1) // atoms_per_window_queries + 1) * atoms_per_window_queries - n_atoms
    for key in (
        "atom_pad_mask",
        "ref_pos",
        "atom_resolved_mask",
        "ref_atom_name_chars",
        "ref_element",
        "ref_charge",
        "ref_chirality",
        "atom_backbone_feat",
        "ref_space_uid",
        "atom_to_token",
        "bfactor",
        "plddt",
    ):
        out[key] = _pad(out[key], 0, pad_len)
    for key in ("coords", "token_to_rep_atom", "token_to_center_atom", "r_set_to_rep_atom"):
        out[key] = _pad(out[key], 1, pad_len)
    return out


# Constraint features (for the steering potentials) -----------------------------------------------


def residue_constraint_features(target: Target) -> dict[str, np.ndarray]:
    """Index tables transposed to `[k, n]`."""
    c = target.residue_constraints

    def idx(name: str, width: int) -> np.ndarray:
        return np.asarray(c[name]["atom_idxs"], np.int64).reshape(-1, width).T

    return {
        "rdkit_bounds_index": idx("rdkit_bounds_constraints", 2),
        "rdkit_bounds_bond_mask": c["rdkit_bounds_constraints"]["is_bond"].astype(bool),
        "rdkit_bounds_angle_mask": c["rdkit_bounds_constraints"]["is_angle"].astype(bool),
        "rdkit_upper_bounds": c["rdkit_bounds_constraints"]["upper_bound"].astype(np.float32),
        "rdkit_lower_bounds": c["rdkit_bounds_constraints"]["lower_bound"].astype(np.float32),
        "chiral_atom_index": idx("chiral_atom_constraints", 4),
        "chiral_reference_mask": c["chiral_atom_constraints"]["is_reference"].astype(bool),
        "chiral_atom_orientations": c["chiral_atom_constraints"]["is_r"].astype(bool),
        "stereo_bond_index": idx("stereo_bond_constraints", 4),
        "stereo_reference_mask": c["stereo_bond_constraints"]["is_reference"].astype(bool),
        "stereo_bond_orientations": c["stereo_bond_constraints"]["is_e"].astype(bool),
        "planar_bond_index": idx("planar_bond_constraints", 6),
        "planar_ring_5_index": idx("planar_ring_5_constraints", 5),
        "planar_ring_6_index": idx("planar_ring_6_constraints", 6),
    }


def chain_constraint_features(target: Target) -> dict[str, np.ndarray]:
    s = target.structure
    inter = s.bonds[s.bonds["chain_1"] != s.bonds["chain_2"]]
    entity = s.chains["entity_id"]
    pairs = [(i, j) for i in range(len(entity)) for j in range(i + 1, len(entity)) if entity[i] == entity[j]]
    return {
        "connected_chain_index": np.stack([inter["chain_1"], inter["chain_2"]]).astype(np.int64),
        "connected_atom_index": np.stack([inter["atom_1"], inter["atom_2"]]).astype(np.int64),
        "symmetric_chain_index": np.asarray(pairs, np.int64).reshape(-1, 2).T,
    }


def contact_constraint_features(tokens: np.ndarray, target: Target) -> dict[str, np.ndarray]:
    pair_index, union_index, thresholds = [], [], []

    def add(atoms_1: np.ndarray, atoms_2: np.ndarray, max_distance: float) -> None:
        pairs = np.stack(np.meshgrid(atoms_1, atoms_2, indexing="ij"), -1).reshape(-1, 2).T
        pair_index.append(pairs)
        union_index.append(np.full(pairs.shape[1], len(union_index), np.int64))
        thresholds.append(np.full(pairs.shape[1], max_distance, np.float32))

    def token_atoms(token: np.void) -> np.ndarray:
        return np.arange(token["atom_idx"], token["atom_idx"] + token["atom_num"])

    for binder, contacts, max_distance, force in target.pocket_constraints:
        if not force:
            continue
        chain = target.structure.chains[binder]
        binder_atoms = np.arange(chain["atom_idx"], chain["atom_idx"] + chain["atom_num"])
        for token in tokens:
            if any(_token_matches(token, c) for c in contacts):
                add(binder_atoms, token_atoms(token), max_distance)
    for token1, token2, max_distance, force in target.contact_constraints:
        if not force:
            continue
        t1 = next((t for t in tokens if _token_matches(t, token1)), None)
        t2 = next((t for t in tokens if _token_matches(t, token2)), None)
        if t1 is not None and t2 is not None:
            add(token_atoms(t1), token_atoms(t2), max_distance)

    if not pair_index:
        return {
            "contact_pair_index": np.zeros((2, 0), np.int64),
            "contact_union_index": np.zeros(0, np.int64),
            "contact_negation_mask": np.zeros(0, bool),
            "contact_thresholds": np.zeros(0, np.float32),
        }
    union = np.concatenate(union_index)
    return {
        "contact_pair_index": np.concatenate(pair_index, axis=1).astype(np.int64),
        "contact_union_index": union,
        "contact_negation_mask": np.ones(len(union), bool),
        "contact_thresholds": np.concatenate(thresholds),
    }


# Padding to a fixed shape -------------------------------------------------------------------------

_TOKEN, _ATOM, _MSA_ROW = "token", "atom", "msa_row"

# Every feature whose shape follows the token, atom, or MSA row count, and which axes do:
# ``process_token_features``/``process_atom_features``/``process_msa_features``'s
# ``max_tokens``/``max_atoms`` branches, and the template features' ``num_tokens``.
_PAD_AXES: dict[str, tuple[tuple[int, str], ...]] = {
    "affinity_token_mask": ((0, _TOKEN),),
    "asym_id": ((0, _TOKEN),),
    "atom_backbone_feat": ((0, _ATOM),),
    "atom_pad_mask": ((0, _ATOM),),
    "atom_resolved_mask": ((0, _ATOM),),
    "atom_to_token": ((0, _ATOM), (1, _TOKEN)),
    "bfactor": ((0, _ATOM),),
    "contact_conditioning": ((0, _TOKEN), (1, _TOKEN)),
    "contact_threshold": ((0, _TOKEN), (1, _TOKEN)),
    "coords": ((1, _ATOM),),
    "cyclic_period": ((0, _TOKEN),),
    "deletion_mean": ((0, _TOKEN),),
    "deletion_mean_affinity": ((0, _TOKEN),),
    "deletion_value": ((0, _MSA_ROW), (1, _TOKEN)),
    "disto_center": ((0, _TOKEN),),
    "disto_coords_ensemble": ((1, _TOKEN),),
    "disto_target": ((0, _TOKEN), (1, _TOKEN)),
    "entity_id": ((0, _TOKEN),),
    "frame_resolved_mask": ((1, _TOKEN),),
    "frames_idx": ((1, _TOKEN),),
    "has_deletion": ((0, _MSA_ROW), (1, _TOKEN)),
    "method_feature": ((0, _TOKEN),),
    "modified": ((0, _TOKEN),),
    "mol_type": ((0, _TOKEN),),
    "msa": ((0, _MSA_ROW), (1, _TOKEN)),
    "msa_mask": ((0, _MSA_ROW), (1, _TOKEN)),
    "msa_paired": ((0, _MSA_ROW), (1, _TOKEN)),
    "plddt": ((0, _ATOM),),
    "profile": ((0, _TOKEN),),
    "profile_affinity": ((0, _TOKEN),),
    "query_to_template": ((1, _TOKEN),),
    "r_set_to_rep_atom": ((0, _TOKEN), (1, _ATOM)),
    "ref_atom_name_chars": ((0, _ATOM),),
    "ref_charge": ((0, _ATOM),),
    "ref_chirality": ((0, _ATOM),),
    "ref_element": ((0, _ATOM),),
    "ref_pos": ((0, _ATOM),),
    "ref_space_uid": ((0, _ATOM),),
    "res_type": ((0, _TOKEN),),
    "residue_index": ((0, _TOKEN),),
    "sym_id": ((0, _TOKEN),),
    "template_ca": ((1, _TOKEN),),
    "template_cb": ((1, _TOKEN),),
    "template_frame_rot": ((1, _TOKEN),),
    "template_frame_t": ((1, _TOKEN),),
    "template_mask": ((1, _TOKEN),),
    "template_mask_cb": ((1, _TOKEN),),
    "template_mask_frame": ((1, _TOKEN),),
    "template_restype": ((1, _TOKEN),),
    "token_bonds": ((0, _TOKEN), (1, _TOKEN)),
    "token_disto_mask": ((0, _TOKEN),),
    "token_index": ((0, _TOKEN),),
    "token_pad_mask": ((0, _TOKEN),),
    "token_resolved_mask": ((0, _TOKEN),),
    "token_to_center_atom": ((0, _TOKEN), (1, _ATOM)),
    "token_to_rep_atom": ((0, _TOKEN), (1, _ATOM)),
    "type_bonds": ((0, _TOKEN), (1, _TOKEN)),
    "visibility_ids": ((1, _TOKEN),),
}
# Padded MSA tokens use the gap ID and have a zero mask.
_PAD_VALUE = {"msa": const.token_ids["-"]}


def pad_features(
    feats: Mapping[str, Any],
    *,
    max_tokens: int | None = None,
    max_atoms: int | None = None,
    max_msa_rows: int | None = None,
) -> dict[str, Any]:
    """Added token, atom, and MSA rows have zero masks. Use masked centering during sampling to exclude padded atoms
    from the centroid.
    """
    n_tokens = len(np.asarray(feats["token_pad_mask"]))
    n_atoms = len(np.asarray(feats["atom_pad_mask"]))
    n_msa = np.asarray(feats["msa"]).shape[0] if "msa" in feats else 0
    if max_atoms is not None and max_atoms % ATOMS_PER_WINDOW:
        raise ValueError(f"max_atoms must be a multiple of {ATOMS_PER_WINDOW}, got {max_atoms}")
    grow = {
        _TOKEN: 0 if max_tokens is None else max_tokens - n_tokens,
        _ATOM: 0 if max_atoms is None else max_atoms - n_atoms,
        _MSA_ROW: 0 if (max_msa_rows is None or "msa" not in feats) else max_msa_rows - n_msa,
    }
    if grow[_TOKEN] < 0 or grow[_ATOM] < 0 or grow[_MSA_ROW] < 0:
        raise ValueError(
            f"input does not fit: {n_tokens} tokens / {n_atoms} atoms / {n_msa} msa rows "
            f"exceed max_tokens={max_tokens} / max_atoms={max_atoms} / max_msa_rows={max_msa_rows}"
        )
    out = dict(feats)
    if not (grow[_TOKEN] or grow[_ATOM] or grow[_MSA_ROW]):
        return out
    for key, axes in _PAD_AXES.items():
        if key not in out:
            continue
        value = np.asarray(out[key])
        shape = list(value.shape)
        for axis, kind in axes:
            if axis < value.ndim and grow[kind]:
                shape[axis] += grow[kind]
        if tuple(shape) == value.shape:
            continue
        fill = _PAD_VALUE.get(key, 0)
        padded = np.zeros(shape, value.dtype) if fill == 0 else np.full(shape, fill, value.dtype)
        padded[tuple(slice(0, s) for s in value.shape)] = value
        out[key] = padded
    return out


# Assembly ----------------------------------------------------------------------------------------


def molecules_for(tokens: np.ndarray, target: Target, store: MolStore | None = None) -> dict[str, CCDMol]:
    out: dict[str, CCDMol] = {}
    for name in sorted(set(tokens["res_name"].tolist())):
        if name in target.extra_mols:
            out[name] = target.extra_mols[name]
        else:
            if store is None:
                store = mol_store()
            out[name] = store[name]
    return out


def _chain_msas(target: Target, msas: "Mapping[str, ChainMSA] | None") -> "dict[int, ChainMSA]":
    """Per-asym alignments: ``msas[chain name]`` first, then the chain's own ChainMSA."""
    out = {}
    for chain in target.chains:
        if chain.mol_type != const.chain_type_ids["PROTEIN"]:
            continue
        msa = (msas or {}).get(chain.name, chain.msa)
        if msa is None:
            continue
        if not isinstance(msa, ChainMSA):
            raise TypeError(f"alignment for chain {chain.name} must be a ChainMSA")
        out[chain.asym_id] = msa
    return out


def _chain_res_type(target: Target) -> dict[int, np.ndarray]:
    """Each chain's residue types as the structure stores them (whole chain, even if cropped)."""
    s = target.structure
    return {int(c["asym_id"]): s.residues["res_type"][c["res_idx"] : c["res_idx"] + c["res_num"]] for c in s.chains}


def _msa_features(
    tokens: np.ndarray,
    target: Target,
    chain_msas: "Mapping[int, ChainMSA]",
    *,
    zero_deletions: bool,
    affinity: bool,
) -> dict[str, np.ndarray]:
    from mufold.models.boltz2.data.msa import affinity_msa_features, msa_features

    args = (
        tokens["asym_id"],
        tokens["res_idx"],
        tokens["mol_type"],
        _chain_res_type(target),
        dict(chain_msas),
    )
    out = msa_features(*args, max_seqs=const.max_msa_seqs, zero_deletions=zero_deletions)
    if affinity:
        out |= affinity_msa_features(*args, zero_deletions=zero_deletions)
    return out


class _RDKitMols(Mapping[str, Any]):
    def __init__(self, store: MolStore) -> None:
        self._store = store

    def __getitem__(self, code: str) -> Any:
        return self._store[code].rdkit()

    def __iter__(self) -> Iterator[str]:
        return iter(self._store.codes)

    def __len__(self) -> int:
        return len(self._store)


def _template_features(
    tokens: np.ndarray, target: Target, *, affinity: bool, store: MolStore | None
) -> dict[str, np.ndarray]:
    from mufold.models.boltz2.data.templates import dummy_template_features, template_features

    templates = () if affinity else target.templates
    if not templates:
        return dummy_template_features(len(tokens))
    protein = const.chain_type_ids["PROTEIN"]
    sequences = {c.name: target.sequences[c.entity_id] for c in target.chains if c.mol_type == protein}
    return template_features(
        tokens["asym_id"],
        tokens["res_idx"],
        target.chain_names,
        sequences,
        templates,
        mols=_RDKitMols(store if store is not None else mol_store()),
    )


def featurize(
    target: Target,
    tokens: np.ndarray,
    token_bonds: np.ndarray,
    *,
    msas: "Mapping[str, ChainMSA] | None" = None,
    seed: int | None = 0,
    augment: bool = True,
    zero_deletions: bool = False,
    disto_target: bool = False,
    affinity: bool = False,
    method: str | None = None,
    store: MolStore | None = None,
    include_msa: bool = True,
    include_templates: bool = True,
    max_tokens: int | None = None,
    max_atoms: int | None = None,
    max_msa_rows: int | None = None,
) -> dict[str, Any]:
    """`Boltz2Featurizer.process(training=False, compute_frames=True, compute_constraint_features=True)` on tokens of
    `target`.
    """
    rng = np.random.default_rng(seed)
    molecules = molecules_for(tokens, target, store)
    feats: dict[str, Any] = {
        **token_features(tokens, token_bonds, target, method=method or target.method),
        **atom_features(tokens, target, molecules, rng=rng, augment=augment, disto_target=disto_target),
    }
    if include_msa:
        chain_msas = _chain_msas(target, msas)
        feats |= _msa_features(tokens, target, chain_msas, zero_deletions=zero_deletions, affinity=affinity)
    if affinity:
        if target.affinity is None:
            raise ValueError(f"{target.name}: no affinity binder")
        feats["affinity_mw"] = target.affinity.mw
    if include_templates:
        feats |= _template_features(tokens, target, affinity=affinity, store=store)
    feats["ensemble_ref_idxs"] = np.zeros(1, np.int64)
    feats |= residue_constraint_features(target)
    feats |= chain_constraint_features(target)
    feats |= contact_constraint_features(tokens, target)
    return pad_features(feats, max_tokens=max_tokens, max_atoms=max_atoms, max_msa_rows=max_msa_rows)


@dataclass(frozen=True, slots=True)
class JobFeatures(PreparedJob):
    target: Target
    msas: "Mapping[str, ChainMSA] | None" = field(default=None, kw_only=True)
    zero_deletions: bool = field(default=False, kw_only=True)


def features_for_job(
    job: Assembly,
    *,
    constraints: Sequence[Constraint] = (),
    templates: Sequence[BoltzTemplate] = (),
    affinity: Affinity | str | None = None,
    method: str | None = None,
    msas: "Mapping[str, ChainMSA] | None" = None,
    seed: int | None = 0,
    smiles_seed: int | None = None,
    augment: bool = True,
    zero_deletions: bool = False,
    disto_target: bool = False,
    store: MolStore | None = None,
    max_tokens: int | None = None,
    max_atoms: int | None = None,
    max_msa_rows: int | None = None,
) -> JobFeatures:
    """Prepare model features and shared metadata for the structure pass."""
    target = build_target(
        job,
        constraints=constraints,
        templates=templates,
        affinity=affinity,
        method=method,
        store=store,
        seed=smiles_seed,
    )
    tokens, token_bonds = tokenize_structure(target.structure, target.affinity)
    feats = featurize(
        target,
        tokens,
        token_bonds,
        msas=msas,
        seed=seed,
        augment=augment,
        zero_deletions=zero_deletions,
        disto_target=disto_target,
        store=store,
        max_tokens=max_tokens,
        max_atoms=max_atoms,
        max_msa_rows=max_msa_rows,
    )
    return JobFeatures(
        job.name,
        feats,
        to_atom_array(target, store=store),
        target,
        components=target.components,
        msas=msas,
        zero_deletions=zero_deletions,
    )


def affinity_features(
    target: Target,
    coords: np.ndarray,
    *,
    msas: "Mapping[str, ChainMSA] | None" = None,
    seed: int | None = 0,
    augment: bool = True,
    zero_deletions: bool = False,
    disto_target: bool = False,
    store: MolStore | None = None,
) -> dict[str, Any]:
    from mufold.models.boltz2.data.affinity import AFFINITY_MAX_ATOMS, AFFINITY_MAX_TOKENS, affinity_crop

    if target.affinity is None:
        raise ValueError(f"{target.name}: no affinity binder")
    posed = with_coords(target, coords)
    tokens, token_bonds = tokenize_structure(posed.structure, posed.affinity)
    keep = affinity_crop(
        tokens["asym_id"],
        tokens["res_idx"],
        tokens["mol_type"],
        tokens["atom_num"],
        tokens["center_coords"],
        tokens["resolved_mask"],
        tokens["affinity_mask"],
        max_tokens=AFFINITY_MAX_TOKENS,
        max_atoms=AFFINITY_MAX_ATOMS,
    )
    # The cropped tokens keep their original token_idx; only bonds within the crop stay.
    tokens = tokens[keep]
    inside = np.isin(token_bonds["token_1"], tokens["token_idx"]) & np.isin(token_bonds["token_2"], tokens["token_idx"])
    token_bonds = token_bonds[inside]
    return featurize(
        posed,
        tokens,
        token_bonds,
        msas=msas,
        seed=seed,
        augment=augment,
        zero_deletions=zero_deletions,
        disto_target=disto_target,
        affinity=True,
        method="other",
        store=store,
    )
