from typing import Any

import numpy as np

__all__ = ["ATOM_TYPES", "N_RESTYPE", "features_from_length", "pad_features"]

# This atom order indexes the one-hot features consumed by the checkpoint.
ATOM_TYPES = (
    "N",
    "CA",
    "C",
    "O",
    "CB",
    "CG",
    "CG1",
    "CG2",
    "OG",
    "OG1",
    "SG",
    "CD",
    "CD1",
    "CD2",
    "ND1",
    "ND2",
    "OD1",
    "OD2",
    "SD",
    "CE",
    "CE1",
    "CE2",
    "CE3",
    "NE",
    "NE1",
    "NE2",
    "OE1",
    "OE2",
    "CH2",
    "NH1",
    "NH2",
    "OH",
    "CZ",
    "CZ2",
    "CZ3",
    "NZ",
    "OXT",
)
ATOM_SYMBOLS = ("N", "C", "O", "S")
N_RESTYPE = 20
_CA = ATOM_TYPES.index("CA")


def features_from_length(length: int) -> dict[str, np.ndarray]:
    atom_type = np.zeros((length, len(ATOM_TYPES)), dtype=np.float32)
    atom_type[:, _CA] = 1.0
    atom_symbol = np.zeros((length, len(ATOM_SYMBOLS)), dtype=np.float32)
    atom_symbol[:, ATOM_SYMBOLS.index("C")] = 1.0

    features: dict[str, Any] = {
        "token_mask": np.ones(length, dtype=np.float32),
        "token_index": np.arange(length, dtype=np.float32),
        "residue_index": np.arange(length, dtype=np.float32) + 1,
        "asym_id": np.zeros(length, dtype=np.float32),
        "sym_id": np.zeros(length, dtype=np.float32),
        "entity_id": np.zeros(length, dtype=np.float32),
        "is_atomized": np.zeros(length, dtype=np.float32),
        "gt_restype": np.zeros((length, N_RESTYPE), dtype=np.float32),
        "atom_type": atom_type,
        "atom_symbol": atom_symbol,
        "gt_atom_mask": np.ones(length, dtype=np.float32),
        "gt_atom_positions": np.zeros((length, 3), dtype=np.float32),
        "cond_group": np.zeros(length, dtype=np.float32),
        "cond_seq_mask": np.zeros(length, dtype=np.float32),
        "cond_struct_mask": np.zeros(length, dtype=np.float32),
        "cond_struct_frame_mask": np.zeros(length, dtype=np.float32),
        "cond_interface_mask": np.zeros(length, dtype=np.float32),
    }
    _add_frame_indices(features)
    _add_struct_frame_mask(features)
    return features


def _add_frame_indices(features: dict[str, Any]) -> None:
    atom_type = np.asarray(features["atom_type"])
    residue_index = np.asarray(features["residue_index"])
    n_token = atom_type.shape[0]
    if n_token < 3:
        raise ValueError(f"need at least 3 tokens to build frames, got {n_token}")

    # Neighboring Cα frames never span a chain boundary.
    asym_id = np.asarray(features["asym_id"])
    cindex = np.arange(n_token)
    lindex = np.full(n_token, -1)
    rindex = np.full(n_token, -1)
    ca_rank: dict[int, tuple[list[int], int]] = {}
    for chain in dict.fromkeys(asym_id.tolist()):
        positions = np.flatnonzero((asym_id == chain) & (atom_type[:, _CA] > 0)).tolist()
        for rank, position in enumerate(positions):
            ca_rank[position] = (positions, rank)

    for i in range(n_token):
        if i in ca_rank:
            positions, rank = ca_rank[i]
            if rank > 0:
                lindex[i] = positions[rank - 1]
            if rank < len(positions) - 1:
                rindex[i] = positions[rank + 1]
        else:
            if i > 0 and residue_index[i - 1] == residue_index[i]:
                lindex[i] = i - 1
            if i < n_token - 1 and residue_index[i] == residue_index[i + 1]:
                rindex[i] = i + 1
    complete = (lindex != -1) & (rindex != -1)

    lindex_adj, rindex_adj, cindex_adj = lindex.copy(), rindex.copy(), cindex.copy()
    for i in range(n_token):
        if complete[i]:
            continue
        if i in ca_rank:
            # A terminal Cα borrows its neighbor’s triple. Chains shorter than three residues have no such frame.
            positions, rank = ca_rank[i]
            neighbor = rindex[i] if rank == 0 else lindex[i]
            if neighbor == -1 or lindex[neighbor] == -1 or rindex[neighbor] == -1:
                chain = int(asym_id[i])
                raise ValueError(
                    f"chain {chain} has {len(positions)} C-alpha tokens; frames need at "
                    "least 3 per chain, since a terminal one borrows its neighbor's"
                )
            lindex_adj[i], rindex_adj[i] = lindex[neighbor], rindex[neighbor]
            cindex_adj[i] = neighbor
        else:
            lindex_adj[i], rindex_adj[i] = lindex_adj[i - 1], rindex_adj[i - 1]
            cindex_adj[i] = cindex_adj[i - 1]

    features.update(
        {
            "token_frame_lindex": lindex,
            "token_frame_rindex": rindex,
            "token_frame_lindex_adj": lindex_adj,
            "token_frame_rindex_adj": rindex_adj,
            "token_frame_cindex_adj": cindex_adj,
        }
    )


def _add_struct_frame_mask(features: dict[str, Any]) -> None:
    present = features["gt_atom_mask"].astype(bool)
    valid = (
        present[features["token_frame_cindex_adj"]]
        & present[features["token_frame_lindex_adj"]]
        & present[features["token_frame_rindex_adj"]]
    )
    features["token_struct_mask"] = features["gt_atom_mask"]
    features["token_struct_frame_mask"] = valid.astype(np.float32)


def pad_features(features: dict[str, Any], n_token: int) -> dict[str, np.ndarray]:
    """Padded tokens have zero masks and their own chain ID. Existing frame indices keep their original values."""
    present = len(features["token_mask"])
    if n_token == present:
        return dict(features)
    if n_token < present:
        raise ValueError(f"cannot pad {present} tokens down to {n_token}")
    pad = n_token - present

    padded: dict[str, np.ndarray] = {}
    for key, value in features.items():
        array = np.asarray(value)
        if key.startswith("token_frame_"):
            block = np.arange(present, n_token, dtype=array.dtype)
        else:
            block = np.zeros((pad, *array.shape[1:]), dtype=array.dtype)
        padded[key] = np.concatenate([array, block])

    tail = slice(present, n_token)
    padded["token_mask"][tail] = 0.0
    padded["gt_atom_mask"][tail] = 0.0
    padded["token_index"][tail] = np.arange(present, n_token)
    padded["residue_index"][tail] = np.arange(1, pad + 1)
    padded["asym_id"][tail] = padded["asym_id"][:present].max() + 1
    padded["entity_id"][tail] = padded["entity_id"][:present].max() + 1
    padded["atom_type"][tail] = 0.0
    padded["atom_type"][tail, ATOM_TYPES.index("CA")] = 1.0

    return padded
