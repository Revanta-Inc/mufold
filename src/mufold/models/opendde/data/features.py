import itertools
from collections.abc import Mapping, Sequence

import biotite.structure as struc
import numpy as np
from biotite.structure import AtomArray

from mufold.models.opendde.data.constants import GAP_RESTYPE, N_RESTYPES, STD_RESIDUES
from mufold.models.opendde.data.encoding import encode_atom_names, encode_elements, encode_restypes
from mufold.models.opendde.data.tokens import StructuralToken, Token, tokenize, tokenize_structural
from mufold.models.opendde.data.windows import window_pair_features

__all__ = ["build_features", "center_reference_conformers", "pad_features", "token_bonds", "unpad_features"]

# Frame atoms, by polymer type (AF3 section 4.3.2).
_PROTEIN_FRAME = ("N", "CA", "C")
_NUCLEIC_FRAME = ("C1'", "C3'", "C4'")
_NO_FRAME = (-1, -1, -1)
# Structural roles whose frame is defined by the parent residue's backbone.
_BACKBONE_ROLES = frozenset({"protein_bb", "dna_bb", "rna_bb"})
_CHILD_ROLES = frozenset({"protein_sc", "dna_base", "rna_base"})


def center_reference_conformers(
    ref_pos: np.ndarray,
    ref_space_uid: np.ndarray,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    centered = np.array(ref_pos, np.float32, copy=True)
    for uid in np.unique(ref_space_uid):
        block = ref_space_uid == uid
        centered[block] -= centered[block].mean(axis=0, keepdims=True)
        if rng is not None:
            quaternion = rng.normal(size=4)
            x, y, z, w = quaternion / np.linalg.norm(quaternion)
            rotation = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ]
            )
            centered[block] = centered[block] @ rotation.T + rng.uniform(-1.0, 1.0, size=3)
    return centered.astype(np.float32)


def _atom_to_token(tokens: Sequence[Token | StructuralToken], n_atoms: int) -> np.ndarray:
    mapping = np.full(n_atoms, -1, np.int64)
    for index, token in enumerate(tokens):
        mapping[list(token.atom_indices)] = index
    if (mapping < 0).any():
        raise ValueError(f"{int((mapping < 0).sum())} atoms belong to no token")
    return mapping


def token_bonds(atom_array: AtomArray, tokens: Sequence[Token]) -> np.ndarray:
    """Symmetric `[n_token, n_token]` matrix of inter-token bonds."""
    n_tokens = len(tokens)
    matrix = np.zeros((n_tokens, n_tokens), np.float32)
    if atom_array.bonds is None:
        return matrix

    bonds = atom_array.bonds.as_array()[:, :2]
    if not len(bonds):
        return matrix

    res_name = atom_array.get_annotation("res_name")
    mol_type = atom_array.get_annotation("mol_type")
    space_uid = atom_array.get_annotation("ref_space_uid")
    res_id = atom_array.res_id
    chain = atom_array.chain_id

    polymer = np.isin(mol_type, ("protein", "dna", "rna"))
    standard = np.isin(res_name, list(STD_RESIDUES)) & polymer
    modified = polymer & ~standard

    i, j = bonds[:, 0], bonds[:, 1]
    redundant = (
        (standard[i] & standard[j])
        | (standard[i] & modified[j])
        | (standard[j] & modified[i])
        | ((modified[i] & modified[j]) & (space_uid[i] != space_uid[j]))
    )
    discontinuous = (np.abs(res_id[i] - res_id[j]) > 1) | (chain[i] != chain[j])
    kept = bonds[~redundant | discontinuous]
    if not len(kept):
        return matrix

    owner = _atom_to_token(tokens, len(atom_array))
    a, b = owner[kept[:, 0]], owner[kept[:, 1]]
    matrix[a, b] = 1.0
    matrix[b, a] = 1.0
    return matrix


def _token_frames(
    atom_array: AtomArray, tokens: Sequence[Token | StructuralToken], ref_pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    res_name = atom_array.get_annotation("res_name")
    mol_type = atom_array.get_annotation("mol_type")
    space_uid = atom_array.get_annotation("ref_space_uid")
    ref_mask = atom_array.get_annotation("ref_mask")

    has_frame = np.zeros(len(tokens), np.int64)
    frame_atoms = np.full((len(tokens), 3), -1, np.int64)

    for index, token in enumerate(tokens):
        center = token.center_atom_index
        standard = (
            str(res_name[center]) in STD_RESIDUES and str(mol_type[center]) != "ligand" and len(token.atom_indices) > 1
        )
        if standard:
            wanted = _PROTEIN_FRAME if str(mol_type[center]) == "protein" else _NUCLEIC_FRAME
            if all(name in token.atom_names for name in wanted):
                has_frame[index] = 1
                frame_atoms[index] = [token.atom_indices[token.atom_names.index(name)] for name in wanted]
            continue

        # Nearest neighbors within the same reference conformer.
        siblings = np.flatnonzero(space_uid == space_uid[center])
        if len(siblings) < 3:
            continue
        distances = np.linalg.norm(ref_pos[siblings] - ref_pos[center], axis=-1)
        nearest = siblings[np.argsort(distances, kind="stable")]
        nearest = [int(i) for i in nearest if i != center][:2]
        a, c = nearest[0], nearest[1]
        frame_atoms[index] = [a, center, c]
        if not (ref_mask[a] and ref_mask[center] and ref_mask[c]):
            continue
        ab, bc = ref_pos[center] - ref_pos[a], ref_pos[c] - ref_pos[center]
        na, nb = np.linalg.norm(ab), np.linalg.norm(bc)
        if np.isclose(na, 0) or np.isclose(nb, 0):
            continue
        degrees = float(np.degrees(np.arccos(np.clip(np.dot(ab, bc) / (na * nb + np.float32(1e-4)), -1, 1))))
        if 25.0 < degrees < 155.0:
            has_frame[index] = 1

    return has_frame, frame_atoms


def build_features(
    atom_array: AtomArray,
    *,
    n_queries: int = 32,
    n_keys: int = 128,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    tokens = tokenize(atom_array)
    structural = tokenize_structural(atom_array, tokens)

    centers = np.array([t.center_atom_index for t in tokens], np.int64)
    get = atom_array.get_annotation
    ref_pos = center_reference_conformers(get("ref_pos"), get("ref_space_uid"), rng=rng)

    has_frame, frame_atoms = _token_frames(atom_array, tokens, ref_pos)
    d_lm, v_lm = window_pair_features(ref_pos, get("ref_space_uid"), n_queries=n_queries, n_keys=n_keys)

    cyclic_period = (
        get("cyclic_period")[centers].astype(np.int64)
        if "cyclic_period" in atom_array.get_annotation_categories()
        else np.zeros(len(tokens), np.int64)
    )
    features: dict[str, np.ndarray] = {
        # Token level.
        "token_index": np.arange(len(tokens), dtype=np.int64),
        "residue_index": get("res_id")[centers].astype(np.int64),
        "asym_id": get("asym_id_int")[centers].astype(np.int64),
        "entity_id": get("entity_id_int")[centers].astype(np.int64),
        "sym_id": get("sym_id_int")[centers].astype(np.int64),
        "cyclic_period": cyclic_period,
        "restype": encode_restypes(get("cano_seq_resname")[centers]),
        # Use zeros for alignment features when no MSA is supplied.
        "profile": np.zeros((len(tokens), N_RESTYPES), np.float32),
        "deletion_mean": np.zeros((len(tokens), 1), np.float32),
        "token_bonds": token_bonds(atom_array, tokens),
        "has_frame": has_frame,
        "frame_atom_index": frame_atoms,
        # Atom level.
        "ref_pos": ref_pos,
        "ref_mask": get("ref_mask").astype(np.int64),
        "ref_element": encode_elements(get("element")),
        "ref_charge": get("ref_charge").astype(np.int64),
        "ref_atom_name_chars": encode_atom_names(get("atom_name")),
        "ref_space_uid": get("ref_space_uid").astype(np.int64),
        "atom_to_token_idx": _atom_to_token(tokens, len(atom_array)),
        "atom_to_tokatom_idx": get("tokatom_idx").astype(np.int64),
        "d_lm": d_lm,
        "v_lm": v_lm,
        # Per-atom molecule type.
        "is_protein": get("is_protein").astype(np.int64),
        "is_dna": get("is_dna").astype(np.int64),
        "is_rna": get("is_rna").astype(np.int64),
        "is_ligand": get("is_ligand").astype(np.int64),
        "modified_res_mask": get("modified_res_mask").astype(np.int64),
        "distogram_rep_atom_mask": get("distogram_rep_atom_mask").astype(np.int64),
        "pae_rep_atom_mask": get("pae_rep_atom_mask").astype(np.int64),
        "plddt_m_rep_atom_mask": get("plddt_m_rep_atom_mask").astype(np.int64),
    }
    features |= _structural_features(atom_array, structural, ref_pos)
    return features


def _structural_features(
    atom_array: AtomArray, tokens: Sequence[StructuralToken], ref_pos: np.ndarray
) -> dict[str, np.ndarray]:
    """Features on the expanded structural-token axis."""
    parent = np.array([t.parent_residue_idx for t in tokens], np.int64)
    centers = np.array([t.center_atom_index for t in tokens], np.int64)
    get = atom_array.get_annotation
    has_frame, frame_atoms = _token_frames(atom_array, tokens, ref_pos)
    has_frame, frame_atoms = _inherit_backbone_frames(tokens, has_frame, frame_atoms)

    # Chain neighbors of each subtoken's parent residue, for the pair features.
    res_id = get("res_id")[centers]
    asym = get("asym_id_int")[centers]
    period = (
        get("cyclic_period")[centers]
        if "cyclic_period" in atom_array.get_annotation_categories()
        else np.zeros(len(tokens), np.int64)
    )
    same_chain = asym[:, None] == asym[None, :]
    previous = np.full(len(tokens), -1, np.int64)
    following = np.full(len(tokens), -1, np.int64)
    for index in range(len(tokens)):
        p = int(period[index])
        prev_res = p if p > 0 and res_id[index] == 1 else res_id[index] - 1
        next_res = 1 if p > 0 and res_id[index] == p else res_id[index] + 1
        back = np.flatnonzero(same_chain[index] & (res_id == prev_res))
        forward = np.flatnonzero(same_chain[index] & (res_id == next_res))
        if len(back):
            previous[index] = parent[back[0]]
        if len(forward):
            following[index] = parent[forward[0]]

    polymer = np.where(get("is_protein")[centers] == 1, 1, 0)
    polymer = np.where(get("is_dna")[centers] == 1, 2, polymer)
    polymer = np.where(get("is_rna")[centers] == 1, 3, polymer)

    return {
        "parent_residue_idx": parent,
        "subtoken_role_id": np.array([t.role_id for t in tokens], np.int64),
        "structural_token_index": np.arange(len(tokens), dtype=np.int64),
        "structural_polymer_type": polymer.astype(np.int64),
        "prev_parent_residue_idx": previous,
        "next_parent_residue_idx": following,
        "atom_to_structural_token_idx": _atom_to_token(tokens, len(atom_array)),
        "atom_to_structural_tokatom_idx": _tokatom_within(tokens, len(atom_array)),
        "structural_has_frame": has_frame,
        "structural_frame_atom_index": frame_atoms,
        "structural_distogram_rep_atom_mask": _rep_mask(tokens, len(atom_array)),
        "structural_pae_rep_atom_mask": _rep_mask(tokens, len(atom_array)),
    }


def _inherit_backbone_frames(
    tokens: Sequence[StructuralToken], has_frame: np.ndarray, frame_atoms: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    from_parent = {
        token.parent_residue_idx: (has_frame[i], frame_atoms[i])
        for i, token in enumerate(tokens)
        if token.role in _BACKBONE_ROLES
    }
    has_frame, frame_atoms = has_frame.copy(), frame_atoms.copy()
    for i, token in enumerate(tokens):
        if token.role not in _CHILD_ROLES:
            continue
        inherited = from_parent.get(token.parent_residue_idx)
        if inherited is None:
            has_frame[i], frame_atoms[i] = 0, _NO_FRAME
        else:
            has_frame[i], frame_atoms[i] = inherited
    return has_frame, frame_atoms


def _tokatom_within(tokens: Sequence[StructuralToken], n_atoms: int) -> np.ndarray:
    order = np.zeros(n_atoms, np.int64)
    for token in tokens:
        for position, atom in enumerate(token.atom_indices):
            order[atom] = position
    return order


def _rep_mask(tokens: Sequence[StructuralToken], n_atoms: int) -> np.ndarray:
    mask = np.zeros(n_atoms, np.int64)
    mask[[t.center_atom_index for t in tokens]] = 1
    return mask


def residue_bounds(atom_array: AtomArray) -> list[tuple[int, int]]:
    """Half-open atom ranges for each residue, for callers that need them."""
    bounds = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
    return list(itertools.pairwise(int(b) for b in bounds))


# Fixed-shape padding ------------------------------------------------------------------------------

_RESIDUE_TOKEN_FEATURES = frozenset(
    {
        "token_index",
        "residue_index",
        "asym_id",
        "entity_id",
        "sym_id",
        "cyclic_period",
        "restype",
        "profile",
        "deletion_mean",
        "has_frame",
        "frame_atom_index",
        "token_mask",
    }
)
_STRUCTURAL_TOKEN_FEATURES = frozenset(
    {
        "parent_residue_idx",
        "subtoken_role_id",
        "structural_token_index",
        "structural_polymer_type",
        "prev_parent_residue_idx",
        "next_parent_residue_idx",
        "structural_has_frame",
        "structural_frame_atom_index",
        "structural_token_mask",
    }
)
_ATOM_FEATURES = frozenset(
    {
        "ref_pos",
        "ref_mask",
        "ref_element",
        "ref_charge",
        "ref_atom_name_chars",
        "ref_space_uid",
        "atom_to_token_idx",
        "atom_to_tokatom_idx",
        "atom_to_structural_token_idx",
        "atom_to_structural_tokatom_idx",
        "is_protein",
        "is_dna",
        "is_rna",
        "is_ligand",
        "modified_res_mask",
        "distogram_rep_atom_mask",
        "pae_rep_atom_mask",
        "plddt_m_rep_atom_mask",
        "structural_distogram_rep_atom_mask",
        "structural_pae_rep_atom_mask",
        "atom_mask",
    }
)
_MSA_FEATURES = frozenset({"msa", "msa_mask", "deletion_matrix", "has_deletion", "deletion_value"})
_PAIR_TEMPLATE_FEATURES = frozenset(
    {
        "template_distogram",
        "template_pseudo_beta_mask",
        "template_unit_vector",
        "template_backbone_frame_mask",
    }
)


def pad_features(
    features: Mapping[str, np.ndarray],
    *,
    tokens: int,
    atoms: int,
    structural_tokens: int | None = None,
    msa_rows: int | None = None,
    n_queries: int = 32,
    n_keys: int = 128,
) -> dict[str, np.ndarray]:
    n_token = len(features["token_index"])
    n_struct = len(features["structural_token_index"])
    n_atom = len(features["ref_pos"])
    has_msa = "msa" in features
    n_rows = int(np.shape(features["msa"])[0]) if has_msa else 0
    s_tokens = n_struct if structural_tokens is None else structural_tokens
    rows = n_rows if msa_rows is None else msa_rows
    if tokens < n_token or s_tokens < n_struct or atoms < n_atom or (has_msa and rows < n_rows):
        raise ValueError(
            f"cannot pad {n_token} tokens, {n_struct} structural tokens, {n_atom} atoms and {n_rows} MSA rows "
            f"down to {tokens}, {s_tokens}, {atoms} and {msa_rows}"
        )

    source = dict(features)
    source.setdefault("token_mask", np.ones(n_token, bool))
    source.setdefault("structural_token_mask", np.ones(n_struct, bool))
    source.setdefault("atom_mask", np.ones(n_atom, bool))
    if has_msa:
        source.setdefault("msa_row_mask", np.ones(n_rows, bool))
        source.setdefault("msa_mask", np.ones((n_rows, n_token), np.float32))

    out: dict[str, np.ndarray] = {}
    for name, value in source.items():
        if name in ("d_lm", "v_lm"):
            continue
        arr = np.asarray(value)
        if name in _RESIDUE_TOKEN_FEATURES:
            shape = (tokens, *arr.shape[1:])
        elif name in _STRUCTURAL_TOKEN_FEATURES:
            shape = (s_tokens, *arr.shape[1:])
        elif name in _ATOM_FEATURES:
            shape = (atoms, *arr.shape[1:])
        elif name in _MSA_FEATURES:
            shape = (rows, tokens, *arr.shape[2:])
        elif name == "msa_row_mask":
            shape = (rows,)
        elif name in ("token_bonds", "distance_constraint"):
            shape = (tokens, tokens, *arr.shape[2:])
        elif name == "template_aatype":
            shape = (arr.shape[0], tokens)
        elif name in _PAIR_TEMPLATE_FEATURES:
            shape = (arr.shape[0], tokens, tokens, *arr.shape[3:])
        else:
            raise ValueError(f"cannot pad the feature {name!r}: classify it in mufold.models.opendde.data.features")
        padded = np.zeros(shape, arr.dtype)
        if name not in _PAIR_TEMPLATE_FEATURES or arr.any():
            padded[tuple(slice(0, n) for n in arr.shape)] = arr
        out[name] = padded

    if tokens > n_token:
        extra = np.arange(tokens - n_token, dtype=np.int64)
        out["token_index"][n_token:] = n_token + extra
        out["asym_id"][n_token:] = out["asym_id"][:n_token].max(initial=-1) + 1 + extra
        out["entity_id"][n_token:] = out["entity_id"][:n_token].max(initial=-1) + 1 + extra
        out["residue_index"][n_token:] = 1
        out["frame_atom_index"][n_token:] = -1

    if s_tokens > n_struct:
        extra_s = np.arange(s_tokens - n_struct, dtype=np.int64)
        out["structural_token_index"][n_struct:] = n_struct + extra_s
        out["parent_residue_idx"][n_struct:] = tokens - 1
        out["prev_parent_residue_idx"][n_struct:] = -1
        out["next_parent_residue_idx"][n_struct:] = -1
        out["structural_frame_atom_index"][n_struct:] = -1

    if atoms > n_atom:
        out["ref_space_uid"][n_atom:] = -1 - np.arange(atoms - n_atom, dtype=np.int64)
        out["atom_to_token_idx"][n_atom:] = tokens - 1
        out["atom_to_structural_token_idx"][n_atom:] = s_tokens - 1
        out["d_lm"], out["v_lm"] = window_pair_features(
            out["ref_pos"], out["ref_space_uid"], n_queries=n_queries, n_keys=n_keys
        )
    else:
        if "d_lm" in source:
            out["d_lm"] = np.asarray(source["d_lm"])
        if "v_lm" in source:
            out["v_lm"] = np.asarray(source["v_lm"])

    if has_msa:
        if out["msa"].ndim == 2:
            if rows > n_rows:
                out["msa"][n_rows:, :] = GAP_RESTYPE
            if tokens > n_token:
                out["msa"][:n_rows, n_token:] = GAP_RESTYPE
        else:
            if rows > n_rows:
                out["msa"][n_rows:, :, GAP_RESTYPE] = 1.0
            if tokens > n_token:
                out["msa"][:n_rows, n_token:, GAP_RESTYPE] = 1.0
        if "msa_mask" in out:
            out["msa_mask"] = (
                out["msa_mask"].astype(bool) & out["msa_row_mask"][:, None] & out["token_mask"][None, :]
            ).astype(out["msa_mask"].dtype)

    return out


def unpad_features(
    features: Mapping[str, np.ndarray], *, n_queries: int = 32, n_keys: int = 128
) -> dict[str, np.ndarray]:
    """Inverse of :func:`pad_features`: trim every feature back to masked-in entries."""
    n_token = (
        int(np.count_nonzero(features["token_mask"])) if "token_mask" in features else len(features["token_index"])
    )
    n_struct = (
        int(np.count_nonzero(features["structural_token_mask"]))
        if "structural_token_mask" in features
        else len(features["structural_token_index"])
    )
    n_atom = int(np.count_nonzero(features["atom_mask"])) if "atom_mask" in features else len(features["ref_pos"])
    has_msa = "msa" in features
    n_rows = (
        int(np.count_nonzero(features["msa_row_mask"]))
        if has_msa and "msa_row_mask" in features
        else (int(np.asarray(features["msa"]).shape[0]) if has_msa else 0)
    )
    out: dict[str, np.ndarray] = {}
    for name, value in features.items():
        if name in ("d_lm", "v_lm"):
            continue
        arr = np.asarray(value)
        if name in _RESIDUE_TOKEN_FEATURES:
            out[name] = arr[:n_token]
        elif name in _STRUCTURAL_TOKEN_FEATURES:
            out[name] = arr[:n_struct]
        elif name in _ATOM_FEATURES:
            out[name] = arr[:n_atom]
        elif name in _MSA_FEATURES:
            out[name] = arr[:n_rows, :n_token]
        elif name == "msa_row_mask":
            out[name] = arr[:n_rows]
        elif name in ("token_bonds", "distance_constraint"):
            out[name] = arr[:n_token, :n_token]
        elif name == "template_aatype":
            out[name] = arr[:, :n_token]
        elif name in _PAIR_TEMPLATE_FEATURES:
            out[name] = arr[:, :n_token, :n_token]
        else:
            raise ValueError(f"cannot unpad the feature {name!r}: classify it in mufold.models.opendde.data.features")
    if "d_lm" in features or "v_lm" in features:
        out["d_lm"], out["v_lm"] = window_pair_features(
            out["ref_pos"], out["ref_space_uid"], n_queries=n_queries, n_keys=n_keys
        )
    return out
