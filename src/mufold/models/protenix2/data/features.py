from collections.abc import Mapping, Sequence

import numpy as np
from biotite.structure import AtomArray
from scipy.spatial.transform import Rotation

from mufold.models.protenix2.data.constants import GAP, STD_RESIDUES
from mufold.models.protenix2.data.encoding import encode_atom_names, encode_elements, encode_restypes
from mufold.models.protenix2.data.tokens import Token

__all__ = [
    "ATOM_FEATURES",
    "MSA_FEATURES",
    "TEMPLATE_FEATURES",
    "TOKEN_FEATURES",
    "build_features",
    "pad_features",
    "reference_positions",
    "token_bonds",
    "token_frames",
    "unpad_features",
]

type Rng = np.random.Generator | np.random.RandomState

_PROTEIN_FRAME = ("N", "CA", "C")
_NUCLEIC_FRAME = ("C1'", "C3'", "C4'")
_COLINEAR_DEGREES = (25.0, 155.0)

# How each feature grows when a job is padded (see `pad_features`).
TOKEN_FEATURES = frozenset(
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
ATOM_FEATURES = frozenset(
    {
        "ref_pos",
        "ref_charge",
        "ref_mask",
        "ref_element",
        "ref_atom_name_chars",
        "ref_space_uid",
        "atom_to_token_idx",
        "atom_to_tokatom_idx",
        "is_protein",
        "is_ligand",
        "is_dna",
        "is_rna",
        "distogram_rep_atom_mask",
        "pae_rep_atom_mask",
        "plddt_m_rep_atom_mask",
        "modified_res_mask",
        "atom_mask",
    }
)
MSA_FEATURES = frozenset({"msa", "has_deletion", "deletion_value"})  # [rows, tokens]
TEMPLATE_FEATURES = frozenset(
    {
        "template_aatype",  # [templates, tokens]
        "template_distogram",  # [templates, tokens, tokens, 39]
        "template_pseudo_beta_mask",  # [templates, tokens, tokens]
        "template_unit_vector",  # [templates, tokens, tokens, 3]
        "template_backbone_frame_mask",  # [templates, tokens, tokens]
    }
)
_PAIR_TEMPLATE_FEATURES = TEMPLATE_FEATURES - {"template_aatype"}


def reference_positions(
    ref_pos: np.ndarray, ref_space_uid: np.ndarray, *, augment: bool, rng: Rng | None = None
) -> np.ndarray:
    if augment and rng is None:
        rng = np.random.default_rng()
    positions = np.asarray(ref_pos, np.float32)
    out = np.empty_like(positions)
    for uid in np.unique(ref_space_uid):
        block = ref_space_uid == uid
        points = positions[block]
        points = points - points.mean(axis=0)
        if augment:
            assert rng is not None
            translation = rng.uniform(-1.0, 1.0, size=3)
            rotation = Rotation.from_quat(rng.normal(size=4)).as_matrix()
            points = np.dot(points + translation, rotation.T)
        out[block] = points
    return out


def token_bonds(array: AtomArray, atom_to_token: np.ndarray, n_token: int) -> np.ndarray:
    """`token_bonds` `[n, n]`: tokens joined by a bond the sequence does not already imply."""
    matrix = np.zeros((n_token, n_token), np.float32)
    bonds = array.bonds.as_array()[:, :2].astype(np.int64) if array.bonds is not None else np.zeros((0, 2), np.int64)
    if not len(bonds):
        return matrix
    mol_type = array.get_annotation("mol_type")
    uid = array.get_annotation("ref_space_uid")
    polymer = np.isin(mol_type, ("protein", "dna", "rna"))
    standard = np.isin(array.res_name, list(STD_RESIDUES)) & polymer
    modified = ~standard & polymer
    i, j = bonds[:, 0], bonds[:, 1]
    dropped = (
        (standard[i] & standard[j])
        | (standard[i] & modified[j])
        | (standard[j] & modified[i])
        | (modified[i] & modified[j] & (uid[i] != uid[j]))
    )
    distant = (np.abs(array.res_id[i] - array.res_id[j]) > 1) | (array.chain_id[i] != array.chain_id[j])
    kept = bonds[~dropped | distant]
    a, b = atom_to_token[kept[:, 0]], atom_to_token[kept[:, 1]]
    matrix[a, b] = 1.0
    matrix[b, a] = 1.0
    return matrix


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ab, bc = b - a, c - b
    cosine = np.clip(np.dot(ab, bc) / (np.linalg.norm(ab) * np.linalg.norm(bc) + np.float32(1e-4)), -1, 1)
    return float(np.degrees(np.arccos(cosine)))


def token_frames(
    array: AtomArray, tokens: Sequence[Token], ref_pos: np.ndarray, ref_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mol_type = array.get_annotation("mol_type")
    res_name = array.res_name
    uid = array.get_annotation("ref_space_uid")
    positions = np.asarray(ref_pos, np.float32)
    # Distances in float64, as sklearn's KDTree measures them; ties keep atom order.
    conformers: dict[int, np.ndarray] = {}

    has_frame = np.zeros(len(tokens), np.int64)
    frames = np.full((len(tokens), 3), -1, np.int64)
    for index, token in enumerate(tokens):
        center = token.center_atom_index
        if mol_type[center] != "ligand" and str(res_name[center]) in STD_RESIDUES and len(token.atom_indices) > 1:
            protein = mol_type[center] == "protein"
            names = _PROTEIN_FRAME if protein else _NUCLEIC_FRAME
            if names[0] not in token.atom_names:
                continue
            frames[index] = [token.atom_indices[token.atom_names.index(name)] for name in names]
            has_frame[index] = 1
            continue

        key = int(uid[center])
        if key not in conformers:
            conformers[key] = np.flatnonzero(uid == key)
        siblings = conformers[key]
        if len(siblings) < 3:
            frames[index] = [-1, center, -1]
            continue
        distance = np.linalg.norm(
            positions[siblings].astype(np.float64) - positions[center].astype(np.float64), axis=-1
        )
        nearest = siblings[np.argsort(distance, kind="stable")[:3]]
        a, c = int(nearest[1]), int(nearest[2])
        frames[index] = [a, center, c]
        if not (ref_mask[a] and ref_mask[center] and ref_mask[c]):
            continue
        first, second = positions[center] - positions[a], positions[c] - positions[center]
        if np.isclose(np.linalg.norm(first), 0) or np.isclose(np.linalg.norm(second), 0):
            continue
        degrees = _angle(positions[a], positions[center], positions[c])
        if _COLINEAR_DEGREES[0] < degrees < _COLINEAR_DEGREES[1]:
            has_frame[index] = 1
    return has_frame, frames


def build_features(
    array: AtomArray, tokens: Sequence[Token], *, ref_pos_augment: bool = True, rng: Rng | None = None
) -> dict[str, np.ndarray]:
    get = array.get_annotation
    centers = np.array([t.center_atom_index for t in tokens], np.int64)
    atom_to_token = np.full(len(array), -1, np.int64)
    for index, token in enumerate(tokens):
        atom_to_token[list(token.atom_indices)] = index
    if (atom_to_token < 0).any():
        raise ValueError("some atoms belong to no token")

    ref_mask = get("ref_mask").astype(np.int64)
    ref_pos = reference_positions(get("ref_pos"), get("ref_space_uid"), augment=ref_pos_augment, rng=rng)
    has_frame, frames = token_frames(array, tokens, ref_pos, ref_mask)
    cyclic_period = (
        get("cyclic_period")[centers].astype(np.int64)
        if "cyclic_period" in array.get_annotation_categories()
        else np.zeros(len(tokens), np.int64)
    )
    return {
        "token_index": np.arange(len(tokens), dtype=np.int64),
        "residue_index": array.res_id[centers].astype(np.int64),
        "asym_id": get("asym_id_int")[centers].astype(np.int64),
        "entity_id": get("entity_id_int")[centers].astype(np.int64),
        "sym_id": get("sym_id_int")[centers].astype(np.int64),
        "cyclic_period": cyclic_period,
        "restype": encode_restypes(get("cano_seq_resname")[centers]),
        "token_bonds": token_bonds(array, atom_to_token, len(tokens)),
        "has_frame": has_frame,
        "frame_atom_index": frames,
        "ref_pos": ref_pos,
        "ref_mask": ref_mask,
        "ref_element": encode_elements(array.element),
        "ref_charge": get("ref_charge").astype(np.int64),
        "ref_atom_name_chars": encode_atom_names(array.atom_name),
        "ref_space_uid": get("ref_space_uid").astype(np.int64),
        "atom_to_token_idx": atom_to_token,
        "atom_to_tokatom_idx": get("tokatom_idx").astype(np.int64),
        "is_protein": get("is_protein").astype(np.int64),
        "is_ligand": get("is_ligand").astype(np.int64),
        "is_dna": get("is_dna").astype(np.int64),
        "is_rna": get("is_rna").astype(np.int64),
        "distogram_rep_atom_mask": get("distogram_rep_atom_mask").astype(np.int64),
        "pae_rep_atom_mask": get("center_atom_mask").astype(np.int64),
        "plddt_m_rep_atom_mask": get("plddt_m_rep_atom_mask").astype(np.int64),
        "modified_res_mask": get("modified_res_mask").astype(np.int64),
    }


def _sizes(features: Mapping[str, np.ndarray]) -> tuple[int, int, int]:
    return len(features["token_index"]), len(features["ref_pos"]), int(np.shape(features["msa"])[0])


def pad_features(
    features: Mapping[str, np.ndarray], *, tokens: int, atoms: int, msa_rows: int | None = None
) -> dict[str, np.ndarray]:
    """Padded entries have false masks. Padded tokens receive distinct chain IDs and padded atoms receive distinct
    negative conformer IDs.
    """
    n_token, n_atom, n_rows = _sizes(features)
    rows = n_rows if msa_rows is None else msa_rows
    if tokens < n_token or atoms < n_atom or rows < n_rows:
        raise ValueError(
            f"cannot pad {n_token} tokens, {n_atom} atoms and {n_rows} alignment rows down to "
            f"{tokens}, {atoms} and {msa_rows}"
        )
    source = dict(features)
    source.setdefault("token_mask", np.ones(n_token, bool))
    source.setdefault("atom_mask", np.ones(n_atom, bool))
    source.setdefault("msa_row_mask", np.ones(n_rows, bool))

    out: dict[str, np.ndarray] = {}
    for name, value in source.items():
        value = np.asarray(value)
        fill = 0
        if name in TOKEN_FEATURES:
            shape = (tokens, *value.shape[1:])
        elif name in ATOM_FEATURES:
            shape = (atoms, *value.shape[1:])
        elif name in MSA_FEATURES:
            shape = (rows, tokens)
            fill = GAP if name == "msa" else 0
        elif name == "msa_row_mask":
            shape = (rows,)
        elif name == "token_bonds":
            shape = (tokens, tokens)
        elif name == "template_aatype":
            shape = (value.shape[0], tokens)
        elif name in _PAIR_TEMPLATE_FEATURES:
            shape = (value.shape[0], tokens, tokens, *value.shape[3:])
        else:
            raise ValueError(f"cannot pad the feature {name!r}: classify it in mufold.models.protenix2.data.features")
        padded = np.zeros(shape, value.dtype) if fill == 0 else np.full(shape, fill, value.dtype)
        # Skip copying all-zero pair template arrays (e.g. blank template_distogram) so zero pages stay untouched.
        if fill != 0 or name not in _PAIR_TEMPLATE_FEATURES or value.any():
            padded[tuple(slice(0, n) for n in value.shape)] = value
        out[name] = padded

    extra_tokens = tokens - n_token
    if extra_tokens:
        new = np.arange(extra_tokens)
        out["asym_id"][n_token:] = (out["asym_id"][:n_token].max(initial=-1)) + 1 + new
        out["entity_id"][n_token:] = (out["entity_id"][:n_token].max(initial=-1)) + 1 + new
        out["residue_index"][n_token:] = 1
    if atoms > n_atom:
        out["ref_space_uid"][n_atom:] = -1 - np.arange(atoms - n_atom)
        out["atom_to_token_idx"][n_atom:] = tokens - 1
    return out


def unpad_features(features: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The inverse of :func:`pad_features`: every feature cut back to the masked-in entries."""
    n_token = int(np.count_nonzero(features["token_mask"]))
    n_atom = int(np.count_nonzero(features["atom_mask"]))
    n_rows = int(np.count_nonzero(features["msa_row_mask"]))
    out: dict[str, np.ndarray] = {}
    for name, value in features.items():
        value = np.asarray(value)
        if name in TOKEN_FEATURES:
            out[name] = value[:n_token]
        elif name in ATOM_FEATURES:
            out[name] = value[:n_atom]
        elif name in MSA_FEATURES:
            out[name] = value[:n_rows, :n_token]
        elif name == "msa_row_mask":
            out[name] = value[:n_rows]
        elif name == "token_bonds":
            out[name] = value[:n_token, :n_token]
        elif name == "template_aatype":
            out[name] = value[:, :n_token]
        elif name in _PAIR_TEMPLATE_FEATURES:
            out[name] = value[:, :n_token, :n_token]
        else:
            raise ValueError(f"cannot unpad the feature {name!r}: classify it in mufold.models.protenix2.data.features")
    return out
