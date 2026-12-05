from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
from biotite.structure import AtomArray, get_residue_starts

from mufold.models.opendde.data.constants import GAP_RESTYPE, N_RESTYPES, RES_ATOM_ORDER, STD_RESIDUES

__all__ = [
    "BACKBONE_ATOM_NAMES",
    "GENERIC_BACKBONE_REFERENCE",
    "LOCAL_BACKBONE_SPEC",
    "LocalBackboneSpec",
    "sanitize_masked_external_features",
    "sanitize_unknown_residue_atoms",
]

BACKBONE_ATOM_NAMES = ("N", "CA", "C", "O")
BACKBONE_ELEMENTS = ("N", "C", "C", "O")
BACKBONE_TOKATOM_INDICES = (0, 1, 2, 3)

# Fixed, centered, non-collinear idealized peptide-backbone reference.
_GENERIC_BACKBONE_REFERENCE = np.asarray(
    [
        [-1.458, 0.000, 0.000],
        [0.000, 0.000, 0.000],
        [0.551, 1.424, 0.000],
        [0.014, 2.501, 0.000],
    ],
    dtype=np.float32,
)
GENERIC_BACKBONE_REFERENCE = _GENERIC_BACKBONE_REFERENCE - _GENERIC_BACKBONE_REFERENCE.mean(axis=0)

# Centered CCD ideal coordinates (components.cif, data_N / data_DN), in atom-name order.
_RNA_BACKBONE_NAMES = (
    "P",
    "OP1",
    "OP2",
    "O5'",
    "C5'",
    "C4'",
    "O4'",
    "C3'",
    "O3'",
    "C2'",
    "O2'",
    "C1'",
)
_DNA_BACKBONE_NAMES = tuple(name for name in _RNA_BACKBONE_NAMES if name != "O2'")
_RNA_BACKBONE_REFERENCE = np.asarray(
    [
        [3.474, -0.068, 0.000],
        [3.591, -0.575, 1.385],
        [3.916, 1.480, -0.044],
        [1.948, -0.205, -0.494],
        [0.846, 0.357, 0.220],
        [-0.456, 0.043, -0.521],
        [-0.708, -1.371, -0.488],
        [-1.639, 0.735, 0.183],
        [-2.288, 1.645, -0.708],
        [-2.591, -0.427, 0.558],
        [-3.954, -0.067, 0.326],
        [-2.139, -1.543, -0.418],
    ],
    dtype=np.float32,
)
_DNA_BACKBONE_REFERENCE = np.asarray(
    [
        [3.087, -0.053, -0.045],
        [3.231, -0.634, 1.309],
        [3.505, 1.501, -0.009],
        [1.557, -0.187, -0.527],
        [0.455, 0.317, 0.231],
        [-0.851, 0.023, -0.510],
        [-1.078, -1.390, -0.553],
        [-2.036, 0.665, 0.243],
        [-2.436, 1.885, -0.383],
        [-3.141, -0.418, 0.101],
        [-2.291, -1.713, 0.146],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True, slots=True)
class LocalBackboneSpec:
    res_name: str
    atom_names: tuple[str, ...]
    elements: tuple[str, ...]
    tokatom_idx: tuple[int, ...]
    reference: np.ndarray
    rep_name: str


def _nucleic_spec(res_name: str, atom_names: tuple[str, ...], reference: np.ndarray) -> LocalBackboneSpec:
    return LocalBackboneSpec(
        res_name=res_name,
        atom_names=atom_names,
        elements=tuple(name[0] for name in atom_names),
        tokatom_idx=tuple(RES_ATOM_ORDER[res_name][name] for name in atom_names),
        reference=reference,
        rep_name="C1'",
    )


LOCAL_BACKBONE_SPEC: dict[str, LocalBackboneSpec] = {
    "protein": LocalBackboneSpec(
        res_name="UNK",
        atom_names=BACKBONE_ATOM_NAMES,
        elements=BACKBONE_ELEMENTS,
        tokatom_idx=BACKBONE_TOKATOM_INDICES,
        reference=GENERIC_BACKBONE_REFERENCE,
        rep_name="CA",
    ),
    "rna": _nucleic_spec("N", _RNA_BACKBONE_NAMES, _RNA_BACKBONE_REFERENCE),
    "dna": _nucleic_spec("DN", _DNA_BACKBONE_NAMES, _DNA_BACKBONE_REFERENCE),
}

_UNKNOWN_RES_MOL_TYPE: dict[str, str] = {spec.res_name: mol_type for mol_type, spec in LOCAL_BACKBONE_SPEC.items()}


def _named_atom_indices(
    atom_array: AtomArray,
    atom_indices: np.ndarray,
    spec: LocalBackboneSpec,
    label: str,
) -> list[int]:
    atom_names = atom_array.atom_name[atom_indices].astype(str)
    named: list[int] = []
    for atom_name in spec.atom_names:
        matching = atom_indices[atom_names == atom_name]
        if matching.size != 1:
            raise ValueError(f"{label} must contain exactly one {atom_name} atom.")
        named.append(int(matching[0]))
    return named


def _sanitize_backbone_residue(
    atom_array: AtomArray,
    model_atom_indices: list[int],
    mol_type: str,
) -> None:
    spec = LOCAL_BACKBONE_SPEC[mol_type]
    idx = np.asarray(model_atom_indices, dtype=np.int64)
    atom_array.res_name[idx] = spec.res_name
    atom_array.get_annotation("cano_seq_resname")[idx] = spec.res_name
    atom_array.element[idx] = np.asarray(spec.elements)
    atom_array.hetero[idx] = False
    atom_array.get_annotation("ref_pos")[idx] = spec.reference
    atom_array.get_annotation("ref_mask")[idx] = 1
    atom_array.get_annotation("ref_charge")[idx] = 0
    atom_array.get_annotation("tokatom_idx")[idx] = np.asarray(spec.tokatom_idx, dtype=np.int64)
    if "modified_res_mask" in atom_array.get_annotation_categories():
        atom_array.get_annotation("modified_res_mask")[idx] = 0
    rep_mask = np.zeros(len(spec.atom_names), dtype=np.int64)
    rep_mask[spec.atom_names.index(spec.rep_name)] = 1
    for annotation in (
        "center_atom_mask",
        "centre_atom_mask",
        "distogram_rep_atom_mask",
        "plddt_m_rep_atom_mask",
        "pae_rep_atom_mask",
    ):
        if annotation in atom_array.get_annotation_categories():
            atom_array.get_annotation(annotation)[idx] = rep_mask


def sanitize_unknown_residue_atoms(atom_array: AtomArray) -> AtomArray:
    res_starts = np.append(get_residue_starts(atom_array), len(atom_array))
    mol_types = atom_array.get_annotation("mol_type")
    order: list[int] = []
    sanitized: list[tuple[list[int], str]] = []
    for start, stop in itertools.pairwise(res_starts):
        atom_indices = np.arange(start, stop)
        mol_type = _UNKNOWN_RES_MOL_TYPE.get(str(atom_array.res_name[start]))
        if mol_type is None or str(mol_types[start]) != mol_type:
            order.extend(atom_indices.tolist())
            continue
        named = _named_atom_indices(
            atom_array,
            atom_indices,
            LOCAL_BACKBONE_SPEC[mol_type],
            f"Residue {atom_array.res_id[start]} ({atom_array.res_name[start]})",
        )
        sanitized.append((list(range(len(order), len(order) + len(named))), mol_type))
        order.extend(named)
    if not sanitized:
        return atom_array
    out = atom_array[np.asarray(order, dtype=np.int64)]
    for model_indices, mol_type in sanitized:
        _sanitize_backbone_residue(out, model_indices, mol_type)
    return out


def sanitize_masked_external_features(
    features: dict[str, Any],
    masked_token_mask: np.ndarray,
    unknown_token_id: np.ndarray,
) -> None:
    """Clear MSA and template identity at unknown polymer residue positions in-place."""
    masked = np.asarray(masked_token_mask, dtype=bool)
    if masked.ndim != 1:
        raise ValueError("masked token mask must be one-dimensional")
    n_token = masked.size
    if not masked.any():
        raise ValueError("masked token mask requires at least one masked token")

    unknown_id = np.asarray(unknown_token_id, dtype=np.int64)
    msa = np.asarray(features["msa"])
    is_one_hot = msa.ndim == 3 and msa.shape[-1] == N_RESTYPES
    if (msa.ndim not in (2, 3)) or msa.shape[1] != n_token:
        raise ValueError("MSA does not match the model token space")
    profile = np.asarray(features["profile"])
    if profile.shape != (n_token, N_RESTYPES):
        raise ValueError("profile does not match the model token space")

    msa_mask = features.get("msa_mask")
    if msa_mask is None:
        profile_weight = np.ones(msa.shape[:2], dtype=np.float32)
    else:
        mask_arr = np.asarray(msa_mask)
        if mask_arr.shape != msa.shape[:2]:
            raise ValueError("msa_mask must match msa")
        profile_weight = mask_arr.astype(np.float32, copy=False)

    masked_cols = np.flatnonzero(masked)
    masked_unknown = unknown_id[masked_cols]
    msa = msa.copy()
    if is_one_hot:
        msa[:, masked_cols, :] = 0.0
        msa[:, masked_cols, GAP_RESTYPE] = 1.0
        msa[0, masked_cols, GAP_RESTYPE] = 0.0
        msa[0, masked_cols, masked_unknown] = 1.0
    else:
        msa[:, masked_cols] = GAP_RESTYPE
        msa[0, masked_cols] = masked_unknown.astype(msa.dtype)
    features["msa"] = msa

    # Recompute profile at masked columns without materializing a full 3D one-hot array.
    w = profile_weight[:, masked_cols]
    denom = np.maximum(w.sum(axis=0), 1.0)
    w0 = w[0]
    w_rest = w[1:].sum(axis=0)
    profile = profile.copy()
    profile[masked_cols, :] = 0.0
    profile[masked_cols, GAP_RESTYPE] = (w_rest / denom).astype(profile.dtype)
    # Handle the (unlikely) case unknown == GAP cleanly via +=.
    np.add.at(profile, (masked_cols, masked_unknown), (w0 / denom).astype(profile.dtype))
    features["profile"] = profile

    for name in ("has_deletion", "deletion_value", "deletion_matrix"):
        if name in features and features[name] is not None:
            arr = np.asarray(features[name]).copy()
            arr[:, masked_cols, ...] = 0
            features[name] = arr
    if "deletion_mean" in features and features["deletion_mean"] is not None:
        arr = np.asarray(features["deletion_mean"]).copy()
        arr[masked_cols, ...] = 0
        features["deletion_mean"] = arr

    unk_protein = masked & (unknown_id == STD_RESIDUES["UNK"])
    for name in ("template_restype", "template_aatype"):
        if name in features and features[name] is not None:
            arr = np.asarray(features[name]).copy()
            arr[:, unk_protein] = STD_RESIDUES["UNK"]
            features[name] = arr
    for name in (
        "template_all_atom_mask",
        "template_all_atom_positions",
        "template_atom_mask",
        "template_atom_positions",
    ):
        if name in features and features[name] is not None:
            arr = np.asarray(features[name]).copy()
            arr[:, masked_cols, ...] = 0
            features[name] = arr
    for name in (
        "template_pseudo_beta_mask",
        "template_backbone_frame_mask",
        "template_distogram",
        "template_unit_vector",
    ):
        if name in features and features[name] is not None:
            arr = np.asarray(features[name]).copy()
            arr[:, masked_cols, ...] = 0
            arr[:, :, masked_cols, ...] = 0
            features[name] = arr
    if "template_token_mask" in features and features["template_token_mask"] is not None:
        arr = np.asarray(features["template_token_mask"]).copy()
        arr[:, masked_cols] = False
        features["template_token_mask"] = arr
