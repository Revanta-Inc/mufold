from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mufold.nn.alphafold3.template import fold_template_slots
from mufold.nn.atoms import token_atom_table
from mufold.nn.attention import trunk_indices

__all__ = ["MODEL_KEYS", "model_inputs", "representative_atoms", "window_pair_features"]

# Every feature the network reads, as the featurizer names it.
MODEL_KEYS = (
    "restype",
    "profile",
    "deletion_mean",
    "token_index",
    "residue_index",
    "asym_id",
    "entity_id",
    "sym_id",
    "token_bonds",
    "ref_pos",
    "ref_charge",
    "ref_mask",
    "ref_element",
    "ref_atom_name_chars",
    "atom_to_token_idx",
    "atom_to_tokatom_idx",
    "msa",
    "has_deletion",
    "deletion_value",
    "template_aatype",
    "template_distogram",
    "template_pseudo_beta_mask",
    "template_unit_vector",
    "template_backbone_frame_mask",
)
_INT = {"token_index", "residue_index", "asym_id", "entity_id", "sym_id", "atom_to_token_idx", "atom_to_tokatom_idx"}


def _block(x: np.ndarray, n_queries: int, n_keys: int, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Cut `axis` into query trunks and their surrounding key windows, zero-padded."""
    q_idx, k_idx, q_pad, pad_left, pad_right = trunk_indices(x.shape[axis], n_queries, n_keys)
    pad_q, pad_k = [(0, 0)] * x.ndim, [(0, 0)] * x.ndim
    pad_q[axis], pad_k[axis] = (0, q_pad), (pad_left, pad_right)
    return np.take(np.pad(x, pad_q), q_idx, axis=axis), np.take(np.pad(x, pad_k), k_idx, axis=axis)


def window_pair_features(
    ref_pos: np.ndarray, ref_space_uid: np.ndarray, *, n_queries: int = 32, n_keys: int = 128
) -> tuple[np.ndarray, np.ndarray]:
    """AF3 Algorithm 5 lines 1-3: `(d_lm, v_lm)` for every atom pair inside a local window."""
    q_pos, k_pos = _block(np.asarray(ref_pos, np.float32), n_queries, n_keys, axis=-2)
    q_uid, k_uid = _block(np.asarray(ref_space_uid).astype(np.int64), n_queries, n_keys, axis=-1)
    d_lm = q_pos[..., None, :] - k_pos[..., None, :, :]
    v_lm = (q_uid[..., None] == k_uid[..., None, :])[..., None]
    return d_lm.astype(np.float32), v_lm.astype(np.float32)


def representative_atoms(features: Mapping[str, np.ndarray]) -> np.ndarray:
    """Per token, the atom whose coordinates stand for it (`distogram_rep_atom_mask`)."""
    n_token = len(features["token_index"])
    owner = np.asarray(features["atom_to_token_idx"])
    mask = np.asarray(features["distogram_rep_atom_mask"], dtype=bool)
    if "atom_mask" in features:
        mask = mask & np.asarray(features["atom_mask"], dtype=bool)
    rep = np.nonzero(mask)[0]
    out = np.zeros(n_token, np.int32)
    out[owner[rep]] = rep
    return out


def model_inputs(
    features: Mapping[str, np.ndarray],
    *,
    n_queries: int = 32,
    n_keys: int = 128,
    fold_templates: bool = False,
    token_atom_width: int | None = None,
    abstract: bool = False,
) -> dict[str, Any]:
    """The network's batch: the model features, their masks and the host-built index arrays, on the device."""
    n_token, n_atom = len(features["token_index"]), len(features["ref_pos"])

    def _put(value: np.ndarray, dtype: np.dtype | type | None = None) -> Any:
        target_dtype = np.dtype(value.dtype if dtype is None else dtype)
        if abstract:
            return jax.ShapeDtypeStruct(value.shape, target_dtype)
        if value.dtype != target_dtype:
            value = value.astype(target_dtype, copy=False)
        return jnp.asarray(value)

    template_src: Mapping[str, np.ndarray] = features
    template_multiplicity: np.ndarray | None = None
    if fold_templates:
        template_src, template_multiplicity = fold_template_slots(
            {k: np.asarray(features[k]) for k in MODEL_KEYS if k.startswith("template_")}
        )

    out: dict[str, Any] = {}
    for key in MODEL_KEYS:
        value = np.asarray(template_src[key] if key.startswith("template_") else features[key])
        if key == "ref_atom_name_chars":
            value = value.reshape(n_atom, 4, 64)
        if key == "msa":
            out[key] = _put(value, np.int8)
        elif key == "template_distogram":
            # Binary {0, 1} one-hot bins: 4x smaller on device & host staging; zero fast-path avoids faulting pages.
            if abstract:
                out[key] = jax.ShapeDtypeStruct(value.shape, jnp.uint8)
            elif not value.any():
                out[key] = jnp.zeros(value.shape, jnp.uint8)
            else:
                out[key] = jnp.asarray(value.astype(np.uint8, copy=False))
        elif key in _INT or key == "template_aatype":
            out[key] = _put(value, np.int32)
        elif value.dtype == np.bool_:
            out[key] = _put(value)
        else:
            out[key] = _put(value, np.float32)

    if "cyclic_period" in features:
        out["cyclic_period"] = _put(np.asarray(features["cyclic_period"]), np.int32)

    if template_multiplicity is not None:
        out["template_multiplicity"] = _put(template_multiplicity, np.float32)

    token_mask = np.asarray(features.get("token_mask", np.ones(n_token, bool)), bool)
    atom_mask = np.asarray(features.get("atom_mask", np.ones(n_atom, bool)), bool)
    msa_row_mask = np.asarray(features.get("msa_row_mask", np.ones(len(features["msa"]), bool)), bool)
    out["token_mask"] = _put(token_mask, np.bool_)
    out["atom_mask"] = _put(atom_mask, np.bool_)
    out["msa_row_mask"] = _put(msa_row_mask, np.bool_)

    if abstract:
        q_idx, _, _, _, _ = trunk_indices(n_atom, n_queries, n_keys)
        n_trunks = q_idx.shape[0]
        out["d_lm"] = jax.ShapeDtypeStruct((n_trunks, n_queries, n_keys, 3), jnp.float32)
        out["v_lm"] = jax.ShapeDtypeStruct((n_trunks, n_queries, n_keys, 1), jnp.float32)
        out["rep_atom_idx"] = jax.ShapeDtypeStruct((n_token,), jnp.int32)
    else:
        d_lm, v_lm = window_pair_features(
            features["ref_pos"], features["ref_space_uid"], n_queries=n_queries, n_keys=n_keys
        )
        out["d_lm"], out["v_lm"] = jnp.asarray(d_lm), jnp.asarray(v_lm)
        out["rep_atom_idx"] = jnp.asarray(representative_atoms(features))

    atom_to_token = np.asarray(features["atom_to_token_idx"], dtype=np.int32)
    try:
        idx, mask = token_atom_table(atom_to_token, atom_mask, n_token, width=token_atom_width)
    except ValueError:
        pass
    else:
        out["token_atom_index"], out["token_atom_mask"] = _put(idx), _put(mask)
    return out
