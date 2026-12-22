from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Literal

import numpy as np

from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.data import tf_math
from mufold.models.alphafold2.data.tf_random import (
    StatefulRandom,
    categorical,
    categorical_colabfold,
    random_shuffle,
    uniform,
    uniform_int32,
)

__all__ = [
    "FEATURE_SCHEMA",
    "NUM_EXTRA_SEQ",
    "NUM_MSA_SEQ",
    "NUM_RES",
    "NUM_TEMPLATES",
    "correct_msa_restypes",
    "crop_extra_msa",
    "delete_extra_msa",
    "fix_templates_aatype",
    "make_atom14_masks",
    "make_fixed_size",
    "make_hhblits_profile",
    "make_masked_msa",
    "make_msa_feat",
    "make_msa_mask",
    "make_pseudo_beta",
    "make_random_crop_to_size_seed",
    "make_seq_mask",
    "make_template_mask",
    "nearest_neighbor_clusters",
    "random_crop_to_size",
    "sample_msa",
    "select_feat",
    "summarize_clusters",
]

type FeatureDict = dict[str, np.ndarray]
# The profile determines how MSA rows are sampled.
type Emulate = Literal["tensorflow", "colabfold"]

# shape_placeholders.py
NUM_RES = "num residues placeholder"
NUM_MSA_SEQ = "msa placeholder"
NUM_EXTRA_SEQ = "extra msa placeholder"
NUM_TEMPLATES = "num templates placeholder"

# Fixed-size feature axes are padded. A None axis retains its input size.
FEATURE_SCHEMA: Mapping[str, tuple[str | None, ...]] = {
    "aatype": (NUM_RES,),
    "all_atom_mask": (NUM_RES, None),
    "all_atom_positions": (NUM_RES, None, None),
    "alt_chi_angles": (NUM_RES, None),
    "atom14_alt_gt_exists": (NUM_RES, None),
    "atom14_alt_gt_positions": (NUM_RES, None, None),
    "atom14_atom_exists": (NUM_RES, None),
    "atom14_atom_is_ambiguous": (NUM_RES, None),
    "atom14_gt_exists": (NUM_RES, None),
    "atom14_gt_positions": (NUM_RES, None, None),
    "atom37_atom_exists": (NUM_RES, None),
    "backbone_affine_mask": (NUM_RES,),
    "backbone_affine_tensor": (NUM_RES, None),
    "bert_mask": (NUM_MSA_SEQ, NUM_RES),
    "chi_angles": (NUM_RES, None),
    "chi_mask": (NUM_RES, None),
    "extra_deletion_value": (NUM_EXTRA_SEQ, NUM_RES),
    "extra_has_deletion": (NUM_EXTRA_SEQ, NUM_RES),
    "extra_msa": (NUM_EXTRA_SEQ, NUM_RES),
    "extra_msa_mask": (NUM_EXTRA_SEQ, NUM_RES),
    "extra_msa_row_mask": (NUM_EXTRA_SEQ,),
    "msa_feat": (NUM_MSA_SEQ, NUM_RES, None),
    "msa_mask": (NUM_MSA_SEQ, NUM_RES),
    "msa_row_mask": (NUM_MSA_SEQ,),
    "pseudo_beta": (NUM_RES, None),
    "pseudo_beta_mask": (NUM_RES,),
    "query_cluster_size": (NUM_RES,),
    "random_crop_to_size_seed": (None,),
    "residue_index": (NUM_RES,),
    "residx_atom14_to_atom37": (NUM_RES, None),
    "residx_atom37_to_atom14": (NUM_RES, None),
    "resolution": (),
    "rigidgroups_alt_gt_frames": (NUM_RES, None, None),
    "rigidgroups_group_exists": (NUM_RES, None),
    "rigidgroups_group_is_ambiguous": (NUM_RES, None),
    "rigidgroups_gt_exists": (NUM_RES, None),
    "rigidgroups_gt_frames": (NUM_RES, None, None),
    "seq_length": (),
    "seq_mask": (NUM_RES,),
    "target_feat": (NUM_RES, None),
    "template_aatype": (NUM_TEMPLATES, NUM_RES),
    "template_all_atom_masks": (NUM_TEMPLATES, NUM_RES, None),
    "template_all_atom_positions": (NUM_TEMPLATES, NUM_RES, None, None),
    "template_backbone_affine_mask": (NUM_TEMPLATES, NUM_RES),
    "template_backbone_affine_tensor": (NUM_TEMPLATES, NUM_RES, None),
    "template_mask": (NUM_TEMPLATES,),
    "template_pseudo_beta": (NUM_TEMPLATES, NUM_RES, None),
    "template_pseudo_beta_mask": (NUM_TEMPLATES, NUM_RES),
    "template_sum_probs": (NUM_TEMPLATES, None),
    "true_msa": (NUM_MSA_SEQ, NUM_RES),
}

_MSA_FEATURE_NAMES = ("msa", "deletion_matrix", "msa_mask", "msa_row_mask", "bert_mask", "true_msa")

_F = np.float32
_TWO_OVER_PI = _F(2.0 / np.pi)  # a Python float meeting a float32 tensor in TF
# TF's graph optimizer (Grappler) rewrites `x / 3.0` as `x * (1 / 3.0)`, the
# reciprocal rounded to float32 -- a different result for a third of all inputs.
_ONE_THIRD = _F(1.0) / _F(3.0)


def _one_hot(indices: np.ndarray, depth: int) -> np.ndarray:
    return (indices[..., None] == np.arange(depth)).astype(np.float32)


# --- Non-ensembled transforms ------------------------------------------------------------------


def correct_msa_restypes(protein: FeatureDict) -> FeatureDict:
    """Map HHblits residue indices to AlphaFold's (``MAP_HHBLITS_AATYPE_TO_OUR_AATYPE``)."""
    new_order = np.asarray(residue_constants.MAP_HHBLITS_AATYPE_TO_OUR_AATYPE, dtype=np.int32)
    protein["msa"] = new_order[protein["msa"]].astype(protein["msa"].dtype)
    return protein


def make_seq_mask(protein: FeatureDict) -> FeatureDict:
    protein["seq_mask"] = np.ones(protein["aatype"].shape, dtype=np.float32)
    return protein


def make_template_mask(protein: FeatureDict) -> FeatureDict:
    protein["template_mask"] = np.ones(protein["template_domain_names"].shape, dtype=np.float32)
    return protein


def make_msa_mask(protein: FeatureDict) -> FeatureDict:
    """Mask features are all ones, but will later be zero-padded."""
    protein["msa_mask"] = np.ones(protein["msa"].shape, dtype=np.float32)
    protein["msa_row_mask"] = np.ones(protein["msa"].shape[:1], dtype=np.float32)
    return protein


def make_hhblits_profile(protein: FeatureDict) -> FeatureDict:
    if "hhblits_profile" in protein:
        return protein
    msa = protein["msa"]
    num_seq, num_res = msa.shape
    counts = np.bincount((np.arange(num_res) * 22 + msa).reshape(-1), minlength=num_res * 22)
    # Eigen's mean reducer: an exact sum, then one division by the count.
    protein["hhblits_profile"] = counts.reshape(num_res, 22).astype(np.float32) / _F(num_seq)
    return protein


def make_random_crop_to_size_seed(protein: FeatureDict, gen: StatefulRandom) -> FeatureDict:
    info = np.iinfo(np.int32)
    protein["random_crop_to_size_seed"] = uniform_int32(gen, (2,), int(info.min), int(info.max))
    return protein


def fix_templates_aatype(protein: FeatureDict) -> FeatureDict:
    """One-hot HHblits template residues -> AlphaFold residue indices."""
    new_order = np.asarray(residue_constants.MAP_HHBLITS_AATYPE_TO_OUR_AATYPE, dtype=np.int32)
    indices = np.argmax(protein["template_aatype"], axis=-1).astype(np.int32)
    protein["template_aatype"] = new_order[indices]
    return protein


def make_pseudo_beta(protein: FeatureDict, prefix: str = "") -> FeatureDict:
    """Pseudo-beta (CA for glycine, else CB) position and mask (``pseudo_beta_fn``)."""
    if prefix not in ("", "template_"):
        raise ValueError(f"unknown prefix {prefix!r}")
    aatype = protein["template_aatype" if prefix else "all_atom_aatype"]
    positions = protein[prefix + "all_atom_positions"]
    masks = protein["template_all_atom_masks" if prefix else "all_atom_mask"]
    is_gly = aatype == residue_constants.restype_order["G"]
    ca, cb = residue_constants.atom_order["CA"], residue_constants.atom_order["CB"]
    protein[prefix + "pseudo_beta"] = np.where(is_gly[..., None], positions[..., ca, :], positions[..., cb, :])
    protein[prefix + "pseudo_beta_mask"] = np.where(is_gly, masks[..., ca], masks[..., cb]).astype(np.float32)
    return protein


def _atom14_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    atom14_to_atom37, atom37_to_atom14, atom14_mask = [], [], []
    for rt in residue_constants.restypes:
        atom_names = residue_constants.restype_name_to_atom14_names[residue_constants.restype_1to3[rt]]
        atom14_to_atom37.append([(residue_constants.atom_order[name] if name else 0) for name in atom_names])
        atom_name_to_idx14 = {name: i for i, name in enumerate(atom_names)}
        atom37_to_atom14.append([atom_name_to_idx14.get(name, 0) for name in residue_constants.atom_types])
        atom14_mask.append([(1.0 if name else 0.0) for name in atom_names])
    atom14_to_atom37.append([0] * 14)
    atom37_to_atom14.append([0] * 37)
    atom14_mask.append([0.0] * 14)

    atom37_mask = np.zeros([21, 37], dtype=np.float32)
    for restype, letter in enumerate(residue_constants.restypes):
        for atom_name in residue_constants.residue_atoms[residue_constants.restype_1to3[letter]]:
            atom37_mask[restype, residue_constants.atom_order[atom_name]] = 1
    return (
        np.array(atom14_to_atom37, dtype=np.int32),
        np.array(atom37_to_atom14, dtype=np.int32),
        np.array(atom14_mask, dtype=np.float32),
        atom37_mask,
    )


def make_atom14_masks(protein: FeatureDict) -> FeatureDict:
    """Per-residue atom14 <-> atom37 index maps and atom-existence masks."""
    atom14_to_atom37, atom37_to_atom14, atom14_mask, atom37_mask = _atom14_tables()
    aatype = protein["aatype"]
    protein["atom14_atom_exists"] = atom14_mask[aatype]
    protein["residx_atom14_to_atom37"] = atom14_to_atom37[aatype]
    protein["residx_atom37_to_atom14"] = atom37_to_atom14[aatype]
    protein["atom37_atom_exists"] = atom37_mask[aatype]
    return protein


# --- Ensembled (per recycle) transforms --------------------------------------------------------


def sample_msa(protein: FeatureDict, max_seq: int, keep_extra: bool, gen: StatefulRandom) -> FeatureDict:
    num_seq = protein["msa"].shape[0]
    shuffled = 1 + random_shuffle(gen, num_seq - 1)  # tf.random_shuffle(tf.range(1, num_seq))
    index_order = np.concatenate([[0], shuffled])
    num_sel = min(max_seq, num_seq)
    sel_seq, not_sel_seq = index_order[:num_sel], index_order[num_sel:]
    for k in _MSA_FEATURE_NAMES:
        if k in protein:
            if keep_extra:
                protein["extra_" + k] = protein[k][not_sel_seq]
            protein[k] = protein[k][sel_seq]
    return protein


def make_masked_msa(
    protein: FeatureDict,
    config: Mapping[str, float],
    replace_fraction: float,
    *,
    position_gen: StatefulRandom,
    value_gen: StatefulRandom,
    threads: int = 1,
    emulate: Emulate = "tensorflow",
) -> FeatureDict:
    msa = protein["msa"]
    num_seq, num_res = msa.shape
    uniform_prob, profile_prob, same_prob = (
        config["uniform_prob"],
        config["profile_prob"],
        config["same_prob"],
    )
    mask_prob = 1.0 - profile_prob - same_prob - uniform_prob
    if mask_prob < 0.0:
        raise ValueError("masked_msa probabilities sum to more than one")

    mask_position = uniform(position_gen, (num_seq, num_res)) < _F(replace_fraction)
    if emulate == "colabfold":
        return _colabfold_masked_msa(
            protein, mask_position, (uniform_prob, profile_prob, same_prob, mask_prob), value_gen
        )

    # Combine replacement probabilities in float32 only at the selected positions.
    random_aa = np.array([0.05] * 20 + [0.0, 0.0], dtype=np.float32)
    background = _F(uniform_prob) * random_aa + _F(profile_prob) * protein["hhblits_profile"]
    rows = np.flatnonzero(mask_position)
    seq, res = np.divmod(rows, num_res)
    probs = np.empty((rows.size, 23), dtype=np.float32)
    probs[:, :22] = background[res] + _F(same_prob) * _one_hot(msa[seq, res], 22)
    probs[:, 22] = _F(mask_prob)
    logits = tf_math.packet_log(probs + _F(1e-10))
    # tf.log's scalar tail: the last (size % 4) elements of the [S, L, 23] tensor.
    tail = (num_seq * num_res * 23) % 4
    if tail and rows.size and rows[-1] == num_seq * num_res - 1:
        logits[-1, 23 - tail :] = np.log(probs[-1, 23 - tail :] + _F(1e-10))

    drawn = categorical(value_gen, logits, threads=threads, rows=rows, num_rows=num_seq * num_res)
    bert_msa = msa.copy()
    bert_msa[seq, res] = drawn

    protein["bert_mask"] = mask_position.astype(np.float32)
    protein["true_msa"] = msa
    protein["msa"] = bert_msa
    return protein


def _colabfold_masked_msa(
    protein: FeatureDict,
    mask_position: np.ndarray,
    probs: tuple[float, float, float, float],
    value_gen: StatefulRandom,
) -> FeatureDict:
    uniform_prob, profile_prob, same_prob, mask_prob = probs
    msa = protein["msa"]
    random_aa = np.array([0.05] * 20 + [0.0, 0.0], dtype=np.float32)
    categorical_probs = (
        _F(uniform_prob) * random_aa + _F(profile_prob) * protein["hhblits_profile"] + _F(same_prob) * _one_hot(msa, 22)
    )
    categorical_probs = np.pad(categorical_probs, [(0, 0), (0, 0), (0, 1)], constant_values=mask_prob)
    logits = np.log(categorical_probs + _F(1e-10)).reshape(-1, 23)
    sample = categorical_colabfold(value_gen, logits).reshape(msa.shape)
    protein["bert_mask"] = mask_position.astype(np.float32)
    protein["true_msa"] = msa
    protein["msa"] = np.where(mask_position, sample, msa)
    return protein


def nearest_neighbor_clusters(
    protein: FeatureDict, gap_agreement_weight: float = 0.0, *, chunk: int = 1024
) -> FeatureDict:
    classes = 22 if gap_agreement_weight else 21  # zero-weight trailing classes drop out
    weights = np.array([1.0] * 21 + [gap_agreement_weight], dtype=np.float32)[:classes]
    msa, extra = protein["msa"], protein["extra_msa"]
    num_seq, num_res = msa.shape
    sample = protein["msa_mask"][:, :, None] * _one_hot(msa, classes) * weights
    sample = sample.reshape(num_seq, num_res * classes)
    assignment = np.zeros(extra.shape[0], dtype=np.int32)
    for start in range(0, extra.shape[0], chunk):
        rows = slice(start, start + chunk)
        extra_one_hot = protein["extra_msa_mask"][rows, :, None] * _one_hot(extra[rows], classes)
        agreement = extra_one_hot.reshape(-1, num_res * classes) @ sample.T
        assignment[rows] = np.argmax(agreement, axis=1)
    protein["extra_cluster_assignment"] = assignment
    return protein


def _cluster_sizes(msa_mask: np.ndarray, member_counts: np.ndarray) -> np.ndarray:
    return (msa_mask + member_counts) + _F(1e-6)


def _cluster_sizes_colabfold(msa_mask: np.ndarray, member_counts: np.ndarray) -> np.ndarray:
    return (_F(1e-6) + msa_mask) + member_counts


def summarize_clusters(protein: FeatureDict, emulate: Emulate = "tensorflow") -> FeatureDict:
    msa = protein["msa"]
    num_seq, num_res = msa.shape
    mask = protein["extra_msa_mask"]
    # Segment id of every extra (row, column): its cluster's (row, column).
    cell = (protein["extra_cluster_assignment"][:, None] * num_res + np.arange(num_res)).reshape(-1)

    def csum(x: np.ndarray) -> np.ndarray:
        # unsorted_segment_sum of integer-valued float32: exact in any order.
        sums = np.bincount(cell, weights=x.reshape(-1), minlength=num_seq * num_res)
        return sums.reshape(num_seq, num_res).astype(np.float32)

    sizes = _cluster_sizes_colabfold if emulate == "colabfold" else _cluster_sizes
    mask_counts = sizes(protein["msa_mask"], csum(mask))
    protein["query_cluster_size"] = mask_counts[0]

    msa_sum = np.bincount(
        cell * 23 + protein["extra_msa"].reshape(-1),
        weights=mask.reshape(-1),
        minlength=num_seq * num_res * 23,
    )
    msa_sum = msa_sum.reshape(num_seq, num_res, 23).astype(np.float32) + _one_hot(msa, 23)
    protein["cluster_profile"] = msa_sum / mask_counts[:, :, None]

    del_sum = csum(mask * protein["extra_deletion_matrix"]) + protein["deletion_matrix"]
    protein["cluster_deletion_mean"] = del_sum / mask_counts
    return protein


def crop_extra_msa(protein: FeatureDict, max_extra_msa: int, gen: StatefulRandom) -> FeatureDict:
    num_seq = protein["extra_msa"].shape[0]
    num_sel = min(max_extra_msa, num_seq)
    select_indices = random_shuffle(gen, num_seq)[:num_sel]
    for k in _MSA_FEATURE_NAMES:
        if "extra_" + k in protein:
            protein["extra_" + k] = protein["extra_" + k][select_indices]
    return protein


def delete_extra_msa(protein: FeatureDict) -> FeatureDict:
    for k in _MSA_FEATURE_NAMES:
        protein.pop("extra_" + k, None)
    return protein


def _deletion_value(deletions: np.ndarray) -> np.ndarray:
    """``atan(d / 3) * (2 / pi)``, with TF's float32 ``atan`` and Grappler's division."""
    return tf_math.atan(deletions * _ONE_THIRD) * _TWO_OVER_PI


def _deletion_value_colabfold(deletions: np.ndarray) -> np.ndarray:
    """ColabFold's numpy: ``np.arctan`` of a true float32 ``d / 3``, times ``2 / pi``."""
    return np.arctan(deletions / _F(3.0)) * _TWO_OVER_PI


def make_msa_feat(protein: FeatureDict, emulate: Emulate = "tensorflow") -> FeatureDict:
    deletion_value = _deletion_value_colabfold if emulate == "colabfold" else _deletion_value
    has_break = np.clip(protein["between_segment_residues"].astype(np.float32), 0, 1)
    target_feat = [has_break[..., None], _one_hot(protein["aatype"], 21)]

    msa_feat = [
        _one_hot(protein["msa"], 23),
        np.clip(protein["deletion_matrix"], _F(0.0), _F(1.0))[..., None],
        deletion_value(protein["deletion_matrix"])[..., None],
    ]
    if "cluster_profile" in protein:
        msa_feat += [
            protein["cluster_profile"],
            deletion_value(protein["cluster_deletion_mean"])[..., None],
        ]
    if "extra_deletion_matrix" in protein:
        protein["extra_has_deletion"] = np.clip(protein["extra_deletion_matrix"], _F(0.0), _F(1.0))
        protein["extra_deletion_value"] = deletion_value(protein["extra_deletion_matrix"])

    protein["msa_feat"] = np.concatenate(msa_feat, axis=-1)
    protein["target_feat"] = np.concatenate(target_feat, axis=-1)
    return protein


def select_feat(protein: FeatureDict, feature_list: Collection[str]) -> FeatureDict:
    return {k: v for k, v in protein.items() if k in feature_list}


def random_crop_to_size(
    protein: FeatureDict,
    crop_size: int,
    max_templates: int,
    shape_schema: Mapping[str, tuple[str | None, ...]],
    subsample_templates: bool = False,
) -> FeatureDict:
    if subsample_templates:
        raise NotImplementedError("subsample_templates is not supported (no preset uses it)")
    seq_length = int(protein["seq_length"])
    if crop_size < seq_length:
        raise NotImplementedError(f"cropping residues ({seq_length} -> {crop_size}) needs TF's stateless RNG")
    num_templates = protein["template_mask"].shape[0] if "template_mask" in protein else 0
    num_templates_crop_size = min(num_templates, max_templates)
    for k, v in protein.items():
        if k not in shape_schema or ("template" not in k and NUM_RES not in shape_schema[k]):
            continue
        if k.startswith("template"):
            protein[k] = v[:num_templates_crop_size]
    protein["seq_length"] = np.asarray(min(seq_length, crop_size), dtype=np.int32)
    return protein


def make_fixed_size(
    protein: FeatureDict,
    shape_schema: Mapping[str, tuple[str | None, ...]],
    msa_cluster_size: int | None,
    extra_msa_size: int | None,
    num_res: int,
    num_templates: int = 0,
) -> FeatureDict:
    """Zero-pad every placeholder axis to its fixed size."""
    pad_size_map = {
        NUM_RES: num_res,
        NUM_MSA_SEQ: msa_cluster_size,
        NUM_EXTRA_SEQ: extra_msa_size,
        NUM_TEMPLATES: num_templates,
    }
    for k, v in protein.items():
        if k == "extra_cluster_assignment":
            continue
        schema = shape_schema[k]
        if v.ndim != len(schema):
            raise ValueError(f"Rank mismatch between shape and shape schema for {k}: {v.shape}")
        # `pad_size_map.get(s2) or s1`: a placeholder mapped to 0 or None keeps its size.
        pad_size = [pad_size_map.get(s2) or s1 for s1, s2 in zip(v.shape, schema, strict=True)]
        padding = [(0, p - s) for p, s in zip(pad_size, v.shape, strict=True)]
        if any(p < 0 for _, p in padding):
            raise ValueError(f"{k} of shape {v.shape} exceeds its fixed size {pad_size}")
        if padding:
            protein[k] = np.pad(v, padding)
    return protein


def compose(fns: Sequence[Callable[[FeatureDict], FeatureDict]], x: FeatureDict) -> FeatureDict:
    for f in fns:
        x = f(x)
    return x
