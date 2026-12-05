from collections.abc import Mapping

import numpy as np

from mufold.models.alphafold2.config import Config
from mufold.models.alphafold2.data import transforms as T  # noqa: N812
from mufold.models.alphafold2.data.tf_random import StatefulRandom, op_seeds
from mufold.models.alphafold2.data.transforms import Emulate

__all__ = ["OUTPUT_KEYS", "TEMPLATE_OUTPUT_KEYS", "process_features"]

type FeatureDict = dict[str, np.ndarray]

# What process_features returns (each with a leading axis of num_recycle + 1).
OUTPUT_KEYS: tuple[str, ...] = (
    "aatype",
    "atom14_atom_exists",
    "atom37_atom_exists",
    "bert_mask",
    "extra_deletion_value",
    "extra_has_deletion",
    "extra_msa",
    "extra_msa_mask",
    "extra_msa_row_mask",
    "msa_feat",
    "msa_mask",
    "msa_row_mask",
    "random_crop_to_size_seed",
    "residue_index",
    "residx_atom14_to_atom37",
    "residx_atom37_to_atom14",
    "seq_length",
    "seq_mask",
    "target_feat",
    "true_msa",
)
TEMPLATE_OUTPUT_KEYS: tuple[str, ...] = (
    "template_aatype",
    "template_all_atom_masks",
    "template_all_atom_positions",
    "template_mask",
    "template_pseudo_beta",
    "template_pseudo_beta_mask",
    "template_sum_probs",
)

# Raw features the pipeline reads (protein_features.FEATURES).
_SEQUENCE_FEATURES = ("aatype", "between_segment_residues", "residue_index", "seq_length")
_TEMPLATE_FEATURES = (
    "template_aatype",
    "template_all_atom_masks",
    "template_all_atom_positions",
    "template_sum_probs",
    "template_domain_names",
)


def _reshape(name: str, value: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    value = np.asarray(value)
    if value.size != int(np.prod(shape)):
        raise ValueError(f"feature {name} of shape {value.shape} does not fit {shape}")
    return value.reshape(shape)


def _to_feature_dict(raw: Mapping[str, np.ndarray], *, use_templates: bool) -> FeatureDict:
    missing = [k for k in (*_SEQUENCE_FEATURES, "msa") if k not in raw]
    if "deletion_matrix_int" not in raw and "deletion_matrix" not in raw:
        missing.append("deletion_matrix_int")
    if use_templates:
        missing += [k for k in _TEMPLATE_FEATURES if k not in raw]
    if missing:
        raise KeyError(f"raw features are missing {missing}")

    num_res = int(np.asarray(raw["seq_length"]).reshape(-1)[0])
    msa = np.asarray(raw["msa"])
    num_msa = msa.size // num_res if num_res else 0
    if "num_alignments" in raw and int(np.asarray(raw["num_alignments"]).reshape(-1)[0]) != num_msa:
        raise ValueError(f"num_alignments disagrees with the {num_msa} MSA rows")
    if "deletion_matrix_int" in raw:  # np_example_to_features
        deletion_matrix = np.asarray(raw["deletion_matrix_int"]).astype(np.float32)
    else:
        deletion_matrix = np.asarray(raw["deletion_matrix"], dtype=np.float32)

    features: FeatureDict = {
        "aatype": np.argmax(_reshape("aatype", raw["aatype"], (num_res, 21)), axis=-1),
        "between_segment_residues": _reshape("between_segment_residues", raw["between_segment_residues"], (num_res,)),
        "residue_index": _reshape("residue_index", raw["residue_index"], (num_res,)),
        "seq_length": np.asarray(num_res),
        "msa": _reshape("msa", msa, (num_msa, num_res)),
        "deletion_matrix": _reshape("deletion_matrix", deletion_matrix, (num_msa, num_res)),
    }
    if use_templates:
        num_templates = np.asarray(raw["template_domain_names"]).shape[0]
        shapes = {
            "template_aatype": (num_templates, num_res, 22),
            "template_all_atom_masks": (num_templates, num_res, 37),
            "template_all_atom_positions": (num_templates, num_res, 37, 3),
            "template_sum_probs": (num_templates, 1),
            "template_domain_names": (num_templates,),
        }
        for k, shape in shapes.items():
            features[k] = _reshape(k, raw[k], shape)
    for k, v in features.items():  # cast_64bit_ints; argmax gives int64 in numpy
        if v.dtype == np.int64:
            features[k] = v.astype(np.int32)
    return features


def _nonensembled(features: FeatureDict, *, random_seed: int, use_templates: bool) -> FeatureDict:
    features = T.correct_msa_restypes(features)
    # randomly_replace_msa_with_unknown(0.0) creates two uniform ops (outer-graph
    # op seeds 0 and 1) that replace nothing.
    features = T.make_seq_mask(features)
    features = T.make_msa_mask(features)
    features = T.make_hhblits_profile(features)
    # The seed counter is process-wide and starts at zero.
    features = T.make_random_crop_to_size_seed(features, StatefulRandom(*op_seeds(random_seed, 0)))
    if use_templates:
        features = T.fix_templates_aatype(features)
        features = T.make_template_mask(features)
        features = T.make_pseudo_beta(features, "template_")
    return T.make_atom14_masks(features)


class _EnsembleOps:
    """The ensembled pipeline's stateful random ops, in the order the graph creates them."""

    def __init__(self, random_seed: int, first_op_seed: int) -> None:
        self._seed = random_seed
        self._next = first_op_seed
        self._ops: dict[str, StatefulRandom] = {}

    def __getitem__(self, name: str) -> StatefulRandom:
        # An op's seed is fixed when the graph first builds it, i.e. at first use.
        if name not in self._ops:
            self._ops[name] = StatefulRandom(*op_seeds(self._seed, self._next))
            self._next += 1
        return self._ops[name]


def _ensembled(
    features: FeatureDict,
    config: Config,
    ops: _EnsembleOps,
    *,
    pad: bool,
    tf_threads: int,
    emulate: Emulate = "tensorflow",
) -> FeatureDict:
    common, evaluation = config.data.common, config.data.eval
    pad_msa_clusters = evaluation.max_msa_clusters
    if common.reduce_msa_clusters_by_max_templates:
        pad_msa_clusters -= evaluation.max_templates
    max_extra_msa = common.max_extra_msa

    data = dict(features)
    data = T.sample_msa(data, pad_msa_clusters, keep_extra=True, gen=ops["sample_msa"])
    if "masked_msa" in common:
        # Before clustering, so the cluster profiles do not leak the masked positions.
        data = T.make_masked_msa(
            data,
            common.masked_msa,
            evaluation.masked_msa_replace_fraction,
            position_gen=ops["masked_msa_position"],
            value_gen=ops["masked_msa_value"],
            threads=tf_threads,
            emulate=emulate,
        )
    if common.msa_cluster_features:
        data = T.nearest_neighbor_clusters(data)
        data = T.summarize_clusters(data, emulate)
    # Crop after creating the cluster profiles.
    if max_extra_msa:
        data = T.crop_extra_msa(data, max_extra_msa, gen=ops["crop_extra_msa"])
    else:
        data = T.delete_extra_msa(data)
    data = T.make_msa_feat(data, emulate)

    num_res = int(data["seq_length"])
    data = T.select_feat(data, T.FEATURE_SCHEMA)
    data = T.random_crop_to_size(
        data, num_res, evaluation.max_templates, T.FEATURE_SCHEMA, evaluation.subsample_templates
    )
    if pad:
        msa_size, extra_size = pad_msa_clusters, max_extra_msa
    else:
        # Rows the model masks out change nothing, so leave them off -- except
        # keep one (masked) extra row rather than none, sparing zero-size arrays.
        msa_size = None
        extra_size = 1 if "extra_msa" in data and data["extra_msa"].shape[0] == 0 else None
    return T.make_fixed_size(data, T.FEATURE_SCHEMA, msa_size, extra_size, num_res, evaluation.max_templates)


def process_features(
    raw: Mapping[str, np.ndarray],
    config: Config,
    *,
    random_seed: int,
    pad: bool = True,
    tf_threads: int = 1,
    emulate: Emulate = "tensorflow",
) -> FeatureDict:
    """Padding reserves the preset’s template slots before allocating MSA rows."""
    if config.model.global_config.multimer_mode:
        raise ValueError("multimer models take raw features; this pipeline is monomer-only")
    common, evaluation = config.data.common, config.data.eval
    if not evaluation.fixed_size:
        raise NotImplementedError("fixed_size=False is not supported (no preset uses it)")
    use_templates = bool(common.use_templates)

    features = _to_feature_dict(raw, use_templates=use_templates)
    features = _nonensembled(features, random_seed=random_seed, use_templates=use_templates)

    num_ensemble = evaluation.num_ensemble
    if common.resample_msa_in_recycling:
        num_ensemble *= common.num_recycle + 1  # a separate batch per recycle
    ops = _EnsembleOps(random_seed, first_op_seed=0 if num_ensemble > 1 else 2)
    batches = [
        _ensembled(features, config, ops, pad=pad, tf_threads=tf_threads, emulate=emulate) for _ in range(num_ensemble)
    ]
    return {k: np.stack([b[k] for b in batches]) for k in batches[0]}
