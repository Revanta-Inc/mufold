import collections
import dataclasses
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from mufold.models.alphafold2.common import residue_constants

__all__ = [
    "CHAIN_FEATURES",
    "MSA_FEATURES",
    "MSA_GAP_IDX",
    "MSA_PAD_VALUES",
    "SEQ_FEATURES",
    "TEMPLATE_FEATURES",
    "MSAStatistics",
    "block_diag",
    "create_paired_features",
    "deduplicate_unpaired_sequences",
    "merge_chain_features",
    "pad_features",
    "pair_sequences",
    "reorder_paired_rows",
]

type FeatureDict = dict[str, np.ndarray]

MSA_GAP_IDX = residue_constants.restypes_with_x_and_gap.index("-")
SEQUENCE_GAP_CUTOFF = 0.5
SEQUENCE_SIMILARITY_CUTOFF = 0.9
# A species with more hits than this in any chain is skipped (not paired).
MAX_HITS_PER_SPECIES = 600

MSA_PAD_VALUES = {
    "msa_all_seq": MSA_GAP_IDX,
    "msa_mask_all_seq": 1,
    "deletion_matrix_all_seq": 0,
    "deletion_matrix_int_all_seq": 0,
    "msa": MSA_GAP_IDX,
    "msa_mask": 1,
    "deletion_matrix": 0,
    "deletion_matrix_int": 0,
}

MSA_FEATURES = ("msa", "msa_mask", "deletion_matrix", "deletion_matrix_int")
SEQ_FEATURES = (
    "residue_index",
    "aatype",
    "all_atom_positions",
    "all_atom_mask",
    "seq_mask",
    "between_segment_residues",
    "has_alt_locations",
    "has_hetatoms",
    "asym_id",
    "entity_id",
    "sym_id",
    "cyclic_period",
    "entity_mask",
    "deletion_mean",
    "prediction_atom_mask",
    "literature_positions",
    "atom_indices_to_group_indices",
    "rigid_group_default_frame",
)
TEMPLATE_FEATURES = ("template_aatype", "template_all_atom_positions", "template_all_atom_mask")
CHAIN_FEATURES = ("num_alignments", "seq_length")


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class MSAStatistics:
    species_identifiers: np.ndarray
    row: np.ndarray
    similarity: np.ndarray
    gap: np.ndarray

    @classmethod
    def from_chain_features(cls, chain_features: FeatureDict) -> "MSAStatistics":
        chain_msa = chain_features["msa_all_seq"]
        target_seq = chain_msa[0]
        return cls(
            species_identifiers=chain_features["msa_species_identifiers_all_seq"],
            row=np.arange(len(chain_features["msa_species_identifiers_all_seq"]), dtype=np.int32),
            similarity=np.mean(target_seq[None] == chain_msa, axis=-1, dtype=np.float32),
            gap=np.mean(chain_msa == MSA_GAP_IDX, axis=-1, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.row)

    def get_top_msa_rows(self, num_rows: int) -> np.ndarray:
        sort_indices = np.argsort(-self.similarity, kind="stable")
        return self.row[sort_indices][:num_rows]

    def to_species_dict(self) -> Mapping[bytes, "MSAStatistics"]:
        if not self.species_identifiers.size:
            return {}
        species_lookup = {}
        sort_indices = np.argsort(self.species_identifiers, kind="stable")
        sorted_species = self.species_identifiers[sort_indices]
        unique_species, split_points = np.unique(sorted_species, return_index=True)
        index_groups = np.split(sort_indices, split_points[1:])
        for species, indices in zip(unique_species, index_groups, strict=True):
            species_lookup[species] = self.__class__(
                species_identifiers=self.species_identifiers[indices],
                row=self.row[indices],
                similarity=self.similarity[indices],
                gap=self.gap[indices],
            )
        return species_lookup


def create_paired_features(chains: Iterable[FeatureDict]) -> list[FeatureDict]:
    chains = list(chains)
    chain_keys = chains[0].keys()
    if len(chains) < 2:
        return chains

    updated_chains = []
    paired_chains_to_paired_row_indices = pair_sequences(chains)
    paired_rows = reorder_paired_rows(paired_chains_to_paired_row_indices)

    for chain_num, chain in enumerate(chains):
        new_chain = {k: v for k, v in chain.items() if "_all_seq" not in k}
        for feature_name in chain_keys:
            if feature_name.endswith("_all_seq"):
                feats_padded = pad_features(chain[feature_name], feature_name)
                new_chain[feature_name] = feats_padded[paired_rows[:, chain_num]]
        new_chain["num_alignments_all_seq"] = np.asarray(len(paired_rows[:, chain_num]))
        updated_chains.append(new_chain)
    return updated_chains


def pad_features(feature: np.ndarray, feature_name: str) -> np.ndarray:
    """Append the padding row that a chain absent from a pairing selects (index -1)."""
    assert feature.dtype != np.dtype(np.bytes_)
    if feature_name in (
        "msa_all_seq",
        "msa_mask_all_seq",
        "deletion_matrix_all_seq",
        "deletion_matrix_int_all_seq",
    ):
        num_res = feature.shape[1]
        padding = MSA_PAD_VALUES[feature_name] * np.ones([1, num_res], feature.dtype)
    elif feature_name == "msa_species_identifiers_all_seq":
        padding = [b""]
    else:
        return feature
    return np.concatenate([feature, padding], axis=0)


def _match_rows_by_sequence_similarity(
    this_species_msa_stats: Sequence[MSAStatistics | None],
) -> list[np.ndarray]:
    all_paired_msa_rows = []
    num_seqs = [len(stats) for stats in this_species_msa_stats if stats is not None]
    take_num_seqs = int(np.min(num_seqs))
    for species_stats in this_species_msa_stats:
        if species_stats is not None:
            msa_rows = species_stats.get_top_msa_rows(take_num_seqs)
        else:
            msa_rows = [-1] * take_num_seqs  # take the last 'padding' row
        all_paired_msa_rows.append(msa_rows)
    return list(np.array(all_paired_msa_rows).transpose())


def pair_sequences(examples: Sequence[FeatureDict]) -> dict[int, np.ndarray]:
    """Paired row indices, keyed by how many chains each pairing spans."""
    num_examples = len(examples)

    all_chain_species_dict = []
    common_species = set()
    for chain_features in examples:
        msa_stats = MSAStatistics.from_chain_features(chain_features)
        species_dict = msa_stats.to_species_dict()
        all_chain_species_dict.append(species_dict)
        common_species.update(set(species_dict))

    common_species = sorted(common_species)
    common_species.remove(b"")  # Remove target sequence species.

    all_paired_msa_rows_dict: dict[int, list] = {k: [] for k in range(num_examples)}
    all_paired_msa_rows_dict[num_examples] = [np.zeros(num_examples, int)]

    for species in common_species:
        if not species:
            continue
        this_species_msa_stats = []
        species_stats_present = 0
        for species_dict in all_chain_species_dict:
            if species in species_dict:
                this_species_msa_stats.append(species_dict[species])
                species_stats_present += 1
            else:
                this_species_msa_stats.append(None)

        # Skip species that are present in only one chain.
        if species_stats_present <= 1:
            continue

        if np.any(
            np.array(
                [
                    len(species_stats.row)
                    for species_stats in this_species_msa_stats
                    if isinstance(species_stats, MSAStatistics)
                ]
            )
            > MAX_HITS_PER_SPECIES
        ):
            continue

        paired_msa_rows = _match_rows_by_sequence_similarity(this_species_msa_stats)
        all_paired_msa_rows_dict[species_stats_present].extend(paired_msa_rows)

    return {
        num_examples: np.array(paired_msa_rows) for num_examples, paired_msa_rows in all_paired_msa_rows_dict.items()
    }


def reorder_paired_rows(all_paired_msa_rows_dict: Mapping[int, np.ndarray]) -> np.ndarray:
    """Flatten the pairings: most chains first, then by `|prod(row indices)|`."""
    all_paired_msa_rows = []
    for num_pairings in sorted(all_paired_msa_rows_dict, reverse=True):
        paired_rows = all_paired_msa_rows_dict[num_pairings]
        paired_rows_product = abs(np.array([np.prod(rows) for rows in paired_rows]))
        paired_rows_sort_index = np.argsort(paired_rows_product, kind="stable")
        all_paired_msa_rows.extend(paired_rows[paired_rows_sort_index])
    return np.array(all_paired_msa_rows)


def _jax_dtype(dtype: np.dtype) -> np.dtype:
    return {
        np.dtype(np.float64): np.dtype(np.float32),
        np.dtype(np.int64): np.dtype(np.int32),
        np.dtype(np.uint64): np.dtype(np.uint32),
        np.dtype(np.complex128): np.dtype(np.complex64),
    }.get(np.dtype(dtype), np.dtype(dtype))


def _block_diag(*arrs: np.ndarray) -> np.ndarray:
    blocks = [np.atleast_2d(a) for a in arrs]
    dtype = _jax_dtype(np.result_type(*blocks))
    rows = sum(a.shape[0] for a in blocks)
    cols = sum(a.shape[1] for a in blocks)
    out = np.zeros((rows, cols), dtype)
    r = c = 0
    for a in blocks:
        out[r : r + a.shape[0], c : c + a.shape[1]] = a
        r, c = r + a.shape[0], c + a.shape[1]
    return out


def block_diag(*arrs: np.ndarray, pad_value: float = 0.0) -> np.ndarray:
    ones_arrs = [np.ones_like(x) for x in arrs]
    off_diag_mask = 1.0 - _block_diag(*ones_arrs)
    diag = _block_diag(*arrs)
    diag += (off_diag_mask * pad_value).astype(diag.dtype)
    return diag


def _correct_post_merged_feats(
    np_example: FeatureDict, np_chains_list: Sequence[FeatureDict], pair_msa_sequences: bool
) -> FeatureDict:
    """Features computed (or recomputed) after merging."""
    np_example["seq_length"] = np.asarray(np_example["aatype"].shape[0], dtype=np.int32)
    np_example["num_alignments"] = np.asarray(np_example["msa"].shape[0], dtype=np.int32)

    msa_masks = [np.ones(x["msa"].shape, dtype=np.float32) for x in np_chains_list]
    if not pair_msa_sequences:
        # 1 on the first row of every block of the block-diagonal MSA, so the
        # cluster stack always includes each chain's query.
        cluster_bias_masks = []
        for chain in np_chains_list:
            mask = np.zeros(chain["msa"].shape[0])
            mask[0] = 1
            cluster_bias_masks.append(mask)
        np_example["cluster_bias_mask"] = np.concatenate(cluster_bias_masks)
        np_example["bert_mask"] = block_diag(*msa_masks, pad_value=0)
    else:
        np_example["cluster_bias_mask"] = np.zeros(np_example["msa"].shape[0])
        np_example["cluster_bias_mask"][0] = 1
        msa_masks_all_seq = [np.ones(x["msa_all_seq"].shape, dtype=np.float32) for x in np_chains_list]
        msa_mask_block_diag = block_diag(*msa_masks, pad_value=0)
        msa_mask_all_seq = np.concatenate(msa_masks_all_seq, axis=1)
        np_example["bert_mask"] = np.concatenate([msa_mask_all_seq, msa_mask_block_diag], axis=0)
    return np_example


def _pad_templates(chains: list[FeatureDict], max_templates: int) -> list[FeatureDict]:
    for chain in chains:
        for k, v in chain.items():
            if k in TEMPLATE_FEATURES:
                padding = np.zeros_like(v.shape)
                padding[0] = max_templates - v.shape[0]
                chain[k] = np.pad(v, [(0, p) for p in padding], mode="constant")
    return chains


def _merge_features_from_multiple_chains(chains: Sequence[FeatureDict], pair_msa_sequences: bool) -> FeatureDict:
    """Merge chains: MSA features concatenated along residues (paired) or block-diagonalised (unpaired); per-residue
    features concatenated; chain counts summed; anything else taken from the first chain.
    """
    merged_example = {}
    for feature_name in chains[0]:
        feats = [x[feature_name] for x in chains]
        feature_name_split = feature_name.split("_all_seq")[0]
        if feature_name_split in MSA_FEATURES:
            if pair_msa_sequences or "_all_seq" in feature_name:
                merged_example[feature_name] = np.concatenate(feats, axis=1)
            else:
                merged_example[feature_name] = block_diag(*feats, pad_value=MSA_PAD_VALUES[feature_name])
        elif feature_name_split in SEQ_FEATURES:
            merged_example[feature_name] = np.concatenate(feats, axis=0)
        elif feature_name_split in TEMPLATE_FEATURES:
            merged_example[feature_name] = np.concatenate(feats, axis=1)
        elif feature_name_split in CHAIN_FEATURES:
            merged_example[feature_name] = np.sum(list(feats)).astype(np.int32)
        else:
            merged_example[feature_name] = feats[0]
    return merged_example


def _merge_homomers_dense_msa(chains: Iterable[FeatureDict]) -> list[FeatureDict]:
    """Merge the copies of each entity side by side (dense MSA), in entity order."""
    entity_chains = collections.defaultdict(list)
    for chain in chains:
        entity_chains[chain["entity_id"][0]].append(chain)
    return [
        _merge_features_from_multiple_chains(entity_chains[entity_id], pair_msa_sequences=True)
        for entity_id in sorted(entity_chains)
    ]


def _concatenate_paired_and_unpaired_features(example: FeatureDict) -> FeatureDict:
    """Stack the paired rows above the block-diagonal unpaired rows."""
    for feature_name in MSA_FEATURES:
        if feature_name in example:
            feat = example[feature_name]
            feat_all_seq = example[feature_name + "_all_seq"]
            example[feature_name] = np.concatenate([feat_all_seq, feat], axis=0)
    example["num_alignments"] = np.array(example["msa"].shape[0], dtype=np.int32)
    return example


def merge_chain_features(
    np_chains_list: list[FeatureDict], pair_msa_sequences: bool, max_templates: int
) -> FeatureDict:
    np_chains_list = _pad_templates(np_chains_list, max_templates=max_templates)
    np_chains_list = _merge_homomers_dense_msa(np_chains_list)
    # Unpaired MSA features are always block-diagonalised; paired ones concatenated.
    np_example = _merge_features_from_multiple_chains(np_chains_list, pair_msa_sequences=False)
    if pair_msa_sequences:
        np_example = _concatenate_paired_and_unpaired_features(np_example)
    return _correct_post_merged_feats(
        np_example=np_example, np_chains_list=np_chains_list, pair_msa_sequences=pair_msa_sequences
    )


def deduplicate_unpaired_sequences(np_chains: list[FeatureDict]) -> list[FeatureDict]:
    feature_names = np_chains[0].keys()
    for chain in np_chains:
        sequence_set = {tuple(s) for s in chain["msa_all_seq"]}
        keep_rows = [row_num for row_num, seq in enumerate(chain["msa"]) if tuple(seq) not in sequence_set]
        for feature_name in feature_names:
            if feature_name in MSA_FEATURES:
                chain[feature_name] = chain[feature_name][keep_rows]
        chain["num_alignments"] = np.array(chain["msa"].shape[0], dtype=np.int32)
    return np_chains
