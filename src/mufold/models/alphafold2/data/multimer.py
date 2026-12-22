import collections
import copy
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from mufold.job import Assembly, Protein
from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.config import Config
from mufold.models.alphafold2.data import msa_pairing
from mufold.models.alphafold2.data.features import (
    Msa,
    make_msa_features,
    make_sequence_features,
    parse_a3m,
    species_id,
)
from mufold.models.alphafold2.data.templates import stack_templates, template_features
from mufold.msa import pairing_key, parse_fasta
from mufold.requests import InputCapabilities

if TYPE_CHECKING:
    from mufold.msa_server import ChainAlignments

__all__ = [
    "CAPABILITIES",
    "MAX_TEMPLATES",
    "MSA_CROP_SIZE",
    "REQUIRED_FEATURES",
    "ChainInput",
    "Pairing",
    "add_assembly_features",
    "build_features",
    "chain_features",
    "chains_from_alignments",
    "chains_from_job",
    "check_copies",
    "convert_monomer_features",
    "crop_chains",
    "int_id_to_str_id",
    "no_template_hits",
    "pad_msa",
    "pair_and_merge",
    "process_final",
    "process_unmerged_features",
    "take_residues",
    "validate_job",
]

CAPABILITIES = InputCapabilities(
    molecule_types=frozenset(("protein",)),
    templates=True,
    modifications=False,
    bonds=False,
    cyclic=True,
)

type FeatureDict = dict[str, np.ndarray]
type Pairing = Literal["species", "rows"]

PDB_CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
PDB_MAX_CHAINS = len(PDB_CHAIN_IDS)  # 62

REQUIRED_FEATURES = frozenset(
    {
        "aatype",
        "all_atom_mask",
        "all_atom_positions",
        "all_chains_entity_ids",
        "all_crops_all_chains_mask",
        "all_crops_all_chains_positions",
        "all_crops_all_chains_residue_ids",
        "assembly_num_chains",
        "asym_id",
        "bert_mask",
        "cluster_bias_mask",
        "cyclic_period",
        "deletion_matrix",
        "deletion_mean",
        "entity_id",
        "entity_mask",
        "mem_peak",
        "msa",
        "msa_mask",
        "num_alignments",
        "num_templates",
        "queue_size",
        "residue_index",
        "resolution",
        "seq_length",
        "seq_mask",
        "sym_id",
        "template_aatype",
        "template_all_atom_mask",
        "template_all_atom_positions",
    }
)

MAX_TEMPLATES = 4
MSA_CROP_SIZE = 2048
# Maximum hits in the paired UniProt search.
MAX_UNIPROT_HITS = 50000
# pad_msa's minimum row count, so the model's extra MSA is never empty.
MIN_NUM_SEQ = 512


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ChainInput:
    """The first row of each alignment is the query. Empty unpaired alignments use the query alone."""

    sequence: str
    unpaired_msas: Sequence[str | Msa] = ()
    paired_msa: str | Msa | None = None
    templates: Mapping[str, np.ndarray] | None = field(default=None, compare=False)
    cyclic: bool = False


def check_copies(chains: Sequence[Any]) -> None:
    first: dict[tuple[str, bool], tuple[int, Any]] = {}
    for number, chain in enumerate(chains, start=1):
        original, expected = first.setdefault((chain.sequence, chain.cyclic), (number, chain))
        if chain != expected:
            raise ValueError(
                f"chains {original} and {number} share a sequence but not their MSAs; AlphaFold2 merges the MSAs of "
                "identical chains row by row, so give every copy the same ones"
            )


def _as_msa(msa: str | Msa) -> Msa:
    return parse_a3m(msa) if isinstance(msa, str) else msa


def _query_msa(sequence: str) -> Msa:
    return Msa([sequence], [[0] * len(sequence)], [""])


def no_template_hits(num_res: int) -> FeatureDict:
    """`HmmsearchHitFeaturizer.get_templates` without hits: one all-zero template."""
    return {
        "template_aatype": np.zeros((1, num_res, len(residue_constants.restypes_with_x_and_gap)), np.float32),
        "template_all_atom_masks": np.zeros((1, num_res, residue_constants.atom_type_num), np.float32),
        "template_all_atom_positions": np.zeros((1, num_res, residue_constants.atom_type_num, 3), np.float32),
        "template_domain_names": np.array([b""], dtype=object),
        "template_sequence": np.array([b""], dtype=object),
        "template_sum_probs": np.array([0], dtype=np.float32),
    }


def _row_species(description: str, sequence: str) -> bytes:
    if not sequence or set(sequence) <= {"-"}:
        return b""
    key = pairing_key(description)
    return b"" if key is None else key.encode()


def _deduplicate(msa: Msa) -> Msa:
    seen: set[str] = set()
    keep = []
    for i, sequence in enumerate(msa.sequences):
        if sequence not in seen:
            seen.add(sequence)
            keep.append(i)
    return Msa(
        [msa.sequences[i] for i in keep],
        [msa.deletion_matrix[i] for i in keep],
        [msa.descriptions[i] for i in keep],
    )


def _all_seq_features(msa: Msa, pairing: Pairing, max_hits: int) -> FeatureDict:
    msa = msa.truncate(max_seqs=max_hits)
    features = make_msa_features([msa])
    if pairing == "rows":
        msa = _deduplicate(msa)
        species = [b""] + [_row_species(d, s) for d, s in zip(msa.descriptions[1:], msa.sequences[1:], strict=True)]
        has_non_gap_hit = any(s and not (set(s) <= {"-"}) for s in msa.sequences[1:])
        if has_non_gap_hit and not any(species[1:]):
            raise ValueError(
                "pairing='rows' needs the MSA server's row keys in the paired alignment's "
                "headers (UniRef100_<acc>_<k>/); pass it through "
                "mufold.msa_server.key_paired_rows, or use pairing='species'"
            )
        features["msa_species_identifiers"] = np.array(species, dtype=np.object_)
    elif pairing == "species":
        # Row 0 is the query and must carry empty species so pair_sequences always pairs row 0.
        if len(features["msa_species_identifiers"]) > 0 and features["msa_species_identifiers"][0] != b"":
            ids = features["msa_species_identifiers"].copy()
            ids[0] = b""
            features["msa_species_identifiers"] = ids
    else:
        raise ValueError(f"unknown pairing {pairing!r}; expected 'species' or 'rows'")
    valid_feats = (*msa_pairing.MSA_FEATURES, "msa_species_identifiers")
    return {f"{k}_all_seq": v for k, v in features.items() if k in valid_feats}


def chain_features(
    chain: ChainInput,
    *,
    description: str,
    paired: bool,
    pairing: Pairing = "species",
    max_paired_hits: int = MAX_UNIPROT_HITS,
) -> FeatureDict:
    num_res = len(chain.sequence)
    msas = [_as_msa(m) for m in chain.unpaired_msas] or [_query_msa(chain.sequence)]
    for msa in msas:
        widths = {len(s) for s in msa.sequences}
        if widths != {num_res}:
            raise ValueError(f"alignment columns {sorted(widths)} do not match the sequence length {num_res}")
    templates = chain.templates if chain.templates is not None else no_template_hits(num_res)
    features = {
        **make_sequence_features(chain.sequence, description, num_res),
        **make_msa_features(msas),
        **templates,
    }
    if paired:
        msa = _query_msa(chain.sequence) if chain.paired_msa is None else _as_msa(chain.paired_msa)
        if {len(s) for s in msa.sequences} != {num_res}:
            raise ValueError("the paired alignment's columns do not match the sequence length")
        features.update(_all_seq_features(msa, pairing, max_paired_hits))
    return features


def chains_from_alignments(sequences: Sequence[str], alignments: Mapping[str, "ChainAlignments"]) -> list[ChainInput]:
    chains = []
    for sequence in sequences:
        found = alignments[sequence]
        unpaired = () if found.unpaired is None else (found.unpaired,)
        chains.append(ChainInput(sequence, unpaired_msas=unpaired, paired_msa=found.paired))
    return chains


def validate_job(
    job: Assembly,
    *,
    multimer: bool,
    model_name: str,
    config: Config,
    colabfold_ptm: bool = False,
) -> None:
    """Validate `job` against AlphaFold2 capabilities and preset constraints before any network/MSA work."""
    CAPABILITIES.validate(job.components, bonds=job.bonds)
    total_chains = sum(entry.copy_count for entry in job.components)
    if not multimer and total_chains != 1:
        raise ValueError(f"{model_name} is a monomer model; fold complexes with a multimer preset")
    if not multimer and any(isinstance(entry, Protein) and entry.templates for entry in job.components):
        if colabfold_ptm:
            raise NotImplementedError("ColabFold ptm templates are not supported")
        if not config.data.common.use_templates:
            raise ValueError(f"{model_name} does not take templates; use model_1 or model_2")


def chains_from_job(job: Assembly) -> tuple[list[ChainInput], Pairing]:
    """Expand a protein-only `mufold.job.Assembly` into AlphaFold2 `ChainInput` s and a pairing mode."""
    CAPABILITIES.validate(job.components, bonds=job.bonds)
    raw_chains: list[ChainInput] = []
    paired_headers: list[str] = []
    for entry in job.components:
        assert isinstance(entry, Protein)
        unpaired = (entry.unpaired_msa,) if entry.unpaired_msa and parse_fasta(entry.unpaired_msa)[0] else ()
        paired: str | None = None
        if entry.paired_msa:
            seqs, headers = parse_fasta(entry.paired_msa)
            if seqs:
                paired = entry.paired_msa
                paired_headers.extend(headers[1:])
        templates = (
            stack_templates(
                [
                    template_features(
                        entry.sequence,
                        tmpl.atoms,
                        tmpl.chain_id,
                        residue_map=tmpl.residue_map,
                        name=tmpl.name or f"t{i}",
                    )
                    for i, tmpl in enumerate(entry.templates)
                ],
                len(entry.sequence),
            )
            if entry.templates
            else None
        )
        chain = ChainInput(
            entry.sequence, unpaired_msas=unpaired, paired_msa=paired, templates=templates, cyclic=entry.cyclic
        )
        raw_chains.extend([chain] * entry.copy_count)

    if not paired_headers:
        return raw_chains, "species"
    if any(species_id(header) for header in paired_headers):
        return raw_chains, "species"
    if any(pairing_key(header) is not None for header in paired_headers):
        return raw_chains, "rows"
    # Attach row keys so row-aligned A3Ms pair across chains.
    from mufold.msa_server import key_paired_rows

    keyed = [
        replace(c, paired_msa=key_paired_rows(c.paired_msa)) if isinstance(c.paired_msa, str) else c for c in raw_chains
    ]
    return keyed, "rows"


# --------------------------------------------------------------------------
# pipeline_multimer.py
# --------------------------------------------------------------------------


def convert_monomer_features(monomer_features: FeatureDict, chain_id: str) -> FeatureDict:
    converted: FeatureDict = {"auth_chain_id": np.asarray(chain_id, dtype=np.object_)}
    unnecessary_leading_dim_feats = {"sequence", "domain_name", "num_alignments", "seq_length"}
    for feature_name, feature in monomer_features.items():
        if feature_name in unnecessary_leading_dim_feats:
            feature = np.asarray(feature[0], dtype=feature.dtype)
        elif feature_name == "aatype":
            feature = np.argmax(feature, axis=-1).astype(np.int32)
        elif feature_name == "template_aatype":
            feature = np.argmax(feature, axis=-1).astype(np.int32)
            new_order_list = residue_constants.MAP_HHBLITS_AATYPE_TO_OUR_AATYPE
            feature = np.take(new_order_list, feature.astype(np.int32), axis=0)
        elif feature_name == "template_all_atom_masks":
            feature_name = "template_all_atom_mask"
        converted[feature_name] = feature
    return converted


def int_id_to_str_id(num: int) -> str:
    if num <= 0:
        raise ValueError(f"Only positive integers allowed, got {num}.")
    num = num - 1
    output = []
    while num >= 0:
        output.append(chr(num % 26 + ord("A")))
        num = num // 26 - 1
    return "".join(output)


def add_assembly_features(
    all_chain_features: MutableMapping[str, FeatureDict],
) -> dict[str, FeatureDict]:
    seq_to_entity_id: dict[tuple[str, bool], int] = {}
    grouped_chains = collections.defaultdict(list)
    for asym_id, chain_features in enumerate(all_chain_features.values(), start=1):
        key = (str(chain_features["sequence"]), bool(np.any(chain_features.get("cyclic_period", 0))))
        if key not in seq_to_entity_id:
            seq_to_entity_id[key] = len(seq_to_entity_id) + 1
        grouped_chains[seq_to_entity_id[key]].append((asym_id, chain_features))

    new_all_chain_features = {}
    for entity_id, group_chain_features in grouped_chains.items():
        for sym_id, (asym_id, chain_features) in enumerate(group_chain_features, start=1):
            new_all_chain_features[f"{int_id_to_str_id(entity_id)}_{sym_id}"] = chain_features
            seq_length = chain_features["seq_length"]
            chain_features["asym_id"] = asym_id * np.ones(seq_length)
            chain_features["sym_id"] = sym_id * np.ones(seq_length)
            chain_features["entity_id"] = entity_id * np.ones(seq_length)
    return new_all_chain_features


def pad_msa(np_example: Mapping[str, np.ndarray], min_num_seq: int) -> FeatureDict:
    """Pad the MSA with empty rows (``msa_mask`` 0) up to `min_num_seq`."""
    np_example = dict(np_example)
    num_seq = np_example["msa"].shape[0]
    if num_seq < min_num_seq:
        for feat in ("msa", "deletion_matrix", "bert_mask", "msa_mask"):
            np_example[feat] = np.pad(np_example[feat], ((0, min_num_seq - num_seq), (0, 0)))
        np_example["cluster_bias_mask"] = np.pad(np_example["cluster_bias_mask"], ((0, min_num_seq - num_seq),))
    return np_example


# --------------------------------------------------------------------------
# feature_processing.py
# --------------------------------------------------------------------------


def _is_homomer_or_monomer(chains: Sequence[FeatureDict]) -> bool:
    """Whether the chains are copies of one entity (``entity_id`` 0 is padding)."""
    num_unique_chains = len(
        np.unique(np.concatenate([np.unique(chain["entity_id"][chain["entity_id"] > 0]) for chain in chains]))
    )
    return num_unique_chains == 1


def pair_and_merge(all_chain_features: MutableMapping[str, FeatureDict]) -> FeatureDict:
    process_unmerged_features(all_chain_features)
    np_chains_list = list(all_chain_features.values())
    pair_msa_sequences = not _is_homomer_or_monomer(np_chains_list)
    if pair_msa_sequences:
        np_chains_list = msa_pairing.create_paired_features(chains=np_chains_list)
        np_chains_list = msa_pairing.deduplicate_unpaired_sequences(np_chains_list)
    np_chains_list = crop_chains(
        np_chains_list,
        msa_crop_size=MSA_CROP_SIZE,
        pair_msa_sequences=pair_msa_sequences,
        max_templates=MAX_TEMPLATES,
    )
    np_example = msa_pairing.merge_chain_features(
        np_chains_list=np_chains_list,
        pair_msa_sequences=pair_msa_sequences,
        max_templates=MAX_TEMPLATES,
    )
    return process_final(np_example)


def crop_chains(
    chains_list: list[FeatureDict],
    msa_crop_size: int,
    pair_msa_sequences: bool,
    max_templates: int,
) -> list[FeatureDict]:
    return [
        _crop_single_chain(
            chain,
            msa_crop_size=msa_crop_size,
            pair_msa_sequences=pair_msa_sequences,
            max_templates=max_templates,
        )
        for chain in chains_list
    ]


def _crop_single_chain(
    chain: FeatureDict, msa_crop_size: int, pair_msa_sequences: bool, max_templates: int
) -> FeatureDict:
    """Crop to `msa_crop_size` rows per chain: at most half paired, the rest unpaired less the paired rows in which this
    chain is not all gaps.
    """
    msa_size = chain["num_alignments"]

    if pair_msa_sequences:
        msa_size_all_seq = chain["num_alignments_all_seq"]
        msa_crop_size_all_seq = np.minimum(msa_size_all_seq, msa_crop_size // 2)
        msa_all_seq = chain["msa_all_seq"][:msa_crop_size_all_seq, :]
        num_non_gapped_pairs = np.sum(np.any(msa_all_seq != msa_pairing.MSA_GAP_IDX, axis=1))
        num_non_gapped_pairs = np.minimum(num_non_gapped_pairs, msa_crop_size_all_seq)
        max_msa_crop_size = np.maximum(msa_crop_size - num_non_gapped_pairs, 0)
        crop_size = np.minimum(msa_size, max_msa_crop_size)
    else:
        crop_size = np.minimum(msa_size, msa_crop_size)

    include_templates = "template_aatype" in chain and max_templates
    if include_templates:
        num_templates = chain["template_aatype"].shape[0]
        templates_crop_size = np.minimum(num_templates, max_templates)

    for k in chain:
        k_split = k.split("_all_seq")[0]
        if k_split in msa_pairing.TEMPLATE_FEATURES:
            chain[k] = chain[k][:templates_crop_size, :]
        elif k_split in msa_pairing.MSA_FEATURES:
            if "_all_seq" in k and pair_msa_sequences:
                chain[k] = chain[k][:msa_crop_size_all_seq, :]
            else:
                chain[k] = chain[k][:crop_size, :]

    chain["num_alignments"] = np.asarray(crop_size, dtype=np.int32)
    if include_templates:
        chain["num_templates"] = np.asarray(templates_crop_size, dtype=np.int32)
    if pair_msa_sequences:
        chain["num_alignments_all_seq"] = np.asarray(msa_crop_size_all_seq, dtype=np.int32)
    return chain


def take_residues(np_example: FeatureDict, rows: np.ndarray) -> FeatureDict:
    by_column = (*msa_pairing.MSA_FEATURES, *msa_pairing.TEMPLATE_FEATURES, "bert_mask")
    return {
        k: v[rows] if k in msa_pairing.SEQ_FEATURES else v[:, rows] if k in by_column else v
        for k, v in np_example.items()
    }


def process_final(np_example: FeatureDict) -> FeatureDict:
    """Remap the MSA to AlphaFold's residue order, add masks, keep the model's features."""
    np_example["msa"] = np.take(residue_constants.MAP_HHBLITS_AATYPE_TO_OUR_AATYPE, np_example["msa"], axis=0).astype(
        np.int32
    )
    seq_mask = (np_example["entity_id"] > 0).astype(np.float32)
    np_example["seq_mask"] = seq_mask
    np_example["msa_mask"] = np.ones_like(np_example["msa"], dtype=np.float32) * seq_mask[None]
    np_example = {k: v for k, v in np_example.items() if k in REQUIRED_FEATURES}
    # Merging moved the copies of a chain next to each other.
    return take_residues(np_example, np.argsort(np_example["asym_id"], kind="stable"))


def process_unmerged_features(all_chain_features: MutableMapping[str, FeatureDict]) -> None:
    """Per-chain features added before merging (in place)."""
    num_chains = len(all_chain_features)
    for chain_features in all_chain_features.values():
        chain_features["deletion_matrix"] = np.asarray(chain_features.pop("deletion_matrix_int"), dtype=np.float32)
        if "deletion_matrix_int_all_seq" in chain_features:
            chain_features["deletion_matrix_all_seq"] = np.asarray(
                chain_features.pop("deletion_matrix_int_all_seq"), dtype=np.float32
            )
        chain_features["deletion_mean"] = np.mean(chain_features["deletion_matrix"], axis=0)
        # A standard-atom mask by residue type, and dummy positions.
        all_atom_mask = residue_constants.STANDARD_ATOM_MASK[chain_features["aatype"]]
        chain_features["all_atom_mask"] = all_atom_mask
        chain_features["all_atom_positions"] = np.zeros([*all_atom_mask.shape, 3])
        chain_features["assembly_num_chains"] = np.asarray(num_chains)
    for chain_features in all_chain_features.values():
        chain_features["entity_mask"] = (chain_features["entity_id"] != 0).astype(np.int32)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def build_features(
    chains: Sequence[ChainInput],
    *,
    pairing: Pairing = "species",
    max_paired_hits: int = MAX_UNIPROT_HITS,
    min_num_seq: int = MIN_NUM_SEQ,
) -> FeatureDict:
    if not chains:
        raise ValueError("at least one chain is required")
    if len(chains) > PDB_MAX_CHAINS:
        raise ValueError(f"Cannot process more chains than the PDB format supports. Got {len(chains)} chains.")
    check_copies(chains)
    any_cyclic = any(c.cyclic for c in chains)
    is_homomer_or_monomer = len({(c.sequence, c.cyclic) for c in chains}) == 1
    all_chain_features: dict[str, FeatureDict] = {}
    sequence_features: dict[tuple[str, bool, int], FeatureDict] = {}
    for chain_id, chain in zip(PDB_CHAIN_IDS, chains, strict=False):
        cache_key = (chain.sequence, chain.cyclic, id(chain.templates))
        if cache_key in sequence_features:
            all_chain_features[chain_id] = copy.deepcopy(sequence_features[cache_key])
            continue
        features = chain_features(
            chain,
            description=f"chain_{chain_id}",
            paired=not is_homomer_or_monomer,
            pairing=pairing,
            max_paired_hits=max_paired_hits,
        )
        features = convert_monomer_features(features, chain_id=chain_id)
        if any_cyclic:
            period = len(chain.sequence) if chain.cyclic else 0
            features["cyclic_period"] = np.full(len(chain.sequence), period, dtype=np.int32)
        all_chain_features[chain_id] = features
        sequence_features[cache_key] = features

    all_chain_features = add_assembly_features(all_chain_features)
    np_example = pair_and_merge(all_chain_features=all_chain_features)
    # Pad the MSA so the model's extra MSA is never empty.
    return pad_msa(np_example, min_num_seq)
