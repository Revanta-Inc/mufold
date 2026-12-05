from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.config import Config
from mufold.models.alphafold2.data import msa_pairing
from mufold.models.alphafold2.data.features import make_msa_features, make_sequence_features, parse_a3m
from mufold.models.alphafold2.data.monomer import process_features
from mufold.models.alphafold2.data.multimer import (
    MAX_TEMPLATES,
    MSA_CROP_SIZE,
    PDB_CHAIN_IDS,
    _is_homomer_or_monomer,
    add_assembly_features,
    convert_monomer_features,
    crop_chains,
    pad_msa,
    process_final,
    process_unmerged_features,
)

__all__ = [
    "ColabFoldChain",
    "mock_template",
    "monomer_features",
    "process_multimer_features",
    "unserialize_a3m",
]

type FeatureDict = dict[str, np.ndarray]


@dataclass(frozen=True)
class ColabFoldChain:
    sequence: str
    unpaired: str | None = None
    paired: str | None = None
    templates: Mapping[str, np.ndarray] | None = field(default=None, compare=False)
    cyclic: bool = False


def mock_template(sequence: str, num_temp: int = 1) -> FeatureDict:
    n = len(sequence)
    aatype = residue_constants.sequence_to_onehot("A" * n, residue_constants.HHBLITS_AA_TO_ID)
    return {
        "template_all_atom_positions": np.zeros((num_temp, n, residue_constants.atom_type_num, 3)),
        "template_all_atom_masks": np.zeros((num_temp, n, residue_constants.atom_type_num)),
        "template_sequence": np.array([b"none"] * num_temp, dtype=object),
        "template_aatype": np.tile(np.array(aatype)[None], [num_temp, 1, 1]),
        "template_confidence_scores": np.tile(np.full(n, 1.0)[None], [num_temp, 1]),
        "template_domain_names": np.array([b"none"] * num_temp, dtype=object),
        "template_release_date": np.array([b"none"] * num_temp, dtype=object),
        "template_sum_probs": np.zeros([num_temp], dtype=np.float32),
    }


def _query_a3m(sequence: str, index: int) -> str:
    """ColabFold's stand-in alignment for a missing one: ``>{101 + i}`` and the query."""
    return f">{101 + index}\n{sequence}"


def _monomer_raw(sequence: str, a3m: str, templates: Mapping[str, np.ndarray] | None) -> FeatureDict:
    return {
        **make_sequence_features(sequence, "none", len(sequence)),
        **make_msa_features([parse_a3m(a3m)], deduplicate=False),
        **(templates if templates is not None else mock_template(sequence)),
    }


def monomer_features(
    sequence: str,
    a3m: str | None,
    config: Config,
    *,
    random_seed: int,
    templates: Mapping[str, np.ndarray] | None = None,
    cyclic: bool = False,
) -> tuple[FeatureDict, FeatureDict]:
    raw = _monomer_raw(sequence, a3m if a3m is not None else _query_a3m(sequence, 0), templates)
    raw["asym_id"] = np.zeros(len(sequence), dtype=int)
    batch = process_features(raw, config, random_seed=random_seed, pad=True, emulate="colabfold")
    passes = batch["aatype"].shape[0]
    batch["asym_id"] = np.tile(raw["asym_id"], passes).reshape(passes, -1)
    if cyclic:
        batch["cyclic_period"] = np.full((passes, len(sequence)), len(sequence), dtype=np.int32)
    return raw, batch


def process_multimer_features(chains: Sequence[ColabFoldChain], *, min_num_seq: int = 512) -> FeatureDict:
    unique: dict[tuple[str, bool], ColabFoldChain] = {}
    for chain in chains:
        unique.setdefault((chain.sequence, chain.cyclic), chain)
    per_sequence: dict[tuple[str, bool], FeatureDict] = {}
    for index, (key, chain) in enumerate(unique.items()):
        sequence = chain.sequence
        unpaired = chain.unpaired if chain.unpaired is not None else _query_a3m(sequence, index)
        features = _monomer_raw(sequence, unpaired, chain.templates)
        paired = chain.paired if chain.paired is not None else _query_a3m(sequence, index)
        all_seq = make_msa_features([parse_a3m(paired)], deduplicate=False)
        features.update({f"{k}_all_seq": v for k, v in all_seq.items()})
        per_sequence[key] = features

    any_cyclic = any(c.cyclic for c in chains)
    all_chain_features: dict[str, FeatureDict] = {}
    for i, chain in enumerate(chains):
        converted = convert_monomer_features(per_sequence[(chain.sequence, chain.cyclic)], PDB_CHAIN_IDS[i])
        if any_cyclic:
            period = len(chain.sequence) if chain.cyclic else 0
            converted["cyclic_period"] = np.full(len(chain.sequence), period, dtype=np.int32)
        all_chain_features[PDB_CHAIN_IDS[i]] = converted
    all_chain_features = add_assembly_features(all_chain_features)
    process_unmerged_features(all_chain_features)
    np_chains_list = list(all_chain_features.values())
    pair_msa_sequences = not _is_homomer_or_monomer(np_chains_list)
    chain_keys = np_chains_list[0].keys()
    updated_chains = []
    for chain in np_chains_list:
        new_chain = {k: v for k, v in chain.items() if "_all_seq" not in k}
        for feature_name in chain_keys:
            if feature_name.endswith("_all_seq"):
                new_chain[feature_name] = msa_pairing.pad_features(chain[feature_name], feature_name)
        new_chain["num_alignments_all_seq"] = np.asarray(len(chain["msa_all_seq"]))
        updated_chains.append(new_chain)
    np_chains_list = crop_chains(
        updated_chains,
        msa_crop_size=MSA_CROP_SIZE,
        pair_msa_sequences=pair_msa_sequences,
        max_templates=MAX_TEMPLATES,
    )
    common = set(np_chains_list[0]).intersection(*np_chains_list)
    np_chains_list = [{k: v for k, v in chain.items() if k in common} for chain in np_chains_list]
    np_example = msa_pairing.merge_chain_features(
        np_chains_list=np_chains_list,
        pair_msa_sequences=pair_msa_sequences,
        max_templates=MAX_TEMPLATES,
    )
    np_example = pad_msa(process_final(np_example), min_num_seq=min_num_seq)
    np_example["asym_id"] = np_example["asym_id"] - np_example["asym_id"][..., 0]
    return np_example


def _normalize_a3m(lines: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    if lines and lines[0].startswith("#"):
        out.append(lines[0].rstrip("\n"))
        i = 1
    header, chunks = None, []
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                out += [header, "".join(chunks)]
            header, chunks = line, []
        else:
            chunks.append("".join(line.split()))
    if header is not None:
        out += [header, "".join(chunks)]
    return out


def unserialize_a3m(
    text: str, query_sequence: str | None = None
) -> tuple[list[str], list[int], list[str], list[str] | None]:
    """ColabFold's (multi-chain) A3M -> per-chain alignments."""
    lines = _normalize_a3m(text.replace("\x00", "").splitlines())
    if not lines[0].startswith("#") or len(lines[0][1:].split("\t")) != 2:
        if query_sequence is None:
            raise ValueError("a single-chain A3M needs its query_sequence")
        return [query_sequence], [1], ["\n".join(lines)], None
    if len(lines) < 3:
        raise ValueError("Unknown file format a3m")
    lengths_field, cards_field = lines[0][1:].split("\t")
    lengths = [int(x) for x in lengths_field.split(",")]
    cardinality = [int(x) for x in cards_field.split(",")]
    num_chains = len(lengths)
    homooligomer = num_chains == 1 and cardinality[0] > 1
    single = num_chains == 1 and cardinality[0] == 1
    sequences, start = [], 0
    for length in lengths:
        sequences.append(lines[2][start : start + max(length, 0)])
        start += max(length, 0)

    def split_by_alignment(row: str) -> tuple[list[str], list[bool]]:
        segments, has_aa = [""] * num_chains, [False] * num_chains
        chain, count, begin, residues = 0, 0, 0, False
        for i, char in enumerate(row):
            if chain >= num_chains:
                break
            if not ("a" <= char <= "z"):
                if char != "-" and "A" <= char <= "Z":
                    residues = True
                count += 1
                if count == lengths[chain]:
                    segments[chain], has_aa[chain] = row[begin : i + 1], residues
                    chain, count, begin, residues = chain + 1, 0, i + 1, False
        return segments, has_aa

    paired_chunks: list[list[str]] = [[] for _ in range(num_chains)]
    unpaired_chunks: list[list[str]] = [[] for _ in range(num_chains)]
    seen: set[tuple[str, str]] = set()
    for i in range(1, len(lines) - 1, 2):
        header, row = lines[i], lines[i + 1]
        if (header, row) in seen:
            continue
        seen.add((header, row))
        segments, has_aa = split_by_alignment(row)
        if not single and not homooligomer and sum(has_aa) > 1:
            fields = header.replace(">", "").split("\t")
            for j, segment in enumerate(segments):
                label = fields[j] if j < len(fields) else (fields[-1] if fields else "")
                paired_chunks[j] += [">", label, "\n", segment, "\n"]
        else:
            for j, segment in enumerate(segments):
                if has_aa[j]:
                    unpaired_chunks[j] += [header, "\n", segment, "\n"]
    if homooligomer:
        paired = [f">{101 + k}\n{sequences[0]}\n" for k in range(max(cardinality[0], 0))]
    elif single:
        paired = None
    else:
        paired = ["".join(chunk) for chunk in paired_chunks]
    return sequences, cardinality, ["".join(chunk) for chunk in unpaired_chunks], paired
