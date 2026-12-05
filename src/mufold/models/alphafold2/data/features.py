import re
import string
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mufold.models.alphafold2.common import residue_constants

__all__ = ["Msa", "make_msa_features", "make_sequence_features", "parse_a3m", "species_id"]

type FeatureDict = dict[str, np.ndarray]


@dataclass(frozen=True)
class Msa:
    sequences: Sequence[str]
    deletion_matrix: Sequence[Sequence[int]]
    descriptions: Sequence[str]

    def __post_init__(self) -> None:
        if not len(self.sequences) == len(self.deletion_matrix) == len(self.descriptions):
            raise ValueError(
                "All fields for an MSA must have the same length. "
                f"Got {len(self.sequences)} sequences, {len(self.deletion_matrix)} rows "
                f"in the deletion matrix and {len(self.descriptions)} descriptions."
            )

    def __len__(self) -> int:
        return len(self.sequences)

    def truncate(self, max_seqs: int) -> "Msa":
        return Msa(
            self.sequences[:max_seqs],
            self.deletion_matrix[:max_seqs],
            self.descriptions[:max_seqs],
        )


def _parse_fasta(text: str) -> tuple[list[str], list[str]]:
    sequences: list[str] = []
    descriptions: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith(">"):
            descriptions.append(line[1:])
            sequences.append("")
        elif line and not line.startswith("#"):
            sequences[-1] += line
    return sequences, descriptions


_DELETIONS = str.maketrans("", "", string.ascii_lowercase)


def parse_a3m(text: str) -> Msa:
    """Aligned sequences, deletion matrix and descriptions."""
    sequences, descriptions = _parse_fasta(text)
    deletion_matrix = []
    for sequence in sequences:
        row, count = [], 0
        for char in sequence:
            if char.islower():
                count += 1
            else:
                row.append(count)
                count = 0
        deletion_matrix.append(row)
    return Msa([s.translate(_DELETIONS) for s in sequences], deletion_matrix, descriptions)


_UNIPROT_PATTERN = re.compile(
    r"""
    ^
    (?:tr|sp)                                   # UniProtKB/TrEMBL or Swiss-Prot
    \|
    (?P<AccessionIdentifier>[A-Za-z0-9]{6,10})  # primary accession
    (?:_\d)?                                    # isoform suffix, ignored
    \|
    (?:[A-Za-z0-9]+)                            # accession again, or mnemonic
    _
    (?P<SpeciesIdentifier>([A-Za-z0-9]){1,5})   # mnemonic species code
    (?:_\d+)?                                   # Small BFD's trailing value
    $
    """,
    re.VERBOSE,
)


def species_id(description: str) -> str:
    """`msa_identifiers.get_identifiers(description).species_id` ('' if none)."""
    words = description.split()
    if not words:
        return ""
    match = _UNIPROT_PATTERN.search(words[0].partition("/")[0].strip())
    return match.group("SpeciesIdentifier") if match else ""


def make_sequence_features(sequence: str, description: str, num_res: int) -> FeatureDict:
    return {
        "aatype": residue_constants.sequence_to_onehot(
            sequence=sequence,
            mapping=residue_constants.restype_order_with_x,
            map_unknown_to_x=True,
        ),
        "between_segment_residues": np.zeros((num_res,), dtype=np.int32),
        "domain_name": np.array([description.encode("utf-8")], dtype=np.object_),
        "residue_index": np.array(range(num_res), dtype=np.int32),
        "seq_length": np.array([num_res] * num_res, dtype=np.int32),
        "sequence": np.array([sequence.encode("utf-8")], dtype=np.object_),
    }


def make_msa_features(msas: Sequence[Msa], *, deduplicate: bool = True) -> FeatureDict:
    if not msas:
        raise ValueError("At least one MSA must be provided.")
    int_msa, deletion_matrix, species_ids = [], [], []
    seen: set[str] = set()
    for index, msa in enumerate(msas):
        if not msa:
            raise ValueError(f"MSA {index} must contain at least one sequence.")
        for sequence, deletions, description in zip(msa.sequences, msa.deletion_matrix, msa.descriptions, strict=True):
            if deduplicate:
                if sequence in seen:
                    continue
                seen.add(sequence)
            int_msa.append([residue_constants.HHBLITS_AA_TO_ID[res] for res in sequence])
            deletion_matrix.append(deletions)
            species_ids.append(species_id(description).encode("utf-8"))
    num_res = len(msas[0].sequences[0])
    return {
        "deletion_matrix_int": np.array(deletion_matrix, dtype=np.int32),
        "msa": np.array(int_msa, dtype=np.int32),
        "num_alignments": np.array([len(int_msa)] * num_res, dtype=np.int32),
        "msa_species_identifiers": np.array(species_ids, dtype=np.object_),
    }
