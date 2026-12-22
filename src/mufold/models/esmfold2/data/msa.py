import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from mufold.job import Assembly, Protein
from mufold.models.esmfold2.data.constants import (
    MSA_GAP_TOKEN_ID,
    PROTEIN_3TO1,
    PROTEIN_RESIDUE_TO_RES_TYPE,
    PROTEIN_UNK_RES_TYPE,
)
from mufold.models.esmfold2.data.structure import Chain
from mufold.msa import pairing_key, parse_fasta

__all__ = [
    "MAX_PAIRED_ROWS",
    "MAX_ROWS",
    "Alignment",
    "alignment_from_a3m",
    "alignment_from_records",
    "chain_alignments",
    "construct_paired_msa",
    "entry_alignment",
    "msa_features",
]

MAX_PAIRED_ROWS = 8192
"""Includes the query row."""
MAX_ROWS = 16384

_KEY = re.compile(r"key=(-?\d+)")


def _letter_table() -> np.ndarray:
    """``protein_letter_to_res_type`` as an ASCII table: the 20 amino acids, gap 1, every other character 22."""
    table = np.full(128, PROTEIN_UNK_RES_TYPE, np.int64)
    for three, one in PROTEIN_3TO1.items():
        table[ord(one)] = PROTEIN_RESIDUE_TO_RES_TYPE[three]
    table[ord("-")] = MSA_GAP_TOKEN_ID
    return table


_LETTER_TO_RES_TYPE = _letter_table()


@dataclass(frozen=True, slots=True)
class Alignment:
    res_type: np.ndarray
    deletions: np.ndarray
    taxonomy: np.ndarray

    @property
    def depth(self) -> int:
        return self.res_type.shape[0]

    @property
    def width(self) -> int:
        return self.res_type.shape[1]

    def columns(self, start: int, end: int) -> "Alignment":
        return Alignment(self.res_type[:, start:end], self.deletions[:, start:end], self.taxonomy)


def _taxonomy(header: str) -> int:
    match = _KEY.search(header) if header else None
    return int(match.group(1)) if match else -1


def alignment_from_records(headers: Sequence[str], sequences: Sequence[str]) -> Alignment:
    if not sequences:
        return Alignment(np.zeros((0, 0), np.int64), np.zeros((0, 0), np.float32), np.zeros(0, np.int64))
    rows, counts = [], []
    for sequence in sequences:
        try:
            codes = np.frombuffer(sequence.encode("ascii"), np.uint8)
        except UnicodeEncodeError:
            raise ValueError("alignment sequences must be ASCII") from None
        insertion = ((codes >= ord("a")) & (codes <= ord("z"))) | (codes == ord("."))
        match = ~insertion
        rows.append(_LETTER_TO_RES_TYPE[codes[match]])
        counts.append(np.diff(np.cumsum(insertion)[match], prepend=0))
        if len(rows[-1]) != len(rows[0]):
            raise ValueError(f"A3M match-column count mismatch. Expected: {len(rows[0])}, Received: {len(rows[-1])}")
    return Alignment(
        np.stack(rows),
        np.stack(counts).astype(np.float32),
        np.array([_taxonomy(h) for h in headers], np.int64),
    )


def alignment_from_a3m(text: str) -> Alignment:
    """An A3M (or FASTA) text as an :class:`Alignment`; ``""`` (no records) is the empty alignment."""
    sequences, headers = parse_fasta(text)
    return alignment_from_records(headers, sequences)


_SPECIES_KEY_BASE = 10**12
_ROW_KEY_BASE = 2 * 10**12
_MAX_DIRECT_KEY = _SPECIES_KEY_BASE - 1


def _keyed_paired_headers(headers: Sequence[str], species_ids: dict[str, int]) -> list[str]:
    """Make cross-chain pairing keys explicit as ``key=<N>`` tokens on paired rows."""
    has_explicit = any(_KEY.search(header) or pairing_key(header) is not None for header in headers)
    if not has_explicit:
        return [f"{header} key={_ROW_KEY_BASE + row}" for row, header in enumerate(headers, start=1)]
    out: list[str] = []
    for header in headers:
        if _KEY.search(header):
            out.append(header)
            continue
        token = pairing_key(header)
        if token is None:
            out.append(header)
        elif token.isdigit() and int(token) <= _MAX_DIRECT_KEY:
            out.append(f"{header} key={int(token)}")
        else:
            key = species_ids.setdefault(token, _SPECIES_KEY_BASE + len(species_ids))
            out.append(f"{header} key={key}")
    return out


def entry_alignment(entry: Protein, *, species_ids: dict[str, int] | None = None) -> Alignment | None:
    if not entry.has_msa():
        return None
    unpaired_sequences, unpaired_headers = parse_fasta(entry.unpaired_msa or "")
    paired_sequences, paired_headers = parse_fasta(entry.paired_msa or "")
    head = (unpaired_headers, unpaired_sequences) if unpaired_sequences else (paired_headers, paired_sequences)
    species_map = {} if species_ids is None else species_ids
    paired = [
        (hdr, seq)
        for hdr, seq in zip(_keyed_paired_headers(paired_headers[1:], species_map), paired_sequences[1:], strict=True)
        if not (set(seq) <= {"-"})
    ]
    headers = [*head[0][:1], *(hdr for hdr, _ in paired), *unpaired_headers[1:]]
    sequences = [*head[1][:1], *(seq for _, seq in paired), *unpaired_sequences[1:]]
    return alignment_from_records(headers, sequences)


def chain_alignments(job: Assembly, chains: Sequence[Chain]) -> list[Alignment | None]:
    """One alignment per chain, or None for a chain that has none (anything but a protein)."""
    entries: dict[int, Alignment | None] = {}
    species_ids: dict[str, int] = {}
    out: list[Alignment | None] = []
    for chain in chains:
        if chain.mol_type != "protein":
            out.append(None)
            continue
        entry = job.components[chain.entry_index]
        assert isinstance(entry, Protein)
        if chain.entry_index not in entries:
            entries[chain.entry_index] = entry_alignment(entry, species_ids=species_ids)
        alignment = entries[chain.entry_index]
        letters = entry.sequence
        if chain.span is not None:
            start, end = chain.span
            letters = letters[start:end]
            if alignment is not None:
                _check_width(alignment, len(entry.sequence), chain)
                alignment = alignment.columns(start, end)
                if alignment.depth == 0:
                    alignment = None
        elif alignment is not None:
            _check_width(alignment, len(chain.residues), chain)
        out.append(alignment if alignment is not None else alignment_from_records([""], [letters]))
    return out


def _check_width(alignment: Alignment, n_residues: int, chain: Chain) -> None:
    if alignment.depth and alignment.width != n_residues:
        raise ValueError(
            f"the alignment of chain {chain.chain_id!r} has {alignment.width} columns but its sequence has "
            f"{n_residues} residues (an alignment must cover the whole sequence, chain-break separators included)"
        )


def construct_paired_msa(
    alignments: Sequence[Alignment | None],
    query_res_types: Sequence[np.ndarray],
    asym_id: np.ndarray,
    residue_index: np.ndarray,
    *,
    max_pairs: int = MAX_PAIRED_ROWS,
    max_total: int = MAX_ROWS,
    max_seqs: int = MAX_ROWS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paired rows share a taxon key across chains. Missing chain segments are filled with gaps."""
    n_chains = len(alignments)
    res_types: list[np.ndarray] = []
    deletions: list[np.ndarray] = []
    taxonomies: list[list[int]] = []
    for chain, alignment in enumerate(alignments):
        if alignment is None or alignment.depth == 0:
            query = np.asarray(query_res_types[chain], np.int64)
            res_types.append(query[None, :])
            deletions.append(np.zeros((1, len(query)), np.float32))
            taxonomies.append([-1])
        else:
            res_types.append(alignment.res_type)
            deletions.append(alignment.deletions)
            taxonomies.append(alignment.taxonomy.tolist())

    # Group rows by taxon, skipping each query row and unkeyed rows.
    groups: dict[int, list[tuple[int, int]]] = {}
    for chain in range(n_chains):
        for row, taxon in enumerate(taxonomies[chain]):
            if row != 0 and taxon != -1:
                groups.setdefault(taxon, []).append((chain, row))
    groups = {taxon: rows for taxon, rows in groups.items() if len(rows) > 1}
    ranked = sorted(groups.values(), key=lambda rows: len({chain for chain, _ in rows}), reverse=True)

    visited = {row for rows in groups.values() for row in rows}
    available: list[list[int]] = [
        [row for row in range(1, len(taxonomies[chain])) if (chain, row) not in visited] for chain in range(n_chains)
    ]
    next_free = [0] * n_chains

    def take(chain: int) -> int:
        if next_free[chain] < len(available[chain]):
            next_free[chain] += 1
            return available[chain][next_free[chain] - 1]
        return -1

    pairing: list[list[int]] = [[0] * n_chains]
    for rows in ranked:
        per_chain: dict[int, list[int]] = {}
        for chain, row in rows:
            per_chain.setdefault(chain, []).append(row)
        for i in range(max(len(v) for v in per_chain.values())):
            pairing.append(
                [per_chain[c][i % len(per_chain[c])] if c in per_chain else take(c) for c in range(n_chains)]
            )
            if len(pairing) >= max_pairs:
                break
        if len(pairing) >= max_pairs:
            break

    left = max((len(a) - n for a, n in zip(available, next_free, strict=True)), default=0)
    for _ in range(min(max_total - len(pairing), left)):
        pairing.append([take(c) for c in range(n_chains)])
        if len(pairing) >= max_total:
            break

    rows_of = np.array(pairing[:max_seqs], np.int64).reshape(-1, n_chains)
    n_rows, n_tokens = rows_of.shape[0], len(asym_id)
    msa = np.full((n_rows, n_tokens), MSA_GAP_TOKEN_ID, np.int64)
    counts = np.zeros((n_rows, n_tokens), np.float32)
    filled = np.zeros((n_rows, n_tokens), bool)
    for chain in range(n_chains):
        tokens = np.flatnonzero(asym_id == chain)
        if tokens.size == 0:
            continue
        columns = np.minimum(residue_index[tokens], res_types[chain].shape[1] - 1)
        valid = np.flatnonzero(rows_of[:, chain] >= 0)
        picked = rows_of[valid, chain]
        msa[np.ix_(valid, tokens)] = res_types[chain][picked[:, None], columns[None, :]]
        counts[np.ix_(valid, tokens)] = deletions[chain][picked[:, None], columns[None, :]]
        filled[np.ix_(rows_of[:, chain] < 0, tokens)] = True
    return msa, counts, filled


def msa_features(
    job: Assembly, chains: Sequence[Chain], features: Mapping[str, np.ndarray], *, max_seqs: int = MAX_ROWS
) -> dict[str, np.ndarray]:
    asym_id, residue_index, res_type = (features[k] for k in ("asym_id", "residue_index", "res_type"))
    alignments = chain_alignments(job, chains)
    msa, counts, filled = construct_paired_msa(
        alignments,
        [res_type[asym_id == i] for i in range(len(chains))],
        asym_id,
        residue_index,
        max_seqs=max_seqs,
    )
    # Chains without an alignment (everything but proteins) show their res_type in the query row; below it they are
    # gaps already, since `construct_paired_msa` fills a chain with no rows with the gap token.
    unaligned = np.array([a is None for a in alignments], bool)[asym_id]
    msa[0, unaligned] = res_type[unaligned]
    # Mask rows absent from a chain’s alignment.
    protein = np.array([chain.mol_type == "protein" for chain in chains], bool)[asym_id]
    mask = ~(filled & protein)

    # Accumulate the deletion mean in float64.
    value = (np.float32(np.pi / 2) * np.arctan(counts / np.float32(3))).astype(np.float32)
    kept = np.where(mask, value, np.float32(0)).sum(axis=0, dtype=np.float64)
    return {
        "msa": msa,
        "deletion_value": value,
        "has_deletion": counts > 0,
        "deletion_mean": (kept / np.maximum(mask.sum(axis=0), 1)).astype(np.float32),
        "msa_attention_mask": mask,
    }
