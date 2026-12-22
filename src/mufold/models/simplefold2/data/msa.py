import string
from collections.abc import Mapping
from typing import Any

import numpy as np

from mufold.models.simplefold2.model.e1 import E1Tokenizer
from mufold.msa import parse_fasta

__all__ = [
    "MAX_MSA_ROWS",
    "build_msa_context",
    "parse_a3m_text",
    "sample_and_filter_msa",
    "sample_msa_inputs",
]

MAX_MSA_ROWS = 10_000
_A3M_INSERTIONS = str.maketrans("", "", string.ascii_lowercase + ".")


def parse_a3m_text(text: str, *, max_rows: int = MAX_MSA_ROWS) -> np.ndarray:
    """Parse A3M text into a ``(N, L)`` ``|S1`` array (query first, insertions stripped)."""
    seqs, _ = parse_fasta(text)
    rows = [s.strip().translate(_A3M_INSERTIONS) for s in seqs[:max_rows] if s.strip()]
    if not rows:
        return np.zeros((0, 0), dtype="|S1")
    width = len(rows[0])
    for idx, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(f"MSA row {idx + 1} has {len(row)} columns, expected {width}")
    return np.frombuffer("".join(rows).encode("ascii"), dtype="|S1").reshape(len(rows), width).copy()


def sample_and_filter_msa(
    msa: np.ndarray,
    rng: np.random.Generator,
    *,
    n_msa: int = 8,
    max_tokens: int = 1_000_000,
    max_msa_seqlen: int = 8192,
) -> np.ndarray:
    """Sample up to ``n_msa`` non-query alignment rows, filtering by ungapped length and context budget."""
    if msa.shape[0] <= 1 or n_msa <= 0:
        return msa[:0]
    seq_len = msa.shape[1]
    align_view = msa[1:][(msa[1:] != b"-").any(axis=1)]
    pick = np.sort(rng.choice(align_view.shape[0], min(n_msa, align_view.shape[0]), replace=False))
    candidates = align_view[pick]
    lengths = seq_len - (candidates.view(np.uint8) == ord("-")).sum(axis=-1)
    keep = lengths <= max_msa_seqlen
    candidates, lengths = candidates[keep], lengths[keep]
    if candidates.shape[0]:
        take = int(np.searchsorted(np.cumsum(lengths), max_tokens - seq_len))
        candidates = candidates[:take]
    return candidates


def build_msa_context(msa_array: np.ndarray, rng: np.random.Generator, *, sep_token: str = ",") -> str:
    """Join sampled MSA rows (shuffled by ``rng``, gaps stripped) into ``'ROW1,ROW2,...,'``."""
    n_rows = msa_array.shape[0]
    if n_rows == 0:
        return ""
    arr = msa_array if msa_array.dtype == np.dtype("|S1") else msa_array.astype("|S1")
    sampled = arr[np.argsort(rng.standard_normal(n_rows))]
    with_sep = np.concatenate((sampled, np.full((n_rows, 1), sep_token.encode(), dtype="|S1")), axis=-1)
    return bytearray(with_sep[with_sep != b"-"]).decode("ascii")


def sample_msa_inputs(
    *,
    full_seqs: Mapping[str, str],
    seq_scatter_idxs: Mapping[str, np.ndarray],
    chain_msas: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    n_msa: int = 8,
    max_msa_seqlen: int = 8192,
    max_context_tokens: int = 1_000_000,
    e1_max_query_len: int = 8192,
    tokenizer: E1Tokenizer | None = None,
) -> dict[str, Any]:
    """Per-sample E1 MSA context sampling and tokenization."""
    msa_contexts: dict[str, str] = {}
    for cid in sorted(chain_msas):
        if chain_msas[cid].shape[0]:
            sampled = sample_and_filter_msa(
                chain_msas[cid], rng, n_msa=n_msa, max_tokens=max_context_tokens, max_msa_seqlen=max_msa_seqlen
            )
            if sampled.shape[0]:
                msa_contexts[cid] = build_msa_context(sampled, rng)

    tok = tokenizer or E1Tokenizer(max_num_positions_within_seq=e1_max_query_len)
    all_sequences: list[str] = []
    kept_chains: list[str] = []
    for cid in full_seqs:
        if cid not in seq_scatter_idxs or len(full_seqs[cid]) > e1_max_query_len:
            continue
        try:
            if len(tok.prepare_multiseq(full_seqs[cid])["input_ids"]) > e1_max_query_len:
                continue
        except ValueError:
            continue
        all_sequences.append(msa_contexts.get(cid, "") + full_seqs[cid])
        kept_chains.append(cid)

    if not all_sequences:
        return {"msa_contexts": msa_contexts, "e1_batch": {}, "e1_chains": [], "e1_query_mask": []}
    e1_batch, e1_query_mask = tok.prepare_batch(all_sequences)
    return {
        "msa_contexts": msa_contexts,
        "e1_batch": e1_batch,
        "e1_chains": kept_chains,
        "e1_query_mask": e1_query_mask,
    }
