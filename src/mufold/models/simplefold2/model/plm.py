from collections.abc import Mapping, Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from mufold.models.esmc.model import EsmcModel, EsmcOutput
from mufold.models.esmc.tokenizer import EsmcTokenizer
from mufold.models.simplefold2.model.e1 import E1Model
from mufold.nn.precision import Precision

__all__ = [
    "DEFAULT_MAX_FULL_SEQ_LEN",
    "DEFAULT_MAX_TOTAL_FULL_SEQ_LEN",
    "LINKER_SIZE",
    "e1_hidden_states",
    "esmc_hidden_states",
    "plan_esmc_full_seq_rows",
]

DEFAULT_MAX_FULL_SEQ_LEN = 2046
DEFAULT_MAX_TOTAL_FULL_SEQ_LEN = 4096
LINKER_SIZE = 25


def plan_esmc_full_seq_rows(
    full_seqs: Mapping[str, str],
    gather_idxs: Mapping[str, np.ndarray],
    chains: Sequence[str],
    *,
    max_chain_len: int = DEFAULT_MAX_FULL_SEQ_LEN,
    max_total_len: int | None = DEFAULT_MAX_TOTAL_FULL_SEQ_LEN,
    dedup: bool = True,
    extent_ceiling_mult: int = 2,
) -> tuple[list[str], dict[str, tuple[int, np.ndarray]]]:
    """Plan independent per-chain ESMC rows with deduplication and length budgeting."""
    groups: list[dict[str, Any]] = []
    by_key: dict[str, dict[str, Any]] = {}
    for cid in chains:
        seq = full_seqs.get(cid)
        g = np.asarray(gather_idxs[cid], dtype=np.int64).reshape(-1) if cid in gather_idxs else np.empty(0, np.int64)
        if not seq or g.size == 0:
            continue
        key = seq if dedup else cid
        if (grp := by_key.get(key)) is None:
            grp = {"seq": seq, "members": [cid], "union": np.unique(g)}
            by_key[key] = grp
            groups.append(grp)
        else:
            grp["members"].append(cid)
            grp["union"] = np.union1d(grp["union"], g)
    if not groups:
        return [], {}

    allow = int(max_chain_len)
    if max_total_len is not None:
        allow = min(allow, max(1, int(max_total_len) // len(groups) - 2))

    rows: list[str] = []
    placement: dict[str, tuple[int, np.ndarray]] = {}
    for b, grp in enumerate(groups):
        seq, union = grp["seq"], grp["union"]
        lo, hi = int(union[0]), int(union[-1])
        span = hi - lo + 1
        if span <= allow:
            width = min(len(seq), max(span, allow))
            start = max(0, min(lo - (width - span) // 2, len(seq) - width))
            rows.append(seq[start : start + width])
            for cid in grp["members"]:
                placement[cid] = (b, np.asarray(gather_idxs[cid], dtype=np.int64).reshape(-1) - start)
        else:
            keep = union.tolist()
            rows.append("".join(seq[j] for j in keep))
            rank = {int(j): k for k, j in enumerate(keep)}
            for cid in grp["members"]:
                g = np.asarray(gather_idxs[cid], dtype=np.int64).reshape(-1)
                placement[cid] = (b, np.fromiter((rank[int(j)] for j in g.tolist()), dtype=np.int64, count=g.size))

    if (
        max_total_len is not None
        and extent_ceiling_mult
        and len(rows) * (max(len(r) for r in rows) + 2) > int(extent_ceiling_mult) * int(max_total_len)
    ):
        return [], {}
    return rows, placement


def _esmc_81_layers(
    esmc: EsmcModel, rows: Sequence[str], *, precision: Precision | None = None
) -> Float[Array, "n_layers b s d"]:
    """Recombine ``EsmcModel`` into SimpleFold2's 81-layer stack ``[block_0..block_79, norm(block_79)]``."""
    tokenizer = EsmcTokenizer()
    ids = jnp.asarray(
        tokenizer(list(rows), padding=True, add_special_tokens=True, return_tensors="np")["input_ids"], jnp.int32
    )
    seq_id = jnp.where(ids != tokenizer.pad_token_id, 0, -1)
    out = esmc(input_ids=ids, sequence_id=seq_id, output_hidden_states=True, precision=precision)
    assert isinstance(out, EsmcOutput)
    assert out.hidden_states is not None
    assert out.last_hidden_state_prenorm is not None
    return jnp.concatenate(
        [out.hidden_states[1:-1], out.last_hidden_state_prenorm[None], out.last_hidden_state[None]], axis=0
    )


def esmc_hidden_states(
    esmc: EsmcModel,
    *,
    n_tokens: int,
    is_protein: np.ndarray,
    full_seqs: Mapping[str, str],
    seq_gather_idxs: Mapping[str, np.ndarray],
    seq_scatter_idxs: Mapping[str, np.ndarray],
    prot_seq: str,
    full_seq_mode: bool = True,
    max_chain_len: int = DEFAULT_MAX_FULL_SEQ_LEN,
    max_total_len: int = DEFAULT_MAX_TOTAL_FULL_SEQ_LEN,
    precision: Precision | None = None,
) -> np.ndarray:
    """Compute raw per-layer ESMC states ``(1, T, 81, D)`` matching SimpleFold2's ``ESMCEmbedder``."""
    n_layers, d_model = esmc.config.num_hidden_layers + 1, esmc.config.hidden_size
    is_prot = np.asarray(is_protein, dtype=bool).reshape(-1)
    if not is_prot.any():
        return np.zeros((1, n_tokens, n_layers, d_model), dtype=np.float32)

    if full_seq_mode:
        chains, scatter = [], {}
        for cid, seq in full_seqs.items():
            if not seq or cid not in seq_gather_idxs or cid not in seq_scatter_idxs:
                continue
            g = np.asarray(seq_gather_idxs[cid], dtype=np.int64).reshape(-1)
            s = np.asarray(seq_scatter_idxs[cid], dtype=np.int64).reshape(-1)
            if (
                g.size > 0
                and g.size == s.size
                and g.min() >= 0
                and g.max() < len(seq)
                and s.min() >= 0
                and s.max() < n_tokens
                and bool(is_prot[s].any())
            ):
                chains.append(cid)
                scatter[cid] = s

        rows, placement = plan_esmc_full_seq_rows(
            full_seqs, seq_gather_idxs, chains, max_chain_len=max_chain_len, max_total_len=max_total_len
        )
        if rows:
            layers = np.asarray(_esmc_81_layers(esmc, rows, precision=precision))
            out = np.zeros((1, n_tokens, layers.shape[0], layers.shape[-1]), dtype=layers.dtype)
            for cid in chains:
                b, p = placement[cid]
                pos = p + 1
                if pos.size and int(pos.min()) >= 1 and int(pos.max()) < layers.shape[2]:
                    out[0, scatter[cid]] = np.transpose(layers[:, b, pos, :], (1, 0, 2))
            return out

    joined = prot_seq.replace(":", ":" * LINKER_SIZE)
    mask = np.array([c != ":" for c in joined], dtype=bool)
    layers = np.asarray(_esmc_81_layers(esmc, [joined.replace(":", "G")], precision=precision))
    emb = np.transpose(layers[:, 0, 1:-1, :], (1, 0, 2))[None][:, mask]
    emb[:, ~is_prot] = 0
    return emb


def e1_hidden_states(
    e1: E1Model,
    *,
    n_tokens: int,
    e1_batch: Mapping[str, np.ndarray],
    e1_chains: Sequence[str],
    e1_query_mask: Sequence[np.ndarray],
    seq_gather_idxs: Mapping[str, np.ndarray],
    seq_scatter_idxs: Mapping[str, np.ndarray],
    precision: Precision | None = None,
) -> np.ndarray:
    """Compute raw per-layer E1 states ``(1, T, 31, D)`` matching SimpleFold2's ``E1MSAEmbedder``."""
    if not e1_batch or not e1_chains:
        return np.zeros((1, n_tokens, e1.config.num_hidden_layers + 1, e1.config.hidden_size), dtype=np.float32)

    positions = [np.flatnonzero(np.asarray(m, dtype=bool)) for m in e1_query_mask]
    gather = np.zeros((len(positions), max(len(p) for p in positions)), dtype=np.int32)
    for b, p in enumerate(positions):
        gather[b, : len(p)] = p

    states = np.asarray(
        e1(
            jnp.asarray(e1_batch["input_ids"], jnp.int32),
            jnp.asarray(e1_batch["within_seq_position_ids"], jnp.int32),
            jnp.asarray(e1_batch["global_position_ids"], jnp.int32),
            jnp.asarray(e1_batch["sequence_ids"], jnp.int32),
            gather=jnp.asarray(gather, jnp.int32),
            precision=precision,
        )
    )
    out = np.zeros((1, n_tokens, states.shape[0], states.shape[-1]), dtype=states.dtype)
    for b, cid in enumerate(e1_chains):
        g = np.asarray(seq_gather_idxs[cid], dtype=np.int64)
        s = np.asarray(seq_scatter_idxs[cid], dtype=np.int64)
        q_len = len(positions[b])
        if (
            g.size
            and s.size
            and int(g.min()) >= 0
            and int(g.max()) < q_len
            and int(s.min()) >= 0
            and int(s.max()) < n_tokens
        ):
            out[0, s] = np.transpose(states[:, b, :q_len, :], (1, 0, 2))[g]
    return out
