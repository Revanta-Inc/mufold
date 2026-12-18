from collections.abc import Mapping, Sequence
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from mufold.alphabet import AMINO_ACIDS
from mufold.models.esmc.model import EsmcModel, EsmcOutput
from mufold.models.esmc.tokenizer import SEQUENCE_VOCAB, EsmcTokenizer, amino_acid_probabilities
from mufold.models.simplefold2.model.e1 import E1Model, soft_e1_tokens
from mufold.nn.precision import Precision

__all__ = [
    "DEFAULT_MAX_FULL_SEQ_LEN",
    "DEFAULT_MAX_TOTAL_FULL_SEQ_LEN",
    "ESMC_AA_IDS",
    "ESMC_VOCAB",
    "LINKER_SIZE",
    "e1_hidden_states",
    "e1_layers_from_plan",
    "esmc_hidden_states",
    "esmc_layers_from_plan",
    "plan_esmc_full_seq_rows",
    "soft_esmc_tokens",
]

DEFAULT_MAX_FULL_SEQ_LEN = 2046
DEFAULT_MAX_TOTAL_FULL_SEQ_LEN = 4096
LINKER_SIZE = 25
ESMC_VOCAB = 64
ESMC_AA_IDS: tuple[int, ...] = tuple(SEQUENCE_VOCAB.index(a) for a in AMINO_ACIDS)


def soft_esmc_tokens(
    input_ids: Array,
    batch_idx: Array | np.ndarray,
    pos_idx: Array | np.ndarray,
    probabilities: Array | np.ndarray,
    *,
    soft: bool = True,
) -> Array:
    """Build pure-JAX ESM-C inputs: hard token ids ``[B, S]`` or soft weights ``[B, S, ESMC_VOCAB]``."""
    ids_in = jnp.asarray(input_ids, dtype=jnp.int32)
    b_idx, p_idx = jnp.asarray(batch_idx, dtype=jnp.int32), jnp.asarray(pos_idx, dtype=jnp.int32)
    probs = jnp.asarray(probabilities)
    if not soft:
        aa_ids = jnp.asarray(ESMC_AA_IDS, dtype=jnp.int32)
        return ids_in.at[b_idx, p_idx].set(aa_ids[jax.lax.stop_gradient(probs.argmax(-1))])
    base = jax.nn.one_hot(ids_in, ESMC_VOCAB, dtype=probs.dtype)
    return base.at[b_idx, p_idx].set(amino_acid_probabilities(probs))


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


def _esmc_81_layers_from_ids(
    esmc: EsmcModel,
    ids: Int[Array, "b s"] | None,
    seq_id: Int[Array, "b s"],
    *,
    soft_tokens: Float[Array, "b s v"] | None = None,
    remat: bool = False,
    precision: Precision | None = None,
) -> Float[Array, "n_layers b s d"]:
    """Run ``EsmcModel`` and recombine into SimpleFold2's 81-layer stack ``[block_0..block_79, norm(block_79)]``."""
    if soft_tokens is not None:
        table = esmc.embed.weight
        embeds: Array | None = jnp.matmul(
            soft_tokens.astype(jnp.float32), table.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST
        ).astype(table.dtype)
        input_ids: Array | None = None
    else:
        input_ids, embeds = ids, None
    out = esmc(
        input_ids=input_ids,
        inputs_embeds=embeds,
        sequence_id=seq_id,
        output_hidden_states=True,
        remat=remat,
        precision=precision,
    )
    assert isinstance(out, EsmcOutput)
    assert out.hidden_states is not None
    assert out.last_hidden_state_prenorm is not None
    return jnp.concatenate(
        [out.hidden_states[1:-1], out.last_hidden_state_prenorm[None], out.last_hidden_state[None]], axis=0
    )


def _esmc_81_layers(
    esmc: EsmcModel, rows: Sequence[str], *, precision: Precision | None = None
) -> Float[Array, "n_layers b s d"]:
    """Tokenize ``rows`` and run ``EsmcModel`` into SimpleFold2's 81-layer stack."""
    tokenizer = EsmcTokenizer()
    ids = jnp.asarray(
        tokenizer(list(rows), padding=True, add_special_tokens=True, return_tensors="np")["input_ids"], jnp.int32
    )
    seq_id = jnp.where(ids != tokenizer.pad_token_id, 0, -1)
    return _esmc_81_layers_from_ids(esmc, ids, seq_id, precision=precision)


def esmc_layers_from_plan(
    esmc: EsmcModel,
    input_ids: Int[Array, "b s"],
    sequence_id: Int[Array, "b s"],
    scatter_rows: Int[Array, " k"],
    scatter_b: Int[Array, " k"],
    scatter_pos: Int[Array, " k"],
    *,
    n_tokens: int,
    soft_tokens: Float[Array, "b s v"] | None = None,
    remat: bool = False,
    precision: Precision | None = None,
) -> Float[Array, "1 t n_layers d"]:
    """Pure-JAX differentiable ESMC forward + scatter into ``(1, T, n_layers, D)``."""
    n_layers, d_model = esmc.config.num_hidden_layers + 1, esmc.config.hidden_size
    if scatter_rows.size == 0:
        return jnp.zeros((1, n_tokens, n_layers, d_model), dtype=jnp.float32)
    layers = _esmc_81_layers_from_ids(
        esmc,
        None if soft_tokens is not None else input_ids,
        sequence_id,
        soft_tokens=soft_tokens,
        remat=remat,
        precision=precision,
    )
    gathered = jnp.transpose(layers[:, scatter_b, scatter_pos, :], (1, 0, 2))
    return (
        jnp.zeros((1, n_tokens, layers.shape[0], layers.shape[-1]), dtype=layers.dtype)
        .at[0, scatter_rows]
        .set(gathered)
    )


def e1_layers_from_plan(
    e1: E1Model,
    input_ids: Int[Array, "b l"],
    within_seq_position_ids: Int[Array, "b l"],
    global_position_ids: Int[Array, "b l"],
    sequence_ids: Int[Array, "b l"],
    gather: Int[Array, "b g"],
    scatter_rows: Int[Array, " k"],
    scatter_b: Int[Array, " k"],
    scatter_q: Int[Array, " k"],
    *,
    n_tokens: int,
    soft_tokens: Float[Array, "b l v"] | None = None,
    remat: bool = False,
    precision: Precision | None = None,
) -> Float[Array, "1 t n_layers d"]:
    """Pure-JAX differentiable E1 forward + scatter into ``(1, T, n_layers, D)``."""
    n_layers, d_model = e1.config.num_hidden_layers + 1, e1.config.hidden_size
    if scatter_rows.size == 0:
        return jnp.zeros((1, n_tokens, n_layers, d_model), dtype=jnp.float32)
    states = e1(
        None if soft_tokens is not None else input_ids,
        within_seq_position_ids,
        global_position_ids,
        sequence_ids,
        gather=gather,
        soft_tokens=soft_tokens,
        remat=remat,
        precision=precision,
    )
    gathered = jnp.transpose(states[:, scatter_b, scatter_q, :], (1, 0, 2))
    return (
        jnp.zeros((1, n_tokens, states.shape[0], states.shape[-1]), dtype=states.dtype)
        .at[0, scatter_rows]
        .set(gathered)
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
    soft_probs_by_pos: Mapping[tuple[str, int], np.ndarray] | None = None,
    lm_input: Literal["soft", "hard"] = "soft",
) -> np.ndarray:
    """Compute raw per-layer ESMC states ``(1, T, 81, D)`` matching SimpleFold2's ``ESMCEmbedder``."""
    n_layers, d_model = esmc.config.num_hidden_layers + 1, esmc.config.hidden_size
    is_prot = np.asarray(is_protein, dtype=bool).reshape(-1)
    if not is_prot.any():
        return np.zeros((1, n_tokens, n_layers, d_model), dtype=np.float32)

    tokenizer = EsmcTokenizer()
    has_soft = bool(soft_probs_by_pos)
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
            full_seqs,
            seq_gather_idxs,
            chains,
            max_chain_len=max_chain_len,
            max_total_len=max_total_len,
            dedup=not has_soft,
        )
        if rows:
            ids = jnp.asarray(
                tokenizer(list(rows), padding=True, add_special_tokens=True, return_tensors="np")["input_ids"],
                jnp.int32,
            )
            seq_id = jnp.where(ids != tokenizer.pad_token_id, 0, -1)
            soft_tok: Array | None = None
            if soft_probs_by_pos:
                b_idxs, p_idxs, probs_list = [], [], []
                for cid in chains:
                    b, p = placement[cid]
                    g = np.asarray(seq_gather_idxs[cid], dtype=np.int64).reshape(-1)
                    g_to_p = {int(gv): int(pv) + 1 for gv, pv in zip(g.tolist(), p.tolist(), strict=True)}
                    for (sc, spos), prob in soft_probs_by_pos.items():
                        if sc == cid and (pos_in_row := g_to_p.get(spos - 1)) is not None:
                            b_idxs.append(b)
                            p_idxs.append(pos_in_row)
                            probs_list.append(prob)
                if probs_list:
                    tok = soft_esmc_tokens(
                        ids, np.array(b_idxs), np.array(p_idxs), np.stack(probs_list), soft=(lm_input == "soft")
                    )
                    if lm_input == "soft":
                        soft_tok = tok
                    else:
                        ids = tok
            layers = np.asarray(_esmc_81_layers_from_ids(esmc, ids, seq_id, soft_tokens=soft_tok, precision=precision))
            out = np.zeros((1, n_tokens, layers.shape[0], layers.shape[-1]), dtype=layers.dtype)
            for cid in chains:
                b, p = placement[cid]
                pos = p + 1
                if pos.size and int(pos.min()) >= 1 and int(pos.max()) < layers.shape[2]:
                    out[0, scatter[cid]] = np.transpose(layers[:, b, pos, :], (1, 0, 2))
            return out

    joined = prot_seq.replace(":", ":" * LINKER_SIZE)
    mask = np.array([c != ":" for c in joined], dtype=bool)
    ids = jnp.asarray(
        tokenizer([joined.replace(":", "G")], padding=True, add_special_tokens=True, return_tensors="np")["input_ids"],
        jnp.int32,
    )
    seq_id = jnp.where(ids != tokenizer.pad_token_id, 0, -1)
    soft_tok = None
    if soft_probs_by_pos:
        tok_to_joined = np.flatnonzero(mask) + 1
        p_idxs, probs_list = [], []
        for (sc, spos), prob in soft_probs_by_pos.items():
            if sc in seq_gather_idxs and sc in seq_scatter_idxs:
                g = np.asarray(seq_gather_idxs[sc], dtype=np.int64).reshape(-1)
                s = np.asarray(seq_scatter_idxs[sc], dtype=np.int64).reshape(-1)
                matches = np.flatnonzero(g == spos - 1)
                if len(matches):
                    p_idxs.append(int(tok_to_joined[int(s[matches[0]])]))
                    probs_list.append(prob)
        if probs_list:
            tok = soft_esmc_tokens(
                ids, np.zeros(len(p_idxs), np.int32), np.array(p_idxs), np.stack(probs_list), soft=(lm_input == "soft")
            )
            if lm_input == "soft":
                soft_tok = tok
            else:
                ids = tok
    layers = np.asarray(_esmc_81_layers_from_ids(esmc, ids, seq_id, soft_tokens=soft_tok, precision=precision))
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
    soft_probs_by_pos: Mapping[tuple[str, int], np.ndarray] | None = None,
    lm_input: Literal["soft", "hard"] = "soft",
) -> np.ndarray:
    """Compute raw per-layer E1 states ``(1, T, 31, D)`` matching SimpleFold2's ``E1MSAEmbedder``."""
    if not e1_batch or not e1_chains:
        return np.zeros((1, n_tokens, e1.config.num_hidden_layers + 1, e1.config.hidden_size), dtype=np.float32)

    positions = [np.flatnonzero(np.asarray(m, dtype=bool)) for m in e1_query_mask]
    gather = np.zeros((len(positions), max(len(p) for p in positions)), dtype=np.int32)
    for b, p in enumerate(positions):
        gather[b, : len(p)] = p

    input_ids = jnp.asarray(e1_batch["input_ids"], jnp.int32)
    soft_tok: Array | None = None
    if soft_probs_by_pos:
        b_idxs, p_idxs, probs_list = [], [], []
        chain_to_b = {cid: b for b, cid in enumerate(e1_chains)}
        for (sc, spos), prob in soft_probs_by_pos.items():
            if (b := chain_to_b.get(sc)) is not None and 0 <= spos - 1 < len(positions[b]):
                b_idxs.append(b)
                p_idxs.append(int(positions[b][spos - 1]))
                probs_list.append(prob)
        if probs_list:
            tok = soft_e1_tokens(
                input_ids, np.array(b_idxs), np.array(p_idxs), np.stack(probs_list), soft=(lm_input == "soft")
            )
            if lm_input == "soft":
                soft_tok = tok
            else:
                input_ids = tok

    states = np.asarray(
        e1(
            None if soft_tok is not None else input_ids,
            jnp.asarray(e1_batch["within_seq_position_ids"], jnp.int32),
            jnp.asarray(e1_batch["global_position_ids"], jnp.int32),
            jnp.asarray(e1_batch["sequence_ids"], jnp.int32),
            gather=jnp.asarray(gather, jnp.int32),
            soft_tokens=soft_tok,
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
