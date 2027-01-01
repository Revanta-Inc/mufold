from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, NamedTuple, overload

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
    "E1Plan",
    "EsmcPlan",
    "build_e1_plan",
    "build_esmc_plan",
    "e1_hidden_states",
    "e1_layers_from_plan",
    "esmc_hidden_states",
    "esmc_layers_from_plan",
    "plan_esmc_full_seq_rows",
    "soft_esmc_tokens",
    "split_plan",
    "tokenize_esmc",
]

DEFAULT_MAX_FULL_SEQ_LEN = 2046
DEFAULT_MAX_TOTAL_FULL_SEQ_LEN = 4096
LINKER_SIZE = 25
ESMC_VOCAB = 64
ESMC_AA_IDS: tuple[int, ...] = tuple(SEQUENCE_VOCAB.index(a) for a in AMINO_ACIDS)


class EsmcPlan(NamedTuple):
    input_ids: Array  # [B, S]
    sequence_id: Array  # [B, S]
    scatter_rows: Array  # [K]
    scatter_b: Array  # [K]
    scatter_pos: Array  # [K]
    binder_b: Array  # [L]
    binder_pos: Array  # [L]


class E1Plan(NamedTuple):
    input_ids: Array  # [B, L]
    within_pos: Array  # [B, L]
    global_pos: Array  # [B, L]
    sequence_ids: Array  # [B, L]
    gather: Array  # [B, G]
    scatter_rows: Array  # [K]
    scatter_b: Array  # [K]
    scatter_q: Array  # [K]
    binder_b: Array  # [L]
    binder_pos: Array  # [L]


def tokenize_esmc(rows: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    tok = EsmcTokenizer()
    ids = np.asarray(tok(list(rows), padding=True, add_special_tokens=True, return_tensors="np")["input_ids"], np.int32)
    return ids, np.where(ids != tok.pad_token_id, 0, -1).astype(np.int32)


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


def _apply_soft_positions(
    fn: Callable[..., Array],
    ids: Array,
    pos_map: Mapping[tuple[str, int], tuple[int, int]],
    soft_probs_by_pos: Mapping[tuple[str, int], np.ndarray] | None,
    lm_input: Literal["soft", "hard"],
) -> tuple[Array, Array | None]:
    if not soft_probs_by_pos:
        return ids, None
    hits = [(pos_map[k], prob) for k, prob in soft_probs_by_pos.items() if k in pos_map]
    if not hits:
        return ids, None
    b_idxs = np.asarray([bp[0] for bp, _ in hits], np.int32)
    p_idxs = np.asarray([bp[1] for bp, _ in hits], np.int32)
    soft = lm_input == "soft"
    tok = fn(ids, b_idxs, p_idxs, np.stack([p for _, p in hits]), soft=soft)
    return (ids, tok) if soft else (tok, None)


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


def build_esmc_plan(
    full_seqs: Mapping[str, str],
    seq_gather_idxs: Mapping[str, np.ndarray],
    seq_scatter_idxs: Mapping[str, np.ndarray],
    is_protein: np.ndarray,
    *,
    n_tokens: int,
    max_chain_len: int = DEFAULT_MAX_FULL_SEQ_LEN,
    max_total_len: int | None = DEFAULT_MAX_TOTAL_FULL_SEQ_LEN,
    dedup: bool = True,
    binder_chain: str | None = None,
    binder_rows: np.ndarray | None = None,
) -> tuple[EsmcPlan | None, dict[tuple[str, int], tuple[int, int]]]:
    """Build a pure-JAX ``EsmcPlan`` and 1-based ``(chain, res_pos) -> (batch, col)`` map."""
    is_prot = np.asarray(is_protein, dtype=bool).reshape(-1)
    chains = []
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
    rows, placement = plan_esmc_full_seq_rows(
        full_seqs, seq_gather_idxs, chains, max_chain_len=max_chain_len, max_total_len=max_total_len, dedup=dedup
    )
    if not rows or (binder_chain is not None and binder_chain not in placement):
        return None, {}
    ids, seq_id = tokenize_esmc(rows)
    s_rows, s_b, s_pos = [], [], []
    pos_map: dict[tuple[str, int], tuple[int, int]] = {}
    binder_map: dict[int, tuple[int, int]] = {}
    for cid in chains:
        b, p = placement[cid]
        pos = (p + 1).astype(np.int32)
        g = np.asarray(seq_gather_idxs[cid], dtype=np.int64).reshape(-1)
        sc = np.asarray(seq_scatter_idxs[cid], dtype=np.int32).reshape(-1)
        if pos.size and int(pos.min()) >= 1 and int(pos.max()) < ids.shape[1]:
            s_rows.append(sc)
            s_b.append(np.full(len(sc), b, dtype=np.int32))
            s_pos.append(pos)
        for gv, pv in zip(g.tolist(), pos.tolist(), strict=True):
            pos_map[(cid, gv + 1)] = (b, pv)
        if cid == binder_chain:
            binder_map = {r: (b, pv) for r, pv in zip(sc.tolist(), pos.tolist(), strict=True)}
    bb = [binder_map[int(r)][0] for r in binder_rows] if binder_rows is not None else []
    bp = [binder_map[int(r)][1] for r in binder_rows] if binder_rows is not None else []
    cat = lambda xs: np.concatenate(xs) if xs else np.empty(0, np.int32)  # noqa: E731
    return (
        EsmcPlan(*(jnp.asarray(x, jnp.int32) for x in (ids, seq_id, cat(s_rows), cat(s_b), cat(s_pos), bb, bp))),
        pos_map,
    )


def build_e1_plan(
    e1_batch: Mapping[str, np.ndarray],
    e1_chains: Sequence[str],
    e1_query_mask: Sequence[np.ndarray],
    seq_gather_idxs: Mapping[str, np.ndarray],
    seq_scatter_idxs: Mapping[str, np.ndarray],
    *,
    n_tokens: int,
    binder_chain: str | None = None,
    binder_rows: np.ndarray | None = None,
) -> tuple[E1Plan | None, dict[tuple[str, int], tuple[int, int]]]:
    """Build a pure-JAX ``E1Plan`` and 1-based ``(chain, res_pos) -> (batch, col)`` map."""
    if not e1_batch or not e1_chains or (binder_chain is not None and binder_chain not in e1_chains):
        return None, {}
    positions = [np.flatnonzero(np.asarray(m, dtype=bool)) for m in e1_query_mask]
    gather = np.zeros((len(positions), max(len(p) for p in positions)), dtype=np.int32)
    for b, p in enumerate(positions):
        gather[b, : len(p)] = p
    s_rows, s_b, s_q = [], [], []
    pos_map: dict[tuple[str, int], tuple[int, int]] = {}
    binder_map: dict[int, tuple[int, int]] = {}
    for b, cid in enumerate(e1_chains):
        q_len = len(positions[b])
        for gv, pv in enumerate(positions[b].tolist()):
            pos_map[(cid, gv + 1)] = (b, pv)
        g = np.asarray(seq_gather_idxs[cid], dtype=np.int32).reshape(-1)
        sc = np.asarray(seq_scatter_idxs[cid], dtype=np.int32).reshape(-1)
        if (
            g.size
            and sc.size
            and int(g.min()) >= 0
            and int(g.max()) < q_len
            and int(sc.min()) >= 0
            and int(sc.max()) < n_tokens
        ):
            s_rows.append(sc)
            s_b.append(np.full(len(sc), b, dtype=np.int32))
            s_q.append(g)
        if cid == binder_chain:
            binder_map = {r: (b, int(positions[b][gv])) for r, gv in zip(sc.tolist(), g.tolist(), strict=True)}
    bb = [binder_map[int(r)][0] for r in binder_rows] if binder_rows is not None else []
    bp = [binder_map[int(r)][1] for r in binder_rows] if binder_rows is not None else []
    cat = lambda xs: np.concatenate(xs) if xs else np.empty(0, np.int32)  # noqa: E731
    return (
        E1Plan(
            *(
                jnp.asarray(x, jnp.int32)
                for x in (
                    e1_batch["input_ids"],
                    e1_batch["within_seq_position_ids"],
                    e1_batch["global_position_ids"],
                    e1_batch["sequence_ids"],
                    gather,
                    cat(s_rows),
                    cat(s_b),
                    cat(s_q),
                    bb,
                    bp,
                )
            )
        ),
        pos_map,
    )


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
    embeds: Array | None = None
    if soft_tokens is not None:
        table = esmc.embed.weight
        embeds = jnp.matmul(
            soft_tokens.astype(jnp.float32), table.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST
        ).astype(table.dtype)
        ids = None
    out = esmc(
        input_ids=ids,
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
    ids, seq_id = tokenize_esmc(rows)
    return _esmc_81_layers_from_ids(esmc, jnp.asarray(ids), jnp.asarray(seq_id), precision=precision)


def _subset_plan(plan: EsmcPlan | E1Plan, keep_rows: np.ndarray) -> EsmcPlan | E1Plan | None:
    if keep_rows.size == 0:
        return None
    old_to_new = np.full(plan.input_ids.shape[0], -1, dtype=np.int32)
    old_to_new[keep_rows] = np.arange(len(keep_rows), dtype=np.int32)
    s_b = np.asarray(plan.scatter_b, dtype=np.int32)
    keep_s = old_to_new[s_b] >= 0
    if not np.any(keep_s):
        return None
    seq_id = (plan.sequence_id if isinstance(plan, EsmcPlan) else plan.sequence_ids)[keep_rows]
    valid_cols = np.flatnonzero(np.any(np.asarray(seq_id) >= 0, axis=0))
    width = int(valid_cols[-1]) + 1 if valid_cols.size else 1
    b_b = np.asarray(plan.binder_b, dtype=np.int32)
    keep_b = old_to_new[b_b] >= 0
    ids = plan.input_ids[keep_rows, :width]
    scatter_rows = plan.scatter_rows[keep_s]
    scatter_b = jnp.asarray(old_to_new[s_b[keep_s]], dtype=jnp.int32)
    binder_b = jnp.asarray(old_to_new[b_b[keep_b]], dtype=jnp.int32)
    binder_pos = plan.binder_pos[keep_b]
    if isinstance(plan, EsmcPlan):
        return EsmcPlan(
            ids, seq_id[:, :width], scatter_rows, scatter_b, plan.scatter_pos[keep_s], binder_b, binder_pos
        )
    q_width = int(np.asarray(plan.scatter_q, dtype=np.int32)[keep_s].max()) + 1
    return E1Plan(
        ids,
        plan.within_pos[keep_rows, :width],
        plan.global_pos[keep_rows, :width],
        seq_id[:, :width],
        plan.gather[keep_rows, :q_width],
        scatter_rows,
        scatter_b,
        plan.scatter_q[keep_s],
        binder_b,
        binder_pos,
    )


@overload
def split_plan(plan: EsmcPlan) -> tuple[EsmcPlan | None, EsmcPlan]: ...
@overload
def split_plan(plan: E1Plan) -> tuple[E1Plan | None, E1Plan]: ...
def split_plan(plan: EsmcPlan | E1Plan) -> tuple[EsmcPlan | E1Plan | None, EsmcPlan | E1Plan]:
    """Split an ``EsmcPlan`` or ``E1Plan`` into fixed-chain rows (cached once) and compact mutable-chain rows."""
    mut_rows = np.unique(np.asarray(plan.binder_b, dtype=np.int32))
    fix_rows = np.setdiff1d(np.arange(plan.input_ids.shape[0], dtype=np.int32), mut_rows)
    mutable = _subset_plan(plan, mut_rows)
    if mutable is None:
        raise ValueError("plan has no mutable binder rows")
    return _subset_plan(plan, fix_rows), mutable


def esmc_layers_from_plan(
    esmc: EsmcModel,
    plan: EsmcPlan,
    *,
    n_tokens: int,
    input_ids: Int[Array, "b s"] | None = None,
    soft_tokens: Float[Array, "b s v"] | None = None,
    base: Float[Array, "1 t n_layers d"] | None = None,
    remat: bool = False,
    precision: Precision | None = None,
) -> Float[Array, "1 t n_layers d"]:
    """Pure-JAX differentiable ESMC forward + scatter into ``(1, T, n_layers, D)``."""
    n_layers, d_model = esmc.config.num_hidden_layers + 1, esmc.config.hidden_size
    if plan.scatter_rows.size == 0:
        return jnp.zeros((1, n_tokens, n_layers, d_model), dtype=jnp.float32) if base is None else base
    ids = plan.input_ids if input_ids is None else input_ids
    layers = _esmc_81_layers_from_ids(
        esmc,
        None if soft_tokens is not None else ids,
        plan.sequence_id,
        soft_tokens=soft_tokens,
        remat=remat,
        precision=precision,
    )
    gathered = jnp.transpose(layers[:, plan.scatter_b, plan.scatter_pos, :], (1, 0, 2))
    out = (
        jnp.zeros((1, n_tokens, layers.shape[0], layers.shape[-1]), dtype=layers.dtype)
        if base is None
        else base.astype(layers.dtype)
    )
    return out.at[0, plan.scatter_rows].set(gathered)


def e1_layers_from_plan(
    e1: E1Model,
    plan: E1Plan,
    *,
    n_tokens: int,
    input_ids: Int[Array, "b l"] | None = None,
    soft_tokens: Float[Array, "b l v"] | None = None,
    base: Float[Array, "1 t n_layers d"] | None = None,
    remat: bool = False,
    precision: Precision | None = None,
) -> Float[Array, "1 t n_layers d"]:
    """Pure-JAX differentiable E1 forward + scatter into ``(1, T, n_layers, D)``."""
    n_layers, d_model = e1.config.num_hidden_layers + 1, e1.config.hidden_size
    if plan.scatter_rows.size == 0:
        return jnp.zeros((1, n_tokens, n_layers, d_model), dtype=jnp.float32) if base is None else base
    ids = plan.input_ids if input_ids is None else input_ids
    states = e1(
        None if soft_tokens is not None else ids,
        plan.within_pos,
        plan.global_pos,
        plan.sequence_ids,
        gather=plan.gather,
        soft_tokens=soft_tokens,
        remat=remat,
        precision=precision,
    )
    gathered = jnp.transpose(states[:, plan.scatter_b, plan.scatter_q, :], (1, 0, 2))
    out = (
        jnp.zeros((1, n_tokens, states.shape[0], states.shape[-1]), dtype=states.dtype)
        if base is None
        else base.astype(states.dtype)
    )
    return out.at[0, plan.scatter_rows].set(gathered)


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

    if full_seq_mode:
        plan, pos_map = build_esmc_plan(
            full_seqs,
            seq_gather_idxs,
            seq_scatter_idxs,
            is_prot,
            n_tokens=n_tokens,
            max_chain_len=max_chain_len,
            max_total_len=max_total_len,
            dedup=not bool(soft_probs_by_pos),
        )
        if plan is not None:
            ids, soft_tok = _apply_soft_positions(
                soft_esmc_tokens, plan.input_ids, pos_map, soft_probs_by_pos, lm_input
            )
            return np.asarray(
                esmc_layers_from_plan(
                    esmc, plan, n_tokens=n_tokens, input_ids=ids, soft_tokens=soft_tok, precision=precision
                )
            )

    joined = prot_seq.replace(":", ":" * LINKER_SIZE)
    mask = np.array([c != ":" for c in joined], dtype=bool)
    ids_np, seq_np = tokenize_esmc([joined.replace(":", "G")])
    tok_to_joined = np.flatnonzero(mask) + 1
    pos_map = {
        (cid, int(gv) + 1): (0, int(tok_to_joined[int(sv)]))
        for cid in seq_gather_idxs
        if cid in seq_scatter_idxs
        for gv, sv in zip(
            np.asarray(seq_gather_idxs[cid], np.int64).reshape(-1).tolist(),
            np.asarray(seq_scatter_idxs[cid], np.int64).reshape(-1).tolist(),
            strict=True,
        )
    }
    ids, soft_tok = _apply_soft_positions(soft_esmc_tokens, jnp.asarray(ids_np), pos_map, soft_probs_by_pos, lm_input)
    layers = np.asarray(
        _esmc_81_layers_from_ids(esmc, ids, jnp.asarray(seq_np), soft_tokens=soft_tok, precision=precision)
    )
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
    plan, pos_map = build_e1_plan(
        e1_batch, e1_chains, e1_query_mask, seq_gather_idxs, seq_scatter_idxs, n_tokens=n_tokens
    )
    if plan is None:
        return np.zeros((1, n_tokens, e1.config.num_hidden_layers + 1, e1.config.hidden_size), dtype=np.float32)
    ids, soft_tok = _apply_soft_positions(soft_e1_tokens, plan.input_ids, pos_map, soft_probs_by_pos, lm_input)
    return np.asarray(
        e1_layers_from_plan(e1, plan, n_tokens=n_tokens, input_ids=ids, soft_tokens=soft_tok, precision=precision)
    )
