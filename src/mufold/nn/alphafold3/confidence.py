from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.nn.alphafold3.heads import ConfidencePredictions
from mufold.nn.chunk import map_rows
from mufold.nn.precision import large_n_above
from mufold.nn.stages import concat_host_tree, slice_stage_array, to_host_numpy
from mufold.prediction import ConfidenceOutputs
from mufold.prepared import is_prefix_mask

__all__ = [
    "AF3_CLASH_THRESHOLD",
    "PAE_BINS",
    "PDE_BINS",
    "PLDDT_BINS",
    "BinSpec",
    "ReducedAf3Confidence",
    "build_af3_confidence_outputs",
    "chain_gpde_tables",
    "chain_plddt_tables",
    "chain_ptm_tables",
    "compact_af3_outputs",
    "compute_iptm",
    "compute_ptm",
    "concat_af3_confidence",
    "contiguous_chain_ids",
    "cut_af3_confidence",
    "has_af3_clash",
    "logits_to_score",
    "pae_tm_matrices",
    "prepare_af3_summary_inputs",
    "prepare_summary_inputs",
    "reduce_af3_confidence",
    "softmax",
    "tm_weight",
]


@dataclass(frozen=True, slots=True)
class BinSpec:
    """Evenly spaced bins over `[min_bin, max_bin]`, scored at their centers."""

    min_bin: float
    max_bin: float
    no_bins: int

    def centers(self) -> np.ndarray:
        width = (self.max_bin - self.min_bin) / self.no_bins
        edges = np.linspace(self.min_bin, self.max_bin - width, self.no_bins, dtype=np.float32)
        return edges + np.float32(0.5 * width)


PLDDT_BINS = BinSpec(0.0, 1.0, 50)
PAE_BINS = BinSpec(0.0, 32.0, 64)
PDE_BINS = BinSpec(0.0, 32.0, 64)
AF3_CLASH_THRESHOLD = 1.1


def softmax(logits: np.ndarray) -> np.ndarray:
    """Probabilities are normalized along the last axis in float32."""
    logits = np.asarray(logits, np.float32)
    shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


def logits_to_score(logits: np.ndarray, bins: BinSpec) -> np.ndarray:
    return softmax(logits) @ bins.centers()


def contiguous_chain_ids(asym_id: np.ndarray) -> np.ndarray:
    """Chain IDs renumbered 0..n_chain-1 in sorted order, including gapped IDs."""
    return np.unique(asym_id, return_inverse=True)[1].reshape(-1).astype(np.int64)


def tm_weight(n: int) -> np.ndarray:
    d0 = 1.24 * (max(n, 19) - 15) ** (1 / 3) - 1.8
    return (1 / (1 + (PAE_BINS.centers() / d0) ** 2)).astype(np.float32)


def _token_pair_tm(
    pae_prob: np.ndarray | tuple[np.ndarray, np.ndarray], n: int, mask: np.ndarray | None = None
) -> np.ndarray:
    if isinstance(pae_prob, tuple):
        ptm_arr, pair_ptm_arr = pae_prob
        return ptm_arr if mask is None else pair_ptm_arr[mask][:, mask]
    sub = pae_prob if mask is None else pae_prob[mask][:, mask]
    return sub @ tm_weight(n)


def compute_ptm(
    pae_prob: np.ndarray | tuple[np.ndarray, np.ndarray], has_frame: np.ndarray, mask: np.ndarray | None = None
) -> float:
    """pTM aligned on each framed token in turn; the best alignment wins."""
    hf = has_frame if mask is None else has_frame[mask]
    if not hf.any():
        return 0.0
    per_pair = _token_pair_tm(pae_prob, len(hf), mask)
    return float(per_pair.mean(axis=-1)[hf].max())


def compute_iptm(
    pae_prob: np.ndarray | tuple[np.ndarray, np.ndarray],
    has_frame: np.ndarray,
    asym_id: np.ndarray,
    mask: np.ndarray | None = None,
    eps: float = 1e-8,
) -> float:
    """Interface pTM over other-chain columns, aligned only on framed tokens."""
    hf = has_frame if mask is None else has_frame[mask]
    if not hf.any():
        return 0.0
    aid = asym_id if mask is None else asym_id[mask]
    per_pair = _token_pair_tm(pae_prob, len(hf), mask)
    other_chain = aid[None, :] != aid[:, None]
    per_row = (per_pair * other_chain).sum(axis=-1) / (eps + other_chain.sum(axis=-1))
    return float(per_row[hf].max())


def chain_ptm_tables(
    pae_prob: np.ndarray | tuple[np.ndarray, np.ndarray],
    has_frame: np.ndarray,
    asym_id: np.ndarray,
    token_is_ligand: np.ndarray,
) -> dict[str, np.ndarray]:
    n_chain = int(asym_id.max()) + 1
    chains = [asym_id == c for c in range(n_chain)]
    # Rounding down deliberately makes a one-token polymer chain count as a ligand.
    is_ligand_chain = [token_is_ligand[m].sum() >= m.sum() // 2 for m in chains]

    pair_iptm = np.zeros((n_chain, n_chain), np.float32)
    for a in range(n_chain):
        for b in range(a + 1, n_chain):
            pair_iptm[a, b] = pair_iptm[b, a] = compute_iptm(pae_prob, has_frame, asym_id, mask=chains[a] | chains[b])

    chain_ptm = np.array([compute_ptm(pae_prob, has_frame, mask=m) for m in chains], np.float32)

    # Both orderings of a pair count, skipping pairs whose first chain has no
    # frame to align on. A framed partner therefore contributes twice.
    has_any_frame = [bool(has_frame[m].any()) for m in chains]
    chain_iptm = np.zeros(n_chain, np.float32)
    for c in range(n_chain):
        values = [
            pair_iptm[i, j]
            for i in range(n_chain)
            for j in range(n_chain)
            if c in (i, j) and i != j and has_any_frame[i]
        ]
        if values:
            chain_iptm[c] = np.mean(np.array(values, np.float32), dtype=np.float32)

    # Against a ligand, use the ligand's interface score; between polymers,
    # use the mean of the two chains' scores.
    pair_iptm_global = np.zeros((n_chain, n_chain), np.float32)
    for a in range(n_chain):
        for b in range(n_chain):
            if a == b:
                continue
            if is_ligand_chain[a]:
                pair_iptm_global[a, b] = chain_iptm[a]
            elif is_ligand_chain[b]:
                pair_iptm_global[a, b] = chain_iptm[b]
            else:
                pair_iptm_global[a, b] = (chain_iptm[a] + chain_iptm[b]) * np.float32(0.5)

    return {
        "chain_ptm": chain_ptm,
        "chain_iptm": chain_iptm,
        "chain_pair_iptm": pair_iptm,
        "chain_pair_iptm_global": pair_iptm_global,
    }


def chain_gpde_tables(
    token_pair_pde: np.ndarray, contact: np.ndarray, asym_id: np.ndarray, eps: float = 1e-8
) -> dict[str, np.ndarray]:
    n_chain = int(asym_id.max()) + 1
    chains = [asym_id == c for c in range(n_chain)]

    def gpde(rows: np.ndarray, cols: np.ndarray) -> np.float32:
        weight = contact[rows][:, cols]
        return (token_pair_pde[rows][:, cols] * weight).sum() / (weight.sum() + np.float32(eps))

    chain_gpde = np.array([gpde(m, m) for m in chains], np.float32)
    pair_gpde = np.zeros((n_chain, n_chain), np.float32)
    for a in range(n_chain):
        for b in range(a + 1, n_chain):
            pair_gpde[a, b] = pair_gpde[b, a] = gpde(chains[a], chains[b])
    return {"chain_gpde": chain_gpde, "chain_pair_gpde": pair_gpde}


def chain_plddt_tables(
    atom_plddt: np.ndarray, asym_id: np.ndarray, atom_to_token_idx: np.ndarray
) -> dict[str, np.ndarray]:
    """Mean atom pLDDT (0-1) of each chain and each chain pair."""
    n_chain = int(asym_id.max()) + 1
    atom_chain = asym_id[atom_to_token_idx]

    def mean(chains: tuple[int, ...]) -> np.float32:
        # Accumulate means in float64 off MPS.
        return np.float32(atom_plddt[np.isin(atom_chain, chains)].astype(np.float64).mean())

    chain_plddt = np.array([mean((c,)) for c in range(n_chain)], np.float32)
    pair_plddt = np.zeros((n_chain, n_chain), np.float32)
    for a in range(n_chain):
        for b in range(n_chain):
            if a != b:
                pair_plddt[a, b] = mean((a, b))
    return {"chain_plddt": chain_plddt, "chain_pair_plddt": pair_plddt}


def _pairwise_count_below(first: np.ndarray, second: np.ndarray, threshold: float, pairs: int = 1 << 22) -> int:
    if len(first) == 0 or len(second) == 0:
        return 0
    # Axis-aligned bounding-box prefilter eliminates distant atoms exactly before O(N*M) comparison.
    lo_b, hi_b = second.min(axis=0) - threshold, second.max(axis=0) + threshold
    if np.isfinite(lo_b).all() and np.isfinite(hi_b).all():
        first = first[np.all((first >= lo_b) & (first <= hi_b), axis=-1)]
        if len(first) == 0:
            return 0
        lo_a, hi_a = first.min(axis=0) - threshold, first.max(axis=0) + threshold
        if np.isfinite(lo_a).all() and np.isfinite(hi_a).all():
            second = second[np.all((second >= lo_a) & (second <= hi_a), axis=-1)]
            if len(second) == 0:
                return 0
    thresh2 = threshold * threshold
    chunk = max(1, pairs // max(1, len(second)))
    total = 0
    for start in range(0, len(first), chunk):
        difference = first[start : start + chunk, None, :] - second[None, :, :]
        total += int(((difference * difference).sum(-1) < thresh2).sum())
    return total


def has_af3_clash(
    coords: np.ndarray,
    asym_id: np.ndarray,
    atom_to_token_idx: np.ndarray,
    is_ligand: np.ndarray,
    threshold: float = AF3_CLASH_THRESHOLD,
) -> bool:
    """Two polymer chains with >100 clashing pairs or >50% of the smaller chain's atom count."""
    asym_id = contiguous_chain_ids(np.asarray(asym_id))
    n_chain = int(asym_id.max()) + 1
    atom_chain = asym_id[np.asarray(atom_to_token_idx)]
    is_ligand = np.asarray(is_ligand)
    chains = [atom_chain == c for c in range(n_chain)]
    ligand = []
    for c, mask in enumerate(chains):
        kinds = np.unique(is_ligand[mask])
        if len(kinds) != 1:
            raise ValueError(f"chain {c} mixes ligand and polymer atoms")
        ligand.append(bool(kinds[0]))

    coords = np.asarray(coords, np.float32)
    for a in range(n_chain):
        for b in range(a + 1, n_chain):
            if ligand[a] or ligand[b]:
                continue
            first, second = coords[chains[a]], coords[chains[b]]
            total = _pairwise_count_below(first, second, threshold)
            if total > 100 or total / min(len(first), len(second)) > 0.5:
                return True
    return False


def _on_gpu(arr: Any) -> bool:
    return jax.default_backend() == "gpu" and isinstance(arr, jax.Array) and next(iter(arr.devices())).platform == "gpu"


def _d0_jax(sz: jax.Array) -> jax.Array:
    return jnp.float32(1.24) * jnp.power(
        jnp.maximum(sz, jnp.float32(19.0)) - jnp.float32(15.0), jnp.float32(1 / 3)
    ) - jnp.float32(1.8)


def pae_tm_matrices(
    pae_probs: jax.Array, asym_id: jax.Array, token_mask: jax.Array | None = None
) -> tuple[jax.Array, jax.Array]:
    """Compute complex ``ptm_arr`` and chain/pair ``pair_ptm_arr`` from ``[N, N, 64]`` PAE probabilities."""
    pae_bins = jnp.asarray(PAE_BINS.centers(), jnp.float32)
    tok_mask = jnp.ones(asym_id.shape, dtype=jnp.bool_) if token_mask is None else token_mask.astype(jnp.bool_)
    n_res = jnp.sum(tok_mask.astype(jnp.float32))
    same_chain = (asym_id[:, None] == asym_id[None, :]) & (tok_mask[:, None] & tok_mask[None, :])
    chain_len = jnp.sum(same_chain.astype(jnp.float32), axis=-1)
    pair_sz = jnp.where(
        asym_id[:, None] == asym_id[None, :], chain_len[:, None], chain_len[:, None] + chain_len[None, :]
    )
    w_all = jnp.float32(1.0) / (jnp.float32(1.0) + jnp.square(pae_bins / _d0_jax(n_res)))
    ptm_arr = jnp.matmul(pae_probs, w_all, precision=jax.lax.Precision.HIGHEST)
    w_pair = jnp.float32(1.0) / (jnp.float32(1.0) + jnp.square(pae_bins / _d0_jax(pair_sz)[..., None]))
    pair_ptm_arr = jnp.sum(pae_probs * w_pair, axis=-1)
    return ptm_arr, pair_ptm_arr


def _pae_summary_body(
    pae_logits: jax.Array, asym_id: jax.Array, token_mask: jax.Array | None = None
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Row-chunked PAE expectation plus complex and per-chain/pair TM matrices from ``[N, N, 64]`` logits."""
    pae_bins = jnp.asarray(PAE_BINS.centers(), jnp.float32)
    hi = jax.lax.Precision.HIGHEST
    tok_mask = jnp.ones(asym_id.shape, dtype=jnp.bool_) if token_mask is None else token_mask.astype(jnp.bool_)
    n_res = jnp.sum(tok_mask.astype(jnp.float32))
    same_chain = (asym_id[:, None] == asym_id[None, :]) & (tok_mask[:, None] & tok_mask[None, :])
    chain_len = jnp.sum(same_chain.astype(jnp.float32), axis=-1)
    w_all = jnp.float32(1.0) / (jnp.float32(1.0) + jnp.square(pae_bins / _d0_jax(n_res)))

    def slab(x: jax.Array, aid_row: jax.Array, clen_row: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        probs = jax.nn.softmax(x.astype(jnp.float32), axis=-1)
        pae = jnp.matmul(probs, pae_bins, precision=hi)
        ptm = jnp.matmul(probs, w_all, precision=hi)
        pair_sz = jnp.where(
            aid_row[:, None] == asym_id[None, :], clen_row[:, None], clen_row[:, None] + chain_len[None, :]
        )
        w_pair = jnp.float32(1.0) / (jnp.float32(1.0) + jnp.square(pae_bins / _d0_jax(pair_sz)[..., None]))
        pair_ptm = jnp.sum(probs * w_pair, axis=-1)
        return pae, ptm, pair_ptm

    return map_rows(
        pae_logits.shape[0],
        lambda i0, size: slab(
            jax.lax.dynamic_slice_in_dim(pae_logits, i0, size, axis=0),
            jax.lax.dynamic_slice_in_dim(asym_id, i0, size, axis=0),
            jax.lax.dynamic_slice_in_dim(chain_len, i0, size, axis=0),
        ),
        chunk_size=256,
        remat=False,
    )


def _softmax_proj_body(logits: jax.Array, proj: jax.Array) -> jax.Array:
    def slab(x: jax.Array) -> jax.Array:
        return jnp.matmul(jax.nn.softmax(x.astype(jnp.float32), axis=-1), proj, precision=jax.lax.Precision.HIGHEST)

    if logits.ndim != 3:
        return slab(logits)
    return map_rows(
        logits.shape[0],
        lambda i0, size: slab(jax.lax.dynamic_slice_in_dim(logits, i0, size, axis=0)),
        chunk_size=256,
        remat=False,
    )


@jax.jit
def _softmax_proj(logits: jax.Array, proj: jax.Array) -> jax.Array:
    return _softmax_proj_body(logits, proj)


@jax.jit
def _map_softmax_proj(logits: jax.Array, proj: jax.Array) -> jax.Array:
    return jax.lax.map(lambda x: _softmax_proj(x, proj), logits)


@jax.jit
def _map_pae_summary(logits: jax.Array, asym_id: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    return jax.lax.map(lambda x: _pae_summary_body(x, asym_id), logits)


def _host_distogram_contact(distogram: Any, mask_f32: np.ndarray, *, row_chunk: int = 256) -> np.ndarray:
    """Compute ``softmax(distogram) @ mask_f32`` on host, row-chunking large N to avoid 65 GiB FP32 spikes."""
    arr = np.asarray(to_host_numpy(distogram))
    if arr.ndim == 3 and arr.shape[0] > large_n_above():
        n = arr.shape[0]
        out = np.empty((n, arr.shape[1]), dtype=np.float32)
        for i0 in range(0, n, row_chunk):
            out[i0 : i0 + row_chunk] = softmax(arr[i0 : i0 + row_chunk]) @ mask_f32
        return out
    return softmax(arr) @ mask_f32


def prepare_summary_inputs(
    *,
    distogram: Any,
    plddt: Any,
    pae: Any,
    pde: Any,
    coords: Any,
    asym_id: np.ndarray,
    contact_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Return ``(contact, coords_host, per_sample_kwargs)``, reducing 50/64-bin logits on GPU when available."""
    mask_f32 = np.asarray(contact_mask, np.float32)
    if _on_gpu(pae):
        aid = jnp.asarray(contiguous_chain_ids(np.asarray(asym_id)), jnp.int32)
        contact, atom_plddts, pdes, (pae_mats, ptm_arrs, pair_ptm_arrs), coords_host = to_host_numpy(
            (
                _softmax_proj(distogram, jnp.asarray(mask_f32))
                if _on_gpu(distogram)
                else _host_distogram_contact(distogram, mask_f32),
                _map_softmax_proj(plddt, jnp.asarray(PLDDT_BINS.centers())),
                _map_softmax_proj(pde, jnp.asarray(PDE_BINS.centers())),
                _map_pae_summary(pae, aid),
                coords,
            )
        )
        return (
            contact,
            coords_host,
            [
                {"reduced": (atom_plddts[i], pdes[i], pae_mats[i], (ptm_arrs[i], pair_ptm_arrs[i]))}
                for i in range(coords_host.shape[0])
            ],
        )
    contact = _host_distogram_contact(distogram, mask_f32)
    coords_host, plddt_np, pae_np, pde_np = (np.asarray(x) for x in to_host_numpy((coords, plddt, pae, pde)))
    return (
        contact,
        coords_host,
        [
            {"plddt_logits": plddt_np[i], "pae_logits": pae_np[i], "pde_logits": pde_np[i]}
            for i in range(coords_host.shape[0])
        ],
    )


class ReducedAf3Confidence(eqx.Module):
    """Per-sample reduced AF3 confidence expectations plus complex and per-chain/pair TM matrices."""

    plddt_atom: jax.Array
    pae: jax.Array
    pde: jax.Array
    ptm_arr: jax.Array
    pair_ptm_arr: jax.Array


def _reduce_one_af3(
    preds: ConfidencePredictions, asym_id: jax.Array, token_mask: jax.Array | None
) -> ReducedAf3Confidence:
    assert preds.plddt is not None
    assert preds.pae is not None
    assert preds.pde is not None
    hi = jax.lax.Precision.HIGHEST
    plddt_atom = jnp.matmul(
        jax.nn.softmax(preds.plddt.astype(jnp.float32), axis=-1), jnp.asarray(PLDDT_BINS.centers()), precision=hi
    )
    pde = _softmax_proj_body(preds.pde, jnp.asarray(PDE_BINS.centers()))
    pae, ptm_arr, pair_ptm_arr = _pae_summary_body(preds.pae, asym_id, token_mask)
    return ReducedAf3Confidence(
        plddt_atom=plddt_atom,
        pae=pae,
        pde=pde,
        ptm_arr=ptm_arr,
        pair_ptm_arr=pair_ptm_arr,
    )


def reduce_af3_confidence(
    preds: ConfidencePredictions,
    asym_id: jax.Array,
    token_mask: jax.Array | None = None,
) -> ReducedAf3Confidence:
    """Reduce single-sample or sample-batched AF3 confidence logits inside a compiled stage."""
    assert preds.plddt is not None
    if preds.plddt.ndim == 3:
        core = ConfidencePredictions(plddt=preds.plddt, pae=preds.pae, pde=preds.pde, resolved=None)
        return jax.lax.map(lambda p: _reduce_one_af3(p, asym_id, token_mask), core)
    return _reduce_one_af3(preds, asym_id, token_mask)


def _trim_atom(x: Any, n_atom: int, idx: np.ndarray | None = None) -> Any:
    if x is None or x.shape[1] == n_atom:
        return x
    if idx is None:
        return slice_stage_array(x, slice(None), slice(None, n_atom))
    return np.asarray(to_host_numpy(x))[:, idx]


def _trim_pair(x: Any, n_token: int, idx: np.ndarray | None = None) -> Any:
    if x is None or x.shape[1:3] == (n_token, n_token):
        return x
    if idx is None:
        return slice_stage_array(x, slice(None), slice(None, n_token), slice(None, n_token))
    return np.asarray(to_host_numpy(x))[:, idx[:, None], idx[None, :]]


def cut_af3_confidence(
    confidence: ConfidencePredictions | ReducedAf3Confidence,
    n_token: int,
    n_atom: int,
    *,
    token_idx: np.ndarray | None = None,
    atom_idx: np.ndarray | None = None,
) -> ConfidencePredictions | ReducedAf3Confidence:
    """Trim (or gather via ``token_idx``/``atom_idx``) AF3 confidence outputs to ``(n_token, n_atom)``."""
    if isinstance(confidence, ReducedAf3Confidence):
        return ReducedAf3Confidence(
            _trim_atom(confidence.plddt_atom, n_atom, atom_idx),
            _trim_pair(confidence.pae, n_token, token_idx),
            _trim_pair(confidence.pde, n_token, token_idx),
            _trim_pair(confidence.ptm_arr, n_token, token_idx),
            _trim_pair(confidence.pair_ptm_arr, n_token, token_idx),
        )
    return ConfidencePredictions(
        _trim_atom(confidence.plddt, n_atom, atom_idx),
        _trim_pair(confidence.pae, n_token, token_idx),
        _trim_pair(confidence.pde, n_token, token_idx),
        _trim_atom(confidence.resolved, n_atom, atom_idx),
    )


def compact_af3_outputs(
    coords: Any,
    confidence: ConfidencePredictions | ReducedAf3Confidence,
    distogram: Any,
    token_mask: np.ndarray,
    atom_mask: np.ndarray,
) -> tuple[Any, ConfidencePredictions | ReducedAf3Confidence, Any]:
    """Trim or compact AF3 ``(coords, confidence, distogram)`` to real tokens and atoms."""
    tmask, amask = np.asarray(token_mask, dtype=bool), np.asarray(atom_mask, dtype=bool)
    n_tok, n_atom = int(tmask.sum()), int(amask.sum())
    t_idx = None if is_prefix_mask(tmask) else np.flatnonzero(tmask)
    a_idx = None if is_prefix_mask(amask) else np.flatnonzero(amask)
    if distogram.shape[:2] != (n_tok, n_tok):
        distogram = (
            slice_stage_array(distogram, slice(None, n_tok), slice(None, n_tok))
            if t_idx is None
            else np.asarray(to_host_numpy(distogram))[np.ix_(t_idx, t_idx)]
        )
    return (
        _trim_atom(coords, n_atom, a_idx),
        cut_af3_confidence(confidence, n_tok, n_atom, token_idx=t_idx, atom_idx=a_idx),
        distogram,
    )


def concat_af3_confidence[T](parts: Sequence[T]) -> T:
    """Concatenate streamed single-sample AF3 confidence outputs onto host CPU arrays."""
    return concat_host_tree(parts, to_cpu=True)


def prepare_af3_summary_inputs(
    *,
    distogram: Any,
    confidence: ConfidencePredictions | ReducedAf3Confidence,
    coords: Any,
    asym_id: np.ndarray,
    contact_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Prepare ``(contact, coords_host, per_sample_kwargs)`` for either raw logits or ``ReducedAf3Confidence``."""
    if not isinstance(confidence, ReducedAf3Confidence):
        if confidence.plddt is None or confidence.pae is None or confidence.pde is None:
            raise ValueError("summaries need the pLDDT, PAE and PDE heads")
        return prepare_summary_inputs(
            distogram=distogram,
            plddt=confidence.plddt,
            pae=confidence.pae,
            pde=confidence.pde,
            coords=coords,
            asym_id=asym_id,
            contact_mask=contact_mask,
        )
    mask_f32 = np.asarray(contact_mask, np.float32)
    contact_in = (
        _softmax_proj(distogram, jnp.asarray(mask_f32))
        if _on_gpu(distogram)
        else _host_distogram_contact(distogram, mask_f32)
    )
    contact, coords_host, atom_plddts, pae_mats, pdes, ptm_arrs, pair_ptm_arrs = to_host_numpy(
        (
            contact_in,
            coords,
            confidence.plddt_atom,
            confidence.pae,
            confidence.pde,
            confidence.ptm_arr,
            confidence.pair_ptm_arr,
        )
    )
    sample_scores = [
        {"reduced": (atom_plddts[i], pdes[i], pae_mats[i], (ptm_arrs[i], pair_ptm_arrs[i]))}
        for i in range(coords_host.shape[0])
    ]
    return np.asarray(contact), np.asarray(coords_host), sample_scores


def build_af3_confidence_outputs(
    summaries: Sequence[Any],
    atom_token: np.ndarray,
    n_token: int,
    confidence: ConfidencePredictions | ReducedAf3Confidence,
) -> ConfidenceOutputs:
    """Assemble shared ``ConfidenceOutputs`` from AF3 summaries and optional raw logits."""
    plddt_atom = np.stack([s.plddt_per_atom for s in summaries], axis=0).astype(np.float32)
    valid = (atom_token >= 0) & (atom_token < n_token)
    owners = atom_token[valid]
    counts = np.bincount(owners, minlength=n_token)
    sums = np.zeros((len(summaries), n_token), dtype=np.float64)
    for i in range(len(summaries)):
        np.add.at(sums[i], owners, plddt_atom[i, valid])
    plddt_token = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0).astype(np.float32)
    chain_ptm = np.stack([s.chain_ptm for s in summaries], axis=0).astype(np.float32)
    chain_pair_iptm = np.stack([s.chain_pair_iptm for s in summaries], axis=0).astype(np.float32)
    diag = np.arange(chain_pair_iptm.shape[-1])
    chain_pair_iptm[:, diag, diag] = chain_ptm
    kept = confidence if isinstance(confidence, ConfidencePredictions) else None
    return ConfidenceOutputs(
        plddt_token=plddt_token,
        plddt_atom=plddt_atom,
        plddt_logits=None if kept is None else kept.plddt,
        pae=np.stack([s.pae for s in summaries], axis=0).astype(np.float32),
        pae_logits=None if kept is None else kept.pae,
        pde=np.stack([s.pde for s in summaries], axis=0).astype(np.float32),
        pde_logits=None if kept is None else kept.pde,
        resolved_logits=None if kept is None else kept.resolved,
        ptm=np.array([s.ptm for s in summaries], dtype=np.float32),
        iptm=np.array([s.iptm for s in summaries], dtype=np.float32),
        ranking_score=np.array([s.ranking_score for s in summaries], dtype=np.float32),
        chain_ptm=chain_ptm,
        chain_pair_iptm=chain_pair_iptm,
        chain_iptm=np.stack([s.chain_iptm for s in summaries], axis=0).astype(np.float32),
        has_clash=np.array([s.has_clash for s in summaries], dtype=bool),
        disorder=np.array([s.disorder for s in summaries], dtype=np.float32),
    )
