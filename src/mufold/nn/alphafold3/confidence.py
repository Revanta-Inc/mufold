from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "AF3_CLASH_THRESHOLD",
    "PAE_BINS",
    "PDE_BINS",
    "PLDDT_BINS",
    "BinSpec",
    "chain_gpde_tables",
    "chain_plddt_tables",
    "chain_ptm_tables",
    "compute_iptm",
    "compute_ptm",
    "contiguous_chain_ids",
    "has_af3_clash",
    "logits_to_score",
    "prepare_summary_inputs",
    "reduce_pae_tm_on_device",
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
    pae_prob: np.ndarray | Mapping[int, np.ndarray], n: int, mask: np.ndarray | None = None
) -> np.ndarray:
    if isinstance(pae_prob, Mapping):
        per_pair = pae_prob[n]
        return per_pair if mask is None else per_pair[mask][:, mask]
    sub = pae_prob if mask is None else pae_prob[mask][:, mask]
    return sub @ tm_weight(n)


def compute_ptm(
    pae_prob: np.ndarray | Mapping[int, np.ndarray], has_frame: np.ndarray, mask: np.ndarray | None = None
) -> float:
    """pTM aligned on each framed token in turn; the best alignment wins."""
    hf = has_frame if mask is None else has_frame[mask]
    if not hf.any():
        return 0.0
    per_pair = _token_pair_tm(pae_prob, len(hf), mask)
    return float(per_pair.mean(axis=-1)[hf].max())


def compute_iptm(
    pae_prob: np.ndarray | Mapping[int, np.ndarray],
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
    pae_prob: np.ndarray | Mapping[int, np.ndarray],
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


_MAX_DEVICE_TM_SIZES = 16


def _on_gpu(arr: Any) -> bool:
    return (
        jax.default_backend() == "gpu"
        and isinstance(arr, jax.Array)
        and next(iter(arr.devices())).platform == "gpu"
    )


def _tm_projection_columns(
    asym_id: np.ndarray, *, include_pae: bool
) -> tuple[set[int], dict[int, int], np.ndarray] | None:
    counts = np.bincount(contiguous_chain_ids(np.asarray(asym_id))).tolist()
    all_sizes = {
        sum(counts),
        *counts,
        *(counts[a] + counts[b] for a in range(len(counts)) for b in range(a + 1, len(counts))),
    }
    unique_keys = sorted({max(sz, 19) for sz in all_sizes})
    if len(unique_keys) > _MAX_DEVICE_TM_SIZES:
        return None
    offset = int(include_pae)
    cols = np.zeros((PAE_BINS.no_bins, offset + _MAX_DEVICE_TM_SIZES), np.float32)
    if include_pae:
        cols[:, 0] = PAE_BINS.centers()
    for idx, key in enumerate(unique_keys):
        cols[:, idx + offset] = tm_weight(key)
    return all_sizes, {key: idx + offset for idx, key in enumerate(unique_keys)}, cols


@jax.jit
def _softmax_proj(logits: jax.Array, proj: jax.Array) -> jax.Array:
    return jnp.matmul(jax.nn.softmax(logits.astype(jnp.float32), axis=-1), proj, precision=jax.lax.Precision.HIGHEST)


@jax.jit
def _map_softmax_proj(logits: jax.Array, proj: jax.Array) -> jax.Array:
    return jax.lax.map(lambda x: _softmax_proj(x, proj), logits)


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
    if _on_gpu(pae) and (proj := _tm_projection_columns(asym_id, include_pae=True)) is not None:
        all_sizes, key_to_col, pae_cols = proj
        contact, atom_plddts, pdes, pae_reds, coords_host = jax.device_get((
            _softmax_proj(distogram, jnp.asarray(mask_f32)),
            _map_softmax_proj(plddt, jnp.asarray(PLDDT_BINS.centers())),
            _map_softmax_proj(pde, jnp.asarray(PDE_BINS.centers())),
            _map_softmax_proj(pae, jnp.asarray(pae_cols)),
            coords,
        ))
        return (
            contact,
            coords_host,
            [
                {
                    "reduced": (
                        atom_plddts[i],
                        pdes[i],
                        pae_reds[i, ..., 0],
                        {sz: pae_reds[i, ..., key_to_col[max(sz, 19)]] for sz in all_sizes},
                    )
                }
                for i in range(coords_host.shape[0])
            ],
        )
    contact = softmax(np.asarray(distogram)) @ mask_f32
    coords_host = np.asarray(coords)
    plddt_np, pae_np, pde_np = (np.asarray(x) for x in (plddt, pae, pde))
    return (
        contact,
        coords_host,
        [
            {"plddt_logits": plddt_np[i], "pae_logits": pae_np[i], "pde_logits": pde_np[i]}
            for i in range(coords_host.shape[0])
        ],
    )


def reduce_pae_tm_on_device(pae_logits: Any, asym_id: np.ndarray) -> list[dict[int, np.ndarray]] | None:
    """Reduce ``[S, N, N, 64]`` PAE logits to per-size TM matrices on GPU."""
    if not _on_gpu(pae_logits) or (proj := _tm_projection_columns(asym_id, include_pae=False)) is None:
        return None
    all_sizes, key_to_col, tm_cols = proj
    reduced = np.asarray(jax.device_get(_map_softmax_proj(pae_logits, jnp.asarray(tm_cols))))
    return [{sz: reduced[i, ..., key_to_col[max(sz, 19)]] for sz in all_sizes} for i in range(reduced.shape[0])]
