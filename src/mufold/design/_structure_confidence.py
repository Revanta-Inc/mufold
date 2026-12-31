import functools
from pathlib import Path
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ._structure_core import OutputLoss, StructureOutput
from .outputs import OutputRequirements


class _ConfidenceLoss(OutputLoss):
    channel: ClassVar[str] = "interface"

    @property
    def requires_confidence(self) -> bool:
        return True

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(pae=True)


def _masked_mean(values: jax.Array, mask: jax.Array) -> jax.Array:
    return jnp.where(mask, values, 0).sum() / jnp.maximum(mask.sum(), 1)


class PLDDTLoss(_ConfidenceLoss):
    """Negative mean binder pLDDT, in [0,1] units (not the PDB's [0,100])."""

    channel: ClassVar[str] = "fold"

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(plddt_token=True)

    def per_residue_score(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, dict[str, Any], jax.Array | None]:
        if output.plddt_token is None:
            raise ValueError("PLDDTLoss requires plddt_token")
        rows = output.binder_rows
        plddt = output.plddt_token[rows]
        mask = output.token_mask[rows].astype(bool)
        score = _masked_mean(plddt, mask)
        return -score, {"plddt": score}, jnp.where(mask, -plddt, 0.0)


class WithinBinderPAE(_ConfidenceLoss):
    """Penalize mean binder PAE above `target` Angstroms (default 6)."""

    channel: ClassVar[str] = "fold"
    target: float = 6.0

    def per_residue_score(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, dict[str, Any], jax.Array | None]:
        if output.pae is None:
            raise ValueError("WithinBinderPAE requires pae")
        rows = output.binder_rows
        pae = jnp.where(jnp.eye(rows.size, dtype=bool), 0, output.pae[rows[:, None], rows[None, :]])
        valid = output.token_mask[rows].astype(bool)
        pair_m = valid[:, None] & valid[None, :]
        score = _masked_mean(pae, pair_m)
        row_mean = jnp.where(pair_m, pae, 0).sum(-1) / jnp.maximum(pair_m.sum(-1), 1)
        per_res = jnp.where(valid & (score > self.target), row_mean - self.target, 0.0)
        return jax.nn.relu(score - self.target), {"bb_pae": score}, per_res


def _directional_pae(
    output: StructureOutput, rows: jax.Array, columns: jax.Array, *, reduce_axis: int
) -> tuple[jax.Array, jax.Array]:
    if output.pae is None:
        raise ValueError("directional PAE loss requires pae")
    valid = output.token_mask.astype(bool)
    block = output.pae[rows[:, None], columns[None, :]]
    pair_m = valid[rows, None] & valid[None, columns]
    score = _masked_mean(block, pair_m)
    per_res = jnp.where(pair_m, block, 0).sum(reduce_axis) / jnp.maximum(pair_m.sum(reduce_axis), 1)
    return score, per_res


def _select_rows(rows: jax.Array, idx: tuple[int, ...] | None, name: str) -> jax.Array:
    if idx is None:
        return rows
    if not idx:
        raise ValueError(f"{name} must be nonempty")
    if any(isinstance(i, bool) or not isinstance(i, int) or not -rows.size <= i < rows.size for i in idx):
        raise ValueError(f"{name} indices must be integers in [{-rows.size}, {rows.size})")
    return rows[jnp.asarray(idx)]


class BinderTargetPAE(_ConfidenceLoss):
    """Mean PAE[binder rows, target columns], in Angstroms. `epitope_idx` (indexes into output.target_rows) keeps those
    target columns alone.
    """

    epitope_idx: tuple[int, ...] | None = eqx.field(static=True, default=None)

    def per_residue_score(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, dict[str, Any], jax.Array | None]:
        target = _select_rows(output.target_rows, self.epitope_idx, "epitope_idx")
        score, per_res = _directional_pae(output, output.binder_rows, target, reduce_axis=-1)
        return score, {"bt_pae": score}, per_res


class TargetBinderPAE(_ConfidenceLoss):
    """Mean PAE[target rows, binder columns], in Angstroms. `epitope_idx` (indexes into output.target_rows) keeps those
    target rows alone.
    """

    epitope_idx: tuple[int, ...] | None = eqx.field(static=True, default=None)

    def per_residue_score(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, dict[str, Any], jax.Array | None]:
        target = _select_rows(output.target_rows, self.epitope_idx, "epitope_idx")
        score, per_res = _directional_pae(output, target, output.binder_rows, reduce_axis=0)
        return score, {"tb_pae": score}, per_res


class InterfacePDE(_ConfidenceLoss):
    """Mean of the ``top_k`` smallest valid inter-chain PDE entries in Angstroms (``top_k=1`` is ``min_ipde``;
    ``top_k=None`` averages all valid pairs). Optional ``paratope_idx`` / ``epitope_idx`` restrict binder / target rows.
    """

    top_k: int | None = eqx.field(static=True, default=16)
    epitope_idx: tuple[int, ...] | None = eqx.field(static=True, default=None)
    paratope_idx: tuple[int, ...] | None = eqx.field(static=True, default=None)

    def __post_init__(self) -> None:
        if self.top_k is not None and (
            isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1
        ):
            raise ValueError("top_k must be a positive integer or None")

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(pde=True)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        del sequence, key
        if output.pde is None:
            raise ValueError("InterfacePDE requires pde")
        binder = _select_rows(output.binder_rows, self.paratope_idx, "paratope_idx")
        target = _select_rows(output.target_rows, self.epitope_idx, "epitope_idx")
        valid = output.token_mask.astype(bool)
        pairs = valid[binder, None] & valid[None, target]
        pde = output.pde.astype(jnp.result_type(output.pde.dtype, jnp.float32))
        sym = 0.5 * (pde[binder[:, None], target[None, :]] + pde[target[None, :], binder[:, None]])
        if self.top_k is None:
            score = _masked_mean(sym, pairs)
            min_raw = jnp.where(pairs, jax.lax.stop_gradient(sym), jnp.inf).min(initial=jnp.inf)
        else:
            flat = jnp.where(pairs, sym, jnp.inf).reshape(-1)
            smallest = -jax.lax.top_k(-flat, min(self.top_k, flat.size))[0]
            score = _masked_mean(smallest, jnp.isfinite(smallest))
            min_raw = jax.lax.stop_gradient(smallest[0]) if smallest.size else jnp.asarray(jnp.inf, pde.dtype)
        min_ipde = jnp.where(jnp.isfinite(min_raw), min_raw, 0.0)
        return score, {"ipde": score, "min_ipde": min_ipde}


def _directional_ipsae(
    output: StructureOutput, rows: jax.Array, columns: jax.Array, pae_cutoff: float | None
) -> jax.Array:
    """Dunbrack's protein ipSAE_d0res, with one d0 per alignment row; ``pae_cutoff=None`` keeps every pair."""
    if output.pae is None:
        raise ValueError("directional ipSAE requires pae")
    pae = output.pae[rows[:, None], columns[None, :]]
    valid = output.token_mask.astype(bool)
    pairs = valid[rows, None] & valid[None, columns]
    if pae_cutoff is not None:
        pairs &= pae < pae_cutoff
    count = pairs.sum(-1, keepdims=True)
    d0 = jnp.maximum(1.0, 1.24 * (jnp.maximum(count, 26) - 15) ** (1.0 / 3.0) - 1.8)
    safe_pae = jnp.where(pairs, pae, 0)
    terms = 1 / (1 + jnp.square(safe_pae / d0))
    per_alignment = jnp.where(pairs, terms, 0).sum(-1) / jnp.maximum(count[:, 0], 1)
    # As for ipTM, prevent CUDA reduction reassociation from dropping max's gradient.
    return jax.lax.optimization_barrier(per_alignment).max(initial=0)


class BinderTargetIPSAE(_ConfidenceLoss):
    """Uses mean PAE below the strict cutoff. An empty interface scores zero."""

    pae_cutoff: float | None = 10.0

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        score = _directional_ipsae(output, output.binder_rows, output.target_rows, self.pae_cutoff)
        return -score, {"bt_ipsae": score}


class TargetBinderIPSAE(_ConfidenceLoss):
    pae_cutoff: float | None = 10.0

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        score = _directional_ipsae(output, output.target_rows, output.binder_rows, self.pae_cutoff)
        return -score, {"tb_ipsae": score}


class IPSAE(_ConfidenceLoss):
    pae_cutoff: float | None = 10.0

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        bt = _directional_ipsae(output, output.binder_rows, output.target_rows, self.pae_cutoff)
        tb = _directional_ipsae(output, output.target_rows, output.binder_rows, self.pae_cutoff)
        score = (bt + tb) / 2
        return -score, {"ipsae": score, "bt_ipsae": bt, "tb_ipsae": tb}


class IPSAEMin(_ConfidenceLoss):
    pae_cutoff: float | None = 10.0

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        bt = _directional_ipsae(output, output.binder_rows, output.target_rows, self.pae_cutoff)
        tb = _directional_ipsae(output, output.target_rows, output.binder_rows, self.pae_cutoff)
        score = jnp.minimum(bt, tb)
        return -score, {"ipsae_min": score, "bt_ipsae": bt, "tb_ipsae": tb}


def _row_mask(output: StructureOutput, rows: jax.Array) -> jax.Array:
    """Boolean selector over all tokens for rows, excluding padding."""
    valid = output.token_mask.astype(bool)
    return jnp.zeros(valid.shape[0], bool).at[rows].set(True) & valid


def _predicted_tm(output: StructureOutput, pairs: jax.Array) -> jax.Array:
    if output.pae_logits is None or output.pae_bins is None:
        raise ValueError("predicted TM losses require pae_logits and pae_bins")
    d0 = 1.24 * (jnp.maximum(output.token_mask.astype(bool).sum(), 19) - 15) ** (1.0 / 3.0) - 1.8
    per_bin = 1 / (1 + jnp.square(output.pae_bins) / jnp.square(d0))
    expected = (jax.nn.softmax(output.pae_logits, axis=-1) * per_bin).sum(-1)
    weights = pairs / (1e-8 + pairs.sum(-1, keepdims=True))
    per_alignment = (jnp.where(pairs, expected, 0) * weights).sum(-1)
    # Keep the max and its transpose on the same rounded alignment scores.
    # CUDA/XLA can otherwise fuse/reassociate the reductions differently:
    # the equality mask in max's derivative then selects no alignment.
    return jax.lax.optimization_barrier(per_alignment)


def _interface_pairs(output: StructureOutput) -> jax.Array:
    binder, target = _row_mask(output, output.binder_rows), _row_mask(output, output.target_rows)
    return (binder[:, None] & target[None, :]) | (target[:, None] & binder[None, :])


def _binder_target_iptm(output: StructureOutput) -> jax.Array:
    return _predicted_tm(output, _interface_pairs(output))[output.binder_rows].max()


class IPTMLoss(_ConfidenceLoss):
    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(pae_logits=True)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        score = _predicted_tm(output, _interface_pairs(output)).max()
        return -score, {"iptm": score}


class BinderTargetIPTM(_ConfidenceLoss):
    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(pae_logits=True)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        score = _binder_target_iptm(output)
        return -score, {"bt_iptm": score}


class OffTargetIPTM(_ConfidenceLoss):
    """Hinge on BinderTargetIPTM's score for a target the binder must not bind: `max(0, iptm - ceiling)`.

    `bayesian_optimize` treats it as the constraint `iptm <= ceiling`.
    """

    ceiling: float

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(pae_logits=True)

    def constraint_spec(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, jax.Array | float, dict[str, Any]]:
        score = _binder_target_iptm(output)
        return score, self.ceiling, {"off_target_iptm": score}

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        score = _binder_target_iptm(output)
        return jnp.maximum(score - self.ceiling, 0.0), {"off_target_iptm": score}


class BinderPTMLoss(_ConfidenceLoss):
    channel: ClassVar[str] = "fold"

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(pae_logits=True)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        binder = _row_mask(output, output.binder_rows)
        score = _predicted_tm(output, binder[:, None] & binder[None, :])[output.binder_rows].max()
        return -score, {"binder_ptm": score}


class pTMEnergy(_ConfidenceLoss):  # noqa: N801 - public loss name
    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(pae_logits=True)

    def per_residue_score(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, dict[str, Any], jax.Array | None]:
        if output.pae_logits is None or output.pae_bins is None:
            raise ValueError("pTMEnergy requires pae_logits and pae_bins")
        valid = output.token_mask.astype(bool)
        d0 = 1.24 * (jnp.maximum(valid.sum(), 19) - 15) ** (1.0 / 3.0) - 1.8
        per_bin = 1 / (1 + jnp.square(output.pae_bins) / jnp.square(d0))
        energy = jax.scipy.special.logsumexp(jax.nn.log_softmax(output.pae_logits, axis=-1), b=per_bin, axis=-1)
        binder, target = output.binder_rows, output.target_rows
        pairs = valid[binder, None] & valid[None, target]
        bt_block = energy[binder[:, None], target[None, :]]
        tb_block = energy[target[:, None], binder[None, :]]
        binder_target = _masked_mean(bt_block, pairs)
        target_binder = _masked_mean(tb_block, pairs.T)
        loss = -(binder_target + target_binder) / 2
        bt_res = jnp.where(pairs, bt_block, 0).sum(-1) / jnp.maximum(pairs.sum(-1), 1)
        tb_res = jnp.where(pairs.T, tb_block, 0).sum(0) / jnp.maximum(pairs.sum(-1), 1)
        return loss, {"pTMEnergy": loss}, -0.5 * (bt_res + tb_res)


@functools.cache
def _natural_marginals() -> tuple[np.ndarray, np.ndarray]:
    """UniRef50 amino-acid [20] and adjacent-pair [20, 20] frequencies, each summing to 1."""
    with np.load(Path(__file__).with_name("uniref50_marginals.npz")) as data:
        return data["unigram"].astype(np.float32), data["bigram"].astype(np.float32)


class _SequenceLoss(OutputLoss):
    channel: ClassVar[str] = "fold"

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements()


class UnigramExcess(_SequenceLoss):
    natural: jax.Array = eqx.field(default_factory=lambda: jnp.asarray(_natural_marginals()[0]))

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        excess = (jax.nn.relu(sequence.mean(0) - self.natural) ** 2).sum()
        return excess, {"unigram_excess": excess}


class BigramExcess(_SequenceLoss):
    """UnigramExcess for adjacent pairs: relu(f[a, b] - natural[a, b])^2, summed."""

    natural: jax.Array = eqx.field(default_factory=lambda: jnp.asarray(_natural_marginals()[1]))

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        if sequence.shape[0] < 2:
            raise ValueError("BigramExcess requires at least two positions")
        pairs = jnp.einsum("ia,ib->ab", sequence[:-1], sequence[1:]) / (sequence.shape[0] - 1)
        excess = (jax.nn.relu(pairs - self.natural) ** 2).sum()
        return excess, {"bigram_excess": excess}
