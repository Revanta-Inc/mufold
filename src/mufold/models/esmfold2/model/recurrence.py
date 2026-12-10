from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from mufold.models.esmfold2.config import ModelConfig, MsaEncoderConfig
from mufold.models.esmfold2.model.common import TrunkDraws
from mufold.models.esmfold2.model.msa import (
    ExperimentalMSAEncoder,
    MSAEncoder,
    apply_msa_column_masking,
    draw_msa_column_keep,
    draw_msa_row_indices,
    prepare_msa_inputs,
    subsample_msa,
)
from mufold.nn.kernels import TriangleKernel
from mufold.nn.recycling import EmbeddedInputs, RecyclingState, recycle

__all__ = ["MsaLoop", "build_msa_encoder", "draw_msa", "msa_loop", "scan_loops", "starting_pair"]


def build_msa_encoder[E: (MSAEncoder, ExperimentalMSAEncoder)](
    cls: type[E], config: ModelConfig, key: PRNGKeyArray
) -> E | None:
    """A `cls` encoder of the config's MSA section, None when it is disabled."""
    msa = config.msa_encoder
    if not msa.enabled:
        return None
    return cls(
        msa.hidden_size,
        config.pairwise_hidden_size,
        config.single_inputs_size,
        msa.outer_hidden_size,
        msa.num_hidden_layers,
        msa.num_attention_heads,
        msa.head_width,
        key=key,
    )


def draw_msa(
    encoder: MSAEncoder | ExperimentalMSAEncoder | None,
    config: MsaEncoderConfig,
    key_column: PRNGKeyArray,
    key_rows: PRNGKeyArray,
    n_tokens: int,
    steps: int,
    *,
    depth: int | None,
    max_depth: int | None,
    column_mask_rate: float | None,
    valid_rows: Array | None = None,
) -> tuple[Array | None, Array | None]:
    """The column mask (drawn once, shared by every loop) and one row subsample per loop `[steps, k]`."""
    if encoder is None or depth is None:
        return None, None
    cap = config.max_depth if max_depth is None else max_depth
    rate = config.column_mask_rate if column_mask_rate is None else column_mask_rate
    column = draw_msa_column_keep(key_column, n_tokens, rate)
    if cap is None or depth <= 1 or depth <= cap:
        rows = jnp.broadcast_to(jnp.arange(depth), (steps, depth))
    else:
        rows = jax.vmap(lambda k: draw_msa_row_indices(k, depth, cap, valid_rows=valid_rows))(
            jax.random.split(key_rows, steps)
        )
    return column, rows


class MsaLoop(NamedTuple):
    """The MSA encoder and the column-masked alignment of a trunk (depth-first ``[M, L]``)."""

    encoder: MSAEncoder | ExperimentalMSAEncoder
    msa: Array
    mask: Array
    has_deletion: Array | None
    deletion_value: Array | None

    def encode(
        self,
        rows: Array,
        pair: Array,
        inputs: EmbeddedInputs,
        kernel: TriangleKernel,
        *,
        remat: bool = False,
        prepared: Any = None,
    ) -> Array:
        assert inputs.token_mask is not None
        msa, mask, deletion, value = subsample_msa(rows, self.msa, self.mask, self.has_deletion, self.deletion_value)
        assert msa is not None
        if msa.ndim == 2:
            # Keep integer MSA compact through the encoder's weight-table gather instead of expanding [L, M, 33].
            mask_t = (
                jnp.broadcast_to(
                    inputs.token_mask.astype(jnp.float32)[:, None], (inputs.token_mask.shape[0], msa.shape[0])
                )
                if mask is None
                else mask.T.astype(jnp.float32)
            )
            zeros = jnp.zeros(mask_t.shape, jnp.float32)
            hd = zeros if deletion is None else deletion.T.astype(jnp.float32)
            dv = zeros if value is None else value.T.astype(jnp.float32)
            out = self.encoder(
                pair, inputs.s_inputs, msa.T, hd, dv, mask_t, kernel=kernel, remat=remat, prepared=prepared
            )
        else:
            mi = prepare_msa_inputs(msa, mask, deletion, value, inputs.token_mask)
            out = self.encoder(
                pair,
                inputs.s_inputs,
                mi.msa_oh,
                mi.has_deletion,
                mi.deletion_value,
                mi.msa_attention_mask,
                kernel=kernel,
                remat=remat,
                prepared=prepared,
            )
        return out.astype(pair.dtype)


def msa_loop(
    encoder: MSAEncoder | ExperimentalMSAEncoder | None,
    f: Mapping[str, Any],
    draws: TrunkDraws,
    token_mask: Array,
    steps: int,
) -> tuple[MsaLoop | None, Array]:
    """The column-masked alignment of a feature dict, and the scan input of the loops."""
    if encoder is None or f.get("msa") is None:
        return None, jnp.arange(steps)
    if draws.msa_row_indices is None:
        raise ValueError("an MSA needs `draws.msa_row_indices` (see draw_trunk)")
    msa = jnp.asarray(f["msa"])
    mask = f.get("msa_attention_mask")
    mask = jnp.broadcast_to(token_mask[None, :] > 0, msa.shape[:2]) if mask is None else jnp.asarray(mask).astype(bool)
    if draws.msa_column_keep is not None:
        mask = apply_msa_column_masking(mask, draws.msa_column_keep)
    has_deletion, deletion_value = f.get("has_deletion"), f.get("deletion_value")
    loop = MsaLoop(
        encoder,
        msa,
        mask,
        None if has_deletion is None else jnp.asarray(has_deletion),
        None if deletion_value is None else jnp.asarray(deletion_value),
    )
    return loop, draws.msa_row_indices


def scan_loops(
    step: Callable[[Array, Any], tuple[Array, None]], carry: Array, xs: Any, *, steps: int, stop_gradient: bool
) -> Array:
    return recycle(lambda c, x: step(c, x)[0], carry, steps, xs, stop_gradient=stop_gradient)


def starting_pair(
    initial_state: RecyclingState | None, z_like: Array | jax.ShapeDtypeStruct, *, stop_gradient: bool
) -> Array | None:
    """The pair stream a recurrence starts from, taken from `initial_state`; None without one."""
    if initial_state is None:
        return None
    if initial_state.s is not None:
        raise ValueError("this trunk carries only the pair stream; the initial_state has a single representation")
    if initial_state.z.shape != z_like.shape:
        raise ValueError(f"initial_state has shape {initial_state.z.shape}; the trunk carries {z_like.shape}")
    start = initial_state.z.astype(z_like.dtype)
    return jax.lax.stop_gradient(start) if stop_gradient else start
