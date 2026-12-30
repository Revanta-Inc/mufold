from collections.abc import Mapping
from typing import Any

import equinox as eqx
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import PRNGKeyArray

from mufold.convert import cast_projections, check_weight_precision
from mufold.models.rfd4.model import RFD4
from mufold.models.rfd4.search import RFD4Sample, RFD4Trajectory
from mufold.nn.precision import Precision, autocast, precision_dtype, resolve_precision
from mufold.nn.scan import Stacked, stack_blocks
from mufold.nn.stages import StageCache, partition_params, stage_compiler_options, staged_executables

__all__ = ["prepare", "sample"]
_CACHE = StageCache()


def prepare(model: RFD4, *, stacked: bool = True, dtype: Any = None) -> RFD4:
    """Build a stacked/scanned runtime view after loading the checkpoint, without mutation."""
    if not stacked:
        return cast_projections(model, dtype)

    def stack(blocks: Any) -> Any:
        if isinstance(blocks, Stacked):
            return blocks
        indices = tuple(i for i, block in enumerate(blocks) if block is not None)
        selected = [blocks[i] for i in indices]
        return Stacked(*stack_blocks(selected, "RFD4"), checkpoint_indices=indices) if selected else []

    prepared = eqx.tree_at(
        lambda m: (
            m.nn.transformer_layers,
            m.nn.pair_update_layers,
            m.autoencoder.encoder.transformer_layers,
            m.autoencoder.encoder.pair_update_layers,
            m.autoencoder.decoder.transformer_layers,
            m.autoencoder.decoder.pair_update_layers,
        ),
        model,
        replace_fn=stack,
    )
    return cast_projections(prepared, dtype)


def _bind(static: Any, options: Mapping[str, Any]) -> tuple:
    dtype = precision_dtype(options["precision"])

    def initial(params: Any, key: PRNGKeyArray) -> Any:
        with autocast(dtype):
            return eqx.combine(params, static).init(key=key)

    def advance(params: Any, state: Any, key: PRNGKeyArray) -> Any:
        run = eqx.combine(params, static)
        with autocast(dtype):
            return run.advance(state, jnp.int32(0), jnp.int32(run.num_steps), key=key)

    def decode(params: Any, state: Any) -> Any:
        with autocast(dtype):
            return eqx.combine(params, static).output(state)

    return initial, advance, decode


def _executables(
    run: RFD4Trajectory, initial: PRNGKeyArray, steps: PRNGKeyArray, *, precision: Precision, autotune_all: bool = False
) -> tuple:
    check_weight_precision(run.model, precision)
    return staged_executables(
        _CACHE,
        run,
        (initial, steps),
        {"precision": precision},
        bind=_bind,
        options=stage_compiler_options(3, autotune_all=autotune_all),
        plan=lambda params, arrays: (
            lambda outs: (params, arrays[0]),
            lambda outs: (params, outs[0], arrays[1]),
            lambda outs: (params, outs[1]),
        ),
        token_count=len(run.features["padding_mask"]),
    )


@hpf_jax.filter_jit
def _sample(run: RFD4Trajectory, initial: PRNGKeyArray, steps: PRNGKeyArray, precision: Precision) -> RFD4Sample:
    with autocast(precision_dtype(precision)):
        return run.output(run.advance(run.init(key=initial), jnp.int32(0), jnp.int32(run.num_steps), key=steps))


def sample(
    run: RFD4Trajectory,
    initial: PRNGKeyArray,
    steps: PRNGKeyArray,
    *,
    precision: Precision | None = None,
    staged: bool = True,
) -> RFD4Sample:
    """Generate using separate compiled stages by default."""
    precision = resolve_precision(precision)
    check_weight_precision(run.model, precision)
    if not staged:
        return _sample(run, initial, steps, precision)
    initial_fn, advance_fn, decode_fn = _executables(run, initial, steps, precision=precision)
    params, _ = partition_params(run)
    return hpf_jax.to_jax(decode_fn(params, advance_fn(params, initial_fn(params, initial), steps)))
