from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from mufold.models.proton_potts.model import PottsContext, candidate_energies, energy
from mufold.models.proton_potts.potts import joint_table


class BlockTables(NamedTuple):
    rows: Array
    sizes: Array
    fields: Array
    outgoing_idx: Array
    outgoing: Array
    incoming_idx: Array
    incoming: Array
    pairs: Array


@jax.jit
def _tables(
    context: PottsContext, rows: Array, sizes: Array, sources: Array, slots: Array, present: Array
) -> BlockTables:
    b = rows.shape[1]
    active = jnp.arange(b)[None] < sizes[:, None]
    out_idx = context.E_idx[rows, 1:]
    out = context.etab[rows, 1:]
    inside = (out_idx[..., None] == rows[:, None, None, :]) & active[:, None, None, :]
    pairs = jnp.zeros((*rows.shape, b, 30, 30), out.dtype)
    for i in range(b):
        for j in range(i + 1, b):
            forward = (out[:, i] * (out_idx[:, i] == rows[:, j, None])[..., None, None]).sum(1)
            reverse = (out[:, j] * (out_idx[:, j] == rows[:, i, None])[..., None, None]).sum(1)
            pair = (forward + reverse.swapaxes(-1, -2)) * (active[:, i] & active[:, j])[:, None, None]
            pairs = pairs.at[:, i, j].set(pair)
    out = out * (active[..., None] & ~inside.any(-1))[..., None, None]
    incoming = context.etab[sources, slots]
    internal = ((sources[..., None] == rows[:, None, None, :]) & active[:, None, None, :]).any(-1)
    incoming *= (present & ~internal & active[..., None])[..., None, None]
    fields = jnp.diagonal(context.etab[rows, 0], axis1=-2, axis2=-1) * active[..., None]
    return BlockTables(rows, sizes, fields, out_idx, out, sources, incoming, pairs)


def prepare_tables(context: PottsContext, blocks: list[tuple[int, ...]]) -> BlockTables:
    """Pack variable-length blocks and directed incoming adjacency on the host."""
    idx = np.asarray(context.E_idx)
    width = max(map(len, blocks))
    rows = np.zeros((len(blocks), width), np.int32)
    sizes = np.asarray([len(block) for block in blocks], np.int32)
    incoming: list[list[tuple[int, int]]] = [[] for _ in idx]
    for source in range(len(idx)):
        for slot in range(1, idx.shape[1]):
            target = int(idx[source, slot])
            if target != source:
                incoming[target].append((source, slot))
    degree = max(1, max(len(incoming[p]) for block in blocks for p in block))
    sources = np.zeros((*rows.shape, degree), np.int32)
    slots = np.zeros_like(sources)
    present = np.zeros_like(sources, bool)
    for i, block in enumerate(blocks):
        rows[i, : len(block)] = block
        for j, position in enumerate(block):
            for k, (source, slot) in enumerate(incoming[position]):
                sources[i, j, k], slots[i, j, k], present[i, j, k] = source, slot, True
    return _tables(context, *(jnp.asarray(x) for x in (rows, sizes, sources, slots, present)))


def _unary(tables: BlockTables, sequence: Array, block_index: Array, self_weight: float | Array) -> Array:
    outgoing = jnp.take_along_axis(
        tables.outgoing[block_index], sequence[tables.outgoing_idx[block_index]][..., None, None], axis=-1
    )[..., 0].sum(1)
    incoming = jnp.take_along_axis(
        tables.incoming[block_index], sequence[tables.incoming_idx[block_index]][..., None, None], axis=-2
    )[..., 0, :].sum(1)
    return self_weight * tables.fields[block_index] + outgoing + incoming


def _joint(unary: Array, pairs: Array, allowed: Array, size: int) -> Array:
    u = unary[:size, allowed]
    p = pairs[:size, :size, allowed, :][..., allowed]
    return joint_table(u, p).reshape(-1)


def _std(values: Array, rows: Array) -> Array:
    weights = jnp.broadcast_to(rows[:, None], values.shape)
    count = weights.sum()
    mean = jnp.where(weights, values, 0).sum() / jnp.maximum(count, 1)
    var = jnp.where(weights, (values - mean) ** 2, 0).sum() / jnp.maximum(count, 1)
    return jnp.where(count > 0, jnp.maximum(jnp.sqrt(var), 1e-6), 1.0)


def _scales(
    context: PottsContext,
    tables: BlockTables,
    sequence: Array,
    selection: Array,
    allowed: Array,
    self_weight: float | Array,
    mode: str,
) -> tuple[Array, Array]:
    ds = selection - selection[jnp.arange(len(sequence)), sequence][:, None]
    if mode == "single_mutation":
        # Single-mutation costs use the unweighted energy scale.
        values = candidate_energies(context, sequence)
        values -= values[jnp.arange(len(sequence)), sequence][:, None]
        rows = tables.rows[:, 0]
        dh, delta_sel = values[rows][:, allowed], ds[rows][:, allowed]
        nonzero = jnp.abs(delta_sel).sum(1) > 0
        return _std(dh, jnp.ones(len(rows), bool)), _std(delta_sel, nonzero | ~nonzero.any())

    def variance(i: Array) -> tuple[Array, Array, Array, Array]:
        unary = _unary(tables, sequence, i, self_weight)
        pair = tables.pairs[i]
        selective = ds[tables.rows[i]]

        def for_size(size: int):  # noqa: ANN202 -- static branch factory
            def evaluate() -> tuple[Array, Array, Array, Array]:
                values = _joint(unary, pair, allowed, size)
                sels = _joint(selective, jnp.zeros_like(pair), allowed, size)
                varied = jnp.abs(selective[:size, allowed]).sum() > 0
                return values.var(), sels.var(), jnp.asarray(values.size > 1), varied & (values.size > 1)

            return evaluate

        return jax.lax.switch(tables.sizes[i] - 1, tuple(for_size(s) for s in range(1, tables.rows.shape[1] + 1)))

    # A scan avoids materializing [number_of_blocks,V**B] distributions.
    def accumulate(carry: Array, i: Array) -> tuple[Array, None]:
        vh, vs, use_h, use_s = variance(i)
        return carry + jnp.array([vh * use_h, vs * use_s, use_h, use_s]), None

    sums, _ = jax.lax.scan(accumulate, jnp.zeros(4), jnp.arange(len(tables.rows)))
    scales = jnp.where(sums[2:] > 0, jnp.maximum(jnp.sqrt(sums[:2] / jnp.maximum(sums[2:], 1)), 1e-6), 1.0)
    return scales[0], scales[1]


@partial(jax.jit, static_argnames=("mode", "max_rounds", "record", "greedy"))
def descend(
    context: PottsContext,
    tables: BlockTables,
    sequence: Array,
    selection: Array,
    allowed: Array,
    key: Array,
    self_weight: float,
    combined_lambda: float,
    temperature: float,
    *,
    mode: str,
    max_rounds: int,
    record: bool,
    greedy: bool,
) -> tuple:
    sd_h, sd_sel = _scales(context, tables, sequence, selection, allowed, self_weight, mode)
    wh, ws = (1 - combined_lambda) / sd_h, combined_lambda / sd_sel
    width = tables.rows.shape[1]
    history = jnp.zeros((max_rounds * len(tables.rows) + 1 if record else 0, len(sequence)), jnp.int32)
    if record:
        history = history.at[0].set(sequence)

    def sweep(state: tuple) -> tuple:
        s, rng, rounds, _, history, count = state

        def move(carry: tuple, i: Array) -> tuple[tuple, None]:
            current, rng, changed, history, count = carry
            rng, draw_key = jax.random.split(rng)
            unary = wh * _unary(tables, current, i, self_weight) + ws * selection[tables.rows[i]]
            pairs = wh * tables.pairs[i]

            def for_size(size: int):  # noqa: ANN202 -- static branch factory
                def choose() -> Array:
                    values = _joint(unary, pairs, allowed, size)
                    if greedy:
                        choice = jnp.argmin(values)
                    else:
                        choice = jax.random.categorical(draw_key, -(values - values.min()) / temperature)
                    assignment = allowed[jnp.asarray(jnp.unravel_index(choice, (len(allowed),) * size))]
                    return jnp.pad(assignment, (0, width - size))

                return choose

            assignment = jax.lax.switch(tables.sizes[i] - 1, tuple(for_size(s) for s in range(1, width + 1)))
            active = jnp.arange(width) < tables.sizes[i]
            difference = jnp.any(active & (current[tables.rows[i]] != assignment))
            # Conditional per-slot writes avoid padded rows overwriting a real row.
            for j in range(width):
                row = tables.rows[i, j]
                current = current.at[row].set(jnp.where(active[j], assignment[j], current[row]))
            if record:
                history = jax.lax.cond(difference, lambda h: h.at[count].set(current), lambda h: h, history)
                count += difference.astype(jnp.int32)
            return (current, rng, changed | difference, history, count), None

        (s, rng, changed, history, count), _ = jax.lax.scan(
            move, (s, rng, jnp.asarray(False), history, count), jnp.arange(len(tables.rows))
        )
        return s, rng, rounds + 1, changed, history, count

    final = jax.lax.while_loop(
        lambda state: (state[2] < max_rounds) & state[3],
        sweep,
        (sequence, key, jnp.asarray(0), jnp.asarray(True), history, jnp.asarray(1 if record else 0)),
    )
    return final[0], final[2], ~final[3], sd_h, sd_sel, final[4], final[5]


@jax.jit
def readouts(
    context: PottsContext,
    sequences: Array,
    selection: Array,
    offset: Array,
    self_weight: float,
    combined_lambda: float,
    sd_h: Array,
    sd_sel: Array,
) -> tuple[Array, Array, Array]:
    h = jax.vmap(energy, in_axes=(None, 0))(context, sequences)
    sel = selection[jnp.arange(sequences.shape[1])[None], sequences].sum(1) + offset
    weighted = context._replace(etab=context.etab.at[:, 0].multiply(self_weight))
    stability = jax.vmap(energy, in_axes=(None, 0))(weighted, sequences)
    return h, sel, (1 - combined_lambda) / sd_h * stability + combined_lambda / sd_sel * sel
