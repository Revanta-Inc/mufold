from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from mufold.models.proton_potts.model import PottsContext, candidate_energies, energy


@dataclass(frozen=True)
class PlacementPin:
    position: int  # protein row, across all chains
    protonation_type: str
    prot_idx: int
    dep_idxs: tuple[int, ...]
    res_id: int


@jax.jit
def block_potentials(context: PottsContext, sequence: Array, block: Array) -> tuple[Array, Array]:
    """Unary [B,V] plus pair [B,B,V,V], oriented with the first block index lower."""
    unary = candidate_energies(context, sequence)[block]
    b, v = len(block), context.etab.shape[-1]
    pairs = jnp.zeros((b, b, v, v), context.etab.dtype)
    for i in range(b):
        p = block[i]
        for j in range(i + 1, b):
            q = block[j]
            forward = jnp.sum(context.etab[p, 1:] * (context.E_idx[p, 1:] == q)[:, None, None], axis=0)
            reverse = jnp.sum(context.etab[q, 1:] * (context.E_idx[q, 1:] == p)[:, None, None], axis=0).T
            pair = forward + reverse
            pairs = pairs.at[i, j].set(pair)
            unary = unary.at[i].add(-pair[:, sequence[q]])
            unary = unary.at[j].add(-pair[sequence[p], :])
    return unary, pairs


@jax.jit
def joint_table(unary: Array, pairs: Array) -> Array:
    """All V**B assignments without constructing full-length candidate sequences."""
    b, v = unary.shape
    result = jnp.zeros((v,) * b, unary.dtype)
    for i in range(b):
        shape = [1] * b
        shape[i] = v
        result = result + unary[i].reshape(shape)
        for j in range(i + 1, b):
            pair_shape = shape.copy()
            pair_shape[j] = v
            result = result + pairs[i, j].reshape(pair_shape)
    return result


@jax.jit
def _selective_unary(context: PottsContext, center: Array, protonated: Array, deprotonated: Array) -> Array:
    """The center gap's additive contribution from each neighboring residue."""
    etab, idx = context.etab, context.E_idx
    n, _, v, _ = etab.shape
    outgoing = etab[center, 1:, protonated, :] - etab[center, 1:][:, deprotonated].mean(1)
    result = jnp.zeros((n, v), etab.dtype).at[idx[center, 1:]].add(outgoing)
    incoming = etab[:, 1:, :, protonated] - etab[:, 1:, :, deprotonated].mean(-1)
    result += (incoming * (idx[:, 1:] == center)[..., None]).sum(1)
    return result.at[center].set(0)


def selective_unary(context: PottsContext, pins: tuple[PlacementPin, ...]) -> Array:
    terms = jnp.zeros((len(context.E_idx), context.etab.shape[-1]), context.etab.dtype)
    for pin in pins:
        terms += _selective_unary(
            context, jnp.asarray(pin.position), jnp.asarray(pin.prot_idx), jnp.asarray(pin.dep_idxs)
        )
    return terms


def selective_energy(context: PottsContext, sequence: Array, pins: tuple[PlacementPin, ...]) -> Array:
    s = jnp.asarray(sequence)
    for pin in pins:
        s = s.at[pin.position].set(pin.prot_idx)
    candidates = candidate_energies(context, s)
    return sum(
        (candidates[p.position, p.prot_idx] - candidates[p.position, jnp.asarray(p.dep_idxs)].mean() for p in pins),
        jnp.asarray(0.0),
    )


def reweighted(context: PottsContext, self_weight: float) -> PottsContext:
    return context._replace(etab=context.etab.at[:, 0].multiply(self_weight))


def gibbs_sample(
    context: PottsContext,
    sequence: Array,
    free_mask: Array,
    allowed: Array,
    key: Array,
    *,
    temperature: float = 0.1,
    max_sweeps: int = 50,
) -> tuple[Array, Array]:
    if temperature < 0 or not np.isfinite(temperature) or max_sweeps < 1:
        raise ValueError("temperature must be finite and nonnegative and max_sweeps positive")
    n, _, v, _ = context.etab.shape
    if np.shape(sequence) != (n,) or np.shape(free_mask) != (n,) or np.shape(allowed) != (v,):
        raise ValueError("Expected sequence/free_mask [L] and allowed [V]")
    if not np.asarray(allowed).any():
        raise ValueError("At least one token must be allowed")
    return _gibbs(
        context,
        jnp.asarray(sequence),
        jnp.asarray(free_mask, bool) & context.E_mask.any(-1),
        jnp.asarray(allowed),
        key,
        temperature,
        max_sweeps,
    )


@jax.jit
def _gibbs(
    context: PottsContext,
    sequence: Array,
    free_mask: Array,
    allowed: Array,
    key: Array,
    temperature: float,
    max_sweeps: int,
) -> tuple[Array, Array]:
    def sweep(state: tuple) -> tuple:
        s, rng, count, _ = state
        rng, order_key = jax.random.split(rng)

        def move(carry: tuple, position: Array) -> tuple:
            current, rng = carry
            rng, choice_key = jax.random.split(rng)
            row = jnp.where(allowed, candidate_energies(context, current)[position], jnp.inf)
            chosen = jax.lax.cond(
                temperature > 0,
                lambda: jax.random.categorical(choice_key, -row / temperature),
                lambda: jnp.argmin(row),
            )
            current = current.at[position].set(jnp.where(free_mask[position], chosen, current[position]))
            return (current, rng), None

        (new, rng), _ = jax.lax.scan(move, (s, rng), jax.random.permutation(order_key, len(s)))
        return new, rng, count + 1, jnp.any(new != s)

    final = jax.lax.while_loop(lambda state: (state[2] < max_sweeps) & state[3], sweep, (sequence, key, 0, True))
    return final[0], energy(context, final[0])
