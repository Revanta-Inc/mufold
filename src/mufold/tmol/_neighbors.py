import jax
import jax.numpy as jnp
from jaxtyping import Array


def pair_capacity(n_atoms: int, count: int, per_atom: int) -> int:
    """Bound potential scratch linearly; dense configurations use an exact fallback."""
    return min(count, 1 << max(0, (per_atom * n_atoms - 1).bit_length()))


def spatial_pairs(
    coordinates: Array, i: Array, j: Array, eligible: Array, cutoff: Array, capacity: int
) -> tuple[Array, Array, Array]:
    # Selection has zero coordinate derivative. Rebuild every evaluation rather
    # than retaining a neighbor list that can become stale during minimization.
    near = eligible & (jnp.sum((coordinates[i] - coordinates[j]) ** 2, -1) < cutoff**2)
    selected, fits = compact_indices(near, capacity)
    # Padding is the invalid self-pair (0, 0), never a repeated real interaction.
    left = jnp.concatenate((i, jnp.zeros(1, i.dtype)))[selected]
    right = jnp.concatenate((j, jnp.zeros(1, j.dtype)))[selected]
    return left, right, fits


def compact_indices(mask: Array, capacity: int) -> tuple[Array, Array]:
    return jnp.nonzero(mask, size=capacity, fill_value=len(mask))[0], jnp.sum(mask) <= capacity


def neighbor_pairs(
    coordinates: Array,
    i: Array,
    j: Array,
    region_a: Array,
    region_b: Array,
    cutoff: Array,
    capacity: int,
    reference: Array,
    reference_i: Array,
    reference_j: Array,
    radius: Array,
) -> tuple[Array, Array, Array]:
    def select(left: Array, right: Array) -> tuple[Array, Array, Array]:
        eligible = (region_a[left] & region_b[right]) | (region_b[left] & region_a[right])
        return spatial_pairs(coordinates, left, right, eligible, cutoff, capacity)

    if not len(reference):
        return select(i, j)
    # A Verlet shell is valid only while the two largest possible atom motions
    # cannot bring an omitted pair into range. Changed cutoffs are checked too.
    displacement = jnp.sqrt(jnp.max(jnp.sum((jax.lax.stop_gradient(coordinates) - reference) ** 2, -1)))
    safe = 2 * displacement + cutoff + 1e-4 <= radius
    return jax.lax.cond(safe, lambda: select(reference_i, reference_j), lambda: select(i, j))
