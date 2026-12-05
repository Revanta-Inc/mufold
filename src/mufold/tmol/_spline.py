from itertools import product

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array


def periodic_spline(tables: Array, coordinates: Array, table_indices: Array) -> Array:
    """Evaluate indexed 2-D/3-D coefficient grids without gathering entire grids."""
    ndim = coordinates.shape[-1]
    integer = jnp.floor(coordinates)
    fraction = coordinates - integer
    w3 = fraction**3 / 6
    w0 = 1 / 6 + 0.5 * fraction * (fraction - 1) - w3
    w2 = fraction + w0 - 2 * w3
    w1 = 1 - w0 - w2 - w3
    weights = jnp.stack((w0, w1, w2, w3), axis=-1)
    corners = jnp.asarray(np.asarray(list(product(range(4), repeat=ndim)), np.int32))
    indices = integer.astype(jnp.int32)[:, None, :] - 1 + corners[None]
    indices %= jnp.asarray(tables.shape[1:], jnp.int32)
    values = tables[(table_indices[:, None], *(indices[..., dim] for dim in range(ndim)))]
    corner_weights = jnp.ones(values.shape, coordinates.dtype)
    for dim in reversed(range(ndim)):
        corner_weights *= weights[:, dim, corners[:, dim]]
    return jnp.sum(corner_weights * values, axis=-1)
