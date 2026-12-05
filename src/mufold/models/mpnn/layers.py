from collections.abc import Mapping

import jax
import jax.numpy as jnp
from jax import Array

from mufold.nn.precision import cast

Params = Mapping[str, Array]


def linear(x: Array, p: Params, name: str) -> Array:
    name = name.lstrip(".")
    dtype = jnp.result_type(x, p[f"{name}.weight"])
    x, w, bias = cast(x, p[f"{name}.weight"], p.get(f"{name}.bias"))
    y = x @ w.T
    return (y if bias is None else y + bias).astype(dtype)


def norm(x: Array, p: Params, name: str) -> Array:
    name = name.lstrip(".")
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(var + 1e-5) * p[f"{name}.weight"] + p[f"{name}.bias"]


def gather_nodes(x: Array, idx: Array) -> Array:
    """Gather nodes of [B,L,H] at [B,...] indices."""
    return jax.vmap(lambda a, i: a[i])(x, idx)


def dense(x: Array, p: Params, prefix: str) -> Array:
    return linear(jax.nn.gelu(linear(x, p, f"{prefix}.W_in"), approximate=False), p, f"{prefix}.W_out")


def enc_layer(
    h_v: Array,
    h_e: Array,
    e_idx: Array,
    p: Params,
    prefix: str,
    mask_v: Array | None = None,
    mask_e: Array | None = None,
) -> tuple[Array, Array]:
    neighbors = gather_nodes(h_v, e_idx)
    h_ev = jnp.concatenate((jnp.broadcast_to(h_v[:, :, None], neighbors.shape), h_e, neighbors), -1)
    msg = linear(
        jax.nn.gelu(
            linear(jax.nn.gelu(linear(h_ev, p, f"{prefix}.W1"), approximate=False), p, f"{prefix}.W2"),
            approximate=False,
        ),
        p,
        f"{prefix}.W3",
    )
    if mask_e is not None:
        msg = msg * mask_e[..., None]
    h_v = norm(h_v + jnp.sum(msg, axis=-2) / 30.0, p, f"{prefix}.norm1")
    h_v = norm(h_v + dense(h_v, p, f"{prefix}.dense"), p, f"{prefix}.norm2")
    if mask_v is not None:
        h_v = h_v * mask_v[..., None]
    neighbors = gather_nodes(h_v, e_idx)
    h_ev = jnp.concatenate((jnp.broadcast_to(h_v[:, :, None], neighbors.shape), h_e, neighbors), -1)
    msg = linear(
        jax.nn.gelu(
            linear(jax.nn.gelu(linear(h_ev, p, f"{prefix}.W11"), approximate=False), p, f"{prefix}.W12"),
            approximate=False,
        ),
        p,
        f"{prefix}.W13",
    )
    h_e = norm(h_e + msg, p, f"{prefix}.norm3")
    return h_v, h_e


def dec_layer(
    h_v: Array,
    h_e: Array,
    p: Params,
    prefix: str,
    mask_v: Array | None = None,
    mask_e: Array | None = None,
) -> Array:
    h_ev = jnp.concatenate((jnp.broadcast_to(h_v[..., None, :], (*h_e.shape[:-1], h_v.shape[-1])), h_e), -1)
    msg = linear(
        jax.nn.gelu(
            linear(jax.nn.gelu(linear(h_ev, p, f"{prefix}.W1"), approximate=False), p, f"{prefix}.W2"),
            approximate=False,
        ),
        p,
        f"{prefix}.W3",
    )
    if mask_e is not None:
        msg = msg * mask_e[..., None]
    h_v = norm(h_v + jnp.sum(msg, axis=-2) / 30.0, p, f"{prefix}.norm1")
    h_v = norm(h_v + dense(h_v, p, f"{prefix}.dense"), p, f"{prefix}.norm2")
    return h_v if mask_v is None else h_v * mask_v[..., None]


def positional_encoding(offset: Array, same_chain: Array, p: Params) -> Array:
    idx = jnp.where(same_chain, jnp.clip(offset + 32, 0, 64), 65)
    name = "graph_featurization_module.positional_embedding.embed_positional_features"
    # A one-hot matmul is equivalent to direct row selection and wastes work.
    return p[f"{name}.weight"].T[idx] + p[f"{name}.bias"]
