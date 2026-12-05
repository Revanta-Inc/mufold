import math

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.genie3.frames import T, masked_pair
from mufold.nn._init import InitName
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.transition import PairTransition

__all__ = [
    "BackboneUpdate",
    "InvariantPointAttention",
    "PairTransition",
    "ReducedInvariantPointAttention",
    "RelposEmbedder",
    "StructureTransition",
    "StructureTransitionLayer",
    "binned_one_hot",
    "linear",
    "sinusoidal_encoding",
]


def linear(c_in: int, c_out: int, key: PRNGKeyArray, *, bias: bool = True, init: InitName = "default") -> Linear:
    return Linear(c_in, c_out, key=key, use_bias=bias, initializer=init)


def sinusoidal_encoding(v: Float[Array, "..."], n: int, d: int) -> Float[Array, "... d"]:
    k = jnp.arange(1, d + 1, dtype=jnp.float32)
    value = v[..., None].astype(jnp.float32)
    sin_enc = jnp.sin(value * math.pi / n ** (2 * k / d))
    cos_enc = jnp.cos(value * math.pi / n ** (2 * (k - 1) / d))
    return jnp.where(jnp.arange(d) % 2 == 0, cos_enc, sin_enc)


def binned_one_hot(x: Float[Array, "..."], bins: Float[Array, " b"]) -> Float[Array, "... b"]:
    return jax.nn.one_hot(jnp.argmin(jnp.abs(x[..., None] - bins), axis=-1), bins.shape[0])


class RelposEmbedder(eqx.Module):
    linear_relpos: Linear
    max_relative_index: int = eqx.field(static=True)
    max_relative_chain: int = eqx.field(static=True)

    def __init__(self, c_z: int, max_relative_index: int, max_relative_chain: int, *, key: PRNGKeyArray) -> None:
        self.max_relative_index = max_relative_index
        self.max_relative_chain = max_relative_chain
        num_dims = (2 * max_relative_index + 2) * 2 + (2 * max_relative_chain + 2) + 1
        self.linear_relpos = linear(num_dims, c_z, key, bias=False)

    @staticmethod
    def relpos(pos: Float[Array, " n"], condition: Array, clip: int) -> Float[Array, "n n bins"]:
        offset = pos[..., :, None] - pos[..., None, :]
        clipped = jnp.clip(offset + clip, 0, 2 * clip)
        final = jnp.where(condition, clipped, 2 * clip + 1)
        return binned_one_hot(final, jnp.arange(2 * clip + 2, dtype=jnp.float32))

    def __call__(
        self,
        asym_id: Array,
        sym_id: Array,
        entity_id: Array,
        token_index: Array,
        residue_index: Array,
    ) -> Float[Array, "n n c_z"]:
        same_chain = asym_id[:, None] == asym_id[None, :]
        same_res = residue_index[:, None] == residue_index[None, :]
        rel_pos = self.relpos(residue_index, same_chain, self.max_relative_index)
        rel_token = self.relpos(token_index, same_chain & same_res, self.max_relative_index)
        same_entity = (entity_id[:, None] == entity_id[None, :])[..., None]
        # Note the negation: the chain term keys on being in a *different* chain.
        rel_chain = self.relpos(sym_id, ~same_chain, self.max_relative_chain)
        feat = jnp.concatenate([rel_pos, rel_token, same_entity.astype(rel_pos.dtype), rel_chain], axis=-1)
        return self.linear_relpos(feat)


class StructureTransitionLayer(eqx.Module):
    linear_1: Linear
    linear_2: Linear
    linear_3: Linear

    def __init__(self, c: int, *, key: PRNGKeyArray) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        self.linear_1 = linear(c, c, k1, init="relu")
        self.linear_2 = linear(c, c, k2, init="relu")
        self.linear_3 = linear(c, c, k3, init="final")

    def __call__(self, s: Float[Array, "... c"]) -> Float[Array, "... c"]:
        residual = s
        s = self.linear_3(jax.nn.relu(self.linear_2(jax.nn.relu(self.linear_1(s)))))
        return s + residual


class StructureTransition(eqx.Module):
    layers: list[StructureTransitionLayer]
    layer_norm: LayerNorm

    def __init__(self, c: int, num_layers: int, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, num_layers)
        self.layers = [StructureTransitionLayer(c, key=k) for k in keys]
        self.layer_norm = LayerNorm(c)

    def __call__(self, s: Float[Array, "... c"]) -> Float[Array, "... c"]:
        for layer in self.layers:
            s = layer(s)
        return self.layer_norm(s)


class BackboneUpdate(eqx.Module):
    """AF2 Algorithm 23: six numbers per token -> a rigid update."""

    linear: Linear

    def __init__(self, c_s: int, *, key: PRNGKeyArray) -> None:
        self.linear = linear(c_s, 6, key)

    def __call__(self, s: Float[Array, "n c_s"]) -> T:
        from mufold.models.genie3.frames import quat_to_rot

        update = self.linear(s)
        quat = jnp.concatenate([jnp.ones_like(update[..., :1]), update[..., :3]], axis=-1)
        quat = quat / jnp.linalg.norm(quat, axis=-1, keepdims=True)
        return T(rots=quat_to_rot(quat), trans=update[..., 3:])


class InvariantPointAttention(eqx.Module):
    linear_q: Linear
    linear_kv: Linear
    linear_q_points: Linear
    linear_kv_points: Linear
    linear_b: Linear
    head_weights: Float[Array, " h"]
    linear_out: Linear
    c_hidden: int = eqx.field(static=True)
    no_heads: int = eqx.field(static=True)
    no_qk_points: int = eqx.field(static=True)
    no_v_points: int = eqx.field(static=True)
    inf: float = eqx.field(static=True)
    eps: float = eqx.field(static=True)

    def __init__(
        self,
        c_s: int,
        c_z: int,
        c_hidden: int,
        no_heads: int,
        no_qk_points: int,
        no_v_points: int,
        *,
        inf: float = 1e5,
        eps: float = 1e-8,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 6)
        hc = c_hidden * no_heads
        self.linear_q = linear(c_s, hc, keys[0])
        self.linear_kv = linear(c_s, 2 * hc, keys[1])
        self.linear_q_points = linear(c_s, no_heads * no_qk_points * 3, keys[2])
        self.linear_kv_points = linear(c_s, no_heads * (no_qk_points + no_v_points) * 3, keys[3])
        self.linear_b = linear(c_z, no_heads, keys[4])
        self.head_weights = jnp.full((no_heads,), math.log(math.e - 1.0))
        concat_out = no_heads * (c_z + c_hidden + no_v_points * 4)
        self.linear_out = linear(concat_out, c_s, keys[5], init="final")
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.no_qk_points = no_qk_points
        self.no_v_points = no_v_points
        self.inf = inf
        self.eps = eps

    @staticmethod
    def _points(proj: Array) -> Float[Array, "n hp 3"]:
        x, y, z = jnp.split(proj, 3, axis=-1)
        return jnp.stack([x, y, z], axis=-1)

    def __call__(
        self,
        s: Float[Array, "n c_s"],
        z: Float[Array, "n n c_z"],
        t: T,
        mask: Float[Array, " n"],
    ) -> Float[Array, "n c_s"]:
        n = s.shape[-2]
        q = self.linear_q(s).reshape(n, self.no_heads, self.c_hidden)
        kv = self.linear_kv(s).reshape(n, self.no_heads, 2 * self.c_hidden)
        k, v = jnp.split(kv, 2, axis=-1)

        frames = t[..., None]
        q_pts = frames.apply(self._points(self.linear_q_points(s)))
        q_pts = q_pts.reshape(n, self.no_heads, self.no_qk_points, 3)
        kv_pts = frames.apply(self._points(self.linear_kv_points(s)))
        kv_pts = kv_pts.reshape(n, self.no_heads, self.no_qk_points + self.no_v_points, 3)
        k_pts = kv_pts[..., : self.no_qk_points, :]
        v_pts = kv_pts[..., self.no_qk_points :, :]

        b = self.linear_b(z)
        a = jnp.einsum("ihc,jhc->hij", q, k) * math.sqrt(1.0 / (3 * self.c_hidden))
        a = a + math.sqrt(1.0 / 3) * jnp.moveaxis(b, -1, -3)

        # [n, n, h]: squared distance between each query and key point, row-chunked to avoid 5D [n, n, h, p, 3].
        head_weights = jax.nn.softplus(self.head_weights) * math.sqrt(1.0 / (3 * (self.no_qk_points * 9.0 / 2)))

        def pt_slab(q_slab: Array) -> Array:
            disp = q_slab[:, None] - k_pts[None, :]
            return jnp.sum(jnp.sum(disp**2, axis=-1) * head_weights[:, None], axis=-1) * (-0.5)

        per_row = n * self.no_heads * self.no_qk_points * 3 * 4
        raw = max(1, (64 << 20) // max(1, per_row))
        row_chunk = min(n, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            pt_att = pt_slab(q_pts)
        else:
            full = (n // row_chunk) * row_chunk
            starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
            body = jax.checkpoint(
                lambda i0: pt_slab(jax.lax.dynamic_slice_in_dim(q_pts, i0, row_chunk, axis=0)),
                prevent_cse=False,
            )
            pt_att = jax.lax.map(body, starts).reshape(full, n, self.no_heads)
            if full != n:
                pt_att = jnp.concatenate((pt_att, pt_slab(q_pts[full:])), axis=0)

        square_mask = self.inf * (masked_pair(mask) - 1)
        a = a + jnp.moveaxis(pt_att, -1, -3) + square_mask[None]
        a = jax.nn.softmax(a, axis=-1)

        o = jnp.einsum("hij,jhc->ihc", a, v).reshape(n, -1)
        o_pt = jnp.einsum("hij,jhpx->ihpx", a, v_pts)
        o_pt = t[..., None, None].invert_apply(o_pt)
        o_pt_norm = jnp.sqrt(jnp.sum(o_pt**2, axis=-1) + self.eps).reshape(n, -1)
        o_pair = jnp.einsum("hij,ijc->ihc", a, z).reshape(n, -1)

        # Concatenate x, y, and z as separate blocks.
        parts = [o, *[o_pt[..., i].reshape(n, -1) for i in range(3)], o_pt_norm, o_pair]
        return self.linear_out(jnp.concatenate(parts, axis=-1))


class ReducedInvariantPointAttention(eqx.Module):
    """IPA without the point terms: no frames, no geometry, just the scalar and pair paths. Used inside the latent
    transformer, where there is no structure.
    """

    linear_q: Linear
    linear_kv: Linear
    linear_b: Linear
    linear_out: Linear
    c_hidden: int = eqx.field(static=True)
    no_heads: int = eqx.field(static=True)
    inf: float = eqx.field(static=True)

    def __init__(
        self,
        c_s: int,
        c_z: int,
        c_hidden: int,
        no_heads: int,
        *,
        inf: float = 1e5,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 4)
        hc = c_hidden * no_heads
        self.linear_q = linear(c_s, hc, keys[0])
        self.linear_kv = linear(c_s, 2 * hc, keys[1])
        self.linear_b = linear(c_z, no_heads, keys[2])
        self.linear_out = linear(no_heads * (c_z + c_hidden), c_s, keys[3], init="final")
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.inf = inf

    def __call__(
        self,
        s: Float[Array, "n c_s"],
        z: Float[Array, "n n c_z"],
        mask: Float[Array, " n"],
    ) -> Float[Array, "n c_s"]:
        n = s.shape[-2]
        q = self.linear_q(s).reshape(n, self.no_heads, self.c_hidden)
        kv = self.linear_kv(s).reshape(n, self.no_heads, 2 * self.c_hidden)
        k, v = jnp.split(kv, 2, axis=-1)

        b = self.linear_b(z)
        # 1/2, not full IPA's 1/3: there are two terms here, not three.
        a = jnp.einsum("ihc,jhc->hij", q, k) * math.sqrt(1.0 / (2 * self.c_hidden))
        a = a + math.sqrt(1.0 / 2) * jnp.moveaxis(b, -1, -3)
        a = a + (self.inf * (masked_pair(mask) - 1))[None]
        a = jax.nn.softmax(a, axis=-1)

        o = jnp.einsum("hij,jhc->ihc", a, v).reshape(n, -1)
        o_pair = jnp.einsum("hij,ijc->ihc", a, z).reshape(n, -1)
        return self.linear_out(jnp.concatenate([o, o_pair], axis=-1))
