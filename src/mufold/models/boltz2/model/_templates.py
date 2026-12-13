from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.boltz2.data import const
from mufold.models.boltz2.model.pairformer import PairformerNoSeqModule
from mufold.nn.chunk import map_rows, row_chunk_size
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast, bf16_pair_carry, large_n_above

type Feats = dict[str, Array]

NUM_TOKENS = const.num_tokens  # 33


def torch_linspace(start: float, end: float, steps: int) -> np.ndarray:
    step = np.float64(np.float32((np.float32(end) - np.float32(start)) / np.float32(steps - 1)))
    i = np.arange(steps, dtype=np.float64)
    forward = np.float64(np.float32(start)) + i * step
    backward = np.float64(np.float32(end)) - (steps - 1 - i) * step
    return np.where(i < steps // 2, forward, backward).astype(np.float32)


class TemplateV2Module(eqx.Module):
    """An all-zero template mask contributes exactly zero to the pair representation."""

    z_norm: LayerNorm
    v_norm: LayerNorm
    z_proj: Linear
    a_proj: Linear
    u_proj: Linear
    pairformer: PairformerNoSeqModule
    min_dist: float = eqx.field(static=True)
    max_dist: float = eqx.field(static=True)
    num_bins: int = eqx.field(static=True)

    def __init__(
        self,
        token_z: int,
        template_dim: int,
        template_blocks: int,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        min_dist: float = 3.25,
        max_dist: float = 50.75,
        num_bins: int = 38,
        *,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 4)
        self.z_norm = LayerNorm(token_z)
        self.v_norm = LayerNorm(template_dim)
        self.z_proj = linear(token_z, template_dim, keys[0])
        self.a_proj = linear(NUM_TOKENS * 2 + num_bins + 5, template_dim, keys[1])
        self.u_proj = linear(template_dim, token_z, keys[2])
        self.pairformer = PairformerNoSeqModule(
            template_dim, template_blocks, pairwise_head_width, pairwise_num_heads, key=keys[3]
        )
        self.min_dist = min_dist
        self.max_dist = max_dist
        self.num_bins = num_bins

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.a_proj,)

    def _template_features_slab(
        self,
        cb: Array,
        ca: Array,
        rot: Array,
        trans: Array,
        cb_mask: Array,
        frame_mask: Array,
        vis: Array,
        res_type: Array,
        i0: Array | int,
        size: int,
    ) -> Float[Array, "r n d"]:
        f32 = jnp.float32
        w = self.a_proj.weight.astype(f32)  # [d, 109]
        nb = self.num_bins
        w_dist, w_cb, w_unit, w_frame = w[:, :nb], w[:, nb], w[:, nb + 1 : nb + 4], w[:, nb + 4]
        w_res_i, w_res_j = w[:, nb + 5 : nb + 5 + NUM_TOKENS], w[:, nb + 5 + NUM_TOKENS :]

        cb = cb.astype(f32)
        ca = ca.astype(f32)
        rot = rot.astype(f32)
        trans = trans.astype(f32)
        cb_mask = cb_mask.astype(f32)
        frame_mask = frame_mask.astype(f32)
        res_type = res_type.astype(f32)

        cb_i = jax.lax.dynamic_slice_in_dim(cb, i0, size, axis=0)
        ca_i = jax.lax.dynamic_slice_in_dim(ca, i0, size, axis=0)
        cb_mask_i = jax.lax.dynamic_slice_in_dim(cb_mask, i0, size, axis=0)
        frame_mask_i = jax.lax.dynamic_slice_in_dim(frame_mask, i0, size, axis=0)
        vis_i = jax.lax.dynamic_slice_in_dim(vis, i0, size, axis=0)
        res_i = jax.lax.dynamic_slice_in_dim(res_type, i0, size, axis=0)

        # Distogram of CB distances: count of edges strictly below the distance.
        dists = jnp.sqrt(jnp.sum(jnp.square(cb_i[:, None] - cb[None, :]), axis=-1))
        edges = jnp.asarray(torch_linspace(self.min_dist, self.max_dist, nb - 1))
        bins = jnp.sum(dists[..., None] > edges, axis=-1)

        # The length-one trailing axis normalizes the local coordinates component by component.
        vector = jnp.einsum("jba,ijb->ija", rot, ca_i[:, None] - trans[None, :])
        unit = jnp.sign(vector)

        pair_cb = cb_mask_i[:, None] * cb_mask[None, :]
        pair_frame = frame_mask_i[:, None] * frame_mask[None, :]
        same_vis = (vis_i[:, None] == vis[None, :]).astype(f32)

        geometric = w_dist.T[bins] + pair_cb[..., None] * w_cb + unit @ w_unit.T + pair_frame[..., None] * w_frame
        return geometric * same_vis[..., None] + (res_i @ w_res_i.T)[:, None] + (res_type @ w_res_j.T)[None, :]

    def _template_features_one(
        self,
        cb: Array,
        ca: Array,
        rot: Array,
        trans: Array,
        cb_mask: Array,
        frame_mask: Array,
        vis: Array,
        res_type: Array,
    ) -> Float[Array, "n n d"]:
        return self._template_features_slab(cb, ca, rot, trans, cb_mask, frame_mask, vis, res_type, 0, int(cb.shape[0]))

    def template_features(self, feats: Feats) -> Float[Array, "t n n d"]:
        return jax.lax.map(
            lambda args: self._template_features_one(*args),
            (
                feats["template_cb"],
                feats["template_ca"],
                feats["template_frame_rot"],
                feats["template_frame_t"],
                feats["template_mask_cb"],
                feats["template_mask_frame"],
                feats["visibility_ids"],
                feats["template_restype"],
            ),
        )

    def __call__(
        self,
        z: Float[Array, "n n c_z"],
        feats: Feats,
        pair_mask: Float[Array, "n n"] | None,
        *,
        kernel: TriangleKernelSpec = "auto",
        remat: bool = False,
    ) -> Float[Array, "n n c_z"]:
        template_mask = jnp.any(feats["template_mask"] != 0, axis=1).astype(jnp.float32)
        num_templates = jnp.maximum(template_mask.sum(), 1.0)
        # z_proj(z_norm(z)) is the same for every template: computed once (row-chunked at large N).
        n_tok, _, c_z = z.shape
        bf16_carry = bf16_pair_carry(n_tok, remat=remat)
        threshold = 0 if bf16_carry else large_n_above()
        r_chunk = row_chunk_size(n_tok, n_tok * c_z * 4, budget=256 << 20)

        def _rows(fn: Any) -> Array:
            return map_rows(n_tok, fn, chunk_size=r_chunk, threshold=threshold)

        z_base = _rows(lambda i0, sz: self.z_proj(self.z_norm(jax.lax.dynamic_slice_in_dim(z, i0, sz, axis=0))))

        # Scan sequentially over templates: build, refine, norm, and accumulate one [n, n, d] slab at a time
        # instead of materializing [T, n, n, d] x 4 (~25 GiB at N=2560, T=4).
        per_template = (
            feats["template_cb"],
            feats["template_ca"],
            feats["template_frame_rot"],
            feats["template_frame_t"],
            feats["template_mask_cb"],
            feats["template_mask_frame"],
            feats["visibility_ids"],
            feats["template_restype"],
            template_mask,
        )

        z_dtype = jnp.bfloat16 if bf16_carry else jnp.float32

        def step(acc: Array, xs: tuple[Array, ...]) -> tuple[Array, None]:
            *tpl_args, t_mask = xs

            def _build_slab(i0: Array | int, sz: int) -> Array:
                zb_sl = jax.lax.dynamic_slice_in_dim(z_base, i0, sz, axis=0)
                with autocast(None):
                    at_sl = self._template_features_slab(*tpl_args, i0, sz)
                v_sl = zb_sl + at_sl
                return v_sl.astype(z_dtype) if z_dtype == jnp.bfloat16 else v_sl

            v_t = _rows(_build_slab)
            pf = self.pairformer(v_t, pair_mask, kernel=kernel, remat=remat).astype(v_t.dtype)

            def _norm_accum_slab(i0: Array | int, sz: int) -> Array:
                v_sl = jax.lax.dynamic_slice_in_dim(v_t, i0, sz, axis=0)
                pf_sl = jax.lax.dynamic_slice_in_dim(pf, i0, sz, axis=0)
                acc_sl = jax.lax.dynamic_slice_in_dim(acc, i0, sz, axis=0)
                vn_sl = self.v_norm(v_sl + pf_sl)
                return acc_sl + (vn_sl * t_mask.astype(vn_sl.dtype)).astype(acc.dtype)

            return _rows(_norm_accum_slab), None

        init = jnp.zeros(z_base.shape, dtype=z_dtype)
        u_sum, _ = jax.lax.scan(jax.checkpoint(step) if remat else step, init, per_template)
        inv_n = (jnp.float32(1.0) / num_templates).astype(u_sum.dtype) if bf16_carry else None
        return _rows(
            lambda i0, sz: self.u_proj(
                jax.nn.relu(
                    jax.lax.dynamic_slice_in_dim(u_sum, i0, sz, axis=0) * inv_n
                    if inv_n is not None
                    else jax.lax.dynamic_slice_in_dim(u_sum, i0, sz, axis=0) / num_templates
                )
            )
        )


def has_templates(feats: dict[str, np.ndarray]) -> bool:
    return bool(np.any(np.asarray(feats["template_mask"]) != 0))
