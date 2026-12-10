from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from mufold.models.bioemu2.config import BioEmu2Config
from mufold.models.bioemu2.model.layers import (
    ConditionedSlidingWindowTransformerLayer,
    MultiExponentialTimeEmbedding,
    broadcast_tokens,
    norm_linear,
    sequential,
    window_keys,
)
from mufold.nn.embedding import Embedding
from mufold.nn.linear import Linear
from mufold.nn.scan import scan_blocks


class AtomContext(NamedTuple):
    q: Array
    c: Array
    p: Array
    atom_pad_mask: Array
    atom_to_token_ids: Array
    token_pad_mask: Array


class AtomAttentionEncoder(eqx.Module):
    proj_atom_continuous: Linear
    embed_element: Embedding
    embed_atom_name_chars: list[Embedding]
    embed_atompair_ref_pos: Linear
    embed_atompair_ref_dist: Linear
    embed_atompair_mask: Linear
    s_to_c_trans: list[Any] | None
    z_to_p_trans: list[Any] | None
    r_to_q_trans: Linear | None
    cond_to_q_trans: Linear | None
    dt_gate_embed: MultiExponentialTimeEmbedding | None
    dt_gate_log_w: Array | None
    c_to_p_trans_k: list[Any]
    c_to_p_trans_q: list[Any]
    p_mlp: list[Any]
    atom_encoder_layers: list[ConditionedSlidingWindowTransformerLayer] | None
    atom_to_token_trans: list[Any] | None
    window: tuple[int, int] = eqx.field(static=True)

    def __init__(self, cfg: BioEmu2Config, *, key: Array, structure_prediction: bool) -> None:
        keys = iter(jax.random.split(key, 19))
        a, p, s = cfg.atom_s, cfg.atom_z, cfg.token_s
        self.proj_atom_continuous = Linear(4, a, key=next(keys), use_bias=False)
        self.embed_element = Embedding(128, a, key=next(keys))
        self.embed_atom_name_chars = [Embedding(64, a, key=next(keys)) for _ in range(4)]
        self.embed_atompair_ref_pos = Linear(3, p, key=next(keys), use_bias=False)
        self.embed_atompair_ref_dist = Linear(1, p, key=next(keys), use_bias=False)
        self.embed_atompair_mask = Linear(1, p, key=next(keys), use_bias=False)
        self.s_to_c_trans = norm_linear(s, a, next(keys)) if structure_prediction else None
        self.z_to_p_trans = norm_linear(cfg.token_z, p, next(keys)) if structure_prediction else None
        self.r_to_q_trans = Linear(3, a, key=next(keys), use_bias=False) if structure_prediction else None
        dynamics = structure_prediction and cfg.use_dynamics_conditioning
        self.cond_to_q_trans = Linear(3, a, key=next(keys), use_bias=False) if dynamics else None
        gated = dynamics and cfg.downscale_condition_contrib
        self.dt_gate_embed = MultiExponentialTimeEmbedding(cfg.dt_embed_num_timescales) if gated else None
        self.dt_gate_log_w = (
            jnp.full(cfg.dt_embed_num_timescales, jnp.log(jnp.expm1(1 / cfg.dt_embed_num_timescales)))
            if gated
            else None
        )
        self.c_to_p_trans_k = [eqx.nn.Lambda(jax.nn.relu), Linear(a, p, key=next(keys), use_bias=False)]
        self.c_to_p_trans_q = [eqx.nn.Lambda(jax.nn.relu), Linear(a, p, key=next(keys), use_bias=False)]
        self.p_mlp = []
        for _ in range(3):
            self.p_mlp.extend([eqx.nn.Lambda(jax.nn.relu), Linear(p, p, key=next(keys), use_bias=False)])
        self.window = cfg.atoms_per_window_queries, cfg.atoms_per_window_keys
        if structure_prediction:
            self.atom_encoder_layers, self.atom_to_token_trans = None, None
        else:
            self.atom_encoder_layers = [
                ConditionedSlidingWindowTransformerLayer(a, p, a, 4, 4 * a, self.window, key=k)
                for k in jax.random.split(next(keys), 3)
            ]
            self.atom_to_token_trans = [Linear(a, s, key=next(keys), use_bias=False), eqx.nn.Lambda(jax.nn.relu)]

    def compute_static_context(
        self, feats: dict[str, Array], s_trunk: Array | None = None, z: Array | None = None
    ) -> AtomContext:
        ref, mask, ids = feats["template_coords"], feats["atom_pad_mask"], feats["token_idx_at_atom"]
        c = self.proj_atom_continuous(jnp.concatenate([ref, feats["charge"][:, None]], -1))
        c = c + self.embed_element(feats["element"])
        for i, embedding in enumerate(self.embed_atom_name_chars):
            c = c + embedding(feats["name_encoding"][:, i])
        c = jnp.where(mask[:, None], c, 0)
        w, h = self.window
        nw = len(ref) // w
        disp = window_keys(ref, w, h)[:, None, :, :] - ref.reshape(nw, w, 1, 3)
        inv_dist = 1 / (1 + jnp.square(disp).sum(-1, keepdims=True))
        uid = feats["ref_space_uid"]
        masked_uid = jnp.where(mask, uid, -1)
        same = mask.reshape(nw, w, 1) & (uid.reshape(nw, w, 1) == window_keys(masked_uid, w, h, fill=-1)[:, None])
        p = (
            self.embed_atompair_ref_pos(disp)
            + self.embed_atompair_ref_dist(inv_dist)
            + self.embed_atompair_mask(same[..., None].astype(c.dtype))
        )
        p = jnp.where(same[..., None], p, 0)
        q = c
        if self.s_to_c_trans is not None:
            assert s_trunk is not None
            assert z is not None
            assert self.z_to_p_trans is not None
            c = c + broadcast_tokens(sequential(self.s_to_c_trans, s_trunk), ids, mask)
            tq = jnp.maximum(ids.reshape(nw, w), 0)
            tk = jnp.maximum(window_keys(ids, w, h), 0)
            z_to_p_trans = self.z_to_p_trans

            def _proj_win(tq_sl: Array, tk_sl: Array) -> Array:
                return sequential(z_to_p_trans, z[tq_sl[:, :, None], tk_sl[:, None, :]])

            per_win = w * h * int(z.shape[-1]) * 4
            raw_w = max(1, (64 << 20) // max(1, per_win))
            w_chunk = min(nw, 1 << (raw_w.bit_length() - 1))
            if nw <= w_chunk:
                mapped = _proj_win(tq, tk)
            else:
                full_w = (nw // w_chunk) * w_chunk
                starts_w = jnp.arange(0, full_w, w_chunk, dtype=jnp.int32)
                body_w = jax.checkpoint(
                    lambda w0: _proj_win(
                        jax.lax.dynamic_slice_in_dim(tq, w0, w_chunk, axis=0),
                        jax.lax.dynamic_slice_in_dim(tk, w0, w_chunk, axis=0),
                    ),
                    prevent_cse=False,
                )
                mapped = jax.lax.map(body_w, starts_w).reshape(full_w, w, h, -1)
                if full_w != nw:
                    mapped = jnp.concatenate((mapped, _proj_win(tq[full_w:], tk[full_w:])), axis=0)
            valid = mask.reshape(nw, w, 1) & window_keys(mask, w, h)[:, None, :]
            p = p + jnp.where(valid[..., None], mapped, 0)
        p = p + sequential(self.c_to_p_trans_q, c.reshape(nw, w, 1, -1))
        p = p + sequential(self.c_to_p_trans_k, window_keys(c, w, h)[:, None])
        p = p + sequential(self.p_mlp, p)
        return AtomContext(q, c, p, mask, ids, feats["token_pad_mask"])

    def apply_dynamic(
        self,
        context: AtomContext,
        r: Array | None = None,
        *,
        coords_cond: Array | None = None,
        is_dynamics_conditioned: Array | bool = False,
        dt: Array | float = 0,
        remat: bool = False,
    ) -> tuple[Array | None, Array]:
        q = context.q
        if self.r_to_q_trans is not None:
            assert r is not None
            q = q + self.r_to_q_trans(r)
            if self.cond_to_q_trans is not None:
                assert coords_cond is not None
                contrib = self.cond_to_q_trans(coords_cond)
                if self.dt_gate_embed is not None:
                    assert self.dt_gate_log_w is not None
                    gate = (self.dt_gate_embed(jnp.asarray(dt)) * jax.nn.softplus(self.dt_gate_log_w)).sum(-1)
                    contrib = contrib * gate
                q = q + jnp.where(is_dynamics_conditioned, contrib, 0)
        if self.atom_encoder_layers is not None:

            def apply(layer: ConditionedSlidingWindowTransformerLayer, q: Array) -> Array:
                return layer(q, context.p, context.c, context.atom_pad_mask)

            q = scan_blocks(self.atom_encoder_layers, q, eqx.filter_checkpoint(apply) if remat else apply)
        if self.atom_to_token_trans is None:
            return None, q
        values = sequential(self.atom_to_token_trans, q).astype(jnp.float32)
        n = len(context.token_pad_mask)
        # Padding goes into a discarded segment, including internal unused residue slots.
        ids = jnp.where(context.atom_pad_mask, context.atom_to_token_ids, n)
        pooled = jax.ops.segment_sum(values, ids, num_segments=n + 1)[:n]
        counts = jax.ops.segment_sum(jnp.ones(len(ids)), ids, num_segments=n + 1)[:n]
        return pooled / (counts[:, None] + 1e-6), q


class InputEmbedder(eqx.Module):
    atom_attention_encoder: AtomAttentionEncoder
    num_token_types: int = eqx.field(static=True)
    num_pocket_classes: int = eqx.field(static=True)

    def __init__(self, cfg: BioEmu2Config, *, key: Array) -> None:
        self.atom_attention_encoder = AtomAttentionEncoder(cfg, key=key, structure_prediction=False)
        self.num_token_types, self.num_pocket_classes = cfg.num_token_types, cfg.num_pocket_classes

    def __call__(self, feats: dict[str, Array], *, remat: bool = False) -> Array:
        context = self.atom_attention_encoder.compute_static_context(feats)
        a, _ = self.atom_attention_encoder.apply_dynamic(context, remat=remat)
        assert a is not None
        res = feats["res_type"]
        res = jax.nn.one_hot(res, self.num_token_types) if res.ndim == 1 else res
        pocket = jax.nn.one_hot(feats["pocket_feature"], self.num_pocket_classes)
        return jnp.concatenate([a, res, feats["profile"], feats["deletion_mean"][:, None], pocket], -1)
