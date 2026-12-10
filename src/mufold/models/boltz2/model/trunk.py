from typing import Any, ClassVar, Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.boltz2.data import const
from mufold.models.boltz2.model.pairformer import (
    PairformerModule,
    PairformerNoSeqLayer,
    PairformerNoSeqModule,
    _plan_pair_layer,
    _prepare_pair_layer,
)
from mufold.nn.conditioning import FourierEmbedding
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernelSpec, cuda_infer, split_triangle_kernels
from mufold.nn.linear import Linear, linear
from mufold.nn.msa import OuterProductMean, PairWeightedAveraging, msa_row_update
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast, cast
from mufold.nn.recycling import EmbeddedInputs, RecyclingState, initial_carry, recycle
from mufold.nn.scan import Stacked, scan_blocks, stack_blocks
from mufold.nn.transition import Transition

__all__ = [
    "NUM_BOND_TYPES",
    "NUM_TOKENS",
    "BFactorModule",
    "ContactConditioning",
    "DistogramModule",
    "MSALayer",
    "MSAModule",
    "RelativePositionEncoder",
    "TemplateV2Module",
    "TrunkModel",
    "add_pair_inputs",
    "has_templates",
    "token_bonds_linear",
    "token_bonds_type_embedding",
    "torch_linspace",
    "trunk_forward",
    "trunk_inputs",
]

type Feats = dict[str, Array]

NUM_TOKENS = const.num_tokens  # 33
# UNSPECIFIED, UNSELECTED, POCKET>BINDER, BINDER>POCKET, CONTACT.
NUM_CONTACT_CLASSES = len(const.contact_conditioning_info)
# The bond types plus 0 = no bond.
NUM_BOND_TYPES = len(const.bond_types) + 1


def _one_hot_table(weight: Array) -> tuple[Array, jnp.dtype]:
    """`weight.T` for replacing `one_hot(idx) @ weight.T` by `table[idx]`."""
    (w,) = cast(weight)
    return w.T.astype(jnp.float32), w.dtype


def torch_linspace(start: float, end: float, steps: int) -> np.ndarray:
    step = np.float64(np.float32((np.float32(end) - np.float32(start)) / np.float32(steps - 1)))
    i = np.arange(steps, dtype=np.float64)
    forward = np.float64(np.float32(start)) + i * step
    backward = np.float64(np.float32(end)) - (steps - 1 - i) * step
    return np.where(i < steps // 2, forward, backward).astype(np.float32)


class RelativePositionEncoder(eqx.Module):
    linear_layer: Linear
    r_max: int = eqx.field(static=True)
    s_max: int = eqx.field(static=True)
    fix_sym_check: bool = eqx.field(static=True)
    cyclic_pos_enc: bool = eqx.field(static=True)

    def __init__(
        self,
        token_z: int,
        r_max: int = 32,
        s_max: int = 2,
        *,
        fix_sym_check: bool = True,
        cyclic_pos_enc: bool = True,
        key: PRNGKeyArray,
    ) -> None:
        self.linear_layer = linear(4 * (r_max + 1) + 2 * (s_max + 1) + 1, token_z, key)
        self.r_max = r_max
        self.s_max = s_max
        self.fix_sym_check = fix_sym_check
        self.cyclic_pos_enc = cyclic_pos_enc

    def __call__(self, feats: Feats) -> Float[Array, "n n c_z"]:
        r, s = self.r_max, self.s_max

        def outer_eq(x: Array) -> Array:
            return x[:, None] == x[None, :]

        same_chain = outer_eq(feats["asym_id"])
        same_residue = outer_eq(feats["residue_index"])
        same_entity = outer_eq(feats["entity_id"])

        res = feats["residue_index"]
        d_residue = res[:, None] - res[None, :]
        if self.cyclic_pos_enc:
            cyclic = feats["cyclic_period"]
            # [n] against [n, n] broadcasts over rows: the period is the key
            # token's (j). Within a chain -- the only pairs that keep this
            # offset -- both tokens share it.
            period = jnp.where(cyclic > 0, cyclic, 10000.0).astype(jnp.float32)[None, :]
            d = d_residue.astype(jnp.float32)
            wrapped = (d - period * jnp.round(d / period)).astype(d_residue.dtype)
            d_residue = jnp.where(jnp.any(cyclic > 0), wrapped, d_residue)
        d_residue = jnp.where(same_chain, jnp.clip(d_residue + r, 0, 2 * r), 2 * r + 1)

        tok = feats["token_index"]
        d_token = jnp.clip(tok[:, None] - tok[None, :] + r, 0, 2 * r)
        d_token = jnp.where(same_chain & same_residue, d_token, 2 * r + 1)

        sym = feats["sym_id"]
        d_chain = jnp.clip(sym[:, None] - sym[None, :] + s, 0, 2 * s)
        unrelated = ~same_entity if self.fix_sym_check else same_chain
        d_chain = jnp.where(unrelated, 2 * s + 1, d_chain)

        # Feature layout: rel_pos (2r + 2) | rel_token (2r + 2) | same_entity | rel_chain,
        # summed in that (the one-hot matmul's) order.
        n_pos = 2 * r + 2
        table, dtype = _one_hot_table(self.linear_layer.weight)
        out = table[d_residue] + table[n_pos + d_token]
        out = out + same_entity[..., None] * table[2 * n_pos]
        out = out + table[2 * n_pos + 1 + d_chain]
        return out.astype(dtype)


class ContactConditioning(eqx.Module):
    fourier_embedding: FourierEmbedding
    encoder: Linear
    encoding_unspecified: Float[Array, " c_z"]
    encoding_unselected: Float[Array, " c_z"]
    cutoff_min: float = eqx.field(static=True)
    cutoff_max: float = eqx.field(static=True)

    def __init__(self, token_z: int, cutoff_min: float, cutoff_max: float, *, key: PRNGKeyArray) -> None:
        k_fourier, k_encoder = jax.random.split(key)
        # Set fp32_phase to compute the Fourier phase in float32 under autocast.
        self.fourier_embedding = FourierEmbedding(token_z, key=k_fourier)
        self.encoder = linear(token_z + NUM_CONTACT_CLASSES - 1, token_z, k_encoder, bias=True)
        self.encoding_unspecified = jnp.zeros((token_z,))
        self.encoding_unselected = jnp.zeros((token_z,))
        self.cutoff_min = cutoff_min
        self.cutoff_max = cutoff_max

    def __call__(self, feats: Feats) -> Float[Array, "n n c_z"]:
        cc = feats["contact_conditioning"].astype(jnp.float32)
        threshold = feats["contact_threshold"]
        normalized = (threshold - self.cutoff_min) / (self.cutoff_max - self.cutoff_min)
        fourier = self.fourier_embedding(normalized.reshape(-1))
        fourier = fourier.reshape(*normalized.shape, -1)
        x = jnp.concatenate([cc[..., 2:], normalized[..., None], fourier], axis=-1)
        x = self.encoder(x)
        return (
            x * (1 - cc[..., 0:2].sum(axis=-1, keepdims=True))
            + self.encoding_unspecified * cc[..., 0:1]
            + self.encoding_unselected * cc[..., 1:2]
        )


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

        # Distogram of CB distances: count of edges strictly below the distance.
        dists = jnp.sqrt(jnp.sum(jnp.square(cb[:, None] - cb[None, :]), axis=-1))
        edges = jnp.asarray(torch_linspace(self.min_dist, self.max_dist, nb - 1))
        bins = jnp.sum(dists[..., None] > edges, axis=-1)

        # The length-one trailing axis normalizes the local coordinates component by component.
        vector = jnp.einsum("jba,ijb->ija", rot, ca[:, None] - trans[None, :])
        unit = jnp.sign(vector)

        pair_cb = cb_mask[:, None] * cb_mask[None, :]
        pair_frame = frame_mask[:, None] * frame_mask[None, :]
        same_vis = (vis[:, None] == vis[None, :]).astype(f32)

        geometric = w_dist.T[bins] + pair_cb[..., None] * w_cb + unit @ w_unit.T + pair_frame[..., None] * w_frame
        return geometric * same_vis[..., None] + (res_type @ w_res_i.T)[:, None] + (res_type @ w_res_j.T)[None, :]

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
        # z_proj(z_norm(z)) is the same for every template: computed once.
        z_base = self.z_proj(self.z_norm(z))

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

        def step(acc: Array, xs: tuple[Array, ...]) -> tuple[Array, None]:
            *tpl_args, t_mask = xs
            with autocast(None):
                a_t = self._template_features_one(*tpl_args)
            v_t = z_base + a_t
            # The stack returns the updated input, so the residual adds v_t twice.
            v_t = self.v_norm(v_t + self.pairformer(v_t, pair_mask, kernel=kernel, remat=remat))
            return acc + v_t * t_mask.astype(v_t.dtype), None

        init = jnp.zeros(z_base.shape, dtype=jnp.float32)
        u_sum, _ = jax.lax.scan(jax.checkpoint(step) if remat else step, init, per_template)
        u = u_sum / num_templates
        return self.u_proj(jax.nn.relu(u))


def has_templates(feats: dict[str, np.ndarray]) -> bool:
    return bool(np.any(np.asarray(feats["template_mask"]) != 0))


class MSALayer(eqx.Module):
    """One MSA block. Unlike promera's, the pair track is a nested ``pairformer_layer``."""

    msa_transition: Transition
    pair_weighted_averaging: PairWeightedAveraging
    pairformer_layer: PairformerNoSeqLayer
    outer_product_mean: OuterProductMean

    def __init__(
        self,
        msa_s: int,
        token_z: int,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        *,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 4)
        self.msa_transition = Transition(msa_s, msa_s * 4, key=keys[0])
        self.pair_weighted_averaging = PairWeightedAveraging(msa_s, token_z, 32, 8, key=keys[1])
        self.pairformer_layer = PairformerNoSeqLayer(token_z, pairwise_head_width, pairwise_num_heads, key=keys[2])
        self.outer_product_mean = OuterProductMean(msa_s, 32, token_z, key=keys[3])

    def __call__(
        self,
        z: Float[Array, "n n c_z"],
        m: Float[Array, "s n c_m"],
        token_mask: Float[Array, "n n"] | None,
        msa_mask: Float[Array, "s n"],
        *,
        kernel: TriangleKernelSpec = "auto",
        pair_plan: Any = None,
        prepared_pair: Any = None,
        num_mask: Float[Array, "n n"] | None = None,
    ) -> tuple[Float[Array, "n n c_z"], Float[Array, "s n c_m"]]:
        m = msa_row_update(
            m,
            z,
            token_mask,
            self.pair_weighted_averaging,
            self.msa_transition,
            kernel=split_triangle_kernels(kernel)[0],
        )
        z = z + self.outer_product_mean(m, msa_mask, num_mask=num_mask)
        z = self.pairformer_layer(z, token_mask, kernel=kernel, pair_plan=pair_plan, prepared_pair=prepared_pair)
        return z, m


class MSAModule(eqx.Module):
    s_proj: Linear
    msa_proj: Linear
    layers: list[MSALayer] | Stacked
    use_paired_feature: bool = eqx.field(static=True)

    def __init__(
        self,
        msa_s: int,
        token_z: int,
        token_s: int,
        msa_blocks: int,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        use_paired_feature: bool = True,
        *,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 2 + msa_blocks)
        self.s_proj = linear(token_s, msa_s, keys[0])
        self.msa_proj = linear(NUM_TOKENS + 2 + int(use_paired_feature), msa_s, keys[1])
        self.layers = [MSALayer(msa_s, token_z, pairwise_head_width, pairwise_num_heads, key=k) for k in keys[2:]]
        self.use_paired_feature = use_paired_feature

    def embed(self, emb: Float[Array, "n c_s"], feats: Feats) -> Float[Array, "s n c_m"]:
        """`msa_proj([one_hot(msa), has_deletion, deletion_value, msa_paired])` plus `s_proj(emb)` on every row
        (`msa_paired` only with `use_paired_feature`).
        """
        extra = [feats["has_deletion"], feats["deletion_value"]]
        if self.use_paired_feature:
            extra.append(feats["msa_paired"])
        table, dtype = _one_hot_table(self.msa_proj.weight)
        # Design uses continuous token probabilities; ordinary inference keeps
        # the allocation-free integer gather. Both paths share the same table.
        m = (
            feats["msa_probabilities"].astype(dtype).astype(jnp.float32) @ table[:NUM_TOKENS]
            if "msa_probabilities" in feats
            else table[feats["msa"]]
        )
        for row, value in enumerate(extra, start=NUM_TOKENS):
            # Rounded to the compute dtype first, as the Linear's input would be.
            m = m + value.astype(dtype).astype(jnp.float32)[..., None] * table[row]
        return m.astype(dtype) + self.s_proj(emb)[None]

    def __call__(
        self,
        z: Float[Array, "n n c_z"],
        emb: Float[Array, "n c_s"],
        feats: Feats,
        *,
        kernel: TriangleKernelSpec = "auto",
        padded: bool = True,
        num_mask: Float[Array, "n n"] | None = None,
        remat: bool = False,
    ) -> Float[Array, "n n c_z"]:
        m = self.embed(emb, feats)
        token_mask = None
        if padded:
            token_mask = feats["token_pad_mask"].astype(jnp.float32)
            token_mask = token_mask[:, None] * token_mask[None, :]
        msa_mask = feats["msa_mask"].astype(jnp.float32)

        # One carry dtype for the scan; the first layer widens both streams to
        # float32 anyway (dropout_residual), so start there.
        carry = (z.astype(jnp.float32), m.astype(jnp.float32))
        if not self.layers:
            return carry[0]
        if num_mask is None:
            num_mask = jnp.maximum(jnp.einsum("si,sj->ij", msa_mask, msa_mask), 1)
        stacked, static = stack_blocks(self.layers, "MSA")
        sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static).pairformer_layer
        plan = _plan_pair_layer(sample, carry[0], kernel)
        if plan is None:

            def apply(layer: MSALayer, c: tuple[Array, Array]) -> tuple[Array, Array]:
                return layer(*c, token_mask, msa_mask, kernel=kernel, num_mask=num_mask)

            z, _ = scan_blocks(
                self.layers,
                carry,
                eqx.filter_checkpoint(apply) if remat else apply,
                what="MSA",
            )
            return z
        infer = cuda_infer(split_triangle_kernels(kernel)[0])
        assert infer is not None
        prepared = _prepare_pair_layer(stacked.pairformer_layer, plan, infer)

        def step(carry_: tuple[Array, Array], xs: tuple[MSALayer, Any]) -> tuple[tuple[Array, Array], None]:
            params, q_params = xs
            layer = eqx.combine(params, static)
            return (
                layer(
                    *carry_,
                    token_mask,
                    msa_mask,
                    kernel=kernel,
                    pair_plan=plan,
                    prepared_pair=q_params,
                    num_mask=num_mask,
                ),
                None,
            )

        (z, _), _ = jax.lax.scan(jax.checkpoint(step) if remat else step, carry, (stacked, prepared))
        return z


class DistogramModule(eqx.Module):
    fp32_weights: ClassVar[bool] = True
    distogram: Linear
    num_distograms: int = eqx.field(static=True)
    num_bins: int = eqx.field(static=True)

    def __init__(self, token_z: int, num_bins: int, num_distograms: int = 1, *, key: PRNGKeyArray) -> None:
        self.distogram = linear(token_z, num_distograms * num_bins, key, bias=True)
        self.num_distograms = num_distograms
        self.num_bins = num_bins

    def __call__(self, z: Float[Array, "n n c_z"]) -> Float[Array, "n n k b"]:
        out = self.distogram(z + jnp.swapaxes(z, 0, 1))
        return out.reshape(*z.shape[:2], self.num_distograms, self.num_bins)


class BFactorModule(eqx.Module):
    """B-factor histogram logits per token."""

    bfactor: Linear
    num_bins: int = eqx.field(static=True)

    def __init__(self, token_s: int, num_bins: int, *, key: PRNGKeyArray) -> None:
        self.bfactor = linear(token_s, num_bins, key, bias=True)
        self.num_bins = num_bins

    def __call__(self, s: Float[Array, "n c_s"]) -> Float[Array, "n b"]:
        return self.bfactor(s)


def token_bonds_linear(token_z: int, *, key: PRNGKeyArray) -> Linear:
    """``token_bonds = nn.Linear(1, token_z, bias=False)`` (``maximum_bond_distance`` 0)."""
    return linear(1, token_z, key)


def token_bonds_type_embedding(token_z: int, *, key: PRNGKeyArray) -> Embedding:
    return Embedding(NUM_BOND_TYPES, token_z, key=key)


def add_pair_inputs(
    z: Float[Array, "n n c_z"],
    feats: Feats,
    *,
    rel_pos: RelativePositionEncoder,
    token_bonds: Linear,
    token_bonds_type: Embedding | None,
    contact_conditioning: ContactConditioning,
) -> tuple[Float[Array, "n n c_z"], Float[Array, "n n c_z"]]:
    relpos = rel_pos(feats)
    z = z + relpos
    z = z + token_bonds(feats["token_bonds"].astype(jnp.float32))
    if token_bonds_type is not None:
        z = z + token_bonds_type(feats["type_bonds"])
    z = z + contact_conditioning(feats)
    return z, relpos


class TrunkModel(Protocol):
    s_init: Linear
    z_init_1: Linear
    z_init_2: Linear
    rel_pos: RelativePositionEncoder
    token_bonds: Linear
    token_bonds_type: Embedding
    contact_conditioning: ContactConditioning
    s_norm: LayerNorm
    z_norm: LayerNorm
    s_recycle: Linear
    z_recycle: Linear
    template_module: TemplateV2Module | None
    msa_module: MSAModule
    pairformer_module: PairformerModule


def trunk_inputs(model: TrunkModel, s_inputs: Float[Array, "n c_s"], feats: Feats) -> EmbeddedInputs:
    s_init = model.s_init(s_inputs)
    z_init = model.z_init_1(s_inputs)[:, None] + model.z_init_2(s_inputs)[None, :]
    z_init, relpos = add_pair_inputs(
        z_init,
        feats,
        rel_pos=model.rel_pos,
        token_bonds=model.token_bonds,
        token_bonds_type=model.token_bonds_type,
        contact_conditioning=model.contact_conditioning,
    )
    msa_num_mask = None
    if "msa_mask" in feats:
        msa_mask = feats["msa_mask"].astype(jnp.float32)
        msa_num_mask = jnp.maximum(jnp.einsum("si,sj->ij", msa_mask, msa_mask), 1)
    return EmbeddedInputs(
        s_inputs=s_inputs,
        s_init=s_init,
        z_init=z_init,
        relpos=relpos,
        msa_num_mask=msa_num_mask,
    )


def trunk_forward(
    model: TrunkModel,
    s_inputs: Float[Array, "n c_s"],
    s_init: Float[Array, "n c_s"],
    z_init: Float[Array, "n n c_z"],
    feats: Feats,
    *,
    recycling_steps: int,
    templates: bool = True,
    kernel: TriangleKernelSpec = "auto",
    remat: bool = False,
    stop_recycling_gradient: bool = False,
    initial_state: RecyclingState | None = None,
    padded: bool = True,
    msa_num_mask: Float[Array, "n n"] | None = None,
) -> tuple[Float[Array, "n c_s"], Float[Array, "n n c_z"]]:
    """Runs recycling_steps + 1 passes. The returned single and pair states can seed a subsequent call."""
    mask = feats["token_pad_mask"].astype(jnp.float32)
    pair_mask = mask[:, None] * mask[None, :] if padded else None
    if msa_num_mask is None:
        msa_mask = feats["msa_mask"].astype(jnp.float32)
        msa_num_mask = jnp.maximum(jnp.einsum("si,sj->ij", msa_mask, msa_mask), 1)
    template_module = model.template_module if templates else None

    def one_pass(carry: tuple[Array, Array], _: None) -> tuple[Array, Array]:
        s, z = carry
        s = s_init + model.s_recycle(model.s_norm(s))
        z = z_init + model.z_recycle(model.z_norm(z))
        if template_module is not None:
            z = z + template_module(z, feats, pair_mask, kernel=kernel, remat=remat)
        z = z + model.msa_module(z, s_inputs, feats, kernel=kernel, padded=padded, num_mask=msa_num_mask, remat=remat)
        return model.pairformer_module(s, z, mask, pair_mask, kernel=kernel, remat=remat)

    carry = initial_carry(initial_state, s_init, z_init, dtype=jnp.float32)
    return recycle(one_pass, carry, recycling_steps + 1, stop_gradient=stop_recycling_gradient)
