from collections.abc import Mapping, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from mufold.models.simplefold2.config import ConfidenceHeadConfig, ModelConfig, TrunkConfig, simplefold2_confidence
from mufold.models.simplefold2.model.flow_transformer import BioMoleculeFlowTransformer
from mufold.models.simplefold2.model.layers import TransformerBlock
from mufold.nn.attention import project_pair_bias
from mufold.nn.kernels import TriangleKernel
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.triangle import triangle_multiplicative_update

__all__ = [
    "ConfidenceHead",
    "SimpleFold2Confidence",
    "TriangleMultiplicativeUpdate",
    "distance_bin_index",
    "expected_value",
]


class TriangleMultiplicativeUpdate(eqx.Module):
    """Triangle multiplicative update keeping SimpleFold2 checkpoint keys and using ``mufold.nn.triangle``."""

    norm_in: LayerNorm
    proj_a: Linear
    proj_b: Linear
    gate_a: Linear
    gate_b: Linear
    norm_out: LayerNorm
    proj_out: Linear
    gate_out: Linear
    outgoing: bool = eqx.field(static=True)

    def __init__(self, dim: int, *, outgoing: bool = True, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 6)
        self.outgoing = outgoing
        self.norm_in = LayerNorm(dim)
        self.proj_a = Linear(dim, dim, key=keys[0], use_bias=False)
        self.proj_b = Linear(dim, dim, key=keys[1], use_bias=False)
        self.gate_a = Linear(dim, dim, key=keys[2], use_bias=False)
        self.gate_b = Linear(dim, dim, key=keys[3], use_bias=False)
        self.norm_out = LayerNorm(dim)
        self.proj_out = Linear(dim, dim, key=keys[4], use_bias=False)
        self.gate_out = Linear(dim, dim, key=keys[5], use_bias=False)

    def __call__(
        self,
        z: Float[Array, "... t t c"],
        mask: Float[Array, "... t t"] | None = None,
        *,
        kernel: TriangleKernel = "auto",
    ) -> Float[Array, "... t t c"]:
        ni_w, ni_b = self.norm_in.weight, self.norm_in.bias
        no_w, no_b = self.norm_out.weight, self.norm_out.bias
        assert ni_w is not None
        assert ni_b is not None
        assert no_w is not None
        assert no_b is not None
        p_in = jnp.concatenate([self.proj_a.weight, self.proj_b.weight], axis=0)
        g_in = jnp.concatenate([self.gate_a.weight, self.gate_b.weight], axis=0)

        def _apply(zi: Array, mi: Array | None) -> Array:
            return triangle_multiplicative_update(
                zi,
                mi,
                outgoing=self.outgoing,
                norm_in_weight=ni_w,
                norm_in_bias=ni_b,
                p_in_weight=p_in,
                g_in_weight=g_in,
                norm_out_weight=no_w,
                norm_out_bias=no_b,
                p_out_weight=self.proj_out.weight,
                g_out_weight=self.gate_out.weight,
                eps=1e-5,
                kernel=kernel,
            )

        if z.ndim == 4:
            if z.shape[0] == 1:
                return _apply(z[0], None if mask is None else mask[0])[None]
            return jax.vmap(_apply, in_axes=(0, None if mask is None else 0))(z, mask)
        return _apply(z, mask)


def distance_bin_index(
    x: Float[Array, "b n 3"],
    token_rep_atom_idxs: Int[Array, "b t"],
    distance_bins: Float[Array, " n_edges"],
) -> Int[Array, "b t t"]:
    """Bin of pairwise Euclidean distance between representative atoms, ``(B, T, T)``."""
    safe = jnp.clip(token_rep_atom_idxs.astype(jnp.int32), 0, max(x.shape[1] - 1, 0))
    rep = jax.vmap(lambda coords, idx: coords[idx])(x.astype(jnp.float32), safe)
    dist = jnp.sqrt(jnp.maximum(jnp.sum(jnp.square(rep[:, :, None, :] - rep[:, None, :, :]), axis=-1), 0.0))
    return jnp.sum(dist[..., None] > distance_bins.astype(jnp.float32), axis=-1).astype(jnp.int32)


def expected_value(logits: Float[Array, "... n_bins"], end: float = 1.0) -> Float[Array, "..."]:
    """Expectation over equal-width bin centers on ``[0, end]``."""
    n = logits.shape[-1]
    bounds = (jnp.arange(n, dtype=jnp.float32) + 0.5) * (end / n)
    return jnp.sum(jax.nn.softmax(logits.astype(jnp.float32), axis=-1) * bounds, axis=-1)


def _pair_transition(dim: int, mult: int, *, key: PRNGKeyArray) -> tuple[LayerNorm, Linear, eqx.nn.Lambda, Linear]:
    k1, k2 = jax.random.split(key)
    return (
        LayerNorm(dim),
        Linear(dim, mult * dim, key=k1, use_bias=True),
        eqx.nn.Lambda(jax.nn.relu),
        Linear(mult * dim, dim, key=k2, use_bias=True),
    )


class ConfidenceHead(eqx.Module):
    """AlphaFold3-style confidence head on SimpleFold2's trunk latents and predicted coords."""

    config: ConfidenceHeadConfig = eqx.field(static=True)
    s_trunk_ln: LayerNorm
    flow_latent_ln: LayerNorm
    s_combine_proj: Linear
    pair_sum_a: Linear
    pair_sum_b: Linear
    distance_bins: Float[Array, " n_edges"]
    distance_proj: Linear
    blocks: tuple[TransformerBlock, ...]
    pair_to_bias_lns: tuple[LayerNorm, ...]
    pair_to_bias_projs: tuple[Linear, ...]
    pair_update_lns: tuple[LayerNorm, ...]
    pair_update_projs: tuple[Linear, ...]
    pair_transitions: tuple[tuple[LayerNorm, Linear, eqx.nn.Lambda, Linear], ...]
    tri_mul_out: tuple[TriangleMultiplicativeUpdate, ...]
    tri_mul_in: tuple[TriangleMultiplicativeUpdate, ...]
    pae_ln: LayerNorm
    pae_head: Linear
    pde_ln: LayerNorm
    pde_head: Linear
    distogram_ln: LayerNorm
    distogram_head: Linear
    plddt_ln: LayerNorm
    plddt_weight: Float[Array, "max_atoms hidden n_plddt_bins"]

    def __init__(self, config: ConfidenceHeadConfig | None = None, *, key: PRNGKeyArray) -> None:
        cfg = config or ConfidenceHeadConfig()
        self.config = cfg
        keys = jax.random.split(key, 13)
        h, r, d = cfg.hidden_size, cfg.pair_rank, cfg.depth

        self.s_trunk_ln = LayerNorm(h)
        self.flow_latent_ln = LayerNorm(h)
        self.s_combine_proj = Linear(2 * h, h, key=keys[0], use_bias=False)
        self.pair_sum_a = Linear(h, r, key=keys[1], use_bias=False)
        self.pair_sum_b = Linear(h, r, key=keys[2], use_bias=False)
        self.distance_bins = jnp.arange(
            cfg.distance_bin_start, cfg.distance_bin_end, cfg.distance_bin_step, jnp.float32
        )
        self.distance_proj = Linear(int(self.distance_bins.shape[0]) + 1, r, key=keys[3], use_bias=False)

        block_cfg = TrunkConfig(
            depth=d,
            hidden_size=h,
            num_heads=cfg.num_heads,
            mlp_ratio=cfg.mlp_ratio,
            qkv_bias=cfg.qkv_bias,
            proj_bias=cfg.proj_bias,
            ffn_bias=cfg.ffn_bias,
            qk_norm=cfg.qk_norm,
            is_dit=False,
            rope=cfg.rope,
            multiple_of=cfg.multiple_of,
        )
        self.blocks = tuple(TransformerBlock(block_cfg, key=k) for k in jax.random.split(keys[4], d))
        self.pair_to_bias_lns = tuple(LayerNorm(r) for _ in range(d))
        self.pair_to_bias_projs = tuple(
            Linear(r, cfg.num_heads, key=k, use_bias=False) for k in jax.random.split(keys[5], d)
        )
        self.pair_update_lns = tuple(LayerNorm(h) for _ in range(d))
        self.pair_update_projs = tuple(Linear(h, 2 * r, key=k, use_bias=False) for k in jax.random.split(keys[6], d))
        self.pair_transitions = tuple(
            _pair_transition(r, cfg.pair_transition_n, key=k) for k in jax.random.split(keys[7], d)
        )
        self.tri_mul_out = tuple(
            TriangleMultiplicativeUpdate(r, outgoing=True, key=k) for k in jax.random.split(keys[8], d)
        )
        self.tri_mul_in = tuple(
            TriangleMultiplicativeUpdate(r, outgoing=False, key=k) for k in jax.random.split(keys[9], d)
        )

        self.pae_ln, self.pae_head = LayerNorm(r), Linear(r, cfg.num_pae_bins, key=keys[10], use_bias=True)
        self.pde_ln, self.pde_head = LayerNorm(r), Linear(r, cfg.num_pde_bins, key=keys[11], use_bias=True)
        self.distogram_ln, self.distogram_head = (
            LayerNorm(r),
            Linear(r, cfg.num_distogram_bins, key=keys[12], use_bias=True),
        )
        self.plddt_ln = LayerNorm(h)
        self.plddt_weight = jnp.zeros((cfg.max_atoms_per_token, h, cfg.num_plddt_bins), dtype=jnp.float32)

    def __call__(
        self,
        s_trunk: Float[Array, "b t c"],
        flow_latent: Float[Array, "b t c"],
        x: Float[Array, "b n 3"],
        *,
        token_rep_atom_idxs: Int[Array, "b t"],
        atom_to_token_map: Int[Array, " n"],
        atom_to_tokatom_idx: Int[Array, " n"],
        residue_index: Float[Array, "b t"] | Int[Array, "b t"],
        entity_id: Float[Array, "b t"] | Int[Array, "b t"],
        asym_id: Float[Array, "b t"] | Int[Array, "b t"],
        sym_id: Float[Array, "b t"] | Int[Array, "b t"],
        token_mask: Bool[Array, "b t"] | None = None,
        kernel: TriangleKernel = "auto",
        remat: bool = False,
    ) -> dict[str, Array]:
        clamp = self.config.clamp_s_trunk
        s = self.s_combine_proj(
            jnp.concatenate(
                [self.s_trunk_ln(jnp.clip(s_trunk, -clamp, clamp)), self.flow_latent_ln(flow_latent)], axis=-1
            )
        )
        z = self.pair_sum_a(s)[:, :, None, :] + self.pair_sum_b(s)[:, None, :, :]
        bin_idx = distance_bin_index(x, token_rep_atom_idxs, self.distance_bins)
        z = z + self.distance_proj(jax.nn.one_hot(bin_idx, int(self.distance_bins.shape[0]) + 1, dtype=jnp.float32))

        pair_mask = None if token_mask is None else (token_mask[:, :, None] & token_mask[:, None, :]).astype(z.dtype)
        pos = jnp.stack(
            [a.astype(jnp.float32) for a in (residue_index, entity_id, asym_id, sym_id)],
            axis=-1,
        )

        for i, blk in enumerate(self.blocks):

            def _block_step(s_in: Array, z_in: Array, idx: int = i, b: TransformerBlock = blk) -> tuple[Array, Array]:
                attn_bias = project_pair_bias(
                    z_in, self.pair_to_bias_lns[idx], self.pair_to_bias_projs[idx], heads_first=True
                )
                s_out = b(s_in, pos=pos, attention_bias=attn_bias, key_mask=token_mask)
                p1, p2 = jnp.split(self.pair_update_projs[idx](self.pair_update_lns[idx](s_out)), 2, axis=-1)
                z_out = z_in + p1[:, :, None, :] + p2[:, None, :, :]
                z_out = z_out + self.tri_mul_out[idx](z_out, pair_mask, kernel=kernel)
                z_out = z_out + self.tri_mul_in[idx](z_out, pair_mask, kernel=kernel)
                pt = z_out
                for layer in self.pair_transitions[idx]:
                    pt = layer(pt)
                return s_out, z_out + pt

            s, z = jax.checkpoint(_block_step)(s, z) if remat else _block_step(s, z)

        pae_logits = self.pae_head(self.pae_ln(z))
        pde_logits = self.pde_head(self.pde_ln(z + jnp.swapaxes(z, 1, 2)))
        distogram_logits = self.distogram_head(self.distogram_ln(z))
        distogram_logits = distogram_logits + jnp.swapaxes(distogram_logits, 1, 2)

        a = s[:, atom_to_token_map.astype(jnp.int32), :]
        tokatom = jnp.clip(atom_to_tokatom_idx.astype(jnp.int32), 0, self.config.max_atoms_per_token - 1)
        plddt_logits = jnp.einsum(
            "...nc,ncb->...nb", self.plddt_ln(a).astype(jnp.float32), self.plddt_weight[tokatom].astype(jnp.float32)
        )
        return {
            "pae_logits": pae_logits,
            "pde_logits": pde_logits,
            "distogram_logits": distogram_logits,
            "plddt_logits": plddt_logits,
            "plddt": expected_value(plddt_logits),
        }


class SimpleFold2Confidence(eqx.Module):
    """SimpleFold2 confidence model: live-weight 3B trunk + 4-block confidence head."""

    arch: BioMoleculeFlowTransformer
    head: ConfidenceHead

    @classmethod
    def build(
        cls,
        trunk_config: ModelConfig | None = None,
        head_config: ConfidenceHeadConfig | None = None,
        *,
        key: PRNGKeyArray,
    ) -> "SimpleFold2Confidence":
        default_trunk, default_head = simplefold2_confidence()
        k1, k2 = jax.random.split(key)
        return cls(
            arch=BioMoleculeFlowTransformer(trunk_config or default_trunk, key=k1),
            head=ConfidenceHead(head_config or default_head, key=k2),
        )

    def __call__(
        self,
        coords_angstrom: Float[Array, "1 n 3"],
        feats: Mapping[str, Array],
        *,
        esm_layers: Sequence[Array] | None = None,
        esm_s: Array | None = None,
        latent: Float[Array, "1 m c"] | None = None,
        res_feat: Float[Array, "1 m 37"] | None = None,
        token_mask: Bool[Array, "1 m"] | None = None,
        atom_mask: Bool[Array, "1 n"] | None = None,
        kernel: TriangleKernel = "auto",
        remat: bool = False,
    ) -> dict[str, Array]:
        """Run the confidence trunk at ``t = 1`` on centered coordinates, then the confidence head."""
        x_norm = coords_angstrom.astype(jnp.float32) / jnp.asarray(self.arch.config.scale, dtype=jnp.float32)
        out = self.arch(
            x_norm,
            jnp.ones((1,), dtype=jnp.float32),
            feats,
            esm_layers=esm_layers,
            esm_s=esm_s,
            latent=latent,
            res_feat=res_feat,
            self_cond_pos=None,
            token_mask=token_mask,
            atom_mask=atom_mask,
            remat=remat,
        )
        return self.head(
            out["latent"].astype(jnp.float32),
            out["flow_latent"].astype(jnp.float32),
            coords_angstrom.astype(jnp.float32),
            token_rep_atom_idxs=feats["token_rep_atom_idxs"],
            atom_to_token_map=feats["atom_to_token_map"][0],
            atom_to_tokatom_idx=feats["atom_to_tokatom_idx"][0],
            residue_index=feats["residue_index"],
            entity_id=feats["entity_id"],
            asym_id=feats["asym_id"],
            sym_id=feats["sym_id"],
            token_mask=token_mask,
            kernel=kernel,
            remat=remat,
        )
