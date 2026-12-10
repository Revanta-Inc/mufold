import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.boltz2.config import Boltz2Config
from mufold.models.boltz2.metrics import (
    aggregated_metric,
    compute_ptms,
    pde_aggregates,
    plddt_aggregates,
)
from mufold.models.boltz2.model.pairformer import PairformerModule
from mufold.models.boltz2.model.trunk import (
    ContactConditioning,
    RelativePositionEncoder,
    add_pair_inputs,
    token_bonds_linear,
    token_bonds_type_embedding,
    torch_linspace,
)
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm

__all__ = [
    "ConfidenceHeads",
    "ConfidenceModule",
    "confidence_module",
    "distogram_bins",
    "representative_coords",
    "torch_cdist",
]

type Feats = dict[str, Array]

# torch.cdist uses the matmul form when either input has more rows than this.
CDIST_MM_THRESHOLD = 25


def representative_coords(x: Float[Array, "*S N 3"], feats: Feats) -> Float[Array, "*S n 3"]:
    rep = feats["token_to_rep_atom"]
    if rep.ndim == 2:
        idx, has = jnp.argmax(rep, axis=-1), jnp.any(rep != 0, axis=-1)
    else:
        idx, has = rep, feats["token_pad_mask"] > 0
    return jnp.where(has[:, None], x[..., idx, :], 0.0).astype(jnp.float32)


def torch_cdist(x: Float[Array, "n 3"]) -> Float[Array, "n n"]:
    x = x.astype(jnp.float32)
    if x.shape[0] <= CDIST_MM_THRESHOLD:
        return jnp.sqrt(jnp.sum(jnp.square(x[:, None, :] - x[None, :, :]), axis=-1))
    sq = jnp.sum(jnp.square(x), axis=-1, keepdims=True)
    ones = jnp.ones_like(sq)
    lhs = jnp.concatenate([-2.0 * x, sq, ones], axis=-1)
    rhs = jnp.concatenate([x, ones, sq], axis=-1)
    d2 = jnp.einsum("ik,jk->ij", lhs, rhs, precision=jax.lax.Precision.HIGHEST)
    return jnp.sqrt(jnp.maximum(d2, 1e-30))


def distogram_bins(d: Float[Array, "n n"], boundaries: Float[Array, " b"]) -> Array:
    """``(d[..., None] > boundaries).sum(-1)``: the bin of each distance."""
    return jnp.sum(d[..., None] > boundaries, axis=-1)


class ConfidenceHeads(eqx.Module):
    """PAE, PDE, pLDDT and resolved logits, plus every aggregate the writer reads."""

    to_pae_intra_logits: Linear | None
    to_pae_inter_logits: Linear | None
    to_pae_logits: Linear | None
    to_pde_intra_logits: Linear | None
    to_pde_inter_logits: Linear | None
    to_pde_logits: Linear | None
    to_plddt_logits: Linear
    to_resolved_logits: Linear

    def __init__(
        self,
        token_s: int,
        token_z: int,
        num_plddt_bins: int = 50,
        num_pde_bins: int = 64,
        num_pae_bins: int = 64,
        token_level_confidence: bool = True,
        use_separate_heads: bool = True,
        *,
        key: PRNGKeyArray,
    ) -> None:
        if not token_level_confidence:
            raise NotImplementedError("atom-level confidence is not used by Boltz-2")
        k = jax.random.split(key, 6)
        self.to_pae_intra_logits = self.to_pae_inter_logits = self.to_pae_logits = None
        self.to_pde_intra_logits = self.to_pde_inter_logits = self.to_pde_logits = None
        if use_separate_heads:
            self.to_pae_intra_logits = linear(token_z, num_pae_bins, k[0])
            self.to_pae_inter_logits = linear(token_z, num_pae_bins, k[1])
            self.to_pde_intra_logits = linear(token_z, num_pde_bins, k[2])
            self.to_pde_inter_logits = linear(token_z, num_pde_bins, k[3])
        else:
            self.to_pae_logits = linear(token_z, num_pae_bins, k[0])
            self.to_pde_logits = linear(token_z, num_pde_bins, k[2])
        self.to_plddt_logits = linear(token_s, num_plddt_bins, k[4])
        self.to_resolved_logits = linear(token_s, 2, k[5])

    @staticmethod
    def _pair_logits(
        intra: Linear | None,
        inter: Linear | None,
        joint: Linear | None,
        z: Array,
        same_chain: Array,
    ) -> Float[Array, "n n b"]:
        if joint is not None:
            return joint(z).astype(jnp.float32)
        assert intra is not None
        assert inter is not None
        return jnp.where(same_chain[..., None], intra(z).astype(jnp.float32), inter(z).astype(jnp.float32))

    def __call__(
        self,
        s: Float[Array, "n c_s"],
        z: Float[Array, "n n c_z"],
        x_pred: Float[Array, "N 3"],
        d: Float[Array, "n n"],
        feats: Feats,
        pred_distogram_logits: Float[Array, "n n b"],
    ) -> dict[str, Array]:
        """One sample. `d` is the representative-atom distance matrix; logits come out float32."""
        asym = feats["asym_id"]
        same_chain = asym[:, None] == asym[None, :]
        pae_logits = self._pair_logits(
            self.to_pae_intra_logits, self.to_pae_inter_logits, self.to_pae_logits, z, same_chain
        )
        z_sym = z + jnp.swapaxes(z, 0, 1)
        pde_logits = self._pair_logits(
            self.to_pde_intra_logits,
            self.to_pde_inter_logits,
            self.to_pde_logits,
            z_sym,
            same_chain,
        )
        resolved_logits = self.to_resolved_logits(s).astype(jnp.float32)
        plddt_logits = self.to_plddt_logits(s).astype(jnp.float32)

        plddt = aggregated_metric(plddt_logits)
        pde = aggregated_metric(pde_logits, end=32.0)
        return {
            "pde_logits": pde_logits,
            "plddt_logits": plddt_logits,
            "resolved_logits": resolved_logits,
            "pde": pde,
            "plddt": plddt,
            **plddt_aggregates(plddt, d, feats),
            **pde_aggregates(pde, pred_distogram_logits, feats),
            "pae_logits": pae_logits,
            "pae": aggregated_metric(pae_logits, end=32.0),
            **compute_ptms(pae_logits, x_pred, feats),
        }


class ConfidenceModule(eqx.Module):
    boundaries: Float[Array, " b"]
    dist_bin_pairwise_embed: Embedding
    s_to_z: Linear
    s_to_z_transpose: Linear
    s_to_z_prod_in1: Linear | None
    s_to_z_prod_in2: Linear | None
    s_to_z_prod_out: Linear | None
    s_inputs_norm: LayerNorm
    s_norm: LayerNorm
    z_norm: LayerNorm
    s_input_to_s: Linear | None
    rel_pos: RelativePositionEncoder | None
    token_bonds: Linear | None
    token_bonds_type: Embedding | None
    contact_conditioning: ContactConditioning | None
    pairformer_stack: PairformerModule
    confidence_heads: ConfidenceHeads

    def __init__(
        self,
        token_s: int,
        token_z: int,
        num_blocks: int,
        num_heads: int = 16,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        *,
        num_dist_bins: int = 64,
        max_dist: float = 22.0,
        add_s_to_z_prod: bool = True,
        add_s_input_to_s: bool = True,
        add_z_input_to_z: bool = True,
        bond_type_feature: bool = True,
        fix_sym_check: bool = True,
        cyclic_pos_enc: bool = True,
        conditioning_cutoff_min: float = 4.0,
        conditioning_cutoff_max: float = 20.0,
        num_plddt_bins: int = 50,
        num_pde_bins: int = 64,
        num_pae_bins: int = 64,
        use_separate_heads: bool = True,
        token_level_confidence: bool = True,
        key: PRNGKeyArray,
    ) -> None:
        k = jax.random.split(key, 12)
        self.boundaries = jnp.asarray(torch_linspace(2.0, max_dist, num_dist_bins - 1))
        self.dist_bin_pairwise_embed = Embedding(num_dist_bins, token_z, key=k[0], zero_init=True)
        self.s_to_z = linear(token_s, token_z, k[1], init="gating")
        self.s_to_z_transpose = linear(token_s, token_z, k[2], init="gating")
        self.s_to_z_prod_in1 = self.s_to_z_prod_in2 = self.s_to_z_prod_out = None
        if add_s_to_z_prod:
            self.s_to_z_prod_in1 = linear(token_s, token_z, k[3])
            self.s_to_z_prod_in2 = linear(token_s, token_z, k[4])
            self.s_to_z_prod_out = linear(token_z, token_z, k[5], init="gating")
        self.s_inputs_norm = LayerNorm(token_s)
        self.s_norm = LayerNorm(token_s)
        self.z_norm = LayerNorm(token_z)
        self.s_input_to_s = linear(token_s, token_s, k[6], init="gating") if add_s_input_to_s else None
        self.rel_pos = self.token_bonds = self.token_bonds_type = None
        self.contact_conditioning = None
        if add_z_input_to_z:
            self.rel_pos = RelativePositionEncoder(
                token_z, fix_sym_check=fix_sym_check, cyclic_pos_enc=cyclic_pos_enc, key=k[7]
            )
            self.token_bonds = token_bonds_linear(token_z, key=k[8])
            if bond_type_feature:
                self.token_bonds_type = token_bonds_type_embedding(token_z, key=k[9])
            self.contact_conditioning = ContactConditioning(
                token_z, conditioning_cutoff_min, conditioning_cutoff_max, key=k[10]
            )
        self.pairformer_stack = PairformerModule(
            token_s,
            token_z,
            num_blocks,
            num_heads,
            pairwise_head_width,
            pairwise_num_heads,
            key=k[11],
        )
        self.confidence_heads = ConfidenceHeads(
            token_s,
            token_z,
            num_plddt_bins,
            num_pde_bins,
            num_pae_bins,
            token_level_confidence,
            use_separate_heads,
            key=jax.random.fold_in(key, 1),
        )

    def pair_input(
        self,
        s_inputs: Float[Array, "n c_s"],
        s: Float[Array, "n c_s"],
        z: Float[Array, "n n c_z"],
        feats: Feats,
    ) -> tuple[Float[Array, "n c_s"], Float[Array, "n n c_z"]]:
        """The sample-independent ``(s, z)`` the pairformer starts from, minus the distogram."""
        s_inputs = self.s_inputs_norm(s_inputs)
        s = self.s_norm(s)
        if self.s_input_to_s is not None:
            s = s + self.s_input_to_s(s_inputs)
        z = self.z_norm(z)
        if self.rel_pos is not None:
            assert self.token_bonds is not None
            assert self.contact_conditioning is not None
            z, _ = add_pair_inputs(
                z,
                feats,
                rel_pos=self.rel_pos,
                token_bonds=self.token_bonds,
                token_bonds_type=self.token_bonds_type,
                contact_conditioning=self.contact_conditioning,
            )
        z = z + self.s_to_z(s_inputs)[:, None, :] + self.s_to_z_transpose(s_inputs)[None, :, :]
        if self.s_to_z_prod_out is not None:
            assert self.s_to_z_prod_in1 is not None
            assert self.s_to_z_prod_in2 is not None
            z = z + self.s_to_z_prod_out(
                self.s_to_z_prod_in1(s_inputs)[:, None, :] * self.s_to_z_prod_in2(s_inputs)[None, :, :]
            )
        return s, z

    def __call__(
        self,
        s_inputs: Float[Array, "n c_s"],
        s: Float[Array, "n c_s"],
        z: Float[Array, "n n c_z"],
        x_pred: Float[Array, "S N 3"],
        feats: Feats,
        pred_distogram_logits: Float[Array, "n n b"],
        *,
        kernel: TriangleKernelSpec = "auto",
        remat: bool = False,
        padded: bool = True,
    ) -> dict[str, Array]:
        s, z = self.pair_input(s_inputs, s, z, feats)
        mask = feats["token_pad_mask"].astype(jnp.float32)
        pair_mask = mask[:, None] * mask[None, :] if padded else None

        def one_sample(x: Array) -> dict[str, Array]:
            d = torch_cdist(representative_coords(x, feats))
            z_x = z + self.dist_bin_pairwise_embed(distogram_bins(d, self.boundaries))
            s_t, z_t = self.pairformer_stack(s, z_x, mask, pair_mask, kernel=kernel, remat=remat)
            return self.confidence_heads(s_t, z_t, x, d, feats, pred_distogram_logits)

        return jax.lax.map(one_sample, x_pred)


def confidence_module(cfg: Boltz2Config, *, key: PRNGKeyArray) -> ConfidenceModule:
    c, p = cfg.confidence, cfg.confidence.pairformer
    return ConfidenceModule(
        cfg.dims.token_s,
        cfg.dims.token_z,
        p.num_blocks,
        p.num_heads,
        p.pairwise_head_width,
        p.pairwise_num_heads,
        num_dist_bins=c.num_dist_bins,
        max_dist=c.max_dist,
        add_s_to_z_prod=c.add_s_to_z_prod,
        add_s_input_to_s=c.add_s_input_to_s,
        add_z_input_to_z=c.add_z_input_to_z,
        bond_type_feature=cfg.bond_type_feature,
        fix_sym_check=cfg.fix_sym_check,
        cyclic_pos_enc=cfg.cyclic_pos_enc,
        conditioning_cutoff_min=cfg.conditioning_cutoff_min,
        conditioning_cutoff_max=cfg.conditioning_cutoff_max,
        num_plddt_bins=c.num_plddt_bins,
        num_pde_bins=c.num_pde_bins,
        num_pae_bins=c.num_pae_bins,
        use_separate_heads=c.use_separate_heads,
        token_level_confidence=c.token_level_confidence,
        key=key,
    )
