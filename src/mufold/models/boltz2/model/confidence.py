import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.boltz2.config import Boltz2Config
from mufold.models.boltz2.metrics import (
    aggregated_metric,
    bin_centers,
    compute_ptms,
    pde_aggregates,
    plddt_aggregates,
    tm_function,
)
from mufold.models.boltz2.model.pairformer import PairformerModule
from mufold.models.boltz2.model.trunk import (
    ContactConditioning,
    RelativePositionEncoder,
    token_bonds_linear,
    token_bonds_type_embedding,
    torch_linspace,
)
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernelSpec, is_differentiating
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import BF16_PAIR_ABOVE, bf16_pair_carry, env_threshold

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
    def _pair_logits_slab(
        intra: Linear | None,
        inter: Linear | None,
        joint: Linear | None,
        z: Array,
        asym: Array,
        i0: Array | int,
        size: int,
        *,
        sym: bool = False,
    ) -> Array:
        z_sl = jax.lax.dynamic_slice_in_dim(z, i0, size, axis=0)
        if sym:
            z_col = jax.lax.dynamic_slice_in_dim(z, i0, size, axis=1)
            z_sl = z_sl + jnp.swapaxes(z_col, 0, 1)
        if joint is not None:
            return joint(z_sl).astype(jnp.float32)
        assert intra is not None
        assert inter is not None
        asym_i = jax.lax.dynamic_slice_in_dim(asym, i0, size, axis=0)
        same_sl = asym_i[:, None] == asym[None, :]
        return jnp.where(same_sl[..., None], intra(z_sl).astype(jnp.float32), inter(z_sl).astype(jnp.float32))

    @classmethod
    def _pair_logits(
        cls,
        intra: Linear | None,
        inter: Linear | None,
        joint: Linear | None,
        z: Array,
        asym: Array,
        *,
        sym: bool = False,
        row_chunk: int | None = None,
    ) -> Float[Array, "n n b"]:
        n, _, c_z = z.shape
        out_bins = joint.out_features if joint is not None else (intra.out_features if intra is not None else 0)
        if row_chunk is None:
            if n <= env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE):
                row_chunk = n
            else:
                per_row = n * (c_z + 2 * out_bins) * 4
                raw = max(1, (64 << 20) // max(1, per_row))
                row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return cls._pair_logits_slab(intra, inter, joint, z, asym, 0, n, sym=sym)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        body = jax.checkpoint(
            lambda i0: cls._pair_logits_slab(intra, inter, joint, z, asym, i0, row_chunk, sym=sym),
            prevent_cse=False,
        )
        out = jax.lax.map(body, starts).reshape(full, n, out_bins)
        if full != n:
            out = jnp.concatenate(
                (out, cls._pair_logits_slab(intra, inter, joint, z, asym, full, n - full, sym=sym)), axis=0
            )
        return out

    @classmethod
    def _stream_pair_expectations(
        cls,
        intra: Linear | None,
        inter: Linear | None,
        joint: Linear | None,
        z: Array,
        asym: Array,
        weights: tuple[Array, ...],
        *,
        sym: bool = False,
        row_chunk: int | None = None,
    ) -> tuple[Array, ...]:
        """Row-chunked float32 softmax expectations without materializing ``[n, n, bins]`` logits."""
        n, _, c_z = z.shape
        out_bins = joint.out_features if joint is not None else (intra.out_features if intra is not None else 0)
        if row_chunk is None:
            if n <= env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE):
                row_chunk = n
            else:
                per_row = n * (c_z + 2 * out_bins) * 4
                raw = max(1, (64 << 20) // max(1, per_row))
                row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))

        def slab(i0: Array | int, size: int) -> tuple[Array, ...]:
            logits_sl = cls._pair_logits_slab(intra, inter, joint, z, asym, i0, size, sym=sym)
            probs_sl = jax.nn.softmax(logits_sl, axis=-1)
            return tuple(jnp.sum(probs_sl * w, axis=-1) for w in weights)

        if n <= row_chunk:
            return slab(0, n)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        mapped = jax.lax.map(jax.checkpoint(lambda i0: slab(i0, row_chunk), prevent_cse=False), starts)
        outs = tuple(m.reshape(full, n) for m in mapped)
        if full != n:
            tails = slab(full, n - full)
            outs = tuple(jnp.concatenate((o, t), axis=0) for o, t in zip(outs, tails, strict=True))
        return outs

    def __call__(
        self,
        s: Float[Array, "n c_s"],
        z: Float[Array, "n n c_z"],
        x_pred: Float[Array, "N 3"],
        d: Float[Array, "n n"],
        feats: Feats,
        pred_distogram_logits: Float[Array, "n n b"] | Float[Array, "n n"],
        *,
        row_chunk: int | None = None,
        keep_pair_logits: bool | None = None,
    ) -> dict[str, Array]:
        """One sample. `d` is the representative-atom distance matrix; expectations run in float32."""
        asym = feats["asym_id"]
        n = int(z.shape[0])
        if keep_pair_logits is None:
            is_diff = is_differentiating()
            keep_pair_logits = not (bf16_pair_carry(n) and not is_diff)

        resolved_logits = self.to_resolved_logits(s).astype(jnp.float32)
        plddt_logits = self.to_plddt_logits(s).astype(jnp.float32)
        plddt = aggregated_metric(plddt_logits)

        if not keep_pair_logits:
            pae_bins = (
                self.to_pae_logits.out_features
                if self.to_pae_logits is not None
                else (self.to_pae_intra_logits.out_features if self.to_pae_intra_logits is not None else 64)
            )
            pde_bins = (
                self.to_pde_logits.out_features
                if self.to_pde_logits is not None
                else (self.to_pde_intra_logits.out_features if self.to_pde_intra_logits is not None else 64)
            )
            pae_centers = jnp.asarray(bin_centers(pae_bins, 32.0))
            pde_centers = jnp.asarray(bin_centers(pde_bins, 32.0))
            tm_value = tm_function(pae_centers, feats["token_pad_mask"].astype(jnp.float32).sum())
            pae, tm = self._stream_pair_expectations(
                self.to_pae_intra_logits,
                self.to_pae_inter_logits,
                self.to_pae_logits,
                z,
                asym,
                (pae_centers, tm_value),
                sym=False,
                row_chunk=row_chunk,
            )
            (pde,) = self._stream_pair_expectations(
                self.to_pde_intra_logits,
                self.to_pde_inter_logits,
                self.to_pde_logits,
                z,
                asym,
                (pde_centers,),
                sym=True,
                row_chunk=row_chunk,
            )
            return {
                "plddt_logits": plddt_logits,
                "resolved_logits": resolved_logits,
                "pde": pde,
                "plddt": plddt,
                **plddt_aggregates(plddt, d, feats),
                **pde_aggregates(pde, pred_distogram_logits, feats),
                "pae": pae,
                **compute_ptms(None, x_pred, feats, tm=tm),
            }

        pae_logits = self._pair_logits(
            self.to_pae_intra_logits,
            self.to_pae_inter_logits,
            self.to_pae_logits,
            z,
            asym,
            sym=False,
            row_chunk=row_chunk,
        )
        pde_logits = self._pair_logits(
            self.to_pde_intra_logits,
            self.to_pde_inter_logits,
            self.to_pde_logits,
            z,
            asym,
            sym=True,
            row_chunk=row_chunk,
        )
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
        *,
        row_chunk: int | None = None,
    ) -> tuple[Float[Array, "n c_s"], Float[Array, "n n c_z"]]:
        """The sample-independent ``(s, z)`` the pairformer starts from, minus the distogram."""
        s_inputs = self.s_inputs_norm(s_inputs)
        s = self.s_norm(s)
        if self.s_input_to_s is not None:
            s = s + self.s_input_to_s(s_inputs)
        sz1 = self.s_to_z(s_inputs)
        sz2 = self.s_to_z_transpose(s_inputs)
        p1 = self.s_to_z_prod_in1(s_inputs) if self.s_to_z_prod_in1 is not None else None
        p2 = self.s_to_z_prod_in2(s_inputs) if self.s_to_z_prod_in2 is not None else None

        n, _, c_z = z.shape
        out_dtype = jnp.bfloat16 if bf16_pair_carry(n) else None

        def slab(z_src: Array, i0: Array | int, size: int) -> Array:
            z_sl = self.z_norm(jax.lax.dynamic_slice_in_dim(z_src, i0, size, axis=0))
            if self.rel_pos is not None:
                assert self.token_bonds is not None
                assert self.contact_conditioning is not None
                z_sl = z_sl + self.rel_pos.row_slice(feats, i0, size)
                tb_sl = jax.lax.dynamic_slice_in_dim(feats["token_bonds"], i0, size, axis=0)
                z_sl = z_sl + self.token_bonds(tb_sl.astype(jnp.float32))
                if self.token_bonds_type is not None:
                    ty_sl = jax.lax.dynamic_slice_in_dim(feats["type_bonds"], i0, size, axis=0)
                    z_sl = z_sl + self.token_bonds_type(ty_sl)
                z_sl = z_sl + self.contact_conditioning.row_slice(feats, i0, size)
            sz1_sl = jax.lax.dynamic_slice_in_dim(sz1, i0, size, axis=0)
            z_sl = z_sl + sz1_sl[:, None, :] + sz2[None, :, :]
            if self.s_to_z_prod_out is not None:
                assert p1 is not None
                assert p2 is not None
                p1_sl = jax.lax.dynamic_slice_in_dim(p1, i0, size, axis=0)
                z_sl = z_sl + self.s_to_z_prod_out(p1_sl[:, None, :] * p2[None, :, :])
            return z_sl.astype(out_dtype) if out_dtype is not None else z_sl

        if row_chunk is None:
            if n <= env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE):
                row_chunk = n
            else:
                per_row = n * (3 * c_z) * 4
                raw = max(1, (64 << 20) // max(1, per_row))
                row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            z_out = slab(z, 0, n)
        elif z.dtype == jnp.bfloat16 and out_dtype == jnp.bfloat16:
            full = (n // row_chunk) * row_chunk
            starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)

            def step_in(z_c: Array, i0: Array) -> tuple[Array, None]:
                return jax.lax.dynamic_update_slice_in_dim(z_c, slab(z_c, i0, row_chunk), i0, axis=0), None

            z_out, _ = jax.lax.scan(jax.checkpoint(step_in, prevent_cse=False), z, starts)
            if full != n:
                z_out = jax.lax.dynamic_update_slice_in_dim(z_out, slab(z_out, full, n - full), full, axis=0)
        else:
            full = (n // row_chunk) * row_chunk
            starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
            body = jax.checkpoint(lambda i0: slab(z, i0, row_chunk), prevent_cse=False)
            z_out = jax.lax.map(body, starts).reshape(full, n, c_z)
            if full != n:
                z_out = jnp.concatenate((z_out, slab(z, full, n - full)), axis=0)
        return s, z_out

    def _add_dist_embed(
        self, z: Float[Array, "n n c_z"], d: Float[Array, "n n"], *, row_chunk: int | None = None
    ) -> Float[Array, "n n c_z"]:
        n, _, c_z = z.shape
        z_dtype = z.dtype
        narrow = z_dtype == jnp.bfloat16 or bf16_pair_carry(n)

        def slab(z_src: Array, i0: Array | int, size: int) -> Array:
            z_sl = jax.lax.dynamic_slice_in_dim(z_src, i0, size, axis=0)
            d_sl = jax.lax.dynamic_slice_in_dim(d, i0, size, axis=0)
            emb = self.dist_bin_pairwise_embed(distogram_bins(d_sl, self.boundaries))
            return z_sl + (emb.astype(z_dtype) if narrow else emb)

        if row_chunk is None:
            if n <= env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE):
                row_chunk = n
            else:
                per_row = n * (c_z + int(self.boundaries.shape[0])) * 4
                raw = max(1, (64 << 20) // max(1, per_row))
                row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return slab(z, 0, n)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        if z_dtype == jnp.bfloat16:

            def step(z_c: Array, i0: Array) -> tuple[Array, None]:
                return jax.lax.dynamic_update_slice_in_dim(z_c, slab(z_c, i0, row_chunk), i0, axis=0), None

            out, _ = jax.lax.scan(jax.checkpoint(step, prevent_cse=False), z, starts)
            if full != n:
                out = jax.lax.dynamic_update_slice_in_dim(out, slab(out, full, n - full), full, axis=0)
            return out
        body = jax.checkpoint(lambda i0: slab(z, i0, row_chunk), prevent_cse=False)
        out = jax.lax.map(body, starts).reshape(full, n, c_z)
        if full != n:
            out = jnp.concatenate((out, slab(z, full, n - full)), axis=0)
        return out

    def __call__(
        self,
        s_inputs: Float[Array, "n c_s"],
        s: Float[Array, "n c_s"],
        z: Float[Array, "n n c_z"],
        x_pred: Float[Array, "S N 3"],
        feats: Feats,
        pred_distogram_logits: Float[Array, "n n b"] | Float[Array, "n n"],
        *,
        kernel: TriangleKernelSpec = "auto",
        remat: bool = False,
        padded: bool = True,
        keep_pair_logits: bool | None = None,
    ) -> dict[str, Array]:
        s, z = self.pair_input(s_inputs, s, z, feats)
        mask = feats["token_pad_mask"].astype(jnp.float32)
        pair_mask = mask[:, None] * mask[None, :] if padded else None
        prepared_pf = self.pairformer_stack.prepare_pair(z, kernel) if self.pairformer_stack.layers else None

        def one_sample(x: Array) -> dict[str, Array]:
            d = torch_cdist(representative_coords(x, feats))
            z_x = self._add_dist_embed(z, d)
            s_t, z_t = self.pairformer_stack(
                s, z_x, mask, pair_mask, kernel=kernel, remat=remat, prepared_stack=prepared_pf
            )
            return self.confidence_heads(
                s_t, z_t, x, d, feats, pred_distogram_logits, keep_pair_logits=keep_pair_logits
            )

        if x_pred.shape[0] == 1:
            return jax.tree.map(lambda a: a[None], one_sample(x_pred[0]))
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
