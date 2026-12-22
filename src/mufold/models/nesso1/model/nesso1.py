from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.boltz2.model.pairformer import PairformerNoSeqModule
from mufold.models.nesso1.config import NessoConfig, nesso1
from mufold.models.nesso1.data.const import bond_types
from mufold.models.nesso1.distogram import compute_expected_distance
from mufold.models.nesso1.model.affinity import AffinityModule, affinity_modules, ensemble_affinity
from mufold.models.nesso1.model.crop import (
    affinity_pocket_mask,
    apply_token_mask,
    crop_feats,
    crop_index,
    crop_pairs,
    crop_tokens,
    merge_distogram,
    refine_pocket_mask,
    uncrop_pairs,
    uncrop_tokens,
)
from mufold.models.nesso1.model.encoders import relative_position_encoder
from mufold.models.nesso1.model.esm_module import ESMModule
from mufold.models.nesso1.model.trunk import InputEmbedder
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernel
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.progress import emit_step, step_callbacks_enabled

__all__ = ["Nesso1", "nesso1_model"]

Feats = dict[str, Any]
# The seventh embedding row is unused.
N_BOND_TYPES = len(bond_types) + 1


class Nesso1(eqx.Module):
    input_embedder: InputEmbedder
    rel_pos: Any
    z_init_1: Linear
    z_init_2: Linear
    token_bonds: Linear
    token_bonds_type: Embedding
    z_norm: LayerNorm
    z_recycle: Linear
    esm_module: ESMModule
    pairformer_module: PairformerNoSeqModule
    distogram_head: Linear
    affinity_module: AffinityModule
    affinity_module2: AffinityModule
    config: NessoConfig = eqx.field(static=True)

    def __init__(self, config: NessoConfig | None = None, *, key: PRNGKeyArray) -> None:
        config = config or nesso1()
        dims = config.dims
        k = jax.random.split(key, 12)
        self.config = config
        self.input_embedder = InputEmbedder(dims, config.embedder, key=k[0])
        self.rel_pos = relative_position_encoder(dims.token_z, key=k[1])
        self.z_init_1 = Linear(dims.token_s, dims.token_z, key=k[2], use_bias=False)
        self.z_init_2 = Linear(dims.token_s, dims.token_z, key=k[3], use_bias=False)
        self.token_bonds = Linear(1, dims.token_z, key=k[4], use_bias=False)
        self.token_bonds_type = Embedding(N_BOND_TYPES, dims.token_z, key=k[5])
        self.z_norm = LayerNorm(dims.token_z)
        self.z_recycle = Linear(dims.token_z, dims.token_z, key=k[6], use_bias=False)
        self.esm_module = ESMModule(dims.token_s, dims.token_z, config.esm, key=k[7])
        self.pairformer_module = PairformerNoSeqModule(
            dims.token_z,
            config.pairformer.num_blocks,
            config.pairformer.pairwise_head_width,
            config.pairformer.pairwise_num_heads,
            key=k[8],
        )
        self.distogram_head = Linear(dims.token_z, dims.num_dist_bins, key=k[9])
        self.affinity_module, self.affinity_module2 = affinity_modules(config, key=k[10])

    def _pair_init(self, s_inputs: Float[Array, "n c_s"], feats: Feats) -> Float[Array, "n n c_z"]:
        z = self.z_init_1(s_inputs)[:, None, :] + self.z_init_2(s_inputs)[None, :, :]
        z = z + self.rel_pos(feats)
        z = z + self.token_bonds(feats["token_bonds"].astype(jnp.float32))
        return z + self.token_bonds_type(feats["type_bonds"].astype(jnp.int32))

    def _distogram(self, z: Float[Array, "n n c_z"]) -> Float[Array, "n n b"]:
        """The head reads the *symmetrized* pair, ``z + z.transpose(1, 2)``."""
        return self.distogram_head(z + jnp.swapaxes(z, 0, 1))

    def __call__(
        self,
        feats: Feats,
        *,
        recycling_steps: int | None = None,
        refine: bool | None = None,
        crop_size: int | None = None,
        kernel: TriangleKernel = "auto",
        reference_gradients: bool = False,
        remat: bool = False,
    ) -> dict[str, Array]:
        """Recycling steps count passes after the first. The optional pocket crop is selected after the first pass."""
        s_inputs, feats, out = self.trunk_forward(
            feats, recycling_steps=recycling_steps, refine=refine, crop_size=crop_size, kernel=kernel, remat=remat
        )
        if self.config.affinity_prediction:
            out.update(
                self.affinity_forward(
                    s_inputs,
                    feats,
                    out["z"],
                    out["pdistogram_crop"],
                    crop_index=out.get("crop_index"),
                    num_tokens=out["token_mask"].shape[0],
                    kernel=kernel,
                    reference_gradients=reference_gradients,
                    remat=remat,
                )
            )
        return out

    def trunk_forward(
        self,
        feats: Feats,
        *,
        recycling_steps: int | None = None,
        refine: bool | None = None,
        crop_size: int | None = None,
        kernel: TriangleKernel = "auto",
        remat: bool = False,
    ) -> tuple[Array, Feats, dict[str, Array]]:
        cfg = self.config
        steps = cfg.inference.recycling_steps if recycling_steps is None else recycling_steps
        if steps < 0:
            raise ValueError("recycling_steps must be nonnegative")
        do_refine = cfg.inference.refine_protein_inference if refine is None else refine

        s_inputs = self.input_embedder(feats)
        z_init = self._pair_init(s_inputs, feats)
        z = jnp.zeros_like(z_init)
        n = z.shape[0]
        out: dict[str, Array] = {}
        token_mask = feats["token_pad_mask"] != 0

        def trunk(z: Array, z_init: Array, s_inputs: Array, feats: Feats) -> Array:
            mask = (feats["token_pad_mask"] != 0).astype(jnp.float32)
            pair_mask = mask[:, None] * mask[None, :]
            z = z_init + self.z_recycle(self.z_norm(z))
            z = self.esm_module(z, s_inputs, feats["s_esm"], pair_mask)
            return self.pairformer_module(z, pair_mask, kernel=kernel, remat=remat)

        tracked = step_callbacks_enabled()
        total_passes = steps + 1
        z = trunk(z, z_init, s_inputs, feats)
        if tracked:
            emit_step("trunk", jnp.int32(0), total_passes, z)
        pdistogram_full = keep = index = None
        if do_refine and steps >= 1:
            # Select the crop after the first pass and merge its final distogram into the pre-crop readout.
            pdistogram_full = jax.lax.stop_gradient(self._distogram(z))
            d_exp = compute_expected_distance(pdistogram_full, max_dist=cfg.dims.max_dist)
            keep = refine_pocket_mask(
                jax.lax.stop_gradient(d_exp),
                feats,
                cutoff=cfg.inference.refine_protein_cutoff,
                max_tokens=cfg.inference.refine_protein_tokens_budget,
            )
            out["refine_mask"] = keep
            token_mask = token_mask & keep
            if crop_size is not None and crop_size < n:
                index = crop_index(keep, crop_size)
                z, z_init = crop_pairs(z, index), crop_pairs(z_init, index)
                s_inputs = crop_tokens(s_inputs, index)
                feats = crop_feats(feats, index)
                out["crop_index"] = index
            else:
                feats = apply_token_mask(feats, keep)

        if steps:
            # After the optional crop, every remaining recycle sees the same
            # features and initial pair. Scan compiles one trunk body.
            def _scan_body(carry: Array, idx: Any) -> tuple[Array, None]:
                next_z = trunk(carry, z_init, s_inputs, feats)
                if tracked:
                    emit_step("trunk", idx, total_passes, next_z)
                return next_z, None

            scan_xs = jnp.arange(1, total_passes, dtype=jnp.int32) if tracked else None
            z, _ = jax.lax.scan(_scan_body, z, xs=scan_xs, length=steps)

        pdistogram = self._distogram(z)
        out["z"] = z
        out["token_mask"] = token_mask.astype(jnp.float32)
        out["pdistogram_crop"] = pdistogram
        if index is not None:
            assert pdistogram_full is not None
            out["pdistogram"] = uncrop_pairs(pdistogram_full, pdistogram, index)
        elif keep is not None:
            assert pdistogram_full is not None
            out["pdistogram"] = merge_distogram(pdistogram_full, pdistogram, keep)
        else:
            out["pdistogram"] = pdistogram

        return s_inputs, feats, out

    def affinity_forward(
        self,
        s_inputs: Array,
        feats: Feats,
        z: Array,
        pdistogram: Array,
        *,
        crop_index: Array | None = None,
        num_tokens: int | None = None,
        kernel: TriangleKernel = "auto",
        reference_gradients: bool = False,
        remat: bool = False,
    ) -> dict[str, Array]:
        cfg = self.config
        d_exp = compute_expected_distance(pdistogram, max_dist=cfg.dims.max_dist)
        pocket = affinity_pocket_mask(d_exp, feats, cutoff=cfg.inference.affinity_protein_cutoff)
        affinity_feats = apply_token_mask(feats, pocket)
        # Gradient blocking across the softmax is optional.
        probabilities = jax.nn.softmax(pdistogram, axis=-1)
        if reference_gradients:
            probabilities = jax.lax.stop_gradient(probabilities)
        heads = [
            module(
                s_inputs,
                z,
                probabilities,
                affinity_feats,
                kernel=kernel,
                reference_gradients=reference_gradients,
                remat=remat,
            )
            for module in (self.affinity_module, self.affinity_module2)
        ]
        pocket = pocket.astype(jnp.float32)
        if crop_index is not None:
            if num_tokens is None:
                raise ValueError("a gathered crop needs num_tokens to map the pocket back")
            pocket = uncrop_tokens(pocket, crop_index, num_tokens)
        return {"affinity_pocket_mask": pocket, **ensemble_affinity(*heads)}


def nesso1_model(config: NessoConfig | None = None, *, key: PRNGKeyArray | None = None) -> Nesso1:
    """A shape-only :class:`Nesso1` ready for :func:`mufold.convert.load_weights`."""
    return eqx.filter_eval_shape(lambda k: Nesso1(config, key=k), key if key is not None else jax.random.key(0))
