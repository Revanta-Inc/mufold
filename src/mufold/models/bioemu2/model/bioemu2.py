from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from mufold.convert import load_weights
from mufold.models.bioemu2.config import PREVIEW_CONFIG, BioEmu2Config
from mufold.models.bioemu2.model.atoms import InputEmbedder
from mufold.models.bioemu2.model.diffusion import DualStreamDiffusionModule, StaticContext
from mufold.models.bioemu2.model.layers import FusedRelativePositionEncoder
from mufold.models.bioemu2.model.trunk import PairMixerSequenceEmbedder
from mufold.nn.chunk import map_rows, row_chunk_size
from mufold.nn.kernels import TriangleKernel
from mufold.nn.linear import Linear
from mufold.nn.precision import autocast, bf16_pair_carry, compute_dtype
from mufold.nn.recycling import EmbeddedInputs, RecyclingState
from mufold.sampling import edm_c_noise, edm_denoised, edm_input
from mufold.weights import checkpoint_path


class TrunkEmbeddings(eqx.Module):
    s_inputs: Array
    single: Array
    pair: Array
    relative_position_encoding: Array | None
    distogram: Array

    def float32(self, *, keep_pair_dtype: bool = False) -> "TrunkEmbeddings":
        return TrunkEmbeddings(
            s_inputs=self.s_inputs.astype(jnp.float32),
            single=self.single.astype(jnp.float32),
            pair=self.pair if keep_pair_dtype else self.pair.astype(jnp.float32),
            relative_position_encoding=(
                None if self.relative_position_encoding is None else self.relative_position_encoding.astype(jnp.float32)
            ),
            distogram=self.distogram.astype(jnp.float32),
        )


class DistogramModule(eqx.Module):
    fp32_weights: ClassVar[bool] = True
    distogram: Linear

    def __init__(self, token_z: int, num_bins: int, *, key: Array) -> None:
        self.distogram = Linear(token_z, num_bins, key=key)

    def __call__(self, z: Array, *, row_chunk: int | None = None) -> Array:
        n, c_z = z.shape[-2], z.shape[-1]
        num_bins = self.distogram.out_features
        lead_size = 1
        for d in z.shape[:-3]:
            lead_size *= d
        rc = (
            row_chunk
            if row_chunk is not None
            else row_chunk_size(n, lead_size * n * (c_z + num_bins) * 4, budget=64 << 20)
        )

        def slab(i0: Array | int, size: int) -> Array:
            z_row = jax.lax.dynamic_slice_in_dim(z, i0, size, axis=-3).astype(jnp.float32)
            z_col = jax.lax.dynamic_slice_in_dim(z, i0, size, axis=-2).astype(jnp.float32)
            return self.distogram(z_row + z_col.swapaxes(-2, -3))

        with autocast(None):
            return map_rows(n, slab, chunk_size=rc, axis=-3)


class BioEmu2(eqx.Module):
    sequence_embedder: PairMixerSequenceEmbedder
    input_embedder: InputEmbedder
    rel_pos: FusedRelativePositionEncoder
    token_bonds: Linear
    distogram_module: DistogramModule
    structure_module: DualStreamDiffusionModule
    config: BioEmu2Config = eqx.field(static=True)

    def __init__(self, config: BioEmu2Config = PREVIEW_CONFIG, *, key: Array) -> None:
        keys = jax.random.split(key, 6)
        self.sequence_embedder = PairMixerSequenceEmbedder(config, key=keys[0])
        self.input_embedder = InputEmbedder(config, key=keys[1])
        self.rel_pos = FusedRelativePositionEncoder(config.token_z, key=keys[2], r_max=config.r_max, s_max=config.s_max)
        self.token_bonds = Linear(1, config.token_z, key=keys[3], use_bias=False)
        self.distogram_module = DistogramModule(config.token_z, config.num_bins_distogram, key=keys[4])
        self.structure_module = DualStreamDiffusionModule(config, key=keys[5])
        self.config = config

    @classmethod
    def from_checkpoint(cls, path: str | Path | None = None, *, config: BioEmu2Config = PREVIEW_CONFIG) -> "BioEmu2":
        source = checkpoint_path(path, "bioemu2", "bioemu2-preview.safetensors.index.json")
        shape = eqx.filter_eval_shape(cls, config, key=jax.random.key(0))
        return load_weights(shape, source)

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.input_embedder, self.rel_pos, self.token_bonds)

    def embed_inputs(
        self,
        feats: dict[str, Array],
        *,
        remat: bool = False,
        fp32_residuals: bool = False,
    ) -> EmbeddedInputs:
        with autocast(None if fp32_residuals else compute_dtype()):
            inputs = self.input_embedder(feats, remat=remat)
            relpos = self.rel_pos(feats)
        emb = self.sequence_embedder.embed_inputs(inputs, feats, fp32_residuals=fp32_residuals)
        return replace(emb, relpos=relpos)

    def trunk(
        self,
        feats: dict[str, Array],
        *,
        recycling_steps: int = 0,
        kernel: TriangleKernel = "auto",
        remat: bool = False,
        stop_recycling_gradient: bool = True,
        initial_state: RecyclingState | None = None,
        unconditional: bool = False,
        fp32_residuals: bool = False,
        embedded: EmbeddedInputs | None = None,
    ) -> TrunkEmbeddings:
        with autocast(None if fp32_residuals else compute_dtype()):
            inputs = self.input_embedder(feats, remat=remat) if embedded is None else embedded.s_inputs
        state = self.sequence_embedder(
            inputs,
            feats,
            recycling_steps=recycling_steps,
            kernel=kernel,
            remat=remat,
            stop_recycling_gradient=stop_recycling_gradient,
            initial_state=initial_state,
            unconditional=unconditional,
            fp32_residuals=fp32_residuals,
            embedded=embedded,
        )
        assert state.s is not None
        n_tok = int(state.z.shape[0])
        if embedded is not None and embedded.relpos is not None:
            relpos = embedded.relpos
        elif bf16_pair_carry(n_tok):
            relpos = None
        else:
            with autocast(None if fp32_residuals else compute_dtype()):
                relpos = self.rel_pos(feats)
        return TrunkEmbeddings(inputs, state.s, state.z, relpos, self.distogram_module(state.z))

    def compute_static_context(
        self,
        feats: dict[str, Array],
        trunk: TrunkEmbeddings,
        *,
        cache_conditioning: bool = False,
    ) -> StaticContext:
        return self.structure_module.compute_static_context(
            trunk.single,
            trunk.pair,
            trunk.relative_position_encoding,
            feats,
            s_inputs=trunk.s_inputs,
            cache_conditioning=cache_conditioning,
            rel_pos=self.rel_pos,
        )

    def denoise(
        self,
        context: StaticContext,
        trunk: TrunkEmbeddings,
        coords: Array,
        sigma: Array,
        *,
        remat: bool = False,
        single_conditioning: Array | None = None,
    ) -> Array:
        sd = self.config.sigma_data
        update = self.structure_module.denoise(
            context,
            trunk.s_inputs,
            trunk.single,
            edm_input(coords, sigma, sd),
            edm_c_noise(sigma, sd, min_ratio=None),
            remat=remat,
            single_conditioning=single_conditioning,
        )
        return edm_denoised(coords, update, sigma, sd)
