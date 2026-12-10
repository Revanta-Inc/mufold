from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, DTypeLike, Float, PRNGKeyArray

from mufold.models.esmc.model import EsmcModel
from mufold.models.esmfold2.config import ModelConfig
from mufold.models.esmfold2.model.common import ESMFold2Common, TrunkDraws
from mufold.models.esmfold2.model.embedders import lm_dropout_keep
from mufold.models.esmfold2.model.heads import ExperimentalConfidenceHead
from mufold.models.esmfold2.model.msa import ExperimentalMSAEncoder
from mufold.models.esmfold2.model.recurrence import build_msa_encoder, draw_msa, msa_loop, scan_loops, starting_pair
from mufold.models.esmfold2.model.release import RECOMPUTE_Z_INIT_ABOVE
from mufold.nn.kernels import TriangleKernel
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import BF16_PAIR_ABOVE, autocast, env_threshold
from mufold.nn.recycling import EmbeddedInputs, RecyclingState

__all__ = ["ESMFold2Experimental"]


class ESMFold2Experimental(ESMFold2Common):
    pair_loop_proj: list[LayerNorm | Linear]
    confidence_head: ExperimentalConfidenceHead | None  # ty: ignore[incompatible-mutable-override]
    msa_encoder: ExperimentalMSAEncoder | None

    def __init__(self, config: ModelConfig, *, key: PRNGKeyArray, esmc: EsmcModel | None = None) -> None:
        if config.type != "experimental":
            raise ValueError(f"ESMFold2Experimental needs an experimental config, got type={config.type!r}")
        k_common, k_loop, k_conf, k_msa = jax.random.split(key, 4)
        super().__init__(config, k_common, esmc)
        d_pair, d_inputs, ch = config.pairwise_hidden_size, config.single_inputs_size, config.confidence_head
        self.pair_loop_proj = [LayerNorm(d_pair), Linear(d_pair, d_pair, key=k_loop, use_bias=False)]
        self.confidence_head = (
            ExperimentalConfidenceHead(
                d_inputs,
                config.hidden_size,
                d_pair,
                n_layers=ch.num_hidden_layers,
                distogram_bins=ch.distogram_bins,
                min_dist=ch.min_dist,
                max_dist=ch.max_dist,
                num_plddt_bins=ch.num_plddt_bins,
                num_pae_bins=ch.num_pae_bins,
                key=k_conf,
            )
            if ch.enabled
            else None
        )
        self.msa_encoder = build_msa_encoder(ExperimentalMSAEncoder, config, k_msa)

    # ------------------------------------------------------------------ draws

    def draw_trunk(
        self,
        key: PRNGKeyArray,
        n_tokens: int,
        *,
        msa_depth: int | None = None,
        msa_valid_rows: Array | None = None,
        num_loops: int | None = None,
        msa_max_depth: int | None = None,
        msa_column_mask_rate: float | None = None,
        lm_dropout: float | None = None,
        init_dtype: DTypeLike | None = None,
    ) -> TrunkDraws:
        """Draw what one forward needs: the LM dropout mask, the MSA column mask and one row subsample per loop."""
        del init_dtype
        cfg = self.config
        rate_lm = cfg.lm_dropout if lm_dropout is None else lm_dropout
        steps = (cfg.num_loops if num_loops is None else num_loops) + 1
        k_lm, k_col, k_rows = jax.random.split(key, 3)
        keep = None
        keys = None
        if rate_lm > 0:
            if n_tokens > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE):
                keys = k_lm[None]
            else:
                keep = lm_dropout_keep(k_lm, (n_tokens, n_tokens, cfg.pairwise_hidden_size), rate_lm)
        column, rows = draw_msa(
            self.msa_encoder,
            cfg.msa_encoder,
            k_col,
            k_rows,
            n_tokens,
            steps,
            depth=msa_depth,
            max_depth=msa_max_depth,
            column_mask_rate=msa_column_mask_rate,
            valid_rows=msa_valid_rows,
        )
        return TrunkDraws(
            lm_dropout_keep=keep,
            lm_dropout_keys=keys,
            msa_column_keep=column,
            msa_row_indices=rows,
        )

    # ------------------------------------------------------------------ trunk

    def _trunk(
        self,
        f: Mapping[str, Any],
        inputs: EmbeddedInputs,
        lm_hidden_states: Float[Array, "n layers d_model"] | None,
        draws: TrunkDraws,
        *,
        compute: Any,
        num_loops: int | None,
        lm_dropout: float | None,
        kernel: TriangleKernel,
        remat: bool,
        stop_recycling_gradient: bool,
        initial_state: RecyclingState | None,
        fp32_residuals: bool = False,
        return_state: bool = True,
    ) -> tuple[Float[Array, "n n c"], RecyclingState | None]:
        cfg = self.config
        steps = (cfg.num_loops if num_loops is None else num_loops) + 1
        assert inputs.token_mask is not None
        assert inputs.pair_mask is not None
        pair_mask = inputs.pair_mask
        n_tokens = int(inputs.token_mask.shape[0])
        rate_lm = cfg.lm_dropout if lm_dropout is None else lm_dropout
        large_n = n_tokens > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE)
        recompute_z_init = inputs.z_init is None or n_tokens > env_threshold(
            "MUFOLD_RECOMPUTE_Z_INIT_ABOVE", RECOMPUTE_Z_INIT_ABOVE
        )
        keep_bf16_out = compute == jnp.bfloat16 and not fp32_residuals and large_n
        work_dtype = (
            jnp.dtype(compute)
            if (compute is not None and not fp32_residuals)
            else (jnp.float32 if inputs.z_init is None else inputs.z_init.dtype)
        )
        drop_key = None if draws.lm_dropout_keys is None else draws.lm_dropout_keys[0]
        loop, xs = msa_loop(self.msa_encoder, f, draws, inputs.token_mask, steps)
        # ExperimentalMSAEncoder gates single-row MSAs by track=False (0.0); skip vacuous 2x allocation at large N.
        active_loop = None if (loop is not None and loop.msa.shape[0] <= 1 and large_n) else loop

        z_init: Array | None = None
        z1_1d: Array | None = None
        z2_1d: Array | None = None
        lm_down: Array | None = None
        if not recompute_z_init:
            assert inputs.z_init is not None
            z_init = inputs.z_init
            if lm_hidden_states is not None:
                z_init = z_init + self.language_model(
                    lm_hidden_states,
                    dropout_keep=draws.lm_dropout_keep,
                    dropout_key=drop_key,
                    lm_dropout=rate_lm,
                ).astype(z_init.dtype)
            if compute is not None and not fp32_residuals:
                z_init = z_init.astype(compute)
        else:
            with autocast(None):
                z1_1d = self.z_init_1(inputs.s_inputs)
                z2_1d = self.z_init_2(inputs.s_inputs)
            if lm_hidden_states is not None:
                lm_down = self.language_model.project_down(lm_hidden_states)

        z_shape_ref = (
            z_init
            if z_init is not None
            else jax.ShapeDtypeStruct((n_tokens, n_tokens, cfg.pairwise_hidden_size), work_dtype)
        )
        start = starting_pair(initial_state, z_shape_ref, stop_gradient=stop_recycling_gradient)
        start_z = (
            jnp.zeros((n_tokens, n_tokens, cfg.pairwise_hidden_size), work_dtype)
            if start is None
            else start.astype(work_dtype)
        )
        q_folding = self.folding_trunk.prepare_weights(start_z, kernel)
        q_msa = (
            None
            if (active_loop is None or self.msa_encoder is None)
            else self.msa_encoder.prepare_weights(start_z, kernel)
        )

        def _recycle_pair(z_carry: Array) -> Array:
            if not recompute_z_init and not large_n:
                assert z_init is not None
                update = z_carry
                for layer in self.pair_loop_proj:
                    update = layer(update)
                return z_init + update

            n, _, _ = z_carry.shape
            row_chunk = min(n, 128)

            def slab(z_acc: Array, i0: Array | int, size: int) -> Array:
                upd = jax.lax.dynamic_slice_in_dim(z_acc, i0, size, axis=0)
                for layer in self.pair_loop_proj:
                    upd = layer(upd)
                if z_init is not None:
                    base_sl = jax.lax.dynamic_slice_in_dim(z_init, i0, size, axis=0)
                else:
                    assert z1_1d is not None
                    assert z2_1d is not None
                    base_sl = self.embed_pair_init_slab(z1_1d, z2_1d, f, i0, size, out_dtype=jnp.float32)
                    if lm_down is not None:
                        lm_sl = self.language_model.slab_from_projected(
                            lm_down,
                            i0,
                            size,
                            dropout_keep=draws.lm_dropout_keep,
                            dropout_key=drop_key,
                            lm_dropout=rate_lm,
                        )
                        base_sl = base_sl + lm_sl.astype(base_sl.dtype)
                return (base_sl.astype(z_acc.dtype) + upd.astype(z_acc.dtype)).astype(z_acc.dtype)

            if n <= row_chunk:
                return slab(z_carry, 0, n)
            full = (n // row_chunk) * row_chunk
            starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)

            def recycle_step(z_acc: Array, i0: Array) -> tuple[Array, None]:
                return jax.lax.dynamic_update_slice_in_dim(z_acc, slab(z_acc, i0, row_chunk), i0, axis=0), None

            out, _ = jax.lax.scan(recycle_step, z_carry, starts)
            if full != n:
                out = jax.lax.dynamic_update_slice_in_dim(out, slab(out, full, n - full), full, axis=0)
            return out

        def step(z: Array, rows: Array) -> tuple[Array, None]:
            z = _recycle_pair(z)
            if active_loop is not None:
                z = z + active_loop.encode(rows, z, inputs, kernel, remat=remat, prepared=q_msa)
            return self.folding_trunk(z, pair_mask, kernel=kernel, remat=remat, prepared=q_folding), None

        z = scan_loops(step, start_z, xs, steps=steps, stop_gradient=stop_recycling_gradient)
        out_dtype = jnp.bfloat16 if keep_bf16_out else jnp.float32
        z_out = z.astype(out_dtype)
        return z_out, (RecyclingState(None, z_out) if return_state else None)
