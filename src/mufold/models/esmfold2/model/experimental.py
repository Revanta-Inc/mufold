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
from mufold.nn.kernels import TriangleKernel
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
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
        if rate_lm > 0:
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
        return TrunkDraws(lm_dropout_keep=keep, msa_column_keep=column, msa_row_indices=rows)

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
    ) -> tuple[Float[Array, "n n c"], RecyclingState]:
        cfg = self.config
        steps = (cfg.num_loops if num_loops is None else num_loops) + 1
        z_init = inputs.z_init
        if lm_hidden_states is not None:
            z_init = z_init + self.language_model(
                lm_hidden_states,
                dropout_keep=draws.lm_dropout_keep,
                lm_dropout=cfg.lm_dropout if lm_dropout is None else lm_dropout,
            ).astype(z_init.dtype)
        if compute is not None and not fp32_residuals:
            z_init = z_init.astype(compute)
        assert inputs.token_mask is not None
        pair_mask = inputs.pair_mask
        loop, xs = msa_loop(self.msa_encoder, f, draws, inputs.token_mask, steps)

        def step(z: Array, rows: Array) -> tuple[Array, None]:
            update = z
            for layer in self.pair_loop_proj:
                update = layer(update)
            z = z_init + update
            if loop is not None:
                z = z + loop.encode(rows, z, inputs, kernel, remat=remat)
            return self.folding_trunk(z, pair_mask, kernel=kernel, remat=remat), None

        start = starting_pair(initial_state, z_init, stop_gradient=stop_recycling_gradient)
        z = scan_loops(
            step,
            jnp.zeros_like(z_init) if start is None else start,
            xs,
            steps=steps,
            stop_gradient=stop_recycling_gradient,
        )
        z = z.astype(jnp.float32)
        return z, RecyclingState(None, z)
