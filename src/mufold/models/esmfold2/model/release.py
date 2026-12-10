from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, DTypeLike, Float, PRNGKeyArray

from mufold.models.esmc.model import EsmcModel
from mufold.models.esmfold2.config import ModelConfig
from mufold.models.esmfold2.model.common import ESMFold2Common, TrunkDraws
from mufold.models.esmfold2.model.embedders import lm_dropout_keep
from mufold.models.esmfold2.model.heads import ConfidenceHead
from mufold.models.esmfold2.model.msa import MSAEncoder
from mufold.models.esmfold2.model.pair import FoldingTrunk
from mufold.models.esmfold2.model.recurrence import build_msa_encoder, draw_msa, msa_loop, scan_loops, starting_pair
from mufold.nn.kernels import TriangleKernel
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.recycling import EmbeddedInputs, RecyclingState

__all__ = ["ESMFold2"]


class ESMFold2(ESMFold2Common):
    lm_encoder: FoldingTrunk | None
    parcae_input_norm: LayerNorm
    parcae_log_a: Float[Array, " c"]
    parcae_log_delta: Float[Array, " c"]
    parcae_b_cont: Float[Array, "c c"]
    parcae_readout: Linear
    parcae_coda: FoldingTrunk
    confidence_head: ConfidenceHead | None  # ty: ignore[incompatible-mutable-override]
    msa_encoder: MSAEncoder | None

    def __init__(self, config: ModelConfig, *, key: PRNGKeyArray, esmc: EsmcModel | None = None) -> None:
        if config.type != "release":
            raise ValueError(f"ESMFold2 needs a release config, got type={config.type!r}")
        k_common, k_lm, k_readout, k_coda, k_conf, k_msa = jax.random.split(key, 6)
        super().__init__(config, k_common, esmc)
        d_pair, d_inputs = config.pairwise_hidden_size, config.single_inputs_size
        ch, lm = config.confidence_head, config.lm_encoder
        self.lm_encoder = FoldingTrunk(lm.num_hidden_layers, d_pair, 4, key=k_lm) if lm.enabled else None
        self.parcae_input_norm = LayerNorm(d_pair)
        self.parcae_log_a = jnp.zeros((d_pair,), jnp.float32)
        decay = (1.0 / 5.0) ** 0.5
        delta = -jnp.log(decay)
        # inverse softplus of the initial delta (values only matter for a model built from scratch)
        self.parcae_log_delta = jnp.full((d_pair,), jnp.log(jnp.expm1(delta)), jnp.float32)
        self.parcae_b_cont = jnp.eye(d_pair, dtype=jnp.float32)
        self.parcae_readout = Linear(d_pair, d_pair, key=k_readout, use_bias=False)
        self.parcae_coda = FoldingTrunk(config.parcae_num_coda_layers, d_pair, 4, key=k_coda)
        self.confidence_head = (
            ConfidenceHead(
                d_inputs,
                config.hidden_size,
                d_pair,
                n_layers=ch.num_hidden_layers,
                distogram_bins=ch.distogram_bins,
                min_dist=ch.min_dist,
                max_dist=ch.max_dist,
                num_plddt_bins=ch.num_plddt_bins,
                num_pae_bins=ch.num_pae_bins,
                num_pde_bins=ch.num_pde_bins,
                key=k_conf,
            )
            if ch.enabled
            else None
        )
        self.msa_encoder = build_msa_encoder(MSAEncoder, config, k_msa)

    # ---------------------------------------------------------------- dynamics

    def discretized_dynamics(self) -> tuple[Float[Array, " c"], Float[Array, "c c"]]:
        delta = jax.nn.softplus(self.parcae_log_delta)
        return jnp.exp(-delta * jnp.exp(self.parcae_log_a)), delta[:, None] * self.parcae_b_cont

    # ------------------------------------------------------------------ draws

    def draw_parcae_init(
        self, key: PRNGKeyArray, n_tokens: int, *, dtype: DTypeLike = jnp.float32
    ) -> Float[Array, "n n c"]:
        width = self.config.pairwise_hidden_size
        std = (2.0 / (5.0 * width)) ** 0.5
        # A key per row: one draw over all rows would give every row after the first new values as padding grows n.
        rows = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(key, jnp.arange(n_tokens))
        init = jax.vmap(lambda k: jax.random.truncated_normal(k, -3.0, 3.0, (n_tokens, width), dtype=dtype))(rows)
        return (init * std).astype(dtype)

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
        cfg = self.config
        steps = max(1, (cfg.num_loops if num_loops is None else num_loops) + 1)
        k_init, k_lm, k_col, k_rows = jax.random.split(key, 4)
        init = self.draw_parcae_init(k_init, n_tokens, dtype=jnp.float32 if init_dtype is None else init_dtype)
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
            parcae_init=init,
            lm_dropout_keys=jax.random.split(k_lm, steps),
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
    ) -> tuple[Float[Array, "n n c"], RecyclingState]:
        cfg = self.config
        steps = max(1, (cfg.num_loops if num_loops is None else num_loops) + 1)
        if initial_state is None and draws.parcae_init is None:
            raise ValueError("the release trunk needs `draws.parcae_init` (see draw_trunk) or an `initial_state`")
        z_init, pair_mask = inputs.z_init, inputs.pair_mask
        lm_z = None if lm_hidden_states is None else self.language_model(lm_hidden_states)
        rate = cfg.lm_encoder.lm_dropout if lm_dropout is None else lm_dropout
        per_loop = cfg.lm_encoder.per_loop_lm_dropout or lm_dropout is not None
        dropout = lm_z is not None and per_loop and rate > 0
        if dropout and draws.lm_dropout_keep is None and draws.lm_dropout_keys is None:
            raise ValueError("per-loop LM dropout needs `draws.lm_dropout_keep` or `draws.lm_dropout_keys`")
        if compute is not None and not fp32_residuals:
            z_init = z_init.astype(compute)
        elif fp32_residuals and lm_z is not None:
            lm_z = lm_z.astype(z_init.dtype)
        a, b_mat = self.discretized_dynamics()
        assert inputs.token_mask is not None
        loop, rows_xs = msa_loop(self.msa_encoder, f, draws, inputs.token_mask, steps)
        drop_xs = None
        if dropout:
            drop_xs = draws.lm_dropout_keep if draws.lm_dropout_keep is not None else draws.lm_dropout_keys

        # Hoist pair-block weight preparation once outside the recurrence loop.
        q_folding = self.folding_trunk.prepare_weights(z_init, kernel)
        q_lm = None if self.lm_encoder is None else self.lm_encoder.prepare_weights(z_init, kernel)

        # When lm_encoder is enabled, msa_encoder reads only loop-invariant z_init + rows; if every loop sees
        # the full alignment (depth <= 1 or no subsampling), hoist it once without allocating a dummy buffer otherwise.
        hoist_msa = (
            loop is not None
            and self.lm_encoder is not None
            and (loop.msa.shape[0] <= 1 or rows_xs.shape[1] == loop.msa.shape[0])
        )
        pre_msa: Array | None = None
        if hoist_msa:
            assert loop is not None
            pre_msa = loop.encode(rows_xs[0], z_init, inputs, kernel, remat=remat)
        pre_lm: Array | None = None
        if not dropout and lm_z is not None and self.lm_encoder is not None:
            pre_lm = self.lm_encoder(lm_z.astype(z_init.dtype), pair_mask, kernel=kernel, remat=remat, prepared=q_lm)

        lm_in_loop = pre_lm is None and lm_z is not None and self.lm_encoder is not None
        n_lm = len(self.lm_encoder.blocks) if lm_in_loop and self.lm_encoder is not None else 0
        total_blocks = n_lm + len(self.folding_trunk.blocks)

        def step(z: Array, xs: Any) -> tuple[Array, None]:
            rows, drop = xs
            lm_z_i = lm_z
            if dropout and lm_z is not None:
                assert drop is not None
                keep = drop if draws.lm_dropout_keep is not None else lm_dropout_keep(drop, lm_z.shape, rate)
                lm_z_i = lm_z * (keep.astype(lm_z.dtype) / (1.0 - rate))
            refined = pre_lm
            if refined is None and lm_z_i is not None and self.lm_encoder is not None:
                refined = self.lm_encoder(
                    lm_z_i.astype(z_init.dtype),
                    pair_mask,
                    kernel=kernel,
                    remat=remat,
                    prepared=q_lm,
                    progress_offset=0,
                    progress_total=total_blocks,
                )
            inject = z_init
            if lm_z_i is not None and self.lm_encoder is None:
                inject = inject + lm_z_i.astype(inject.dtype)
            if loop is not None:
                msa_pair = pre_msa if pre_msa is not None else loop.encode(rows, inject, inputs, kernel, remat=remat)
                inject = msa_pair if cfg.msa_encoder.overwrite else inject + msa_pair
            if refined is not None:
                inject = inject + refined.astype(inject.dtype)
            injected = self.parcae_input_norm(inject)
            z = a.astype(z.dtype) * z + injected.astype(z.dtype) @ b_mat.astype(z.dtype).T
            return self.folding_trunk(
                z,
                pair_mask,
                kernel=kernel,
                remat=remat,
                prepared=q_folding,
                progress_offset=n_lm,
                progress_total=total_blocks,
            ), None

        start = starting_pair(initial_state, z_init, stop_gradient=stop_recycling_gradient)
        if start is None:
            assert draws.parcae_init is not None
            start = draws.parcae_init.astype(z_init.dtype)
        carry = scan_loops(step, start, (rows_xs, drop_xs), steps=steps, stop_gradient=stop_recycling_gradient)
        z = self.parcae_readout(carry)
        if fp32_residuals:
            z = z.astype(z_init.dtype)
        z = self.parcae_coda(z, pair_mask, kernel=kernel, remat=remat)
        return z.astype(jnp.float32), RecyclingState(None, carry.astype(jnp.float32))
