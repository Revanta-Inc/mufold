from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, DTypeLike, Float, PRNGKeyArray

from mufold.models.esmc.model import EsmcModel
from mufold.models.esmfold2.config import ModelConfig
from mufold.models.esmfold2.model._host_stash import (
    alloc_host_stash,
    load_host_slab,
    release_host_state,
    stash_pair_to_host,
)
from mufold.models.esmfold2.model.common import ESMFold2Common, TrunkDraws
from mufold.models.esmfold2.model.embedders import lm_dropout_keep
from mufold.models.esmfold2.model.heads import ConfidenceHead
from mufold.models.esmfold2.model.msa import MSAEncoder
from mufold.models.esmfold2.model.pair import FoldingTrunk
from mufold.models.esmfold2.model.recurrence import build_msa_encoder, draw_msa, msa_loop, scan_loops, starting_pair
from mufold.nn.kernels import TriangleKernel, is_differentiating, mlx_available
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import BF16_PAIR_ABOVE, autocast, env_threshold
from mufold.nn.recycling import EmbeddedInputs, RecyclingState

__all__ = ["HOST_PARCAE_CARRY_ABOVE", "RECOMPUTE_LM_Z_ABOVE", "RECOMPUTE_Z_INIT_ABOVE", "ESMFold2"]

# Above these token counts, recompute loop-invariant pair embeddings inside the recurrence scan
# rather than keeping extra [N, N, 256] buffers resident across all blocks.
RECOMPUTE_LM_Z_ABOVE: int = 3072
RECOMPUTE_Z_INIT_ABOVE: int = 4096
HOST_PARCAE_CARRY_ABOVE: int = 6144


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
        def slab(i0: Array | int, size: int) -> Array:
            rows = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(key, jnp.arange(size, dtype=jnp.int32) + i0)
            init = jax.vmap(lambda k: jax.random.truncated_normal(k, -3.0, 3.0, (n_tokens, width), dtype=dtype))(rows)
            return (init * std).astype(dtype)

        if n_tokens <= env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE):
            return slab(0, n_tokens)
        row_chunk = min(n_tokens, 256)
        if n_tokens <= row_chunk:
            return slab(0, n_tokens)
        full = (n_tokens // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        out = jax.lax.map(jax.checkpoint(lambda i0: slab(i0, row_chunk), prevent_cse=False), starts).reshape(
            full, n_tokens, width
        )
        if full != n_tokens:
            out = jnp.concatenate((out, slab(full, n_tokens - full)), axis=0)
        return out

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
        return_state: bool = True,
    ) -> tuple[Float[Array, "n n c"], RecyclingState | None]:
        cfg = self.config
        steps = max(1, (cfg.num_loops if num_loops is None else num_loops) + 1)
        if initial_state is None and draws.parcae_init is None:
            raise ValueError("the release trunk needs `draws.parcae_init` (see draw_trunk) or an `initial_state`")
        assert inputs.token_mask is not None
        assert inputs.pair_mask is not None
        pair_mask = inputs.pair_mask
        n_tokens = int(inputs.token_mask.shape[0])
        bf16_above = env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE)
        large_n = n_tokens > bf16_above
        recompute_lm_z = n_tokens > env_threshold("MUFOLD_RECOMPUTE_LM_Z_ABOVE", RECOMPUTE_LM_Z_ABOVE)
        recompute_z_init = inputs.z_init is None or n_tokens > env_threshold(
            "MUFOLD_RECOMPUTE_Z_INIT_ABOVE", RECOMPUTE_Z_INIT_ABOVE
        )
        keep_bf16_out = compute == jnp.bfloat16 and not fp32_residuals and large_n
        work_dtype = (
            jnp.dtype(compute)
            if (compute is not None and not fp32_residuals)
            else (jnp.float32 if inputs.z_init is None else inputs.z_init.dtype)
        )
        z_init: Array | None = None
        if not recompute_z_init:
            assert inputs.z_init is not None
            z_init = inputs.z_init.astype(work_dtype)

        lm_z: Array | None = None
        if not recompute_lm_z and lm_hidden_states is not None:
            lm_z = self.language_model(lm_hidden_states)
            if fp32_residuals:
                lm_z = lm_z.astype(work_dtype)
        has_lm = lm_hidden_states is not None
        rate = cfg.lm_encoder.lm_dropout if lm_dropout is None else lm_dropout
        per_loop = cfg.lm_encoder.per_loop_lm_dropout or lm_dropout is not None
        dropout = has_lm and per_loop and rate > 0
        if dropout and draws.lm_dropout_keep is None and draws.lm_dropout_keys is None:
            raise ValueError("per-loop LM dropout needs `draws.lm_dropout_keep` or `draws.lm_dropout_keys`")

        a, b_mat = self.discretized_dynamics()
        loop, rows_xs = msa_loop(self.msa_encoder, f, draws, inputs.token_mask, steps)
        drop_xs = None
        if dropout:
            drop_xs = draws.lm_dropout_keep if draws.lm_dropout_keep is not None else draws.lm_dropout_keys

        # Establish the carry seed first so prepare_weights can inspect its shape/dtype without requiring z_init.
        z_shape_ref = (
            z_init
            if z_init is not None
            else jax.ShapeDtypeStruct((n_tokens, n_tokens, cfg.pairwise_hidden_size), work_dtype)
        )
        start = starting_pair(initial_state, z_shape_ref, stop_gradient=stop_recycling_gradient)
        if start is None:
            assert draws.parcae_init is not None
            start = draws.parcae_init.astype(work_dtype)

        # Hoist pair-block weight preparation once outside the recurrence loop.
        q_folding = self.folding_trunk.prepare_weights(start, kernel)
        q_lm = None if self.lm_encoder is None else self.lm_encoder.prepare_weights(start, kernel)
        q_msa = None if (loop is None or self.msa_encoder is None) else self.msa_encoder.prepare_weights(start, kernel)

        # When lm_encoder is enabled, msa_encoder reads only loop-invariant z_init + rows; if every loop sees
        # the full alignment (depth <= 1 or no subsampling), hoist it once unless recomputing to save VRAM.
        hoist_msa = (
            not recompute_lm_z
            and not recompute_z_init
            and z_init is not None
            and loop is not None
            and self.lm_encoder is not None
            and (loop.msa.shape[0] <= 1 or rows_xs.shape[1] == loop.msa.shape[0])
        )
        pre_msa: Array | None = None
        if hoist_msa:
            assert loop is not None
            assert z_init is not None
            pre_msa = loop.encode(rows_xs[0], z_init, inputs, kernel, remat=remat, prepared=q_msa)
        pre_lm: Array | None = None
        if not recompute_lm_z and not dropout and lm_z is not None and self.lm_encoder is not None:
            pre_lm = self.lm_encoder(lm_z.astype(work_dtype), pair_mask, kernel=kernel, remat=remat, prepared=q_lm)

        lm_in_loop = pre_lm is None and has_lm and self.lm_encoder is not None
        n_lm = len(self.lm_encoder.blocks) if lm_in_loop and self.lm_encoder is not None else 0
        total_blocks = n_lm + len(self.folding_trunk.blocks)

        # Precompute 1D pair-init projections when z_init is recomputed per step (tiny [N, C] tensors).
        z1_1d: Array | None = None
        z2_1d: Array | None = None
        if recompute_z_init:
            with autocast(None):
                z1_1d = self.z_init_1(inputs.s_inputs)
                z2_1d = self.z_init_2(inputs.s_inputs)

        fuse_lm_dropout = recompute_lm_z and large_n and draws.lm_dropout_keep is None
        host_parcae_carry = (
            work_dtype == jnp.bfloat16
            and recompute_z_init
            and recompute_lm_z
            and self.lm_encoder is not None
            and has_lm
            and not is_differentiating()
            and not mlx_available()
            and n_tokens > env_threshold("MUFOLD_HOST_PARCAE_CARRY_ABOVE", HOST_PARCAE_CARRY_ABOVE)
        )
        invariant_msa = (
            loop is not None
            and self.lm_encoder is not None
            and (loop.msa.shape[0] <= 1 or rows_xs.shape[1] == loop.msa.shape[0])
        )
        stash_id = alloc_host_stash(start[0, 0, 0]) if host_parcae_carry else jnp.int32(0)

        def _inject_row_chunk(n: int, c: int, dt: Any) -> int:
            if dt == jnp.bfloat16:
                return min(n, 128)
            per_row = n * (3 * c) * 4
            raw = max(1, (64 << 20) // max(1, per_row))
            return min(n, 256, 1 << (raw.bit_length() - 1))

        def _parcae_inject_row_chunked(
            z_carry: Array,
            extra: Array | None,
            extra2: Array | None = None,
            *,
            include_z_init: bool,
        ) -> Array:
            """In-place row-chunked ``a * z + parcae_input_norm(inject) @ b_mat.T``."""
            n, _, c = z_carry.shape
            a_dt = a.astype(z_carry.dtype)
            b_t = b_mat.astype(z_carry.dtype).T

            def slab(z_acc: Array, i0: Array | int, size: int) -> Array:
                z_sl = jax.lax.dynamic_slice_in_dim(z_acc, i0, size, axis=0)
                if include_z_init:
                    assert z1_1d is not None
                    assert z2_1d is not None
                    inj_sl = self.embed_pair_init_slab(z1_1d, z2_1d, f, i0, size, out_dtype=work_dtype)
                    if extra is not None:
                        inj_sl = inj_sl + jax.lax.dynamic_slice_in_dim(extra, i0, size, axis=0).astype(inj_sl.dtype)
                else:
                    assert extra is not None
                    inj_sl = jax.lax.dynamic_slice_in_dim(extra, i0, size, axis=0)
                if extra2 is not None:
                    inj_sl = inj_sl + jax.lax.dynamic_slice_in_dim(extra2, i0, size, axis=0).astype(inj_sl.dtype)
                injected_sl = self.parcae_input_norm(inj_sl).astype(z_acc.dtype)
                return a_dt * z_sl + injected_sl @ b_t

            row_chunk = _inject_row_chunk(n, c, z_carry.dtype)
            if n <= row_chunk:
                return slab(z_carry, 0, n)
            full = (n // row_chunk) * row_chunk
            starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)

            def inject_step(z_acc: Array, i0: Array) -> tuple[Array, None]:
                slab_out = slab(z_acc, i0, row_chunk)
                return jax.lax.dynamic_update_slice_in_dim(z_acc, slab_out, i0, axis=0), None

            out, _ = jax.lax.scan(inject_step, z_carry, starts)
            if full != n:
                out = jax.lax.dynamic_update_slice_in_dim(out, slab(out, full, n - full), full, axis=0)
            return out

        def _parcae_inject_from_host(
            refined_buf: Array,
            host_tok: Array,
            *,
            include_z_init: bool,
            include_host_msa: bool,
        ) -> Array:
            """Update ``refined_buf`` in-place into ``a * z_host + parcae_input_norm(inject) @ b_mat.T`` (`1x` VRAM)."""
            n, _, c = refined_buf.shape
            a_dt = a.astype(refined_buf.dtype)
            b_t = b_mat.astype(refined_buf.dtype).T

            def slab(ref_acc: Array, i0: Array | int, size: int) -> Array:
                ref_sl = jax.lax.dynamic_slice_in_dim(ref_acc, i0, size, axis=0)
                z_sl = load_host_slab(host_tok, i0, size, n, c, ref_acc.dtype, "z")
                inj_sl: Array | None = None
                if include_z_init:
                    assert z1_1d is not None
                    assert z2_1d is not None
                    inj_sl = self.embed_pair_init_slab(z1_1d, z2_1d, f, i0, size, out_dtype=work_dtype)
                if include_host_msa:
                    msa_sl = load_host_slab(host_tok, i0, size, n, c, work_dtype, "msa")
                    inj_sl = msa_sl if inj_sl is None else (inj_sl + msa_sl.astype(inj_sl.dtype))
                ref_cast = ref_sl if inj_sl is None else ref_sl.astype(inj_sl.dtype)
                inj_total = ref_cast if inj_sl is None else (inj_sl + ref_cast)
                injected_sl = self.parcae_input_norm(inj_total).astype(ref_acc.dtype)
                return a_dt * z_sl + injected_sl @ b_t

            row_chunk = _inject_row_chunk(n, c, refined_buf.dtype)
            if n <= row_chunk:
                return slab(refined_buf, 0, n)
            full = (n // row_chunk) * row_chunk
            starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)

            def inject_step(ref_acc: Array, i0: Array) -> tuple[Array, None]:
                slab_out = slab(ref_acc, i0, row_chunk)
                return jax.lax.dynamic_update_slice_in_dim(ref_acc, slab_out, i0, axis=0), None

            out, _ = jax.lax.scan(inject_step, refined_buf, starts)
            if full != n:
                out = jax.lax.dynamic_update_slice_in_dim(out, slab(out, full, n - full), full, axis=0)
            return out

        def _compute_lm_z(lm_h: Array, drop: Array | None) -> Array | None:
            if lm_z is not None or not recompute_lm_z:
                out = lm_z
                if dropout and out is not None:
                    assert drop is not None
                    keep = drop if draws.lm_dropout_keep is not None else lm_dropout_keep(drop, out.shape, rate)
                    out = out * (keep.astype(out.dtype) / (1.0 - rate))
                return out
            if dropout and fuse_lm_dropout:
                assert drop is not None
                out = self.language_model(lm_h, dropout_key=drop, lm_dropout=rate)
            else:
                out = self.language_model(lm_h)
                if dropout:
                    assert drop is not None
                    keep = drop if draws.lm_dropout_keep is not None else lm_dropout_keep(drop, out.shape, rate)
                    out = out * (keep.astype(out.dtype) / (1.0 - rate))
            return out.astype(work_dtype) if fp32_residuals else out

        def step(z: Array, xs: Any) -> tuple[Array, None]:
            rows, drop, loop_i = xs
            if host_parcae_carry:
                assert lm_hidden_states is not None
                assert self.lm_encoder is not None
                z_tok = stash_pair_to_host(z, stash_id, "z")
                if loop is not None:

                    def _run_and_stash_msa(tok_in: Array) -> Array:
                        t_g, x_in = jax.lax.optimization_barrier((tok_in, inputs.s_inputs))
                        inj = self.embed_pair_init(x_in, f, out_dtype=work_dtype)
                        mp = loop.encode(rows, inj, inputs, kernel, remat=remat, prepared=q_msa)
                        return stash_pair_to_host(mp, t_g, "msa")

                    z_tok = (
                        jax.lax.cond(loop_i == 0, _run_and_stash_msa, lambda t_in: t_in, z_tok)
                        if invariant_msa
                        else _run_and_stash_msa(z_tok)
                    )
                z_tok, lm_h = jax.lax.optimization_barrier((z_tok, lm_hidden_states))
                lm_z_i = _compute_lm_z(lm_h, drop)
                assert lm_z_i is not None
                refined = self.lm_encoder(
                    lm_z_i.astype(work_dtype),
                    pair_mask,
                    kernel=kernel,
                    remat=remat,
                    prepared=q_lm,
                    progress_offset=0,
                    progress_total=total_blocks,
                )
                z = _parcae_inject_from_host(
                    refined,
                    z_tok,
                    include_z_init=loop is None or not cfg.msa_encoder.overwrite,
                    include_host_msa=loop is not None,
                )
            else:
                pre_inject: Array | None = None
                if recompute_z_init and loop is not None and self.lm_encoder is not None:
                    # Run MSAEncoder before lm_encoder so z_init + msa_pair do not coexist with refined.
                    inj0 = self.embed_pair_init(inputs.s_inputs, f, out_dtype=work_dtype)
                    msa_pair = (
                        pre_msa
                        if pre_msa is not None
                        else loop.encode(rows, inj0, inputs, kernel, remat=remat, prepared=q_msa)
                    )
                    pre_inject = msa_pair if cfg.msa_encoder.overwrite else inj0 + msa_pair
                lm_z_i = _compute_lm_z(lm_hidden_states, drop) if lm_hidden_states is not None else None
                refined = pre_lm
                if refined is None and lm_z_i is not None and self.lm_encoder is not None:
                    refined = self.lm_encoder(
                        lm_z_i.astype(work_dtype),
                        pair_mask,
                        kernel=kernel,
                        remat=remat,
                        prepared=q_lm,
                        progress_offset=0,
                        progress_total=total_blocks,
                    )
                if recompute_z_init and loop is None:
                    extra = refined if self.lm_encoder is not None else lm_z_i
                    z = _parcae_inject_row_chunked(z, extra, include_z_init=True)
                elif pre_inject is not None:
                    z = _parcae_inject_row_chunked(z, pre_inject, refined, include_z_init=False)
                else:
                    inject = (
                        self.embed_pair_init(inputs.s_inputs, f, out_dtype=work_dtype) if recompute_z_init else z_init
                    )
                    assert inject is not None
                    if lm_z_i is not None and self.lm_encoder is None:
                        inject = inject + lm_z_i.astype(inject.dtype)
                    if loop is not None:
                        msa_pair = (
                            pre_msa
                            if pre_msa is not None
                            else loop.encode(rows, inject, inputs, kernel, remat=remat, prepared=q_msa)
                        )
                        inject = msa_pair if cfg.msa_encoder.overwrite else inject + msa_pair
                    if recompute_lm_z or recompute_z_init:
                        z = _parcae_inject_row_chunked(z, inject, refined, include_z_init=False)
                    else:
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

        loop_indices = jnp.arange(steps, dtype=jnp.int32)
        carry = scan_loops(
            step, start, (rows_xs, drop_xs, loop_indices), steps=steps, stop_gradient=stop_recycling_gradient
        )
        if host_parcae_carry:
            carry = release_host_state(carry, stash_id)
        if not return_state and large_n:
            rc = min(n_tokens, 128)
            if n_tokens <= rc:
                z = self.parcae_readout(carry).astype(carry.dtype)
            else:
                full_r = (n_tokens // rc) * rc

                def readout_step(c_acc: Array, i0: Array) -> tuple[Array, None]:
                    sl = self.parcae_readout(jax.lax.dynamic_slice_in_dim(c_acc, i0, rc, axis=0)).astype(c_acc.dtype)
                    return jax.lax.dynamic_update_slice_in_dim(c_acc, sl, i0, axis=0), None

                z, _ = jax.lax.scan(readout_step, carry, jnp.arange(0, full_r, rc, dtype=jnp.int32))
                if full_r != n_tokens:
                    sl_tail = self.parcae_readout(z[full_r:]).astype(z.dtype)
                    z = jax.lax.dynamic_update_slice_in_dim(z, sl_tail, full_r, axis=0)
        else:
            z = self.parcae_readout(carry)
        if fp32_residuals:
            z = z.astype(work_dtype)
        z = self.parcae_coda(z, pair_mask, kernel=kernel, remat=remat)
        out_dtype = jnp.bfloat16 if keep_bf16_out else jnp.float32
        z_out = z.astype(out_dtype)
        return z_out, (RecyclingState(None, carry.astype(out_dtype)) if return_state else None)
