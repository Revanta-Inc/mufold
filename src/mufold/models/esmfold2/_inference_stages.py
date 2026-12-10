from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax
from jaxtyping import Array

from mufold.convert import check_weight_precision
from mufold.models.esmfold2.model.common import atoms_of
from mufold.models.esmfold2.model.experimental import ESMFold2Experimental
from mufold.models.esmfold2.model.heads import PAE_RANGE
from mufold.models.esmfold2.model.lm import lm_hidden_states
from mufold.models.esmfold2.model.release import RECOMPUTE_Z_INIT_ABOVE, ESMFold2
from mufold.models.esmfold2.model.sampler import draw_sampler_noise
from mufold.nn.kernels import is_stage_array, load_highpairformer
from mufold.nn.precision import (
    BF16_PAIR_ABOVE,
    Precision,
    autocast,
    bf16_pair_carry,
    env_threshold,
    precision_dtype,
)
from mufold.nn.stages import StageArgs, StageCache, stage_compiler_options, staged_executables

if TYPE_CHECKING:
    from mufold.models.esmfold2.inference import SamplerConfig

type Model = ESMFold2 | ESMFold2Experimental

# The confidence outputs by the axes that follow the sample axis: atoms, or a pair of tokens.
_ATOM_OUTPUTS = ("plddt_logits", "plddt_per_atom", "resolved_logits")
_PAIR_OUTPUTS = ("pae", "pae_logits", "pde", "pde_logits", "tm_expected")
_SUMMARY_KEYS = ("plddt_per_atom", "pae", "pde", "tm_expected")

# MSA arrays are consumed only by the trunk; strip them before sample/confidence so they don't hold GPU RAM.
_TRUNK_ONLY_KEYS = frozenset({"msa", "msa_attention_mask", "has_deletion", "deletion_value"})

# Above this token count, score multi-sample confidence one sample per call and move each sample's
# [N, N, 64] PAE/PDE logits off GPU before scoring the next sample.
STREAM_CONFIDENCE_ABOVE = 1536
STREAM_SINGLE_CONFIDENCE_ABOVE = 4096

# Compiled stages by input signature. Shapes are job-specific, so a new job compiles; a repeat reuses these.
compilation_cache = StageCache()


def _without_esmc(tree: Any) -> Any:
    return eqx.tree_at(lambda m: m.esmc, tree, None, is_leaf=lambda x: x is None)


def _tm_expected_jax(pae_logits: Array, token_mask: Array) -> Array:
    """Device-side expected TM-score term per residue pair, matching ``summary._tm_expected``."""
    n_bins = pae_logits.shape[-1]
    bin_width = np.float32(PAE_RANGE[1] / n_bins)
    centers = jnp.asarray((np.arange(n_bins, dtype=np.float32) + np.float32(0.5)) * bin_width)
    n_res = jnp.sum(token_mask.astype(jnp.float32))
    d0 = jnp.float32(1.24) * jnp.power(
        jnp.maximum(n_res, jnp.float32(19.0)) - jnp.float32(15.0), jnp.float32(1.0 / 3.0)
    ) - jnp.float32(1.8)
    per_bin = jnp.float32(1.0) / (jnp.float32(1.0) + jnp.square(centers / d0))
    return jnp.sum(jax.nn.softmax(pae_logits.astype(jnp.float32), axis=-1) * per_bin, axis=-1)


def _cut_confidence(confidence: Mapping[str, Array], n_token: int, n_atom: int) -> dict[str, Array]:
    """Trim padded confidence outputs to ``(n_token, n_atom)``, skipping already-trimmed arrays."""

    def one(name: str, value: Array) -> Array:
        if name in _ATOM_OUTPUTS:
            return value if value.shape[1] == n_atom else value[:, :n_atom]
        if name in _PAIR_OUTPUTS:
            return value if (value.shape[1] == n_token and value.shape[2] == n_token) else value[:, :n_token, :n_token]
        return value

    return {name: one(name, value) for name, value in confidence.items()}


def _cut(
    coords: Array, confidence: Mapping[str, Array], distogram: Array, n_token: int, n_atom: int
) -> tuple[Array, dict[str, Array], Array]:
    """The outputs of a padded run at the job's own sizes (a no-op when already trimmed)."""
    return (
        coords if coords.shape[1] == n_atom else coords[:, :n_atom],
        _cut_confidence(confidence, n_token, n_atom),
        distogram
        if (distogram.shape[0] == n_token and distogram.shape[1] == n_token)
        else distogram[:n_token, :n_token],
    )


def _post_trunk_features(f: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in f.items() if k not in _TRUNK_ONLY_KEYS}


def _query_free_vram(mod: Any) -> int | None:
    """Return free GPU VRAM in bytes from ``mod`` (or its cuda-array submodule), or None if unavailable."""
    candidates = [mod]
    for attr in ("ca", "cuda_array", "_cuda_array", "runtime"):
        sub = getattr(mod, attr, None)
        if sub is not None:
            candidates.append(sub)
    for obj in candidates:
        for fn_name in ("mem_info", "device_mem_info"):
            mem_info = getattr(obj, fn_name, None)
            if callable(mem_info):
                try:
                    info = mem_info()
                    if isinstance(info, tuple) and len(info) >= 1:
                        return int(info[0])
                except Exception:
                    continue
    return None


def _release_device_weights(tree: Any, *, needed_bytes: int, n_tokens: int) -> bool:
    """Evict cached CUDA stage-runtime buffers for ``tree`` (unconditionally above ``BF16_PAIR_ABOVE``).

    Safe no-op on public ``highpairformer 0.6.0`` (where ``evict_cached_arrays`` / ``evict_stage_graphs``
    do not exist) and keeps ``tree`` resident for ``n_tokens <= BF16_PAIR_ABOVE`` when VRAM headroom permits.
    """
    unconditional = n_tokens > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE)
    if not unconditional and n_tokens <= env_threshold("MUFOLD_EVICT_ESMC_ABOVE", BF16_PAIR_ABOVE):
        return False
    hpf_mod = None
    evict = None
    active_backend_fn = getattr(hpf_jax, "active_kernel_backend", None)
    active_mod = active_backend_fn() if callable(active_backend_fn) else None
    facade = sys.modules.get("mufold.models.esmfold2.inference")
    loader = getattr(facade, "load_highpairformer", load_highpairformer)
    cuda_stage_mod = sys.modules.get("highpairformer.jax._cuda")
    for candidate in (active_mod, loader(), hpf_jax, cuda_stage_mod):
        if candidate is None:
            continue
        fn = getattr(candidate, "evict_cached_arrays", None)
        if callable(fn):
            hpf_mod = candidate
            evict = fn
            break
    if not unconditional:
        if evict is None or hpf_mod is None:
            return False
        free_bytes = _query_free_vram(hpf_mod)
        if free_bytes is not None and free_bytes >= needed_bytes:
            return False
    released = False
    if evict is not None:
        leaves = [leaf for leaf in jax.tree.leaves(tree) if eqx.is_array(leaf) or is_stage_array(leaf)]
        if leaves:
            evict(leaves)
            released = True
    if unconditional:
        evict_graphs = getattr(hpf_jax, "evict_stage_graphs", None)
        if callable(evict_graphs):
            evict_graphs()
            released = True
    return released


def _esmc_eviction_needed_bytes(model: Model, n_tokens: int, precision: Precision) -> int:
    c_z = int(model.config.pairwise_hidden_size)
    itemsize = 2 if bf16_pair_carry(n_tokens, precision=precision) else 4
    return int(3.5 * n_tokens * n_tokens * c_z * itemsize) + (4 << 30)


def _stream_confidence(n_tokens: int, num_samples: int) -> bool:
    multi_above = env_threshold("MUFOLD_STREAM_CONFIDENCE_ABOVE", STREAM_CONFIDENCE_ABOVE)
    single_above = env_threshold("MUFOLD_STREAM_SINGLE_CONFIDENCE_ABOVE", STREAM_SINGLE_CONFIDENCE_ABOVE)
    return n_tokens > single_above or (
        num_samples > 1
        and (n_tokens > multi_above or num_samples * n_tokens * n_tokens > 5 * multi_above * multi_above)
    )


def _executables(model: Model, arrays: tuple[Any, ...], statics: dict[str, Any]) -> tuple[Any, ...]:
    """The four stages (ESM-C, trunk, sampler, confidence) for these inputs, compiled once per signature."""
    check_weight_precision(model.folding_trunk, statics["precision"])
    return staged_executables(
        compilation_cache,
        model,
        arrays,
        statics,
        bind=_bind_stages,
        options=stage_compiler_options(4, autotune_all=statics["autotune_gemms"]),
        plan=_stage_args,
        token_count=arrays[2]["token_index"].shape[0],
    )


def _stage_args(params: Any, arrays: tuple[Any, ...]) -> tuple[StageArgs, ...]:
    """Each stage's arguments from the output shapes of the stages before it (``mufold.nn.stages.compile_stages``)."""
    lm, lm_given, f, intra, k_trunk, k_sample = arrays
    f_post = _post_trunk_features(f)
    n_tokens = int(f_post["token_index"].shape[0])

    def trunk_outputs(outs: Sequence[Any]) -> tuple[Any, Any, Any]:
        x_inputs, token_mask, z, _ = outs[1]
        return x_inputs, token_mask, z

    def conf_coords(coords_out: Any) -> Any:
        if _stream_confidence(n_tokens, coords_out.shape[0]):
            return jax.ShapeDtypeStruct((1, *coords_out.shape[1:]), coords_out.dtype)
        return coords_out

    fold_params = _without_esmc(params)
    return (
        lambda outs: None if lm is None else (params.esmc, *lm),
        lambda outs: (fold_params, f, jax.eval_shape(lambda x: x, lm_given) if lm is None else outs[0], k_trunk),
        lambda outs: (fold_params, f_post, *trunk_outputs(outs), k_sample),
        lambda outs: (fold_params, f_post, *trunk_outputs(outs), conf_coords(outs[2]), intra),
    )


def _bind_stages(static: Model, statics: Mapping[str, Any]) -> tuple[Callable[..., Any], ...]:
    sampler: SamplerConfig = statics["sampler"]
    kernel = statics["trimul_kernel"]
    trunk_dtype = precision_dtype(statics["precision"])
    fold_static = _without_esmc(static)

    def lm(esmc_params: Any, ids: Any, sequence_id: Any, token_index: Any, soft_tokens: Any) -> Any:
        assert static.esmc is not None
        esmc = eqx.combine(esmc_params, static.esmc)
        return lm_hidden_states(
            esmc, ids, sequence_id, token_index, soft_tokens=soft_tokens, precision=statics["precision"]
        )

    def trunk(params: Any, f: Any, states: Any, key: Any) -> Any:
        model = eqx.combine(params, fold_static)
        n_tokens = int(f["token_index"].shape[0])
        keep_bf16_z = bf16_pair_carry(n_tokens, precision=statics["precision"])
        recompute_z_init = n_tokens > env_threshold("MUFOLD_RECOMPUTE_Z_INIT_ABOVE", RECOMPUTE_Z_INIT_ABOVE)
        inputs = model.embed_inputs(
            f,
            retain_encodings=False,
            retain_z_init=not recompute_z_init,
            pair_dtype=jnp.bfloat16 if keep_bf16_z else jnp.float32,
        )
        msa_valid_rows = (
            f["msa_attention_mask"].any(axis=-1) if statics["padded_msa"] and "msa_attention_mask" in f else None
        )
        draws = model.draw_trunk(
            key,
            n_tokens,
            msa_depth=f["msa"].shape[0] if "msa" in f else None,
            msa_valid_rows=msa_valid_rows,
            num_loops=statics["recycling_steps"],
            msa_max_depth=statics["msa_max_depth"],
            msa_column_mask_rate=statics["msa_column_mask_rate"],
            lm_dropout=statics["lm_dropout"],
            init_dtype=trunk_dtype,
        )
        z = model.trunk(
            f,
            inputs,
            states,
            draws,
            num_loops=statics["recycling_steps"],
            lm_dropout=statics["lm_dropout"],
            kernel=kernel,
            precision=statics["precision"],
        )
        return inputs.s_inputs, inputs.token_mask, z, model.distogram(z)

    def sample(params: Any, f: Any, x_inputs: Any, token_mask: Any, z: Any, key: Any) -> Any:
        model = eqx.combine(params, fold_static)
        schedule = model.structure_head.schedule(
            sampler.num_steps,
            noise_scale=sampler.noise_scale,
            step_scale=sampler.step_scale,
            max_inference_sigma=sampler.max_inference_sigma,
        )
        n_atoms = f["ref_pos"].shape[0]
        n_tokens = int(f["token_index"].shape[0])
        draws = draw_sampler_noise(key, schedule.num_steps, n_atoms, sampler.num_samples)
        keep_bf16_z = bf16_pair_carry(n_tokens, precision=statics["precision"])
        z_in = z if keep_bf16_z else z.astype(jnp.float32)
        with autocast(trunk_dtype):
            return model.structure_head.sample(
                z_in,
                x_inputs,
                None,
                atoms_of(f),
                token_mask,
                schedule,
                draws,
                batch_size=sampler.batch_size,
                rel_pos_slice=lambda i0, size: model.rel_pos_encoding_slice(f, i0, size),
            )

    def confidence(params: Any, f: Any, x_inputs: Any, token_mask: Any, z: Any, coords: Any, intra: Any) -> Any:
        model = eqx.combine(params, fold_static)
        head = model.confidence_head
        if head is None:
            raise ValueError("this model has no confidence head: it samples structures but cannot score them")
        n_tokens = int(f["token_index"].shape[0])
        keep_bf16_z = bf16_pair_carry(n_tokens, precision=statics["precision"])
        z_in = z if keep_bf16_z else z.astype(jnp.float32)
        atom_to_token = atoms_of(f).atom_to_token
        rel_slice = lambda i0, size: model.rel_pos_encoding_slice(f, i0, size)  # noqa: E731
        bonds_slice = lambda i0, size: model.token_bonds_encoding_slice(f, i0, size)  # noqa: E731
        base_pair = (
            None
            if int(coords.shape[0]) == 1
            else head.initial_pair(
                x_inputs,
                z_in,
                rel_pos_slice=rel_slice,
                bonds_slice=bonds_slice,
                out_dtype=jnp.bfloat16 if keep_bf16_z else jnp.float32,
            )
        )
        keep_logits = statics["keep_confidence_logits"]

        def one(x_pred: Array) -> dict[str, Array]:
            return head(
                x_inputs,
                z_in,
                x_pred,
                jnp.asarray(f["distogram_atom_idx"]),
                token_mask,
                atom_to_token,
                intra,
                initial_pair=base_pair,
                rel_pos_slice=rel_slice,
                bonds_slice=bonds_slice,
                kernel=kernel,
                trunk_dtype=trunk_dtype,
                keep_logits=keep_logits,
                compute_tm_expected=True,
            )

        if int(coords.shape[0]) == 1:
            out = jax.tree.map(lambda a: a[None], one(coords[0]))
        else:
            out = jax.lax.map(one, coords)
        if not keep_logits:
            return {k: out[k] for k in _SUMMARY_KEYS if k in out}
        return out

    return lm, trunk, sample, confidence
