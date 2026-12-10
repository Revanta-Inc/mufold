import sys
from collections.abc import Callable, Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray

from mufold.convert import check_weight_precision
from mufold.models.opendde.model.opendde import OpenDDE, TrunkOutputs
from mufold.nn.alphafold3.confidence import ReducedAf3Confidence, reduce_af3_confidence
from mufold.nn.alphafold3.heads import ConfidencePredictions
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import autocast, env_threshold, precision_dtype
from mufold.nn.stages import StageArgs, StageCache, stage_compiler_options, staged_executables

# Under ``precision="bf16"``, all four stages autocast (use ``precision="fp32"`` for full float32).
BF16_CONFIDENCE_ABOVE = 0
BF16_SAMPLER_ABOVE = 0

# Above this token count, score multi-sample confidence one sample per call and move each sample's
# [N, N, 64] PAE/PDE logits off GPU before scoring the next sample.
STREAM_CONFIDENCE_ABOVE = 1536
OFFLOAD_DISTOGRAM_ABOVE = 1536
# At or above this residue token count, split structural expansion from refiner + diffusion conditioning
# and host-offload trunk.z in between so residue and structural pairs do not coexist on GPU.
SPLIT_EXPAND_ABOVE = 2048

compilation_cache = StageCache()


def _float32(tree: Any) -> Any:
    """Every floating array of `tree` as float32."""
    return jax.tree.map(lambda a: a.astype(jnp.float32) if jnp.issubdtype(a.dtype, jnp.floating) else a, tree)


def _split_expand(n_token: int) -> bool:
    return n_token >= env_threshold("MUFOLD_SPLIT_EXPAND_ABOVE", SPLIT_EXPAND_ABOVE)


def _stream_confidence(n_tokens: int, num_samples: int) -> bool:
    return num_samples > 1 and n_tokens > env_threshold("MUFOLD_STREAM_CONFIDENCE_ABOVE", STREAM_CONFIDENCE_ABOVE)


def _executables(
    model: OpenDDE,
    arrays: tuple[Any, ...],
    statics: dict[str, Any],
    autotune_gemms: bool,
) -> tuple[Callable[..., Any], ...]:
    check_weight_precision(model, statics["precision"])
    n_token = statics["n_token"]
    split_expand = _split_expand(n_token)
    stage_statics = {**statics, "split_expand": split_expand}
    return staged_executables(
        compilation_cache,
        model,
        arrays,
        stage_statics,
        bind=_bind_stages,
        options=stage_compiler_options(5 if split_expand else 4, autotune_all=autotune_gemms),
        plan=lambda params, arrs: _stage_args(params, arrs, n_token=n_token, split_expand=split_expand),
        token_count=n_token,
    )


def _stage_args(
    params: Any, arrays: tuple[Any, ...], *, n_token: int, split_expand: bool = False
) -> tuple[StageArgs, ...]:
    batch, structural, structural_batch, msa, templates, rep_atoms, tokatom, key = arrays
    token_mask = batch.get("token_mask")

    def conf_coords(coords_out: Any) -> Any:
        if _stream_confidence(n_token, coords_out.shape[0]):
            return jax.ShapeDtypeStruct((1, *coords_out.shape[1:]), coords_out.dtype)
        return coords_out

    if split_expand:
        return (
            lambda outs: (params, batch, msa, templates, key),
            lambda outs: (params, outs[0][0], structural),
            lambda outs: (params, outs[1][0], outs[1][1], structural, structural_batch),
            lambda outs: (params, structural_batch, outs[2][0], outs[2][1], outs[2][2], key),
            lambda outs: (
                params,
                outs[0][0],
                conf_coords(outs[3]),
                rep_atoms,
                batch["atom_to_token_idx"],
                tokatom,
                token_mask,
                batch["asym_id"],
            ),
        )

    return (
        lambda outs: (params, batch, msa, templates, key),
        lambda outs: (params, outs[0][0], structural),
        lambda outs: (params, structural_batch, *outs[1], key),
        lambda outs: (
            params,
            outs[0][0],
            conf_coords(outs[2]),
            rep_atoms,
            batch["atom_to_token_idx"],
            tokatom,
            token_mask,
            batch["asym_id"],
        ),
    )


def _bind_stages(static: OpenDDE, statics: Mapping[str, Any]) -> tuple[Callable[..., Any], ...]:
    kernels = {"trimul_kernel": statics["trimul_kernel"], "triattn_kernel": statics["triattn_kernel"]}
    dtype = precision_dtype(statics.get("precision", "fp32"))
    n_token = statics["n_token"]
    facade = sys.modules.get("mufold.models.opendde.inference")
    bf16_sampler_above = getattr(facade, "BF16_SAMPLER_ABOVE", BF16_SAMPLER_ABOVE)
    bf16_confidence_above = getattr(facade, "BF16_CONFIDENCE_ABOVE", BF16_CONFIDENCE_ABOVE)
    sampler_dtype = dtype if n_token > bf16_sampler_above else None
    confidence_dtype = dtype if n_token > bf16_confidence_above else None
    msa_sampling: bool = statics.get("msa_sampling", True)
    msa_depth: int | None = statics.get("msa_depth")
    keep_logits: bool = statics.get("keep_logits", True)
    split_expand: bool = bool(statics.get("split_expand", False))

    def trunk(params: Any, batch: Any, msa: Any, templates: Any, key: Any = None) -> Any:
        model = eqx.combine(params, static)
        msa_key = jax.random.fold_in(key, 1) if msa_sampling and key is not None else None
        return _trunk_stage(
            model,
            batch,
            msa,
            templates,
            n_token=n_token,
            n_cycle=statics["n_cycle"],
            msa_key=msa_key,
            msa_depth=msa_depth,
            dtype=dtype,
            **kernels,
        )

    def confidence(params: Any, trunk: Any, coords: Any, *atom_maps: Any) -> Any:
        if confidence_dtype is None:
            trunk = _float32(trunk)
        with autocast(confidence_dtype):
            return _confidence_stage(
                eqx.combine(params, static),
                trunk,
                coords,
                *atom_maps,
                keep_logits=keep_logits,
                **kernels,
            )

    if split_expand:

        def expand_init(params: Any, trunk: Any, structural: Any) -> Any:
            with autocast(dtype):
                return eqx.combine(params, static).expand_structural_init(
                    trunk, structural, role_pairs=statics["role_pairs"]
                )

        def refine_and_condition(
            params: Any, expanded: Any, attn_bias: Any, structural: Any, structural_batch: Any
        ) -> Any:
            model = eqx.combine(params, static)
            with autocast(dtype):
                refined, attn_bias = model.refine_structural_tokens(expanded, attn_bias, structural, **kernels)
            if sampler_dtype is None:
                refined, attn_bias = _float32((refined, attn_bias))
            with autocast(sampler_dtype):
                pair_z = model.diffusion_module.diffusion_conditioning.prepare_pair(
                    structural_batch.get("relp", structural_batch), refined.z
                )
            refined_no_z = TrunkOutputs(s_inputs=refined.s_inputs, s=refined.s, z=jnp.empty((0,), refined.z.dtype))
            return refined_no_z, pair_z, attn_bias

        def sample_prepared(params: Any, batch: Any, refined_no_z: Any, pair_z: Any, attn_bias: Any, key: Any) -> Any:
            with autocast(sampler_dtype):
                return eqx.combine(params, static).sample_coordinates(
                    batch,
                    refined_no_z,
                    key=key,
                    config=statics["sampler"],
                    extra_attn_bias=attn_bias,
                    pair_z=pair_z,
                )

        return trunk, expand_init, refine_and_condition, sample_prepared, confidence

    def expand(params: Any, trunk: Any, structural: Any) -> Any:
        with autocast(dtype):
            return _expand_stage(
                eqx.combine(params, static),
                trunk,
                structural,
                role_pairs=statics["role_pairs"],
                **kernels,
            )

    def sample(params: Any, batch: Any, expanded: Any, attn_bias: Any, key: Any) -> Any:
        # Use float32 inputs for sampling without autocast.
        if sampler_dtype is None:
            expanded, attn_bias = _float32((expanded, attn_bias))
        with autocast(sampler_dtype):
            return _sample_stage(
                eqx.combine(params, static), batch, expanded, attn_bias, key, sampler=statics["sampler"]
            )

    return trunk, expand, sample, confidence


def _trunk_stage(
    model: OpenDDE,
    residue_batch: dict[str, Any],
    msa: dict[str, Any] | None,
    templates: tuple[Any, Array] | None,
    *,
    n_token: int,
    n_cycle: int | None,
    trimul_kernel: TriangleKernel,
    triattn_kernel: TriangleKernel,
    msa_key: PRNGKeyArray | None = None,
    msa_depth: int | None = None,
    dtype: Any = None,
) -> tuple[TrunkOutputs, Float[Array, "n_token n_token n_bins"]]:
    """`templates` is `_template_slots`: the folded block and each block's slot count."""
    features, multiplicity = (None, None) if templates is None else templates
    with autocast(dtype):
        trunk = model.embed_trunk(
            residue_batch,
            n_token=n_token,
            n_cycle=n_cycle,
            template_features=features,
            template_multiplicity=multiplicity,
            msa=msa,
            msa_key=msa_key,
            msa_depth=msa_depth,
            trimul_kernel=trimul_kernel,
            triattn_kernel=triattn_kernel,
        )
    return trunk, model.distogram_head(trunk.z)


def _expand_stage(
    model: OpenDDE,
    trunk: TrunkOutputs,
    structural: dict[str, Any],
    *,
    role_pairs: tuple[int, ...],
    trimul_kernel: TriangleKernel,
    triattn_kernel: TriangleKernel,
) -> tuple[TrunkOutputs, Float[Array, "n n"]]:
    return model.expand_structural_tokens(
        trunk,
        structural,
        role_pairs=role_pairs,
        trimul_kernel=trimul_kernel,
        triattn_kernel=triattn_kernel,
    )


def _sample_stage(
    model: OpenDDE,
    structural_batch: dict[str, Any],
    expanded: TrunkOutputs,
    attn_bias: Float[Array, "n n"],
    key: PRNGKeyArray,
    *,
    sampler: SamplerConfig,
) -> Float[Array, "n_sample n_atom 3"]:
    return model.sample_coordinates(structural_batch, expanded, key=key, config=sampler, extra_attn_bias=attn_bias)


def _confidence_stage(
    model: OpenDDE,
    trunk: TrunkOutputs,
    coords: Float[Array, "n_sample n_atom 3"],
    rep_atoms: Int[Array, " n_token"],
    atom_to_token_idx: Int[Array, " n_atom"],
    atom_to_tokatom_idx: Int[Array, " n_atom"],
    token_mask: Array | None = None,
    asym_id: Int[Array, " n_token"] | None = None,
    *,
    keep_logits: bool = True,
    trimul_kernel: TriangleKernel,
    triattn_kernel: TriangleKernel,
) -> ConfidencePredictions | ReducedAf3Confidence:
    head = model.confidence_head
    s, z = head.condition(trunk.s_inputs, trunk.s, trunk.z)
    pair_mask = None if token_mask is None else (token_mask[:, None] & token_mask[None, :]).astype(z.dtype)
    extra_attn_bias = (
        None
        if token_mask is None
        else jnp.broadcast_to(jnp.where(token_mask, 0.0, -1e9)[None, :], (token_mask.shape[0],) * 2)
    )
    compute = None if keep_logits else {"plddt", "pae", "pde"}

    def score(sample: Float[Array, "n_atom 3"]) -> ConfidencePredictions | ReducedAf3Confidence:
        preds = head.score(
            s,
            z,
            sample[rep_atoms],
            atom_to_token_idx,
            atom_to_tokatom_idx,
            pair_mask,
            extra_attn_bias=extra_attn_bias,
            compute=compute,
            trimul_kernel=trimul_kernel,
            triattn_kernel=triattn_kernel,
        )
        if keep_logits:
            return preds
        assert asym_id is not None
        return reduce_af3_confidence(preds, asym_id, token_mask)

    if coords.shape[0] == 1:
        return jax.tree.map(lambda a: a[None], score(coords[0]))
    return jax.lax.map(score, coords)
