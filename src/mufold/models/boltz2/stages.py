"""Boltz-2 ``ModelStages`` adapter with precision-consistent stage boundaries."""

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.convert import check_weight_precision
from mufold.models.boltz2._inference_stages import _device_feats, _prepare_stage_features
from mufold.models.boltz2.config import DiffusionConfig
from mufold.models.boltz2.data.features import JobFeatures
from mufold.models.boltz2.design import sequence_features
from mufold.models.boltz2.metrics import confidence_score
from mufold.models.boltz2.model.boltz2 import Boltz2, TrunkOutput, distogram_logits
from mufold.models.boltz2.model.trunk import has_templates, trunk_forward, trunk_inputs
from mufold.models.boltz2.sampler import sample as boltz_sample
from mufold.nn.kernels import TriangleKernelSpec, split_triangle_kernels
from mufold.nn.precision import Precision, autocast, large_n_above, precision_dtype, resolve_precision, stream_above
from mufold.nn.recycling import RecyclingState
from mufold.nn.stages import partition_params
from mufold.padding import PadTo
from mufold.stages import (
    OpaqueHandle,
    Params,
    PortDict,
    Ports,
    PortSpec,
    StageExecutorCache,
    StageSpec,
    _retag_opaque,
    register_model_stages,
    unwrap_opaque,
)

__all__ = ["Boltz2Embedded", "Boltz2Stages"]

_LOGIT_PORTS = ("plddt_logits", "pae_logits", "pde_logits", "resolved_logits")
_CARRY_DTYPES: dict[Precision, tuple[jnp.dtype, str]] = {
    "bf16": (jnp.dtype(jnp.bfloat16), "bf16"),
    "fp16": (jnp.dtype(jnp.float16), "f16"),
}


class Boltz2Embedded(eqx.Module):
    """Opaque embedding state threaded between Boltz-2 stages (differentiable through soft overrides)."""

    s_inputs: jax.Array
    s_init: jax.Array
    z_init: jax.Array | None
    relpos: jax.Array | None = None
    msa_num_mask: jax.Array | None = None
    msa_probabilities: jax.Array | None = None
    res_type: jax.Array | None = None
    profile: jax.Array | None = None


def _unpack_embedded(feats: PortDict, args: PortDict) -> tuple[Boltz2Embedded, dict[str, Any]]:
    emb: Boltz2Embedded = unwrap_opaque(args["embedded"], kind="embedded", binding="")
    overrides = {
        k: v
        for k, v in (("msa_probabilities", emb.msa_probabilities), ("res_type", emb.res_type), ("profile", emb.profile))
        if v is not None
    }
    return emb, ({**feats, **overrides} if overrides else dict(feats))


def _trunk_state(feats: PortDict, args: PortDict, disto: jax.Array | None = None) -> tuple[dict[str, Any], TrunkOutput]:
    emb, step_feats = _unpack_embedded(feats, args)
    return step_feats, TrunkOutput(
        emb.s_inputs, args["s"], args["z"], emb.relpos, jnp.empty((0,), jnp.float32) if disto is None else disto
    )


def _masked_index(arr: Any, mask: np.ndarray) -> np.ndarray:
    idx = np.asarray(arr, dtype=np.int32)
    idx = idx.argmax(axis=-1).astype(np.int32) if idx.ndim == 2 else idx
    return np.where(mask, idx, -1)


@dataclass(frozen=True, slots=True)
class _StaticCtx:
    model_static: Any
    compute_dt: Any
    carry_dt: jnp.dtype
    kernel: TriangleKernelSpec
    templates: bool
    padded: bool
    n_tokens: int
    diff_cfg: DiffusionConfig

    def _embed(
        self,
        model: Boltz2,
        feats: dict[str, jax.Array],
        *,
        msa_probs: jax.Array | None = None,
        res_type: jax.Array | None = None,
        profile: jax.Array | None = None,
    ) -> dict[str, Any]:
        with autocast(self.compute_dt):
            s_inputs = model.input_embedder(feats)
            emb = trunk_inputs(
                model, s_inputs, feats, return_relpos=self.n_tokens <= large_n_above(), retain_z_init=True
            )
        assert emb.s_init is not None
        assert emb.z_init is not None
        s_in, s_init, z_init = (
            s_inputs.astype(jnp.float32),
            emb.s_init.astype(jnp.float32),
            emb.z_init.astype(self.carry_dt),
        )
        payload = Boltz2Embedded(s_in, s_init, z_init, emb.relpos, emb.msa_num_mask, msa_probs, res_type, profile)
        return {"s_inputs": s_in, "s_init": s_init, "z_init": z_init, "embedded": OpaqueHandle("embedded", "", payload)}

    def run_stage(
        self, name: str, cfg: PortDict, model: Boltz2, feats: dict[str, jax.Array], args: dict[str, Any]
    ) -> dict[str, Any]:
        match name:
            case "embed":
                return self._embed(model, feats)
            case "embed_sequence":
                res_p, rows_cfg = jnp.asarray(args["res_probs"]), cfg.get("rows")
                if rows_cfg is None and int(res_p.shape[0]) != self.n_tokens:
                    raise ValueError(
                        f"embed_sequence requires params['rows'] when res_probs length ({res_p.shape[0]}) != "
                        f"n_tokens ({self.n_tokens})"
                    )
                rows = (
                    jnp.arange(self.n_tokens, dtype=jnp.int32)
                    if rows_cfg is None
                    else jnp.asarray(rows_cfg, dtype=jnp.int32)
                )
                soft_feats = sequence_features(
                    feats,
                    res_p,
                    rows,
                    cfg.get("straight_through", ()),
                    alignment=args.get("aln_probs"),
                    profile=args.get("prof_probs"),
                )
                return self._embed(
                    model,
                    soft_feats,
                    msa_probs=soft_feats["msa_probabilities"],
                    res_type=soft_feats["res_type"],
                    profile=soft_feats["profile"],
                )
            case "trunk_step":
                emb, step_feats = _unpack_embedded(feats, args)
                has_s, has_z = "s" in args, "z" in args
                if has_s != has_z:
                    raise ValueError("trunk_step requires both 's' and 'z' or neither")
                with autocast(self.compute_dt):
                    s_out, z_out = trunk_forward(
                        model,
                        emb.s_inputs,
                        emb.s_init,
                        emb.z_init,
                        step_feats,
                        recycling_steps=int(cfg.get("recycles", 1)) - 1,
                        templates=self.templates,
                        kernel=self.kernel,
                        remat=bool(cfg.get("remat", True)),
                        stop_recycling_gradient=bool(cfg.get("stop_recycling_gradient", False)),
                        initial_state=RecyclingState(args["s"], args["z"]) if has_s else None,
                        padded=self.padded,
                        msa_num_mask=emb.msa_num_mask,
                    )
                s_carry, z_carry = s_out.astype(jnp.float32), z_out.astype(self.carry_dt)
                return {"s": s_carry, "z": z_carry, "distogram_logits": distogram_logits(model, z_carry)}
            case "distogram":
                return {"distogram_logits": distogram_logits(model, args["z"])}
            case "prepare_diffusion":
                step_feats, trunk = _trunk_state(feats, args)
                with autocast(self.compute_dt):
                    ctx = model.score_context(step_feats, trunk, ad_compatible=bool(cfg.get("ad_compatible", True)))
                return {"diff_ctx": OpaqueHandle("diff_ctx", "", ctx)}
            case "denoise":
                ctx = unwrap_opaque(args["diff_ctx"], kind="diff_ctx", binding="")
                with autocast(self.compute_dt):
                    return {
                        "x_denoised": model.structure_module.denoise(ctx, args["x_noisy"], args["sigma"]).astype(
                            jnp.float32
                        )
                    }
            case "sample":
                step_feats, trunk = _trunk_state(feats, args)
                with autocast(self.compute_dt):
                    ctx = model.score_context(step_feats, trunk, ad_compatible=False)
                    coords = boltz_sample(
                        model.structure_module,
                        ctx,
                        self.diff_cfg,
                        num_samples=int(cfg.get("num_samples", 1)),
                        num_steps=int(cfg.get("steps", 200)),
                        key=args["key"],
                        masked_centering=bool(cfg.get("masked_centering", False)),
                    )
                return {"coords": coords.astype(jnp.float32)}
            case "confidence":
                keep_logits = bool(cfg.get("keep_logits", False))
                disto = (
                    args["distogram_logits"].astype(jnp.float32)
                    if "distogram_logits" in args
                    else distogram_logits(model, args["z"])
                )
                step_feats, trunk = _trunk_state(feats, args, disto)
                coords = jax.lax.stop_gradient(args["coords"].astype(jnp.float32))
                with autocast(self.compute_dt):
                    raw = model.confidence(
                        step_feats,
                        trunk,
                        coords,
                        kernel=self.kernel,
                        remat=bool(cfg.get("remat", True)),
                        padded=self.padded,
                        keep_pair_logits=keep_logits,
                    )
                out: dict[str, Any] = {
                    "plddt_token": raw["plddt"].astype(jnp.float32),
                    **{k: raw[k].astype(jnp.float32) for k in ("pae", "pde", "ptm", "iptm")},
                    "ranking_score": confidence_score(raw["complex_plddt"], raw["iptm"], raw["ptm"]),
                }
                if keep_logits:
                    out |= {k: raw[k].astype(jnp.float32) for k in _LOGIT_PORTS if k in raw}
                return out
            case "affinity":
                step_feats, trunk = _trunk_state(feats, args)
                coords = args["coords"].astype(jnp.float32)
                coords = coords[None] if coords.ndim == 2 else coords
                iptm = (
                    args["iptm"].astype(jnp.float32)
                    if "iptm" in args
                    else jnp.zeros((coords.shape[0],), dtype=jnp.float32)
                )
                raw = model.affinity(step_feats, trunk, coords, iptm, kernel=self.kernel)
                return {k: raw[k].astype(jnp.float32) for k in ("affinity_pred_value", "affinity_probability_binary")}
            case _:
                raise KeyError(f"unhandled Boltz-2 stage {name!r}")


def _build_specs(
    n: int,
    n_atoms: int,
    c_s: int,
    c_z: int,
    k: int,
    conf_bins: tuple[int, int, int, int],
    dt: str,
    *,
    has_affinity: bool,
) -> dict[str, StageSpec]:
    def f32(
        name: str,
        *,
        diff: bool = False,
        opt: bool = False,
        shape: tuple[int | str, ...] | None = None,
        shape_from: str | None = None,
        enabled_if: str | None = None,
    ) -> PortSpec:
        return PortSpec(
            name,
            shape=shape,
            dtype="f32",
            differentiable=diff,
            optional=opt,
            shape_from=shape_from,
            enabled_if=enabled_if,
        )

    def carry(name: str, shape: tuple[int, ...], *, diff: bool = False, opt: bool = False) -> PortSpec:
        return PortSpec(name, shape=shape, dtype=dt, differentiable=diff, optional=opt)

    plddt_bins, pae_bins, pde_bins, resolved_bins = conf_bins
    s_sh, z_sh = (n, c_s), (n, n, c_z)
    s_p, z_p, s_ro, z_ro = (
        f32("s", diff=True, shape=s_sh),
        carry("z", z_sh, diff=True),
        f32("s", shape=s_sh),
        carry("z", z_sh),
    )
    emb_out_diff = PortSpec("embedded", opaque=True, opaque_kind="embedded", differentiable=True)
    emb_out_ro = PortSpec("embedded", opaque=True, opaque_kind="embedded")
    emb_in = PortSpec("embedded", opaque=True, opaque_kind="embedded", differentiable=True, default_initial=True)
    emb_in_ro = PortSpec("embedded", opaque=True, opaque_kind="embedded", default_initial=True)
    diff_ctx = PortSpec("diff_ctx", opaque=True, opaque_kind="diff_ctx", differentiable=True)
    disto = f32("distogram_logits", diff=True, shape=(n, n, k))
    key_opt = PortSpec("key", (), "prng_key", optional=True)
    s_dim = "dim:coords:0"

    def emb_out(diff: bool) -> tuple[PortSpec, ...]:
        return (
            f32("s_inputs", diff=diff, shape=s_sh),
            f32("s_init", diff=diff, shape=s_sh),
            carry("z_init", z_sh, diff=diff),
            emb_out_diff if diff else emb_out_ro,
        )

    specs: dict[str, StageSpec] = {
        "embed": StageSpec("embed", out=emb_out(False), supports_vjp=False),
        "embed_sequence": StageSpec(
            "embed_sequence",
            args=(
                f32("res_probs", diff=True),
                f32("aln_probs", diff=True, opt=True),
                f32("prof_probs", diff=True, opt=True),
            ),
            out=emb_out(True),
            default_params={"rows": None, "straight_through": ()},
        ),
        "trunk_step": StageSpec(
            "trunk_step",
            args=(f32("s", diff=True, opt=True, shape=s_sh), carry("z", z_sh, diff=True, opt=True), emb_in, key_opt),
            out=(s_p, z_p, disto),
            default_params={"fast_inference": True, "recycles": 1, "remat": True, "stop_recycling_gradient": False},
        ),
        "distogram": StageSpec("distogram", args=(z_p,), out=(disto,)),
        "prepare_diffusion": StageSpec(
            "prepare_diffusion", args=(s_p, z_p, emb_in), out=(diff_ctx,), default_params={"ad_compatible": True}
        ),
        "denoise": StageSpec(
            "denoise",
            args=(diff_ctx, f32("x_noisy", diff=True), f32("sigma", diff=True)),
            out=(f32("x_denoised", diff=True, shape_from="x_noisy"),),
        ),
        "sample": StageSpec(
            "sample",
            args=(s_ro, z_ro, emb_in_ro, PortSpec("key", (), "prng_key")),
            out=(f32("coords", shape=("param:num_samples", n_atoms, 3)),),
            deterministic=False,
            supports_vjp=False,
            default_params={"num_samples": 1, "steps": 200, "masked_centering": False},
        ),
        "confidence": StageSpec(
            "confidence",
            args=(
                s_p,
                z_p,
                emb_in,
                f32("coords"),
                f32("distogram_logits", diff=True, opt=True, shape=(n, n, k)),
                key_opt,
            ),
            out=(
                f32("plddt_token", diff=True, shape=(s_dim, n)),
                f32("pae", diff=True, shape=(s_dim, n, n)),
                f32("pde", diff=True, shape=(s_dim, n, n)),
                f32("ptm", diff=True, shape=(s_dim,)),
                f32("iptm", diff=True, shape=(s_dim,)),
                f32("ranking_score", diff=True, shape=(s_dim,)),
                f32("plddt_logits", diff=True, opt=True, shape=(s_dim, n, plddt_bins), enabled_if="keep_logits"),
                f32("pae_logits", diff=True, opt=True, shape=(s_dim, n, n, pae_bins), enabled_if="keep_logits"),
                f32("pde_logits", diff=True, opt=True, shape=(s_dim, n, n, pde_bins), enabled_if="keep_logits"),
                f32("resolved_logits", diff=True, opt=True, shape=(s_dim, n, resolved_bins), enabled_if="keep_logits"),
            ),
            default_params={"keep_logits": False, "fast_inference": True, "remat": True},
        ),
    }
    if has_affinity:
        specs["affinity"] = StageSpec(
            "affinity",
            args=(s_ro, z_ro, emb_in_ro, f32("coords"), f32("iptm", opt=True)),
            out=(f32("affinity_pred_value", shape=()), f32("affinity_probability_binary", shape=())),
            supports_vjp=False,
        )
    return specs


class Boltz2Stages:
    """``ModelStages`` adapter exposing all 9 Boltz-2 stages with uniform boundary dtypes."""

    model_id: str = "boltz2"

    def __init__(
        self,
        model: Boltz2,
        job: JobFeatures,
        *,
        precision: Precision = "bf16",
        kernel: TriangleKernelSpec = "auto",
        binding: str = "fold",
        pad_to: PadTo | None = None,
        diffusion: DiffusionConfig | None = None,
    ) -> None:
        self.precision: Precision = resolve_precision(precision, allow_cpu_bf16=True)
        check_weight_precision(model, self.precision)
        self.kernel: TriangleKernelSpec = split_triangle_kernels(kernel)
        self.binding, self.model, self.job = binding, model, job
        diff_cfg = DiffusionConfig() if diffusion is None else diffusion
        carry_dt, carry_dt_str = _CARRY_DTYPES.get(self.precision, (jnp.dtype(jnp.float32), "f32"))

        merged = _prepare_stage_features(job.features, pad_to=pad_to)
        self._feats: dict[str, jax.Array] = _device_feats(merged)
        n_tokens, n_atoms, n_msa = (
            int(self._feats["token_pad_mask"].shape[0]),
            int(self._feats["atom_pad_mask"].shape[0]),
            int(self._feats["msa"].shape[0]),
        )
        c_s, c_z, self._num_disto_bins = (
            int(model.s_init.out_features),
            int(model.z_init_1.out_features),
            int(model.distogram_module.num_bins),
        )
        padded = pad_to is not None or not bool(np.all(np.asarray(merged["token_pad_mask"]) > 0))
        templates = model.template_module is not None and has_templates(merged)
        has_affinity = model.affinity_module1 is not None and model.affinity_module2 is not None

        self._model_params, model_static = partition_params(model)
        self._ctx = _StaticCtx(
            model_static, precision_dtype(self.precision), carry_dt, self.kernel, templates, padded, n_tokens, diff_cfg
        )
        static_leaves, static_def = jax.tree.flatten(model_static)
        self.bucket_key: Hashable = (
            n_tokens,
            n_atoms,
            n_msa,
            c_s,
            c_z,
            self._num_disto_bins,
            padded,
            templates,
            has_affinity,
            self.kernel,
            diff_cfg,
            (static_def, tuple(static_leaves)),
        )
        heads = model.confidence_module.confidence_heads
        pae_head = heads.to_pae_logits or heads.to_pae_intra_logits
        pde_head = heads.to_pde_logits or heads.to_pde_intra_logits
        assert pae_head is not None
        assert pde_head is not None
        conf_bins = (
            int(heads.to_plddt_logits.out_features),
            int(pae_head.out_features),
            int(pde_head.out_features),
            int(heads.to_resolved_logits.out_features),
        )
        self._specs = _build_specs(
            n_tokens, n_atoms, c_s, c_z, self._num_disto_bins, conf_bins, carry_dt_str, has_affinity=has_affinity
        )
        self._initial_cache: dict[str, Any] | None = None

    def stages(self) -> dict[str, StageSpec]:
        return dict(self._specs)

    def dynamic_state(self) -> tuple[Any, dict[str, jax.Array]]:
        return self._model_params, self._feats

    def stream_fwd_fast(
        self, cache: StageExecutorCache, name: str, args: PortDict, *, params: Params = None, out_ports: Ports = None
    ) -> dict[str, Any] | None:
        if name != "confidence":
            return None
        coords = args["coords"]
        if coords.ndim != 3 or int(coords.shape[0]) <= 1 or self._ctx.n_tokens <= stream_above():
            return None
        parts = [
            cache.run_fwd_fast(self, name, {**args, "coords": coords[i : i + 1]}, params=params, out_ports=out_ports)
            for i in range(int(coords.shape[0]))
        ]
        return {k: jnp.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}

    def stage_callable(self, name: str, *, params: Params = None) -> Callable[[dict[str, Any]], dict[str, Any]]:
        fn, state, binding = self.stage_callable_with_state(name, params=params), self.dynamic_state(), self.binding

        def run(args: dict[str, Any]) -> dict[str, Any]:
            for v in args.values():
                if isinstance(v, OpaqueHandle) and v.binding != binding:
                    raise ValueError(
                        f"cross-binding opaque handle rejected: expected binding {binding!r}, got {v.binding!r}"
                    )
            return _retag_opaque(fn(state, _retag_opaque(args, "")), binding)

        return run

    def stage_callable_with_state(
        self, name: str, *, params: Params = None
    ) -> Callable[[Any, dict[str, Any]], dict[str, Any]]:
        """Binding-agnostic stage body (opaque handles carry sentinel ``""`` inside JIT)."""
        if name not in self._specs:
            raise KeyError(f"unknown Boltz-2 stage {name!r}; available: {sorted(self._specs)}")
        cfg = {**self._specs[name].default_params, **(params or {})}
        if name == "trunk_step" and int(cfg.get("recycles", 1)) < 1:
            raise ValueError(f"trunk_step recycles must be >= 1, got {cfg['recycles']}")
        ctx = self._ctx

        def run(state: tuple[Any, dict[str, jax.Array]], args: dict[str, Any]) -> dict[str, Any]:
            return ctx.run_stage(name, cfg, eqx.combine(state[0], ctx.model_static), state[1], args)

        return run

    def initial_handles(self, *, cache: StageExecutorCache | None = None) -> dict[str, Any]:
        if self._initial_cache is None:
            emb_out = cache.run_fwd_fast(self, "embed", {}) if cache is not None else self.stage_callable("embed")({})
            self._initial_cache = {k: emb_out[k] for k in ("s_init", "z_init", "embedded")}
        return dict(self._initial_cache)

    def metadata(self) -> dict[str, Any]:
        k = self._num_disto_bins
        tok_mask = np.asarray(self._feats["token_pad_mask"], dtype=bool)
        atom_mask = np.asarray(self._feats["atom_pad_mask"], dtype=bool)
        return {
            "distogram_bins": np.linspace(2.0, 22.0, k, dtype=np.float32),
            "distogram_boundaries": np.linspace(2.0, 22.0, k - 1, dtype=np.float32),
            "token_mask": tok_mask,
            "asym_id": np.asarray(self._feats["asym_id"], dtype=np.int32),
            "residue_index": np.asarray(self._feats["residue_index"], dtype=np.int32),
            "entity_id": np.asarray(self._feats["entity_id"], dtype=np.int32),
            "atom_to_token": _masked_index(self._feats["atom_to_token"], atom_mask),
            "distogram_atom": _masked_index(self._feats["token_to_rep_atom"], tok_mask),
        }


register_model_stages("boltz2", Boltz2Stages)
