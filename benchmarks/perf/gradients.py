"""Warm binder-design and steering gradient performance benchmarks for ``mufold``."""

from __future__ import annotations

import argparse
import importlib
import math
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from benchmarks.gradients._adapters import (
    AdapterConfig,
    DesignTask,
    ModelBundle,
    build_design_loss,
    confidence_output_loss,
    diffusion_output_loss,
    make_smooth_simplex_sequence,
    trunk_output_loss,
)
from benchmarks.perf._accel import (
    HardwareProfile,
    ProfileOption,
    clear_device_cache,
    peak_memory_mb,
    reset_peak_memory,
    resolve_profile,
    runtime_info,
    sync_device,
)
from benchmarks.perf.report import load_perf_file, load_perf_payload, render_report
from benchmarks.perf.targets import (
    GRADIENT_MODELS,
    MODEL_SPECS,
    STEERING_MODELS,
    STEERING_PAIR_RESTRAINTS,
    DesignPerfTarget,
    MsaMode,
    MsaModeOption,
    build_design_job,
    build_job,
    resolve_design_target_names,
    resolve_gradient_model_names,
    resolve_profile_defaults,
    resolve_target_names,
)
from mufold.design.evaluation import StructureDesignLoss
from mufold.design.optimizers import COMPILER_OPTIONS
from mufold.design.structure import OutputLoss, PairContacts
from mufold.job import Job, Protein
from mufold.nn.kernels import TriangleKernel, fast_inference
from mufold.nn.precision import Precision
from mufold.nn.stages import to_jax_arrays
from mufold.steering import (
    DEFAULT_STEERING_CONFIG,
    SteeringAdapter,
    SteeringConfig,
    TrunkState,
    _gradient,
    _init_params,
    _jsd_weights,
    _RoundLoss,
)

SCHEMA_VERSION = 1

type GradientCase = Literal["design_trunk", "design_confidence", "design_diffusion", "steering_step"]
type GradientKind = Literal["design", "steering"]

DESIGN_CASES: tuple[GradientCase, ...] = ("design_trunk", "design_confidence", "design_diffusion")
STEERING_CASES: tuple[GradientCase, ...] = ("steering_step",)
ALL_GRADIENT_CASES: tuple[GradientCase, ...] = (*DESIGN_CASES, *STEERING_CASES)

_MODEL_FAMILIES: dict[str, str] = {
    "boltz2": "boltz2",
    "opendde2": "opendde",
    "esmfold2": "esmfold2",
    "esmfold2:fast": "esmfold2",
    "promera": "promera",
    "bioemu2": "bioemu2",
    "protenix2": "protenix2",
    "mol1": "mol1",
}


def resolve_gradient_cases(spec: str | Sequence[str]) -> tuple[GradientCase, ...]:
    """Parse ``all``, ``design``, ``steering``, or comma-separated gradient case names."""
    raw_items = [spec] if isinstance(spec, str) else list(spec)
    tokens = [part.strip().lower() for item in raw_items for part in item.split(",") if part.strip()]
    if not tokens or "all" in tokens:
        return ALL_GRADIENT_CASES
    out: list[GradientCase] = []
    for tok in tokens:
        expanded: tuple[GradientCase, ...]
        if tok == "design":
            expanded = DESIGN_CASES
        elif tok == "steering":
            expanded = STEERING_CASES
        elif tok in ALL_GRADIENT_CASES:
            expanded = (tok,)  # type: ignore[assignment]
        else:
            raise ValueError(
                f"unknown gradient case {tok!r}; expected all, design, steering, or {', '.join(ALL_GRADIENT_CASES)}"
            )
        for case in expanded:
            if case not in out:
                out.append(case)
    return tuple(out)


def _default_msa_mode_for_model(model_name: str, option: MsaModeOption) -> MsaMode:
    if option in ("msa", "seq"):
        return option
    if model_name in ("esmfold2:fast", "bioemu2"):
        return "seq"
    spec = MODEL_SPECS.get(model_name)
    return spec.default_msa_mode if spec is not None else "msa"


def _strip_msa(job: Job) -> Job:
    entries = tuple(
        replace(e, unpaired_msa=None, paired_msa=None) if isinstance(e, Protein) else e for e in job.sequences
    )
    return Job(name=job.name, sequences=entries, bonds=job.bonds)


@dataclass(frozen=True, slots=True)
class _CaseCtx:
    kind: GradientKind
    model: str
    target: str
    case: GradientCase
    msa_mode: MsaMode
    profile: HardwareProfile
    precision: Precision
    kernel: TriangleKernel
    runs: int
    seed: int
    env_info: dict[str, str]

    def record(
        self,
        *,
        tokens: int = 0,
        compile_s: float | None = None,
        warm_runs: Sequence[float] = (),
        peak_mem_mb: float | None = None,
        grad_norm: float | None = None,
        finite: bool | None = None,
        status: Literal["ok", "skipped", "error"] = "ok",
        error: str | None = None,
    ) -> dict[str, Any]:
        runs_list = [round(float(x), 4) for x in warm_runs]
        return {
            "runner": "mufold",
            "kind": self.kind,
            "model": self.model,
            "target": self.target,
            "tokens": tokens,
            "profile": self.profile,
            "case": self.case,
            "config": self.case,
            "msa_mode": self.msa_mode,
            "precision": self.precision,
            "kernel": self.kernel,
            "compile_s": None if compile_s is None else round(float(compile_s), 4),
            "warm_wall_runs_s": runs_list,
            "warm_wall_med_s": round(statistics.median(runs_list), 4) if runs_list else None,
            "warm_wall_min_s": min(runs_list) if runs_list else None,
            "peak_mem_mb": peak_mem_mb,
            "grad_norm": grad_norm,
            "finite": finite,
            "status": status,
            "error": error,
            "seed": self.seed,
            "timestamp": datetime.now(UTC).isoformat(),
            **self.env_info,
        }


@dataclass
class _LoadedGradientModel:
    model_name: str
    model: Any
    _pendings: tuple[Any, ...]

    def close(self) -> None:
        for p in self._pendings:
            if p is not None and hasattr(p, "close"):
                p.close()


def _load_gradient_model(model_name: str, *, precision: Precision) -> _LoadedGradientModel:
    """Load model weights at ``precision`` for design and steering perf benchmarking."""
    if model_name in ("esmfold2", "esmfold2:fast"):
        from mufold.models import esmfold2
        from mufold.models.esmc.loading import load_model as load_esmc
        from mufold.models.esmfold2.catalog import CATALOG, DEFAULT_ESMC
        from mufold.weights import path as weights_path

        token = "esmfold2_fast" if model_name == "esmfold2:fast" else "esmfold2"
        esmc_name = CATALOG[token].esmc if token in CATALOG else DEFAULT_ESMC
        esmc_dtype = jnp.float32 if precision == "fp32" else jnp.bfloat16
        esmc_p = load_esmc(weights_path("esmc", esmc_name), dtype=esmc_dtype, stacked=True)
        p = esmfold2.load_model(token, esmc=esmc_p, precision=precision)
        return _LoadedGradientModel(model_name, p.result(), (p, esmc_p))

    family = _MODEL_FAMILIES.get(model_name)
    if family is None:
        raise ValueError(f"unsupported gradient perf model {model_name!r}")
    mod = importlib.import_module(f"mufold.models.{family}")
    weight_tokens: dict[str, str | None] = {"opendde2": "opendde-v2", "protenix2": "protenix-v2", "mol1": "mol-1-base"}
    extra = {"sampler_precision": precision} if model_name == "bioemu2" else {}
    p = mod.load_model(weight_tokens.get(model_name), precision=precision, **extra)
    return _LoadedGradientModel(model_name, p.result(), (p,))


def _binder_rows(jf: Any, chain_id: str) -> np.ndarray:
    rows = np.flatnonzero(np.asarray(jf.token_chain_id) == chain_id).astype(np.int32)
    if rows.size == 0:
        raise ValueError(f"binder chain {chain_id!r} not found in job features")
    return rows


def _prepare_design_bundle(model_name: str, model: Any, job: Job, spec: DesignPerfTarget, *, seed: int) -> ModelBundle:
    task = DesignTask(
        target_id=spec.name,
        job=job,
        binder_chain_id=spec.binder_chain_id,
        binder_sequence=spec.binder_sequence,
        binder_length=len(spec.binder_sequence),
        is_complex=True,
        init_sequence=make_smooth_simplex_sequence(spec.binder_sequence, seed=seed),
    )
    if model_name == "boltz2":
        from mufold.models import boltz2

        jf = boltz2.features_for_job(job, seed=seed)
        return ModelBundle(model_name, task, model, jf, _binder_rows(jf, spec.binder_chain_id))
    if model_name in ("esmfold2", "esmfold2:fast"):
        from mufold.models import esmfold2
        from mufold.models.esmfold2.design_features import binder_rows_of_chain, build_atom_templates

        jf = esmfold2.features_for_job(_strip_msa(job))
        rows = binder_rows_of_chain(jf, spec.binder_chain_id).astype(np.int32)
        return ModelBundle(model_name, task, model, jf, rows, atom_templates=build_atom_templates())
    if model_name == "opendde2":
        from mufold.models import opendde
        from mufold.models.opendde.design_features import build_atom_templates

        jf = opendde.features_for_job(job, rng=np.random.default_rng(seed))
        return ModelBundle(
            model_name, task, model, jf, _binder_rows(jf, spec.binder_chain_id), atom_templates=build_atom_templates()
        )
    if model_name == "promera":
        from mufold.models import promera
        from mufold.models.promera.design_features import build_atom_templates

        jf = promera.features_for_job(job, rng=np.random.RandomState(seed))
        return ModelBundle(
            model_name, task, model, jf, _binder_rows(jf, spec.binder_chain_id), atom_templates=build_atom_templates()
        )
    if model_name in ("protenix2", "mol1"):
        from mufold.models import mol1, protenix2
        from mufold.models.protenix2.design_features import build_atom_templates

        mod = protenix2 if model_name == "protenix2" else mol1
        jf = mod.features_for_job(job, rng=np.random.default_rng(seed), ref_pos_augment=False)
        templates = build_atom_templates(conformer_namespace=jf.conformer_namespace)
        return ModelBundle(
            model_name, task, model, jf, _binder_rows(jf, spec.binder_chain_id), atom_templates=templates
        )
    if model_name == "bioemu2":
        from mufold.models import bioemu2
        from mufold.models.bioemu2.design_features import binder_rows_of_chain

        jf = bioemu2.features_for_job(job)
        rows = binder_rows_of_chain(jf, spec.binder_chain_id).astype(np.int32)
        return ModelBundle(model_name, task, model, jf, rows)
    raise ValueError(f"unsupported design perf model {model_name!r}")


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _design_value_and_grad(
    adapter: StructureDesignLoss, seq: jax.Array, key: jax.Array, coords: jax.Array | None
) -> tuple[jax.Array, jax.Array]:
    def scalar_loss(s: jax.Array) -> jax.Array:
        with fast_inference(False):
            val, _ = adapter.evaluate_one(s, key=key, coordinates=coords)
        return val

    return jax.value_and_grad(scalar_loss)(seq)


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _sample_frozen_coords(adapter: StructureDesignLoss, seq: jax.Array, key: jax.Array) -> jax.Array:
    feature_key, sample_key, _ = adapter.evaluation.keys(key)
    with fast_inference(False):
        state = adapter.trunk(seq, key=feature_key)
        coords = adapter.sample(state, key=sample_key)
    return jax.lax.stop_gradient(coords)


def _grad_l2_norm(grad: Any) -> tuple[float | None, bool]:
    host_leaves = [np.asarray(leaf, dtype=np.float64) for leaf in jax.tree.leaves(to_jax_arrays(grad))]
    if not host_leaves:
        return None, False
    finite = all(bool(np.all(np.isfinite(arr))) for arr in host_leaves)
    norm_sq = sum(float(np.sum(arr * arr)) for arr in host_leaves)
    norm = math.sqrt(norm_sq) if math.isfinite(norm_sq) else float("nan")
    return (round(norm, 6) if math.isfinite(norm) else None), (finite and math.isfinite(norm))


def _select_design_loss(bundle: ModelBundle, case: GradientCase, caps: Any) -> tuple[OutputLoss | None, str | None]:
    if case == "design_trunk":
        if not caps.distogram:
            return None, "model does not expose distogram output"
        return trunk_output_loss(bundle.task, n_distogram_bins=bundle.distogram_bins), None
    if case == "design_confidence":
        if not (caps.confidence and caps.plddt_token):
            return None, "model does not expose confidence/pLDDT head"
        return confidence_output_loss(
            bundle.task, supports_pae=bool(caps.pae), supports_iptm=bool(caps.pae_logits)
        ), None
    if case == "design_diffusion":
        if not (caps.backbone or caps.coordinates):
            return None, "model does not expose coordinate gradients"
        return diffusion_output_loss(), None
    raise ValueError(f"unexpected design case {case!r}")


def _run_design_case(bundle: ModelBundle, ctx: _CaseCtx, *, tokens: int) -> dict[str, Any]:
    probe_cfg = AdapterConfig(
        precision=ctx.precision, kernel=ctx.kernel, remat=True, recycling_steps=0, matmul_precision=None
    )
    caps = build_design_loss(
        bundle, trunk_output_loss(bundle.task, n_distogram_bins=bundle.distogram_bins), probe_cfg
    ).capabilities.outputs
    loss_obj, skip_reason = _select_design_loss(bundle, ctx.case, caps)
    if loss_obj is None:
        return ctx.record(tokens=tokens, status="skipped", error=skip_reason)

    cfg = AdapterConfig(
        precision=ctx.precision,
        kernel=ctx.kernel,
        remat=True,
        recycling_steps=1,
        stop_recycling_gradient=True,
        coordinate_gradients=(ctx.case == "design_diffusion"),
        sampling_steps=2,
        num_samples=1,
        batch_size=1,
        matmul_precision=None,
    )
    adapter = build_design_loss(bundle, loss_obj, cfg)
    seq = bundle.task.init_sequence
    key = jax.random.key(ctx.seed)

    coords: jax.Array | None = None
    if ctx.case == "design_confidence":
        coords = to_jax_arrays(_sample_frozen_coords(adapter, seq, key))
        sync_device(coords)

    reset_peak_memory()
    sync_device()
    t0 = time.perf_counter()
    val, grad = _design_value_and_grad(adapter, seq, key, coords)
    sync_device((val, grad))
    compile_s = time.perf_counter() - t0

    warm_runs: list[float] = []
    for i in range(ctx.runs):
        step_key = jax.random.fold_in(key, i + 1)
        sync_device()
        t1 = time.perf_counter()
        val, grad = _design_value_and_grad(adapter, seq, step_key, coords)
        sync_device((val, grad))
        warm_runs.append(time.perf_counter() - t1)

    peak_mb = peak_memory_mb()
    val_f = float(np.asarray(to_jax_arrays(val)))
    grad_norm, grad_finite = _grad_l2_norm(grad)
    finite = math.isfinite(val_f) and grad_finite
    return ctx.record(
        tokens=tokens,
        compile_s=compile_s,
        warm_runs=warm_runs,
        peak_mem_mb=peak_mb,
        grad_norm=grad_norm,
        finite=finite,
        status="ok" if finite else "error",
        error=None if finite else "non-finite loss or gradient",
    )


class _CapturedSteeringError(Exception):
    def __init__(self, adapter: SteeringAdapter, initial: TrunkState) -> None:
        super().__init__("captured steering adapter")
        self.adapter = adapter
        self.initial = initial


def _capture_steering_harness(
    model_name: str,
    model: Any,
    job: Job,
    *,
    objective: OutputLoss,
    kernel: TriangleKernel,
    precision: Precision,
    seed: int,
) -> tuple[SteeringAdapter, TrunkState]:
    """Capture the exact model-native ``(SteeringAdapter, initial_state)`` without running diffusion."""
    family = _MODEL_FAMILIES[model_name]
    mod = importlib.import_module(f"mufold.models.{family}")
    inf_mod: Any = importlib.import_module(f"mufold.models.{'protenix2' if family == 'mol1' else family}.inference")
    orig_steer = inf_mod.steer

    def _capture_steer(adapter: SteeringAdapter, initial: TrunkState, *_args: Any, **_kwargs: Any) -> Any:
        raise _CapturedSteeringError(adapter, initial)

    inf_mod.steer = _capture_steer
    try:
        mod.steered_predict(
            model,
            job,
            objective=objective,
            key=seed,
            config=SteeringConfig(steps=1, rounds=1, lookahead=2),
            kernel=kernel,
            precision=precision,
            recycling_steps=0,
        )
    except _CapturedSteeringError as cap:
        return cap.adapter, to_jax_arrays(cap.initial)
    finally:
        inf_mod.steer = orig_steer
    raise RuntimeError(f"{model_name}.steered_predict did not invoke steer()")


def _run_steering_case(model: Any, job: Job, ctx: _CaseCtx) -> dict[str, Any]:
    if ctx.model not in STEERING_MODELS:
        return ctx.record(status="skipped", error="model does not expose trunk SteeringAdapter")

    pairs = STEERING_PAIR_RESTRAINTS.get(ctx.target, ((5, 45), (10, 60)))
    objective = PairContacts(pairs=np.asarray(pairs, dtype=np.int32), cutoff=8.0)
    adapter, initial = _capture_steering_harness(
        ctx.model, model, job, objective=objective, kernel=ctx.kernel, precision=ctx.precision, seed=ctx.seed
    )
    mask = np.asarray(initial.distribution.token_mask, bool)
    tokens = int(mask.sum())
    rows = jnp.asarray(np.flatnonzero(mask))
    opt_pair_mask = jnp.asarray(mask[:, None] & mask[None, :])[..., None]
    anchor = jax.tree.map(jax.lax.stop_gradient, initial.carry)
    z0 = anchor.z.astype(jnp.float32)
    valid_count = opt_pair_mask.sum(dtype=jnp.float32) * z0.shape[-1]
    mean = jnp.where(opt_pair_mask, z0, 0.0).sum() / valid_count
    scale = jnp.sqrt(jnp.where(opt_pair_mask, (z0 - mean) ** 2, 0.0).sum() / valid_count)
    scale = jnp.where(scale > 0, scale, 1.0)

    cfg = DEFAULT_STEERING_CONFIG
    lookahead = cfg.lookahead if isinstance(cfg.lookahead, int) else cfg.lookahead[0]
    weights = _jsd_weights(initial.distribution, cfg.jsd_entropy_weighting, cfg.jsd_interchain_weight)
    reference = (jnp.asarray(initial.distribution.probabilities), weights)
    rloss = _RoundLoss(
        objective, rows, opt_pair_mask, scale, valid_count, reference, cfg.pass1_weight, cfg.jsd_weight, cfg.reg_weight
    )
    key = jax.random.key(ctx.seed)
    offset = _init_params(z0, jnp.asarray(mask), cfg.rank, jax.random.fold_in(key, 0))
    sync_device((anchor, offset, weights))

    def _step_keys(step_idx: int) -> tuple[jax.Array, ...]:
        sk = jax.random.fold_in(key, step_idx + 1)
        return tuple(jax.random.fold_in(sk, i) for i in range(lookahead))

    reset_peak_memory()
    sync_device()
    t0 = time.perf_counter()
    total, task_l, sat, g_norm, grad = _gradient(rloss, adapter, anchor, offset, _step_keys(0))
    sync_device((total, task_l, sat, g_norm, grad))
    compile_s = time.perf_counter() - t0

    warm_runs: list[float] = []
    for i in range(ctx.runs):
        sync_device()
        t1 = time.perf_counter()
        total, task_l, sat, g_norm, grad = _gradient(rloss, adapter, anchor, offset, _step_keys(i + 1))
        sync_device((total, task_l, sat, g_norm, grad))
        warm_runs.append(time.perf_counter() - t1)

    peak_mb = peak_memory_mb()
    total_f = float(np.asarray(to_jax_arrays(total)))
    norm_f = float(np.asarray(to_jax_arrays(g_norm)))
    finite = math.isfinite(total_f) and math.isfinite(norm_f)
    return ctx.record(
        tokens=tokens,
        compile_s=compile_s,
        warm_runs=warm_runs,
        peak_mem_mb=peak_mb,
        grad_norm=round(norm_f, 6) if math.isfinite(norm_f) else None,
        finite=finite,
        status="ok" if finite else "error",
        error=None if finite else "non-finite steering loss or gradient",
    )


def gradient_record_key(rec: dict[str, Any]) -> tuple[str, str, str, str, str]:
    return (
        str(rec.get("kind", "design")).strip().lower(),
        str(rec.get("model", "")).strip().lower(),
        str(rec.get("target", "")).strip().lower(),
        str(rec.get("case", rec.get("config", ""))).strip().lower(),
        str(rec.get("msa_mode", "msa")).strip().lower(),
    )


def _print_gradient_record(rec: dict[str, Any]) -> None:
    status = str(rec.get("status", "ok")).upper()
    if status != "OK":
        print(
            f"  {rec['model']:14s} {rec['case']:18s} {rec['target']:12s}: {status} ({rec.get('error', '')})", flush=True
        )
        return
    mem = f"{rec['peak_mem_mb']:.1f}MiB" if rec.get("peak_mem_mb") is not None else "-"
    print(
        f"  {rec['model']:14s} {rec['case']:18s} {rec['target']:12s} ({rec['tokens']:3d}t): "
        f"compile={rec['compile_s']:.3f}s warm_med={rec['warm_wall_med_s']:.3f}s "
        f"min={rec['warm_wall_min_s']:.3f}s mem={mem} gnorm={rec['grad_norm']}",
        flush=True,
    )


def run_gradient_benchmarks(
    *,
    models: str | Sequence[str] = GRADIENT_MODELS,
    cases: str | Sequence[str] = ALL_GRADIENT_CASES,
    profile: ProfileOption = "auto",
    design_targets: str | Sequence[str] | None = None,
    steering_targets: str | Sequence[str] | None = None,
    precision: Precision = "bf16",
    kernel: TriangleKernel = "highpairformer",
    runs: int | None = None,
    msa_mode: MsaModeOption = "default",
    seed: int = 42,
    cache_dir: Path | str | None = None,
    local_only: bool = False,
    existing_records: list[dict[str, Any]] | None = None,
    on_record: Any = None,
) -> list[dict[str, Any]]:
    """Run warm binder-design and steering gradient benchmarks and return structured records."""
    resolved_profile = resolve_profile(profile)
    prof_defaults = resolve_profile_defaults(resolved_profile)
    resolved_models = resolve_gradient_model_names(models)
    resolved_cases = resolve_gradient_cases(cases)
    d_targets = prof_defaults.design_targets if design_targets is None else resolve_design_target_names(design_targets)
    s_targets = prof_defaults.steering_targets if steering_targets is None else resolve_target_names(steering_targets)
    resolved_runs = prof_defaults.default_runs if runs is None else runs
    if resolved_runs < 1:
        raise ValueError(f"runs must be >= 1, got {resolved_runs}")

    env_info = runtime_info(profile=resolved_profile)
    records = list(existing_records) if existing_records is not None else []
    completed = {gradient_record_key(r) for r in records if r.get("kind") in {"design", "steering"}}
    design_cases = tuple(c for c in resolved_cases if c in DESIGN_CASES)
    run_steering = "steering_step" in resolved_cases

    def _emit(rec: dict[str, Any]) -> None:
        records.append(rec)
        completed.add(gradient_record_key(rec))
        if on_record is not None:
            on_record(records)
        _print_gradient_record(rec)
        clear_device_cache()

    for model_name in resolved_models:
        mode = _default_msa_mode_for_model(model_name, msa_mode)
        pending_design = [
            (t, c) for t in d_targets for c in design_cases if ("design", model_name, t, c, mode) not in completed
        ]
        pending_steering = [
            t
            for t in (s_targets if run_steering else ())
            if ("steering", model_name, t, "steering_step", mode) not in completed
        ]
        if not pending_design and not pending_steering:
            print(f"=== Skipping {model_name} gradients: all cases done ===", flush=True)
            continue

        print(
            f"=== Loading {model_name} for gradients (profile={resolved_profile}, precision={precision}, "
            f"kernel={kernel}, hpf={env_info['hpf_backend']}, device={env_info['device']}) ===",
            flush=True,
        )
        loaded = _load_gradient_model(model_name, precision=precision)
        try:
            bundle_cache: dict[str, tuple[ModelBundle, int]] = {}
            for tname, case in pending_design:
                ctx = _CaseCtx(
                    "design",
                    model_name,
                    tname,
                    case,
                    mode,
                    resolved_profile,
                    precision,
                    kernel,
                    resolved_runs,
                    seed,
                    env_info,
                )
                try:
                    if tname not in bundle_cache:
                        djob, dspec = build_design_job(tname, msa_mode=mode, cache_dir=cache_dir, local_only=local_only)
                        bundle = _prepare_design_bundle(model_name, loaded.model, djob, dspec, seed=seed)
                        bundle_cache[tname] = (
                            bundle,
                            int(getattr(bundle.job_features, "n_token", dspec.expected_tokens)),
                        )
                    bundle, n_tok = bundle_cache[tname]
                    rec = _run_design_case(bundle, ctx, tokens=n_tok)
                except Exception as exc:
                    rec = ctx.record(status="error", error=f"{type(exc).__name__}: {exc}")
                _emit(rec)

            include_paired = model_name in {"boltz2", "opendde2", "promera", "protenix2", "mol1"}
            for tname in pending_steering:
                ctx = _CaseCtx(
                    "steering",
                    model_name,
                    tname,
                    "steering_step",
                    mode,
                    resolved_profile,
                    precision,
                    kernel,
                    resolved_runs,
                    seed,
                    env_info,
                )
                try:
                    sjob = build_job(
                        tname, msa_mode=mode, include_paired=include_paired, cache_dir=cache_dir, local_only=local_only
                    )
                    rec = _run_steering_case(loaded.model, sjob, ctx)
                except Exception as exc:
                    rec = ctx.record(status="error", error=f"{type(exc).__name__}: {exc}")
                _emit(rec)
        finally:
            loaded.close()
            del loaded
            clear_device_cache()

    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run warm binder-design and steering gradient performance benchmarks.")
    parser.add_argument("--models", type=str, default=",".join(GRADIENT_MODELS), help="Model list or 'all'.")
    parser.add_argument(
        "--cases",
        type=str,
        default="all",
        help="Cases: all, design, steering, design_trunk, design_confidence, design_diffusion, steering_step.",
    )
    parser.add_argument("--profile", choices=("auto", "apple", "gpu"), default="auto", help="Hardware size profile.")
    parser.add_argument("--design-targets", type=str, default=None, help="Override design target(s).")
    parser.add_argument("--steering-targets", type=str, default=None, help="Override steering target(s).")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="bf16", help="Compute precision.")
    parser.add_argument("--kernel", choices=("auto", "xla", "highpairformer"), default="highpairformer")
    parser.add_argument("--runs", type=int, default=None, help="Warm timed steps per case.")
    parser.add_argument("--msa-mode", choices=("default", "msa", "seq"), default="default")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Skip cases already present in --out.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Frozen perf MSA cache directory.")
    parser.add_argument("--local-only", action="store_true", help="Disallow MSA downloads.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    parser.add_argument("--report-out", type=Path, default=None, help="Optional Markdown report path.")
    parser.add_argument("--baseline", type=Path, default=None, help="Optional prior mufold perf JSON baseline.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from benchmarks.perf.run import build_payload, load_existing_records, save_perf_json

    args = build_parser().parse_args(argv)
    resolved_profile = resolve_profile(args.profile)
    resolved_runs = resolve_profile_defaults(resolved_profile).default_runs if args.runs is None else args.runs
    env_info = runtime_info(profile=resolved_profile)
    timestamp = datetime.now(UTC).isoformat()
    existing = load_existing_records(args.out) if args.resume else []

    def _persist(recs: list[dict[str, Any]]) -> dict[str, Any]:
        payload = build_payload(
            recs,
            env_info=env_info,
            precision=args.precision,
            kernel=args.kernel,
            warmup=1,
            runs=resolved_runs,
            seed=args.seed,
            timestamp=timestamp,
        )
        save_perf_json(args.out, payload)
        return payload

    records = run_gradient_benchmarks(
        models=args.models,
        cases=args.cases,
        profile=resolved_profile,
        design_targets=args.design_targets,
        steering_targets=args.steering_targets,
        precision=args.precision,
        kernel=args.kernel,
        runs=resolved_runs,
        msa_mode=args.msa_mode,
        seed=args.seed,
        cache_dir=args.cache_dir,
        local_only=args.local_only,
        existing_records=existing,
        on_record=_persist,
    )
    payload = _persist(records)
    print(f"Wrote {args.out} ({len(payload['records'])} records)", flush=True)

    if args.report_out is not None:
        cand_ds = load_perf_payload(payload, path=args.out)
        base_ds = load_perf_file(args.baseline) if args.baseline is not None and args.baseline.is_file() else None
        report = render_report(cand_ds, base_ds)
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(report.markdown, encoding="utf-8")
        print(f"Wrote {args.report_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
