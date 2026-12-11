"""Warm inference + gradient performance benchmark runner for ``mufold`` -> JSON (+ Markdown)."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import statistics
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from benchmarks.perf._accel import (
    ProfileOption,
    clear_device_cache,
    peak_memory_mb,
    reset_peak_memory,
    resolve_profile,
    runtime_info,
    sync_device,
)
from benchmarks.perf.report import ColabfoldPrecision, load_perf_file, load_perf_payload, render_report
from benchmarks.perf.targets import (
    ALL_MODELS,
    DEFAULT_BASELINE_PATH,
    GRADIENT_MODELS,
    MODEL_SPECS,
    MsaMode,
    MsaModeOption,
    RunConfig,
    build_job,
    resolve_model_names,
    resolve_msa_modes,
    resolve_profile_defaults,
    resolve_target_names,
    select_configs,
)
from mufold.cli.models import resolve_model, start_load
from mufold.job import Job
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision

SCHEMA_VERSION = 1

type SuiteOption = Literal["inference", "gradients", "all"]


@contextmanager
def _stage_timers(inf_mod: Any, bucket: dict[str, float]) -> Generator[None]:
    """Time inference stages without enabling ``mufold.progress`` callbacks that break CUDA graphs."""
    orig_run_stage = inf_mod.run_stage
    orig_run_conf = inf_mod.run_confidence_samples

    def timed_run_stage(stage: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        sync_device()
        t0 = time.perf_counter()
        out = orig_run_stage(stage, fn, *args, **kwargs)
        sync_device(out)
        bucket[stage] = bucket.get(stage, 0.0) + (time.perf_counter() - t0)
        return out

    def timed_run_conf(*args: Any, **kwargs: Any) -> Any:
        sync_device()
        t0 = time.perf_counter()
        out = orig_run_conf(*args, **kwargs)
        sync_device(out)
        bucket["confidence"] = bucket.get("confidence", 0.0) + (time.perf_counter() - t0)
        return out

    inf_mod.run_stage = timed_run_stage
    inf_mod.run_confidence_samples = timed_run_conf
    try:
        yield
    finally:
        inf_mod.run_stage = orig_run_stage
        inf_mod.run_confidence_samples = orig_run_conf


def _opt_round(value: Any, digits: int) -> float | None:
    if value is None:
        return None
    f = float(value)
    if math.isnan(f):
        return None
    return round(f, digits)


def extract_metrics(pred: Any) -> tuple[float | None, float | None, float | None]:
    """Extract best-sample ``(ptm, iptm, plddt_0_100)`` sanity accuracy metrics."""
    samples = list(pred.samples())
    if not samples:
        return None, None, None
    best = samples[int(pred.best)]
    ptm = _opt_round(best.ptm, 4)
    iptm = _opt_round(best.iptm, 4)
    plddt: float | None = None
    if best.plddt_atom is not None and len(best.plddt_atom) > 0:
        val = float(np.mean(best.plddt_atom))
        if not math.isnan(val):
            plddt = round(val * 100.0 if val <= 1.0 else val, 2)
    elif best.plddt_token is not None and len(best.plddt_token) > 0:
        val = float(np.mean(best.plddt_token))
        if not math.isnan(val):
            plddt = round(val * 100.0 if val <= 1.0 else val, 2)
    return ptm, iptm, plddt


def _record_key(rec: dict[str, Any]) -> tuple[str, str, str, str, str]:
    kind = str(rec.get("kind", "inference")).strip().lower()
    cfg = str(rec.get("case", rec.get("config", ""))).strip()
    return (
        kind,
        str(rec.get("model", "")).strip().lower(),
        str(rec.get("target", "")).strip().lower(),
        cfg,
        str(rec.get("msa_mode", "msa")).strip().lower(),
    )


def load_existing_records(path: Path) -> list[dict[str, Any]]:
    """Read previously persisted ``mufold`` perf records for ``--resume``."""
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("records", [])
    elif isinstance(raw, list):
        items = raw
    else:
        return []
    return [dict(item) for item in items if isinstance(item, dict)]


def build_payload(
    records: Sequence[dict[str, Any]],
    *,
    env_info: dict[str, str],
    precision: Precision,
    kernel: TriangleKernel,
    warmup: int,
    runs: int,
    seed: int,
    timestamp: str,
) -> dict[str, Any]:
    """Assemble the top-level structured JSON payload."""
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "runner": "mufold",
        "timestamp": timestamp,
        "device": env_info["device"],
        "backend": env_info["backend"],
        "hpf_backend": env_info["hpf_backend"],
        "git_sha": env_info["git_sha"],
        "precision": precision,
        "kernel": kernel,
        "warmup": warmup,
        "runs": runs,
        "seed": seed,
        "records": list(records),
    }
    if "profile" in env_info:
        payload["profile"] = env_info["profile"]
    return payload


def save_perf_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write the structured perf JSON payload."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _featurize(family: str, job: Job, *, seed: int) -> tuple[Any, float, int, int]:
    from mufold.models import boltz2, esmfold2, opendde

    t0 = time.perf_counter()
    if family == "boltz2":
        jf: Any = boltz2.features_for_job(job, seed=seed)
    elif family == "opendde":
        jf = opendde.features_for_job(job, rng=np.random.default_rng(seed))
    elif family == "esmfold2":
        jf = esmfold2.features_for_job(job)
    else:
        raise ValueError(f"unsupported model family {family!r}")
    feat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    n_tok = int(getattr(jf, "n_token", len(getattr(jf, "token_mask", ()))))
    n_atom = int(getattr(jf, "n_atom", len(getattr(jf, "atom_mask", ()))))
    return jf, feat_ms, n_tok, n_atom


def _inference_module(family: str) -> Any:
    if family not in {"boltz2", "opendde", "esmfold2"}:
        raise ValueError(f"unsupported model family {family!r}")
    return importlib.import_module(f"mufold.models.{family}.inference")


def _run_timed_pass(
    family: str,
    model_obj: Any,
    esmc_obj: Any,
    jf: Any,
    cfg: RunConfig,
    *,
    stage_bucket: dict[str, float],
    seed: int,
    kernel: TriangleKernel,
    precision: Precision,
) -> tuple[Any, float, dict[str, float]]:
    mod = importlib.import_module(f"mufold.models.{family}")
    stage_bucket.clear()
    sync_device()
    t0 = time.perf_counter()
    extra: dict[str, Any] = {}
    if family == "esmfold2":
        extra["lm_hidden_states"] = mod.embed(esmc_obj, jf, precision=precision)
    pred = mod.predict(
        model_obj,
        jf,
        key=seed,
        kernel=kernel,
        precision=precision,
        recycling_steps=cfg.recycles,
        sampling_steps=cfg.steps,
        num_samples=cfg.samples,
        **extra,
    )
    sync_device(pred)
    return pred, time.perf_counter() - t0, dict(stage_bucket)


def run_benchmark(
    *,
    suite: SuiteOption = "inference",
    profile: ProfileOption = "auto",
    models: str | Sequence[str] = ALL_MODELS,
    targets: str | Sequence[str] | None = None,
    gradient_models: str | Sequence[str] | None = None,
    gradient_cases: str | Sequence[str] = "all",
    design_targets: str | Sequence[str] | None = None,
    steering_targets: str | Sequence[str] | None = None,
    precision: Precision = "bf16",
    kernel: TriangleKernel = "highpairformer",
    warmup: int = 1,
    runs: int | None = None,
    include_5n: bool | None = None,
    msa_mode: MsaModeOption = "default",
    seed: int = 42,
    out_path: Path,
    resume: bool = False,
    cache_dir: Path | str | None = None,
    local_only: bool = False,
) -> dict[str, Any]:
    """Execute warm ``mufold`` inference and/or gradient benchmarks and persist structured JSON."""
    resolved_profile = resolve_profile(profile)
    prof_defaults = resolve_profile_defaults(resolved_profile)
    resolved_runs = prof_defaults.default_runs if runs is None else runs
    resolved_include_5n = prof_defaults.inference_include_5n if include_5n is None else include_5n
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if resolved_runs < 1:
        raise ValueError(f"runs must be >= 1, got {resolved_runs}")

    env_info = runtime_info(profile=resolved_profile)
    run_timestamp = datetime.now(UTC).isoformat()

    records: list[dict[str, Any]] = load_existing_records(out_path) if resume else []
    completed = {_record_key(rec) for rec in records}

    def _persist(recs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        nonlocal records
        if recs is not None:
            records = recs
        payload = build_payload(
            records,
            env_info=env_info,
            precision=precision,
            kernel=kernel,
            warmup=warmup,
            runs=resolved_runs,
            seed=seed,
            timestamp=run_timestamp,
        )
        save_perf_json(out_path, payload)
        return payload

    if suite in {"inference", "all"}:
        resolved_models = resolve_model_names(models)
        resolved_targets = prof_defaults.inference_targets if targets is None else resolve_target_names(targets)
        job_cache: dict[tuple[str, MsaMode, bool], Job] = {}

        def _get_job(tname: str, mode: MsaMode, include_paired: bool) -> Job:
            cache_key = (tname, mode, include_paired)
            if cache_key not in job_cache:
                job_cache[cache_key] = build_job(
                    tname,
                    msa_mode=mode,
                    include_paired=include_paired,
                    cache_dir=cache_dir,
                    local_only=local_only,
                )
            return job_cache[cache_key]

        for model_name in resolved_models:
            bench_spec = MODEL_SPECS[model_name]
            configs = select_configs(bench_spec, include_5n=resolved_include_5n)
            modes = resolve_msa_modes(bench_spec, msa_mode)

            pending_cases = [
                (cfg, mode, tname)
                for mode in modes
                for cfg in configs
                for tname in resolved_targets
                if ("inference", model_name, tname, cfg.name, mode) not in completed
            ]
            if not pending_cases:
                print(
                    f"=== Skipping {model_name}: all {len(configs) * len(modes) * len(resolved_targets)} cases done ==="
                )
                continue

            spec = resolve_model(model_name)
            print(
                f"=== Loading {model_name} (profile={resolved_profile}, precision={precision}, kernel={kernel}, "
                f"hpf={env_info['hpf_backend']}, device={env_info['device']}) ===",
                flush=True,
            )
            t_load0 = time.perf_counter()
            loaded = start_load(spec, precision=precision)
            model_obj = loaded.pending.result()
            esmc_obj = loaded.aux_pendings[0].result() if loaded.aux_pendings else None
            sync_device()
            load_s = round(time.perf_counter() - t_load0, 3)

            inf_mod = _inference_module(spec.family)
            feats_cache: dict[tuple[str, MsaMode], tuple[Any, float, int, int]] = {}
            try:
                for cfg, mode, tname in pending_cases:
                    fkey = (tname, mode)
                    if fkey not in feats_cache:
                        feats_cache[fkey] = _featurize(
                            spec.family,
                            _get_job(tname, mode, bench_spec.uses_paired_msa),
                            seed=seed,
                        )
                    jf, feat_ms, n_tok, n_atom = feats_cache[fkey]

                    stage_bucket: dict[str, float] = {}
                    pass_kwargs: dict[str, Any] = {
                        "stage_bucket": stage_bucket,
                        "seed": seed,
                        "kernel": kernel,
                        "precision": precision,
                    }
                    reset_peak_memory()
                    with _stage_timers(inf_mod, stage_bucket):
                        warmup_wall_s: float | None = None
                        for _ in range(warmup):
                            _, w_s, _ = _run_timed_pass(spec.family, model_obj, esmc_obj, jf, cfg, **pass_kwargs)
                            warmup_wall_s = round(w_s, 4)

                        wall_runs: list[float] = []
                        lm_runs: list[float] = []
                        trunk_runs: list[float] = []
                        diff_runs: list[float] = []
                        conf_runs: list[float] = []
                        last_pred: Any = None
                        for _ in range(resolved_runs):
                            last_pred, w_s, st = _run_timed_pass(
                                spec.family, model_obj, esmc_obj, jf, cfg, **pass_kwargs
                            )
                            wall_runs.append(round(w_s, 4))
                            lm_runs.append(round(st.get("esmc", 0.0), 4))
                            trunk_runs.append(round(st.get("trunk", 0.0), 4))
                            diff_runs.append(round(st.get("diffusion", 0.0), 4))
                            conf_runs.append(round(st.get("confidence", 0.0), 4))

                    peak_mb = peak_memory_mb()
                    ptm, iptm, plddt = extract_metrics(last_pred)
                    rec: dict[str, Any] = {
                        "runner": "mufold",
                        "kind": "inference",
                        "model": model_name,
                        "target": tname,
                        "config": cfg.name,
                        "msa_mode": mode,
                        "recycles": cfg.recycles,
                        "steps": cfg.steps,
                        "samples": cfg.samples,
                        "precision": precision,
                        "kernel": kernel,
                        "seed": seed,
                        "timestamp": datetime.now(UTC).isoformat(),
                        **env_info,
                        "tokens": n_tok,
                        "atoms": n_atom,
                        "load_s": load_s,
                        "feat_ms": feat_ms,
                        "warmup_wall_s": warmup_wall_s,
                        "warm_wall_runs_s": wall_runs,
                        "warm_wall_min_s": min(wall_runs),
                        "warm_wall_med_s": round(statistics.median(wall_runs), 4),
                        "lm_med_s": round(statistics.median(lm_runs), 4) if spec.family == "esmfold2" else None,
                        "trunk_med_s": round(statistics.median(trunk_runs), 4),
                        "diff_med_s": round(statistics.median(diff_runs), 4),
                        "conf_med_s": round(statistics.median(conf_runs), 4),
                        "peak_mem_mb": peak_mb,
                        "ptm": ptm,
                        "iptm": iptm,
                        "plddt": plddt,
                    }
                    records.append(rec)
                    completed.add(_record_key(rec))
                    _persist()
                    mem_s = f"{peak_mb:.0f}MiB" if peak_mb is not None else "-"
                    print(
                        f"  {model_name:14s} {cfg.name:20s} ({mode:3s}) {tname:8s}: "
                        f"med={rec['warm_wall_med_s']:.3f}s (min={rec['warm_wall_min_s']:.3f}s) | "
                        f"trunk={rec['trunk_med_s']:.3f}s diff={rec['diff_med_s']:.3f}s "
                        f"conf={rec['conf_med_s']:.3f}s | "
                        f"mem={mem_s} pTM={ptm} pLDDT={plddt}",
                        flush=True,
                    )
            finally:
                loaded.close()
                del model_obj, esmc_obj, loaded
                clear_device_cache()

    if suite in {"gradients", "all"}:
        from benchmarks.perf.gradients import run_gradient_benchmarks

        grad_models = (
            gradient_models if gradient_models is not None else (GRADIENT_MODELS if suite == "gradients" else models)
        )
        records = run_gradient_benchmarks(
            models=grad_models,
            cases=gradient_cases,
            profile=resolved_profile,
            design_targets=design_targets,
            steering_targets=steering_targets,
            precision=precision,
            kernel=kernel,
            runs=resolved_runs,
            msa_mode="default" if msa_mode == "both" else msa_mode,
            seed=seed,
            cache_dir=cache_dir,
            local_only=local_only,
            existing_records=records,
            on_record=_persist,
        )

    return _persist()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run warm mufold inference and/or gradient performance benchmarks.")
    parser.add_argument(
        "--suite",
        choices=("inference", "gradients", "all"),
        default="inference",
        help="Benchmark suite to run: inference, gradients (design+steering), or all (default: inference).",
    )
    parser.add_argument(
        "--profile",
        choices=("auto", "apple", "gpu"),
        default="auto",
        help="Hardware size profile (default: auto -> apple on macOS ARM64/MLX, gpu on Linux/CUDA).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(ALL_MODELS),
        help=f"Comma-separated model list or 'all' (default: {','.join(ALL_MODELS)}).",
    )
    parser.add_argument(
        "--targets",
        type=str,
        default=None,
        help="Comma-separated inference target list or 'all' (default: profile default).",
    )
    parser.add_argument(
        "--gradient-models",
        type=str,
        default=None,
        help=f"Override models for gradients suite (default: --models or {','.join(GRADIENT_MODELS)}).",
    )
    parser.add_argument(
        "--gradient-cases",
        type=str,
        default="all",
        help="Gradient cases: all, design, steering, design_trunk, design_confidence, design_diffusion, steering_step.",
    )
    parser.add_argument(
        "--design-targets",
        type=str,
        default=None,
        help="Override design gradient targets (default: ubq76_b12 on apple, tryp227_b12 on gpu).",
    )
    parser.add_argument(
        "--steering-targets",
        type=str,
        default=None,
        help="Override steering gradient targets (default: ubq76 on apple, tryp227,hb746 on gpu).",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16", "bf16"),
        default="bf16",
        help="Compute precision (default: bf16).",
    )
    parser.add_argument(
        "--kernel",
        choices=("auto", "xla", "highpairformer"),
        default="highpairformer",
        help="Triangle kernel backend (default: highpairformer).",
    )
    parser.add_argument("--warmup", type=int, default=1, help="Warmup iterations per inference case (default: 1).")
    parser.add_argument(
        "--runs", type=int, default=None, help="Timed warm iterations per case (default: profile default)."
    )
    parser.add_argument(
        "--include-5n",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Include 5-sample configs for esmfold2/esmfold2:fast (default: off on apple, on on gpu).",
    )
    parser.add_argument(
        "--msa-mode",
        choices=("default", "msa", "seq", "both"),
        default="default",
        help="MSA mode selection (default: per-model default).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--resume", action="store_true", help="Skip cases already present in --out.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Frozen perf MSA cache directory (defaults to MUFOLD_PERF_CACHE or ~/.cache/mufold/perf/v1).",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Require frozen MSAs to already exist locally in --cache-dir (disable HTTP/R2 download).",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    parser.add_argument("--report-out", type=Path, default=None, help="Optional Markdown report output path.")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE_PATH,
        help=f"Baseline JSON for --report-out (default: {DEFAULT_BASELINE_PATH.name}).",
    )
    parser.add_argument(
        "--colabfold-precision",
        choices=("default", "bf16"),
        default="default",
        help="ColabFold precision arm when generating --report-out (default: default).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = run_benchmark(
        suite=args.suite,
        profile=args.profile,
        models=args.models,
        targets=args.targets,
        gradient_models=args.gradient_models,
        gradient_cases=args.gradient_cases,
        design_targets=args.design_targets,
        steering_targets=args.steering_targets,
        precision=args.precision,
        kernel=args.kernel,
        warmup=args.warmup,
        runs=args.runs,
        include_5n=args.include_5n,
        msa_mode=args.msa_mode,
        seed=args.seed,
        out_path=args.out,
        resume=args.resume,
        cache_dir=args.cache_dir,
        local_only=args.local_only,
    )
    print(f"Wrote {args.out} ({len(payload['records'])} records)", flush=True)

    if args.report_out is not None:
        cand_ds = load_perf_payload(payload, path=args.out)
        base_ds = load_perf_file(args.baseline) if args.baseline is not None and args.baseline.is_file() else None
        cf_prec: ColabfoldPrecision = args.colabfold_precision
        report = render_report(cand_ds, base_ds, colabfold_precision=cf_prec)
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(report.markdown, encoding="utf-8")
        print(f"Wrote {args.report_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
