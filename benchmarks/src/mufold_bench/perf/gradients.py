"""Warm binder-design gradient performance benchmarks for ``mufold``."""

from __future__ import annotations

import argparse
import math
import statistics
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import jax
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.design.evaluation import StructureDesignLoss
from mufold.design.optimizers import COMPILER_OPTIONS
from mufold.job import Protein
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision
from mufold_bench._common import resolve_csv
from mufold_bench._store import PERF_GRADIENTS_TABLE, read_table, upsert_parquet
from mufold_bench.gradients import _adapters, checks
from mufold_bench.perf import _accel, targets
from mufold_bench.perf.report import write_report
from mufold_bench.perf.run import _record_key

type GradientCase = Literal["design_trunk", "design_confidence", "design_diffusion"]
ALL_GRADIENT_CASES: tuple[GradientCase, ...] = ("design_trunk", "design_confidence", "design_diffusion")


def resolve_gradient_cases(spec: str | Sequence[str]) -> tuple[GradientCase, ...]:
    return resolve_csv(
        spec, ALL_GRADIENT_CASES, ALL_GRADIENT_CASES, "gradient case", aliases={"design": ALL_GRADIENT_CASES}
    )  # type: ignore[return-value]


def _default_msa_mode(model_name: str, option: targets.MsaModeOption) -> targets.MsaMode:
    if option in ("msa", "seq"):
        return option
    if model_name in ("esmfold2:fast", "bioemu2"):
        return "seq"
    spec = targets.MODEL_SPECS.get(model_name)
    return spec.default_msa_mode if spec is not None else "msa"


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _design_value_and_grad(
    adapter: StructureDesignLoss, seq: jax.Array, key: jax.Array, coords: jax.Array | None
) -> tuple[jax.Array, jax.Array]:
    def scalar_loss(s: jax.Array) -> jax.Array:
        with hpf_jax.allow_fp8(False):
            return adapter.evaluate_one(s, key=key, coordinates=coords)[0]

    return jax.value_and_grad(scalar_loss)(seq)


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _sample_frozen_coords(adapter: StructureDesignLoss, seq: jax.Array, key: jax.Array) -> jax.Array:
    with hpf_jax.allow_fp8(False):
        return _adapters.frozen_coordinates(adapter, seq, key=key)


def _make_record(base: dict[str, Any], *, warm_runs: Sequence[float] = (), **extra: Any) -> dict[str, Any]:
    runs = [round(float(x), 4) for x in warm_runs]
    cs = extra.pop("compile_s", None)
    return {
        **base,
        "tokens": 0,
        "compile_s": None if cs is None else round(float(cs), 4),
        "warm_wall_runs_s": runs,
        "warm_wall_med_s": round(statistics.median(runs), 4) if runs else None,
        "warm_wall_min_s": min(runs) if runs else None,
        "peak_mem_mb": None,
        "grad_norm": None,
        "finite": None,
        "status": "ok",
        "error": None,
        **extra,
        "timestamp": datetime.now(UTC).isoformat(),
    }


def _run_design_case(bundle: _adapters.ModelBundle, base: dict[str, Any], *, runs: int, tokens: int) -> dict[str, Any]:
    case = base["case"]
    if case not in ALL_GRADIENT_CASES:
        raise ValueError(f"unexpected design case {case!r}")
    probe = _adapters.AdapterConfig(
        precision=base["precision"], kernel=base["kernel"], remat=True, recycling_steps=0, matmul_precision=None
    )
    loss_obj, skip_reason = _adapters.resolve_path_loss(bundle, case.removeprefix("design_"), probe_config=probe)
    if loss_obj is None:
        return _make_record(base, tokens=tokens, status="skipped", error=skip_reason)

    cfg = _adapters.AdapterConfig(
        precision=base["precision"],
        kernel=base["kernel"],
        remat=True,
        recycling_steps=1,
        stop_recycling_gradient=True,
        coordinate_gradients=(case == "design_diffusion"),
        sampling_steps=2,
        num_samples=1,
        batch_size=1,
        matmul_precision=None,
    )
    adapter = _adapters.build_design_loss(bundle, loss_obj, cfg)
    seq, key = bundle.task.init_sequence, jax.random.key(base["seed"])
    with hpf_jax.allow_fp8(False):
        coords = hpf_jax.to_jax(_sample_frozen_coords(adapter, seq, key)) if case == "design_confidence" else None
        if coords is not None:
            _accel.sync_device(coords)

        _accel.reset_peak_memory()
        _accel.sync_device()
        t0 = time.perf_counter()
        val, grad = _design_value_and_grad(adapter, seq, key, coords)
        _accel.sync_device((val, grad))
        compile_s, warm_runs = time.perf_counter() - t0, []
        for i in range(runs):
            _accel.sync_device()
            t1 = time.perf_counter()
            val, grad = _design_value_and_grad(adapter, seq, jax.random.fold_in(key, i + 1), coords)
            _accel.sync_device((val, grad))
            warm_runs.append(time.perf_counter() - t1)

    g_arr = hpf_jax.to_jax(grad)
    gm = checks.gradient_metrics(g_arr, g_arr)
    grad_norm = None if gm["cand_norm"] is None else round(gm["cand_norm"], 6)
    finite = math.isfinite(float(np.asarray(hpf_jax.to_jax(val)))) and bool(gm["finite"])
    return _make_record(
        base,
        tokens=tokens,
        compile_s=compile_s,
        warm_runs=warm_runs,
        peak_mem_mb=_accel.peak_memory_mb(),
        grad_norm=grad_norm,
        finite=finite,
        status="ok" if finite else "error",
        error=None if finite else "non-finite loss or gradient",
    )


def run_gradient_benchmarks(
    *,
    models: str | Sequence[str] = targets.GRADIENT_MODELS,
    cases: str | Sequence[str] = ALL_GRADIENT_CASES,
    profile: _accel.ProfileOption = "auto",
    design_targets: str | Sequence[str] | None = None,
    precision: Precision = "bf16",
    kernel: TriangleKernel = "highpairformer",
    runs: int | None = None,
    msa_mode: targets.MsaModeOption = "default",
    seed: int = 42,
    cache_dir: Path | str | None = None,
    local_only: bool = False,
    existing_records: list[dict[str, Any]] | None = None,
    on_record: Any = None,
) -> list[dict[str, Any]]:
    resolved_profile = _accel.resolve_profile(profile)
    prof = targets.PROFILES[resolved_profile]
    res_cases = resolve_gradient_cases(cases)
    d_targets = (
        prof.design_targets
        if design_targets is None
        else targets.resolve_csv(design_targets, targets.ALL_DESIGN_TARGETS, targets.ALL_DESIGN_TARGETS, "design")
    )
    n_runs = prof.default_runs if runs is None else runs
    if n_runs < 1:
        raise ValueError(f"runs must be >= 1, got {n_runs}")

    env_info = _accel.runtime_info(profile=resolved_profile)
    records = list(existing_records) if existing_records is not None else []
    completed = {_record_key(r) for r in records if r.get("kind") == "design"}
    res_models = targets.resolve_csv(models, targets.ALL_GRADIENT_MODELS, targets.GRADIENT_MODELS, "gradient model")

    for model_name in res_models:
        mode = _default_msa_mode(model_name, msa_mode)
        pending = [(t, c) for t in d_targets for c in res_cases if ("design", model_name, t, c, mode) not in completed]
        if not pending:
            print(f"=== Skipping {model_name} gradients: all cases done ===", flush=True)
            continue
        print(
            f"=== Loading {model_name} for gradients (profile={resolved_profile}, precision={precision}, "
            f"kernel={kernel}, hpf={env_info['hpf_backend']}, device={env_info['device']}) ===",
            flush=True,
        )
        try:
            with _adapters.open_design_model(model_name, precision=precision) as model:
                bcache: dict[str, tuple[_adapters.ModelBundle, int]] = {}
                for tname, case in pending:
                    base = {
                        "runner": "mufold",
                        "kind": "design",
                        "model": model_name,
                        "target": tname,
                        "case": case,
                        "config": case,
                        "msa_mode": mode,
                        "profile": resolved_profile,
                        "precision": precision,
                        "kernel": kernel,
                        "seed": seed,
                        **env_info,
                    }
                    try:
                        if tname not in bcache:
                            djob = targets.build_design_job(
                                tname, msa_mode=mode, cache_dir=cache_dir, local_only=local_only
                            )
                            binder = targets.DEFAULT_BINDER_SEQ_12
                            task = _adapters.DesignTask(
                                tname,
                                djob,
                                "B",
                                binder,
                                len(binder),
                                True,
                                _adapters.make_smooth_simplex_sequence(binder, seed=seed),
                            )
                            bundle = _adapters.prepare_model_bundle(model_name, model, task, seed=seed)
                            toks = sum(len(c.sequence) for c in djob.components if isinstance(c, Protein))
                            bcache[tname] = (bundle, int(getattr(bundle.job_features, "n_token", toks)))
                        rec = _run_design_case(bcache[tname][0], base, runs=n_runs, tokens=bcache[tname][1])
                    except Exception as exc:
                        rec = _make_record(base, status="error", error=f"{type(exc).__name__}: {exc}")
                    records.append(rec)
                    completed.add(_record_key(rec))
                    if on_record is not None:
                        on_record(records)
                    if str(rec["status"]).upper() != "OK":
                        print(
                            f"  {rec['model']:14s} {rec['case']:18s} {rec['target']:12s}: "
                            f"{rec['status'].upper()} ({rec.get('error', '')})",
                            flush=True,
                        )
                    else:
                        mem = f"{rec['peak_mem_mb']:.1f}MiB" if rec.get("peak_mem_mb") is not None else "-"
                        print(
                            f"  {rec['model']:14s} {rec['case']:18s} {rec['target']:12s} ({rec['tokens']:3d}t): "
                            f"compile={rec['compile_s']:.3f}s warm_med={rec['warm_wall_med_s']:.3f}s "
                            f"min={rec['warm_wall_min_s']:.3f}s mem={mem} gnorm={rec['grad_norm']}",
                            flush=True,
                        )
                    _accel.clear_device_cache()
        finally:
            _accel.clear_device_cache()
    return records


def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(description="Run warm binder-design gradient performance benchmarks.")
    p.add_argument("--models", type=str, default=",".join(targets.GRADIENT_MODELS))
    p.add_argument("--cases", type=str, default="all")
    p.add_argument("--profile", choices=("auto", "apple", "gpu"), default="auto")
    p.add_argument("--design-targets", type=str, default=None)
    p.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    p.add_argument("--kernel", choices=("auto", "xla", "highpairformer"), default="highpairformer")
    p.add_argument("--runs", type=int, default=None)
    p.add_argument("--msa-mode", choices=("default", "msa", "seq"), default="default")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--local-only", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report-out", type=Path, default=None)
    p.add_argument("--baseline", type=str, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    resolved_profile = _accel.resolve_profile(args.profile)
    env_info = _accel.runtime_info(profile=resolved_profile)
    existing: list[dict[str, Any]] = []
    if args.resume and args.out.is_file():
        existing = [{**r, "kind": "design"} for r in read_table(args.out, table=PERF_GRADIENTS_TABLE).to_dicts()]
    elif not args.resume and args.out.is_file():
        args.out.unlink()

    def _persist(recs: list[dict[str, Any]]) -> None:
        rows = [targets.perf_record_to_row({**r, "kind": "design"}, envelope=env_info)[1] for r in recs]
        upsert_parquet(args.out, rows, PERF_GRADIENTS_TABLE)

    kw = {k: v for k, v in vars(args).items() if k not in {"out", "resume", "report_out", "baseline"}}
    records = run_gradient_benchmarks(**kw, existing_records=existing, on_record=_persist)
    _persist(records)
    print(f"Wrote {args.out} ({len(records)} records)", flush=True)
    if args.report_out is not None:
        write_report(args.out, args.baseline, args.report_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
