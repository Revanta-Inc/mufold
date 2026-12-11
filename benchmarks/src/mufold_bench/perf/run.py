"""Warm inference + gradient performance benchmark runner for ``mufold`` -> Parquet (+ optional Markdown)."""

from __future__ import annotations

import argparse
import importlib
import math
import statistics
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from mufold.job import Assembly
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision
from mufold.registry import resolve_model, start_load
from mufold_bench._store import PERF_GRADIENTS_TABLE, PERF_INFERENCE_TABLE, read_table, upsert_parquet
from mufold_bench.perf import _accel, targets
from mufold_bench.perf.report import write_report

type SuiteOption = Literal["inference", "gradients", "all"]


@contextmanager
def _stage_timers(inf_mod: Any, bucket: dict[str, float]) -> Generator[None]:
    """Time inference stages without enabling ``mufold.progress`` callbacks that break CUDA graphs."""
    orig_stage, orig_conf = inf_mod.run_stage, inf_mod.run_confidence_samples

    def _timed(stage: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        _accel.sync_device()
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        _accel.sync_device(out)
        bucket[stage] = bucket.get(stage, 0.0) + (time.perf_counter() - t0)
        return out

    inf_mod.run_stage = lambda stage, fn, *a, **kw: _timed(stage, orig_stage, stage, fn, *a, **kw)
    inf_mod.run_confidence_samples = lambda *a, **kw: _timed("confidence", orig_conf, *a, **kw)
    try:
        yield
    finally:
        inf_mod.run_stage, inf_mod.run_confidence_samples = orig_stage, orig_conf


def _opt_round(v: Any, digits: int) -> float | None:
    return None if v is None or math.isnan(f := float(v)) else round(f, digits)


def extract_metrics(pred: Any) -> tuple[float | None, float | None, float | None]:
    samples = list(pred.samples())
    if not samples:
        return None, None, None
    best = samples[int(pred.best)]
    arr = best.plddt_atom if (best.plddt_atom is not None and len(best.plddt_atom) > 0) else best.plddt_token
    plddt = (
        round(val * 100.0 if val <= 1.0 else val, 2)
        if (arr is not None and len(arr) > 0 and not math.isnan(val := float(np.mean(arr))))
        else None
    )
    return _opt_round(best.ptm, 4), _opt_round(best.iptm, 4), plddt


def _record_key(rec: dict[str, Any]) -> tuple[str, str, str, str, str]:
    return (
        str(rec.get("kind", "inference")).strip().lower(), str(rec.get("model", "")).strip().lower(),
        str(rec.get("target", "")).strip().lower(), str(rec.get("case", rec.get("config", ""))).strip().lower(),
        str(rec.get("msa_mode", "msa")).strip().lower(),
    )


def _out_paths(out_dir: Path) -> tuple[Path, Path]:
    if out_dir.suffix.lower() == ".parquet":
        return out_dir, out_dir.with_name(PERF_GRADIENTS_TABLE.filename)
    return out_dir / PERF_INFERENCE_TABLE.filename, out_dir / PERF_GRADIENTS_TABLE.filename


def load_existing_records(out_dir: Path) -> list[dict[str, Any]]:
    inf_path, grad_path = _out_paths(out_dir)
    records: list[dict[str, Any]] = []
    if inf_path.is_file():
        records.extend({**r, "kind": "inference"} for r in read_table(inf_path, table=PERF_INFERENCE_TABLE).to_dicts())
    if grad_path.is_file() and grad_path != inf_path:
        records.extend({**r, "kind": "design"} for r in read_table(grad_path, table=PERF_GRADIENTS_TABLE).to_dicts())
    return records


def _featurize(family: str, job: Assembly, *, seed: int) -> tuple[Any, float, int, int]:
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
    return (
        jf, round((time.perf_counter() - t0) * 1000.0, 1),
        int(getattr(jf, "n_token", len(getattr(jf, "token_mask", ())))),
        int(getattr(jf, "n_atom", len(getattr(jf, "atom_mask", ())))),
    )


def _inference_module(family: str) -> Any:
    if family not in {"boltz2", "opendde", "esmfold2"}:
        raise ValueError(f"unsupported model family {family!r}")
    return importlib.import_module(f"mufold.models.{family}.inference")


def _run_timed_pass(
    family: str, model_obj: Any, esmc_obj: Any, jf: Any, cfg: targets.RunConfig, *,
    stage_bucket: dict[str, float], seed: int, kernel: TriangleKernel, precision: Precision,
) -> tuple[Any, float, dict[str, float]]:
    mod = importlib.import_module(f"mufold.models.{family}")
    stage_bucket.clear()
    _accel.sync_device()
    t0 = time.perf_counter()
    extra = {"lm_hidden_states": mod.embed(esmc_obj, jf, precision=precision)} if family == "esmfold2" else {}
    pred = mod.predict(
        model_obj, jf, key=seed, kernel=kernel, precision=precision,
        recycling_steps=cfg.recycles, sampling_steps=cfg.steps, num_samples=cfg.samples, **extra,
    )
    _accel.sync_device(pred)
    return pred, time.perf_counter() - t0, dict(stage_bucket)


def _med(xs: Sequence[float]) -> float:
    return round(statistics.median(xs), 4)


def run_benchmark(
    *, suite: SuiteOption = "inference", profile: _accel.ProfileOption = "auto",
    models: str | Sequence[str] = targets.ALL_MODELS, target_names: str | Sequence[str] | None = None,
    gradient_models: str | Sequence[str] | None = None, gradient_cases: str | Sequence[str] = "all",
    design_targets: str | Sequence[str] | None = None, precision: Precision = "bf16",
    kernel: TriangleKernel = "highpairformer", warmup: int = 1, runs: int | None = None,
    include_5n: bool | None = None, msa_mode: targets.MsaModeOption = "default", seed: int = 42,
    out_dir: Path, resume: bool = False, cache_dir: Path | str | None = None, local_only: bool = False,
) -> list[dict[str, Any]]:
    resolved_profile = _accel.resolve_profile(profile)
    prof = targets.PROFILES[resolved_profile]
    n_runs = prof.default_runs if runs is None else runs
    inc_5n = prof.inference_include_5n if include_5n is None else include_5n
    if warmup < 0 or n_runs < 1:
        raise ValueError(f"expected warmup >= 0 and runs >= 1, got warmup={warmup}, runs={n_runs}")

    env_info = _accel.runtime_info(profile=resolved_profile)
    inf_path, grad_path = _out_paths(out_dir)
    records: list[dict[str, Any]] = load_existing_records(out_dir) if resume else []
    if not resume:
        for active, path in ((suite in {"inference", "all"}, inf_path), (suite in {"gradients", "all"}, grad_path)):
            if active and path.is_file():
                path.unlink()
    completed = {_record_key(r) for r in records}

    def _persist(recs: list[dict[str, Any]] | None = None) -> None:
        nonlocal records
        if recs is not None:
            records = recs
        for kind, path, tbl in (
            ("inference", inf_path, PERF_INFERENCE_TABLE), ("design", grad_path, PERF_GRADIENTS_TABLE),
        ):
            rows = [
                targets.perf_record_to_row(r, envelope=env_info)[1]
                for r in records if str(r.get("kind", "inference")) == kind
            ]
            if rows:
                upsert_parquet(path, rows, tbl)

    if suite in {"inference", "all"}:
        res_targets = (
            prof.inference_targets if target_names is None
            else targets.resolve_csv(target_names, targets.ALL_TARGETS, targets.ALL_TARGETS, "perf benchmark target")
        )
        job_cache: dict[tuple[str, targets.MsaMode, bool], Assembly] = {}
        for model_name in targets.resolve_model_names(models):
            bspec = targets.MODEL_SPECS[model_name]
            configs = bspec.configs if inc_5n else tuple(c for c in bspec.configs if not c.is_multi_sample)
            modes = targets.resolve_msa_modes(bspec, msa_mode)
            pending = [
                (cfg, mode, tn) for mode in modes for cfg in configs for tn in res_targets
                if ("inference", model_name, tn, cfg.name.lower(), mode) not in completed
            ]
            if not pending:
                print(f"=== Skipping {model_name}: all {len(configs) * len(modes) * len(res_targets)} cases done ===")
                continue

            spec = resolve_model(model_name)
            print(
                f"=== Loading {model_name} (profile={resolved_profile}, precision={precision}, kernel={kernel}, "
                f"hpf={env_info['hpf_backend']}, device={env_info['device']}) ===", flush=True,
            )
            t0 = time.perf_counter()
            loaded = start_load(spec, precision=precision)
            model_obj = loaded.pending.result()
            esmc_obj = loaded.aux_pendings[0].result() if loaded.aux_pendings else None
            _accel.sync_device()
            load_s, inf_mod = round(time.perf_counter() - t0, 3), _inference_module(spec.family)
            feats_cache: dict[tuple[str, targets.MsaMode], tuple[Any, float, int, int]] = {}
            try:
                for cfg, mode, tname in pending:
                    if (tname, mode) not in feats_cache:
                        jkey = (tname, mode, bspec.uses_paired_msa)
                        if jkey not in job_cache:
                            job_cache[jkey] = targets.build_job(
                                tname, msa_mode=mode, include_paired=bspec.uses_paired_msa,
                                cache_dir=cache_dir, local_only=local_only,
                            )
                        feats_cache[(tname, mode)] = _featurize(spec.family, job_cache[jkey], seed=seed)
                    jf, feat_ms, n_tok, n_atom = feats_cache[(tname, mode)]
                    bucket: dict[str, float] = {}
                    kw: dict[str, Any] = {
                        "stage_bucket": bucket, "seed": seed, "kernel": kernel, "precision": precision,
                    }
                    _accel.reset_peak_memory()
                    with _stage_timers(inf_mod, bucket):
                        warmup_wall_s: float | None = None
                        for _ in range(warmup):
                            _, w_s, _ = _run_timed_pass(spec.family, model_obj, esmc_obj, jf, cfg, **kw)
                            warmup_wall_s = round(w_s, 4)
                        wall_runs: list[float] = []
                        st_runs: dict[str, list[float]] = {k: [] for k in ("esmc", "trunk", "diffusion", "confidence")}
                        last_pred: Any = None
                        for _ in range(n_runs):
                            last_pred, w_s, st = _run_timed_pass(spec.family, model_obj, esmc_obj, jf, cfg, **kw)
                            wall_runs.append(round(w_s, 4))
                            for k, vals in st_runs.items():
                                vals.append(round(st.get(k, 0.0), 4))

                    peak_mb, (ptm, iptm, plddt) = _accel.peak_memory_mb(), extract_metrics(last_pred)
                    rec: dict[str, Any] = {
                        "runner": "mufold", "kind": "inference", "model": model_name, "target": tname,
                        "config": cfg.name, "msa_mode": mode, "recycles": cfg.recycles, "steps": cfg.steps,
                        "samples": cfg.samples, "precision": precision, "kernel": kernel, "seed": seed,
                        "timestamp": datetime.now(UTC).isoformat(), **env_info, "tokens": n_tok, "atoms": n_atom,
                        "load_s": load_s, "feat_ms": feat_ms, "warmup_wall_s": warmup_wall_s,
                        "warm_wall_runs_s": wall_runs, "warm_wall_min_s": min(wall_runs),
                        "warm_wall_med_s": _med(wall_runs),
                        "lm_med_s": _med(st_runs["esmc"]) if spec.family == "esmfold2" else None,
                        "trunk_med_s": _med(st_runs["trunk"]), "diff_med_s": _med(st_runs["diffusion"]),
                        "conf_med_s": _med(st_runs["confidence"]), "peak_mem_mb": peak_mb,
                        "ptm": ptm, "iptm": iptm, "plddt": plddt,
                    }
                    records.append(rec)
                    completed.add(_record_key(rec))
                    _persist()
                    mem_s = f"{peak_mb:.0f}MiB" if peak_mb is not None else "-"
                    print(
                        f"  {model_name:14s} {cfg.name:20s} ({mode:3s}) {tname:8s}: med={rec['warm_wall_med_s']:.3f}s "
                        f"(min={rec['warm_wall_min_s']:.3f}s) | trunk={rec['trunk_med_s']:.3f}s "
                        f"diff={rec['diff_med_s']:.3f}s conf={rec['conf_med_s']:.3f}s | "
                        f"mem={mem_s} pTM={ptm} pLDDT={plddt}", flush=True,
                    )
            finally:
                loaded.close()
                del model_obj, esmc_obj, loaded
                _accel.clear_device_cache()

    if suite in {"gradients", "all"}:
        from mufold_bench.perf.gradients import run_gradient_benchmarks

        default_gm = targets.GRADIENT_MODELS if suite == "gradients" else models
        records = run_gradient_benchmarks(
            models=default_gm if gradient_models is None else gradient_models, cases=gradient_cases,
            profile=resolved_profile, design_targets=design_targets, precision=precision, kernel=kernel,
            runs=n_runs, msa_mode="default" if msa_mode == "both" else msa_mode, seed=seed,
            cache_dir=cache_dir, local_only=local_only, existing_records=records, on_record=_persist,
        )
    _persist()
    return records


def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(description="Run warm mufold inference and/or gradient perf benchmarks.")
    p.add_argument("--suite", choices=("inference", "gradients", "all"), default="inference")
    p.add_argument("--profile", choices=("auto", "apple", "gpu"), default="auto")
    p.add_argument("--models", type=str, default=",".join(targets.ALL_MODELS))
    p.add_argument("--targets", dest="target_names", type=str, default=None)
    for flag in ("--gradient-models", "--design-targets", "--baseline"):
        p.add_argument(flag, type=str, default=None)
    p.add_argument("--gradient-cases", type=str, default="all")
    p.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    p.add_argument("--kernel", choices=("auto", "xla", "highpairformer"), default="highpairformer")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--runs", type=int, default=None)
    p.add_argument("--include-5n", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--msa-mode", choices=("default", "msa", "seq", "both"), default="default")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--local-only", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--report-out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = run_benchmark(**{k: v for k, v in vars(args).items() if k not in {"report_out", "baseline"}})
    print(f"Wrote {args.out_dir} ({len(records)} records)", flush=True)
    if args.report_out is not None:
        inf_path, grad_path = _out_paths(args.out_dir)
        write_report(inf_path if inf_path.is_file() else grad_path, args.baseline, args.report_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
