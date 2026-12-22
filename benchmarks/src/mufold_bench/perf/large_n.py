"""Large-N inference scaling sweep: single-sequence 0-recycle passes per model in isolated workers -> Parquet."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mufold.job import Assembly, Protein
from mufold.registry import resolve_model, start_load
from mufold_bench._store import PERF_LARGE_N_TABLE, read_table, upsert_parquet
from mufold_bench.perf import _accel, run, targets

PREVIOUS_MAX: dict[str, int] = {"boltz2": 9216, "opendde2": 3584, "esmfold2": 8704, "esmfold2:fast": 9728}


def _load_records(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = read_table(args.out, table=PERF_LARGE_N_TABLE).to_dicts() if args.out.is_file() else []
    return [r for r in rows if all(r[k] == getattr(args, k) for k in ("steps", "precision", "kernel", "seed"))]


def _save_record(out: Path, rec: dict[str, Any], env: dict[str, Any], args: argparse.Namespace) -> None:
    env_full = {
        "schema_version": 1, "runner": "mufold", "precision": args.precision,
        "kernel": args.kernel, "seed": args.seed, **env,
    }
    upsert_parquet(out, [targets.perf_record_to_row(rec, envelope=env_full)[1]], PERF_LARGE_N_TABLE)


def _row(r: dict[str, Any]) -> str:
    if r["status"] == "fail":
        return f"{r['model']:14s} N={r['size']:5d} FAIL ({r['error']})"
    mem = "-" if r["peak_mem_mb"] is None else f"{r['peak_mem_mb'] / 1024:.1f}GiB"
    return (
        f"{r['model']:14s} N={r['size']:5d} {r['status']:9s} wall={r['wall_s']:8.2f}s trunk={r['trunk_s']:8.2f}s "
        f"conf={r['conf_s']:7.2f}s diff={r['diff_s']:7.2f}s lm={r['lm_s']:6.2f}s mem={mem} atoms={r['atoms']}"
    )


def _run_worker(model: str, sizes: Sequence[int], args: argparse.Namespace) -> None:
    env, spec = _accel.runtime_info(), resolve_model(model)
    cfg = targets.RunConfig(f"large_n_0r_{args.steps}s_1n", 0, args.steps, 1)
    t0 = time.perf_counter()
    loaded = start_load(spec, precision=args.precision)
    model_obj = loaded.pending.result()
    esmc_obj = loaded.aux_pendings[0].result() if loaded.aux_pendings else None
    _accel.sync_device()
    load_s, inf_mod = round(time.perf_counter() - t0, 2), run._inference_module(spec.family)
    try:
        for n in sizes:
            print(f"=== {model} N={n} ===", flush=True)
            seq = (targets.UBQ_SEQ * math.ceil(n / len(targets.UBQ_SEQ)))[:n]
            jf, feat_ms, n_tok, n_atom = run._featurize(
                spec.family, Assembly(components=(Protein(seq, ids=("A",)),)), seed=args.seed
            )
            bucket: dict[str, float] = {}
            _accel.reset_peak_memory()
            with run._stage_timers(inf_mod, bucket):
                pred, wall_s, st = run._run_timed_pass(
                    spec.family, model_obj, esmc_obj, jf, cfg, stage_bucket=bucket,
                    seed=args.seed, kernel=args.kernel, precision=args.precision,
                )
            ptm, _, plddt = run.extract_metrics(pred)
            rec = {
                "runner": "mufold", "kind": "large_n", "model": model, "size": n,
                "status": "pass" if run.all_finite(pred) else "nonfinite", "config": cfg.name, "recycles": 0,
                "steps": cfg.steps, "samples": 1, "precision": args.precision, "kernel": args.kernel, "seed": args.seed,
                "timestamp": datetime.now(UTC).isoformat(), **env, "tokens": n_tok, "atoms": n_atom,
                "load_s": load_s, "feat_ms": feat_ms, "wall_s": round(wall_s, 3),
                "lm_s": round(st.get("esmc", 0.0), 3), "trunk_s": round(st.get("trunk", 0.0), 3),
                "conf_s": round(st.get("confidence", 0.0), 3), "diff_s": round(st.get("diffusion", 0.0), 3),
                "peak_mem_mb": _accel.peak_memory_mb(), "ptm": ptm, "plddt": plddt,
            }
            _save_record(args.out, rec, env, args)
            print(f"  {_row(rec)}", flush=True)
            del pred, jf
            _accel.clear_device_cache()
    finally:
        loaded.close()


def _launch(model: str, sizes: Sequence[int], args: argparse.Namespace) -> str | None:
    cmd = [
        sys.executable, "-m", "mufold_bench.perf.large_n", "--worker", model, "--out", str(args.out),
        "--sizes", *map(str, sizes), "--steps", str(args.steps), "--precision", args.precision,
        "--kernel", args.kernel, "--seed", str(args.seed),
    ]
    try:
        rc = subprocess.run(cmd, check=False, timeout=args.timeout_s).returncode
    except subprocess.TimeoutExpired:
        return f"timeout after {args.timeout_s}s"
    return None if rc == 0 else f"exit {rc}"


def run_large_n(args: argparse.Namespace) -> list[dict[str, Any]]:
    def _done() -> set[tuple[str, int]]:
        return {(str(r["model"]), int(r["size"])) for r in _load_records(args)}

    for model in targets.resolve_model_names(args.models):
        sizes = sorted(args.sizes) if args.sizes else [PREVIOUS_MAX[model] + k * args.step for k in range(args.probes)]
        todo, down = [n for n in sizes if (model, n) not in _done()], 0 if args.sizes else args.probes
        while todo:
            error = _launch(model, todo, args)
            first, todo = todo[0], [n for n in todo if (model, n) not in _done()]
            if not todo or todo[0] != first:
                if not todo:
                    break
                continue
            fail = {
                "runner": "mufold", "kind": "large_n", "model": model, "size": first,
                "steps": args.steps, "status": "fail", "error": error or "no record written",
            }
            _save_record(args.out, fail, _accel.runtime_info(), args)
            passed = any(r["model"] == model and r["status"] == "pass" for r in _load_records(args))
            if passed or down == 0 or first <= args.step:
                break
            down -= 1
            todo = [first - args.step]
    records = sorted(_load_records(args), key=lambda r: (str(r["model"]), int(r["size"])))
    print("\n=== Large-N summary ===")
    for r in records:
        print(_row(r))
    return records


def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(description="Large-N mufold inference benchmark (single sequence, one pass).")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", default=",".join(PREVIOUS_MAX))
    p.add_argument("--sizes", type=int, nargs="+", default=None)
    for flag, default in (("--probes", 3), ("--step", 512), ("--steps", 20), ("--seed", 42)):
        p.add_argument(flag, type=int, default=default)
    p.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    p.add_argument("--kernel", choices=("auto", "xla", "highpairformer"), default="highpairformer")
    p.add_argument("--timeout-s", type=float, default=3600.0)
    p.add_argument("--worker", help=argparse.SUPPRESS)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _run_worker(args.worker, args.sizes, args) if args.worker else run_large_n(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
