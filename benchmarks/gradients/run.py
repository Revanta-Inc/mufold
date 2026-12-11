"""CLI runner for the 3-tier GPU gradient verification suite -> crash-safe JSONL."""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks.accuracy.manifest import DEFAULT_MANIFEST_PATH, default_cache_dir
from benchmarks.gradients._adapters import (
    ALL_MODELS,
    DesignTask,
    ModelBundle,
    build_design_task,
    load_model_bundle,
    resolve_model_names,
)
from benchmarks.gradients.checks import run_bundle_tier

SCHEMA_VERSION = 1
TIER_NAMES: dict[int, str] = {
    1: "fd",
    2: "parity",
    3: "descent",
}


def parse_tiers(spec: str) -> tuple[int, ...]:
    """Parse ``1,2,3`` or ``fd,parity,descent`` into ordered tier integers."""
    name_to_num = {v: k for k, v in TIER_NAMES.items()}
    out: list[int] = []
    for raw in spec.split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if tok in name_to_num:
            tier = name_to_num[tok]
        else:
            try:
                tier = int(tok)
            except ValueError as exc:
                raise ValueError(f"unknown tier {raw!r}; expected 1..3 or {', '.join(TIER_NAMES.values())}") from exc
        if tier not in TIER_NAMES:
            raise ValueError(f"unknown tier {tier!r}; expected 1, 2, or 3")
        if tier not in out:
            out.append(tier)
    if not out:
        raise ValueError("at least one tier must be selected")
    return tuple(out)


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def runtime_info() -> dict[str, str]:
    """Collect device, JAX backend, highpairformer backend, and git SHA."""
    import jax
    from highpairformer import jax as hpf_jax

    devices = jax.local_devices()
    device_kind = devices[0].device_kind if devices else "unknown"
    hpf_backend = str(hpf_jax.active_backend() or "none")
    if hpf_backend == "cuda_rt" and hasattr(hpf_jax, "gpu_capabilities"):
        try:
            caps = hpf_jax.gpu_capabilities()
            if caps is not None and getattr(caps, "sm_arch", None):
                vram_gb = round(caps.vram_bytes / (1024**3))
                device_kind = f"CUDA sm_{caps.sm_arch} ({caps.sm_count} SMs, {vram_gb} GiB)"
        except Exception:
            pass
    return {
        "git_sha": _git_sha(),
        "jax_backend": str(jax.default_backend()),
        "hpf_backend": hpf_backend,
        "device": str(device_kind),
    }


def load_completed_keys(path: Path) -> set[tuple[str, int, str, int]]:
    """Read valid JSONL records from ``path``, sanitizing any truncated partial line from preemption."""
    completed: set[tuple[str, int, str, int]] = set()
    if not path.is_file():
        return completed
    valid_lines: list[str] = []
    dirty = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.strip()
        if not text:
            dirty = True
            continue
        try:
            rec = json.loads(text)
        except json.JSONDecodeError:
            dirty = True
            continue
        if not isinstance(rec, dict):
            dirty = True
            continue
        valid_lines.append(text)
        if rec.get("status") in ("pass", "fail", "skipped"):
            completed.add(
                (
                    str(rec.get("model", "")),
                    int(rec.get("tier", 0)),
                    str(rec.get("target_id", "")),
                    int(rec.get("seed", 0)),
                )
            )
    if dirty:
        path.write_text("".join(f"{ln}\n" for ln in valid_lines), encoding="utf-8")
    return completed


def _format_tier_line(record: dict[str, Any]) -> str:
    status = str(record["status"]).upper()
    wall = record.get("wall_s", 0.0)
    err = f" ({record['error']})" if record.get("error") else ""
    return f"  Tier {record['tier']} ({record['tier_name']}): {status} in {wall:.1f}s{err}"


def run_suite(
    *,
    models: Sequence[str],
    tiers: Sequence[int],
    task: DesignTask,
    out_path: Path,
    seed: int = 42,
    resume: bool = False,
    weights: str | Path | None = None,
    num_directions: int = 2,
    descent_steps: int = 5,
    fail_fast: bool = False,
    bundle_loader: Callable[[str, DesignTask], ModelBundle] | None = None,
    tier_runner: Callable[[ModelBundle, int], dict[str, Any]] | None = None,
    env_info: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Execute the requested ``(model, tier)`` matrix and persist JSONL records with crash-safe resume."""
    if weights is not None and len(models) > 1:
        raise ValueError("--weights override can only be used with a single model")

    info = runtime_info() if env_info is None else dict(env_info)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed_keys(out_path) if resume else set()
    open_mode = "a" if resume and out_path.is_file() else "w"
    written: list[dict[str, Any]] = []

    def _default_load(model_name: str, design_task: DesignTask) -> ModelBundle:
        return load_model_bundle(model_name, design_task, weights=weights, seed=seed)

    def _default_run(bundle: ModelBundle, tier: int) -> dict[str, Any]:
        return run_bundle_tier(
            bundle,
            tier,
            seed=seed,
            num_directions=num_directions,
            descent_steps=descent_steps,
        )

    loader = _default_load if bundle_loader is None else bundle_loader
    runner = _default_run if tier_runner is None else tier_runner

    with out_path.open(open_mode, encoding="utf-8") as handle:
        for model_name in models:
            pending_tiers = [t for t in tiers if (model_name, t, task.target_id, seed) not in completed]
            if not pending_tiers:
                print(
                    f"=== Skipping {model_name} (target={task.target_id}, seed={seed}): all tiers complete ===",
                    flush=True,
                )
                continue
            print(
                f"=== Loading {model_name} (target={task.target_id}, L_binder={task.binder_length}, "
                f"tiers={pending_tiers}, hpf={info['hpf_backend']}, device={info['device']}) ===",
                flush=True,
            )
            try:
                bundle = loader(model_name, task)
            except Exception as exc:
                if fail_fast:
                    raise
                for tier in pending_tiers:
                    record = {
                        "schema_version": SCHEMA_VERSION,
                        "timestamp": datetime.now(UTC).isoformat(),
                        "model": model_name,
                        "tier": tier,
                        "tier_name": TIER_NAMES[tier],
                        "target_id": task.target_id,
                        "binder_length": task.binder_length,
                        "seed": seed,
                        "status": "error",
                        "passed": False,
                        "wall_s": 0.0,
                        "error": f"{type(exc).__name__}: {exc}",
                        **info,
                    }
                    handle.write(json.dumps(record) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                    written.append(record)
                    print(_format_tier_line(record), flush=True)
                continue

            with bundle:
                for tier in pending_tiers:
                    t0 = time.perf_counter()
                    try:
                        payload = runner(bundle, tier)
                        record = {
                            "schema_version": SCHEMA_VERSION,
                            "timestamp": datetime.now(UTC).isoformat(),
                            "model": model_name,
                            "tier": tier,
                            "tier_name": TIER_NAMES[tier],
                            "target_id": task.target_id,
                            "binder_length": task.binder_length,
                            "seed": seed,
                            **info,
                            **payload,
                        }
                    except Exception as exc:
                        if fail_fast:
                            raise
                        record = {
                            "schema_version": SCHEMA_VERSION,
                            "timestamp": datetime.now(UTC).isoformat(),
                            "model": model_name,
                            "tier": tier,
                            "tier_name": TIER_NAMES[tier],
                            "target_id": task.target_id,
                            "binder_length": task.binder_length,
                            "seed": seed,
                            "status": "error",
                            "passed": False,
                            "wall_s": round(time.perf_counter() - t0, 3),
                            "error": f"{type(exc).__name__}: {exc}",
                            **info,
                        }
                    else:
                        completed.add((model_name, tier, task.target_id, seed))
                    handle.write(json.dumps(record) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                    written.append(record)
                    print(_format_tier_line(record), flush=True)
            del bundle
            gc.collect()

    print(f"Wrote gradient verification records to {out_path}", flush=True)
    return written


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 3-tier GPU gradient verification suite across mufold models.")
    parser.add_argument(
        "--models",
        type=str,
        default="all",
        help=f"'all' or comma-separated subset of: {', '.join(ALL_MODELS)}.",
    )
    parser.add_argument(
        "--tiers",
        type=str,
        default="1,2,3",
        help="Comma-separated tier numbers (1,2,3) or names (fd,parity,descent).",
    )
    parser.add_argument("--target", type=str, default="1brs", help="Frozen manifest target ID (e.g. 1brs or 1ubq).")
    parser.add_argument("--binder-length", type=int, default=12, help="Binder slice length for multi-chain targets.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Path to accuracy manifest.json.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Frozen accuracy bundle cache directory.")
    parser.add_argument("--weights", type=str, default=None, help="Optional weights path override (single model only).")
    parser.add_argument("--no-msa", action="store_true", help="Run query-only without frozen MSA files.")
    parser.add_argument("--local-only", action="store_true", help="Fail instead of downloading frozen bundle files.")
    parser.add_argument("--resume", action="store_true", help="Skip (model, tier, target, seed) already in --out.")
    parser.add_argument("--num-directions", type=int, default=2, help="Random tangent directions for Tier 1 FD.")
    parser.add_argument("--descent-steps", type=int, default=5, help="simplex_APGM steps for Tier 3.")
    parser.add_argument("--fail-fast", action="store_true", help="Abort immediately on first error.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL records path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    models = resolve_model_names(args.models)
    tiers = parse_tiers(args.tiers)
    cache_dir = default_cache_dir() if args.cache_dir is None else args.cache_dir.expanduser()
    task = build_design_task(
        args.target,
        binder_length=args.binder_length,
        use_msa=not args.no_msa,
        local_only=args.local_only,
        cache_dir=cache_dir,
        manifest_path=args.manifest,
        seed=args.seed,
    )
    records = run_suite(
        models=models,
        tiers=tiers,
        task=task,
        out_path=args.out,
        seed=args.seed,
        resume=args.resume,
        weights=args.weights,
        num_directions=args.num_directions,
        descent_steps=args.descent_steps,
        fail_fast=args.fail_fast,
    )
    failed = any(r.get("status") in ("fail", "error") for r in records)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
