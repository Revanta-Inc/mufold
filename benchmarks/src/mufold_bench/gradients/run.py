"""CLI runner for the 3-tier GPU gradient verification suite -> Parquet tables."""

from __future__ import annotations

import argparse
import gc
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mufold_bench import _store as store
from mufold_bench._store import TableSpec
from mufold_bench.accuracy.manifest import DEFAULT_MANIFEST_PATH, default_cache_dir
from mufold_bench.gradients import _adapters as ad
from mufold_bench.gradients._adapters import DesignTask, ModelBundle
from mufold_bench.gradients.checks import run_bundle_tier

SCHEMA_VERSION = 1
TIER_NAMES: dict[int, str] = {1: "fd", 2: "parity", 3: "descent"}
TIER_TABLES: dict[int, TableSpec] = {
    1: store.GRADIENTS_FD_TABLE,
    2: store.GRADIENTS_PARITY_TABLE,
    3: store.GRADIENTS_DESCENT_TABLE,
}


def parse_tiers(spec: str) -> tuple[int, ...]:
    """Parse ``1,2,3`` or ``fd,parity,descent`` into ordered tier integers."""
    by_name = {v: k for k, v in TIER_NAMES.items()}
    out: list[int] = []
    for raw in spec.split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        tier = by_name.get(tok, int(tok) if tok.isdigit() else 0)
        if tier not in TIER_NAMES:
            raise ValueError(f"unknown tier {raw!r}; expected 1..3 or {', '.join(TIER_NAMES.values())}")
        if tier not in out:
            out.append(tier)
    if not out:
        raise ValueError("at least one tier must be selected")
    return tuple(out)


def load_completed_keys(out_dir: Path) -> set[tuple[str, int, str, int]]:
    """Read completed ``(model, tier, target_id, seed)`` keys from Parquet files in ``out_dir``."""
    completed: set[tuple[str, int, str, int]] = set()
    if not out_dir.is_dir():
        return completed
    for tier, table in TIER_TABLES.items():
        fpath = out_dir / table.filename
        if not fpath.is_file() or (df := store.read_table(fpath, table=table)).is_empty():
            continue
        ok = df.filter(df["status"].is_in(["pass", "fail", "skip", "skipped"])).select(["model", "target_id", "seed"])
        for r in ok.unique().to_dicts():
            completed.add((str(r["model"] or ""), tier, str(r["target_id"] or ""), int(r["seed"] or 0)))
    return completed


def gradient_record_to_rows(rec: Mapping[str, Any]) -> tuple[TableSpec, list[dict[str, Any]]]:
    """Flatten one gradient verification record into rows for its tier table."""
    tier = int(rec["tier"])
    common = {
        **store.meta_defaults(rec),
        "model": str(rec["model"]).strip().lower(),
        "target_id": str(rec.get("target_id") or "1brs").strip().lower(),
        "binder_length": rec.get("binder_length") or 12,
        "seed": rec.get("seed") or 42,
    }
    if tier in (1, 3):
        table, container, col = (
            (store.GRADIENTS_FD_TABLE, "paths", "path")
            if tier == 1
            else (store.GRADIENTS_DESCENT_TABLE, "modes", "mode")
        )
        items = rec.get(container) or {}
        if not items and rec.get("status") == "error":
            return table, [{**common, col: "all", "status": "error", "passed": False, "error": rec.get("error") or ""}]
        return table, [
            {**common, **v, col: k, "status": v.get("status", "error"), "passed": bool(v.get("passed", False))}
            for k, v in items.items()
        ]
    if tier != 2:
        raise ValueError(f"unsupported gradient tier {tier!r}")
    paths = rec.get("paths") or {}
    if not paths and rec.get("status") == "error":
        err = {"path": "all", "comparison": "all", "status": "error", "passed": False, "error": rec.get("error") or ""}
        return store.GRADIENTS_PARITY_TABLE, [{**common, **err}]
    rows: list[dict[str, Any]] = []
    for pname, p in paths.items():
        comps = p.get("comparisons") or {}
        if not comps:
            rows.append(
                {
                    **common,
                    "path": pname,
                    "comparison": "skip" if p.get("status") == "skip" else "error",
                    "status": p.get("status", "skip"),
                    "passed": bool(p.get("passed", p.get("status") == "skip")),
                    "error": p.get("error") or p.get("reason"),
                }
            )
        for cname, c in comps.items():
            rows.append(
                {
                    **common,
                    **c,
                    "path": pname,
                    "comparison": cname,
                    "status": c.get("status", "error"),
                    "passed": bool(c.get("passed", False)),
                }
            )
    return store.GRADIENTS_PARITY_TABLE, rows


def run_suite(
    *,
    models: Sequence[str],
    tiers: Sequence[int],
    task: DesignTask,
    out_dir: Path,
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
    """Execute the requested ``(model, tier)`` matrix and persist per-tier Parquet tables."""
    if weights is not None and len(models) > 1:
        raise ValueError("--weights override can only be used with a single model")
    info = store.collect_runtime_info() if env_info is None else dict(env_info)
    out_dir.mkdir(parents=True, exist_ok=True)
    completed = load_completed_keys(out_dir) if resume else set()
    if not resume:
        for tier in tiers:
            (out_dir / TIER_TABLES[tier].filename).unlink(missing_ok=True)

    loader = bundle_loader or (lambda m, t: ad.load_model_bundle(m, t, weights=weights, seed=seed))
    runner = tier_runner or (
        lambda b, t: run_bundle_tier(b, t, seed=seed, num_directions=num_directions, descent_steps=descent_steps)
    )
    written: list[dict[str, Any]] = []

    def _emit(model_name: str, tier: int, payload: dict[str, Any]) -> None:
        rec = {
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
        table, rows = gradient_record_to_rows(rec)
        store.upsert_parquet(out_dir / table.filename, rows, table)
        written.append(rec)
        err = f" ({rec['error']})" if rec.get("error") else ""
        st = str(rec["status"]).upper()
        print(f"  Tier {tier} ({rec['tier_name']}): {st} in {rec.get('wall_s', 0.0):.1f}s{err}", flush=True)

    for model_name in models:
        pending = [t for t in tiers if (model_name, t, task.target_id, seed) not in completed]
        if not pending:
            print(f"=== Skipping {model_name} (target={task.target_id}, seed={seed}): complete ===", flush=True)
            continue
        print(
            f"=== Loading {model_name} (target={task.target_id}, L={task.binder_length}, "
            f"tiers={pending}, hpf={info['hpf_backend']}, device={info['device']}) ===",
            flush=True,
        )
        try:
            bundle = loader(model_name, task)
        except Exception as exc:
            if fail_fast:
                raise
            err = {"status": "error", "passed": False, "wall_s": 0.0, "error": f"{type(exc).__name__}: {exc}"}
            for tier in pending:
                _emit(model_name, tier, err)
            continue

        with bundle:
            for tier in pending:
                t0 = time.perf_counter()
                try:
                    payload = runner(bundle, tier)
                except Exception as exc:
                    if fail_fast:
                        raise
                    payload = {
                        "status": "error",
                        "passed": False,
                        "wall_s": round(time.perf_counter() - t0, 3),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                else:
                    completed.add((model_name, tier, task.target_id, seed))
                _emit(model_name, tier, payload)
        del bundle
        gc.collect()

    print(f"Wrote gradient verification Parquet tables to {out_dir}", flush=True)
    return written


def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(description="Run 3-tier GPU gradient verification suite.")
    p.add_argument("--models", default="all", help=f"'all' or subset of: {', '.join(ad.ALL_MODELS)}.")
    p.add_argument("--tiers", default="1,2,3", help="Tier numbers (1,2,3) or names (fd,parity,descent).")
    p.add_argument("--target", default="1brs", help="Frozen manifest target ID.")
    p.add_argument("--binder-length", type=int, default=12, help="Binder slice length for multi-chain targets.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed.")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Path to accuracy manifest.json.")
    p.add_argument("--cache-dir", type=Path, default=None, help="Frozen accuracy bundle cache directory.")
    p.add_argument("--weights", default=None, help="Optional weights path override (single model only).")
    p.add_argument("--no-msa", action="store_true", help="Run query-only without frozen MSA files.")
    p.add_argument("--local-only", action="store_true", help="Fail instead of downloading frozen bundle files.")
    p.add_argument("--resume", action="store_true", help="Skip completed (model, tier, target, seed) entries.")
    p.add_argument("--num-directions", type=int, default=2, help="Random tangent directions for Tier 1 FD.")
    p.add_argument("--descent-steps", type=int, default=5, help="simplex_APGM steps for Tier 3.")
    p.add_argument("--fail-fast", action="store_true", help="Abort immediately on first error.")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for gradients_*.parquet.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    task = ad.build_design_task(
        args.target,
        binder_length=args.binder_length,
        use_msa=not args.no_msa,
        local_only=args.local_only,
        cache_dir=default_cache_dir(args.cache_dir),
        manifest_path=args.manifest,
        seed=args.seed,
    )
    records = run_suite(
        models=ad.resolve_model_names(args.models),
        tiers=parse_tiers(args.tiers),
        task=task,
        out_dir=args.out_dir,
        seed=args.seed,
        resume=args.resume,
        weights=args.weights,
        num_directions=args.num_directions,
        descent_steps=args.descent_steps,
        fail_fast=args.fail_fast,
    )
    return 1 if any(r.get("status") in ("fail", "error") for r in records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
