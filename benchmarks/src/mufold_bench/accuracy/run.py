"""Benchmark runner executing ``mufold`` models across frozen accuracy suites -> Parquet + optional .bcif."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from mufold.api import PreparedPrediction
from mufold.cif import write_bcif
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision
from mufold.prediction import Sample
from mufold.registry import LoadedModel, ModelSpec, resolve_model, run_predict, start_load
from mufold_bench._store import ACCURACY_TABLE, collect_runtime_info, read_table, upsert_parquet
from mufold_bench.accuracy.manifest import (
    DEFAULT_MANIFEST_PATH,
    Manifest,
    SuiteName,
    TargetSpec,
    build_job,
    default_cache_dir,
    ensure_target_files,
    load_manifest,
)
from mufold_bench.accuracy.score import accuracy_record_to_rows, primary_rank_key, score_structure

_EXTRA_MODELS = {"protenix2": ModelSpec("protenix2", "protenix2", "protenix-v2", True, "Protenix-v2")}


def _sample_confidence(sample: Sample) -> dict[str, float | None]:
    plddt = sample.plddt_atom if sample.plddt_atom is not None and len(sample.plddt_atom) > 0 else sample.plddt_token
    return {
        "ptm": None if sample.ptm is None else round(float(sample.ptm), 4),
        "iptm": None if sample.iptm is None else round(float(sample.iptm), 4),
        "mean_plddt": round(float(np.mean(plddt)), 4) if plddt is not None and len(plddt) > 0 else None,
    }


def _base_rec(
    manifest: Manifest, target: TargetSpec, model: str, prec: str, kernel: str,
    seed: int, num_samples: int, status: str, env: dict[str, str], error: str | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "schema_version": manifest.schema_version, "timestamp": datetime.now(UTC).isoformat(), "runner": "mufold",
        "status": status, "target_id": target.target_id, "pdb_id": target.pdb_id, "category": target.category,
        "tier": target.tier, "smoke": target.smoke, "num_tokens": target.num_tokens, "model": model,
        "precision": prec, "kernel": kernel, "scorer": "builtin", "seed": seed, "num_samples": num_samples, **env,
    }
    if error is not None:
        rec["error"] = error
    return rec


def _run_target(
    loaded: LoadedModel, manifest: Manifest, target: TargetSpec, *, truth_path: Path, job: Any,
    precision: Precision | None, kernel: TriangleKernel, num_samples: int, seed: int,
    save_dir: Path | None, env_info: dict[str, str],
) -> dict[str, Any]:
    prepared = PreparedPrediction(
        model=loaded.spec.spec, job=job, seed=seed, recycling_steps=None,
        sampling_steps=None, num_samples=num_samples, soft_inputs=None,
    )
    t0 = time.perf_counter()
    pred = run_predict(loaded, prepared, kernel=kernel, precision=precision)
    wall_s = time.perf_counter() - t0
    samples = list(pred.samples())
    ranking = [int(i) for i in np.asarray(pred.ranking).tolist()] or list(range(len(samples)))
    scores = [score_structure(truth_path, s.atoms, target=target) for s in samples]
    if save_dir is not None:
        out_dir = save_dir / target.target_id / f"seed_{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, s in enumerate(samples):
            write_bcif(
                s.atoms, out_dir / f"sample_{i}.bcif",
                name=f"{target.target_id}_seed{seed}_s{i}", components=s.components,
            )
    best5_idx = max(range(len(scores)), key=lambda i: primary_rank_key(target.category, scores[i]))
    merged = [{**sc.to_dict(), **_sample_confidence(s)} for sc, s in zip(scores, samples, strict=True)]
    base = _base_rec(
        manifest, target, loaded.spec.spec, precision or "default", kernel, seed, len(samples), "ok", env_info
    )
    return {
        **base, "wall_s": round(wall_s, 3), "top1": merged[int(pred.best)],
        "best5": merged[best5_idx], "samples": merged, "ranking": ranking,
    }


def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(description="Run structural accuracy benchmark across mufold models.")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    p.add_argument("--suite", choices=("smoke", "full"), default="smoke")
    p.add_argument("--targets", type=str, default=None)
    p.add_argument("--categories", type=str, default=None)
    p.add_argument("--models", type=str, default="boltz2")
    p.add_argument("--precision", choices=("fp32", "bf16"), default=None)
    p.add_argument("--kernel", choices=("auto", "xla", "highpairformer"), default="auto")
    p.add_argument("--num-samples", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", type=str, default=None)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--weights", type=str, default=None)
    p.add_argument("--save-structures-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--local-only", action="store_true")
    p.add_argument("--fail-fast", action="store_true")
    return p


def _load_completed_keys(path: Path) -> set[tuple[str, str, str, str, int]]:
    if not path.is_file() or (df := read_table(path, table=ACCURACY_TABLE)).is_empty():
        return set()
    rows = (
        df.filter(df["status"].is_in(["ok", "skipped"]))
        .select(["model", "precision", "kernel", "target_id", "seed"])
        .unique()
    )
    return {
        (str(m or ""), str(p or "default"), str(k or ""), str(t or ""), int(s or 0))
        for m, p, k, t, s in rows.iter_rows()
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest: Manifest = load_manifest(args.manifest)
    cache_dir = default_cache_dir() if args.cache_dir is None else args.cache_dir.expanduser()
    csv = lambda v: [x.strip() for x in v.split(",") if x.strip()] if v else None  # noqa: E731
    suite: SuiteName = args.suite
    targets = manifest.select(suite=suite, targets=csv(args.targets), categories=csv(args.categories))
    seeds = [int(s) for s in (csv(args.seeds) or [])] if args.seeds else [int(args.seed)]

    env_info = collect_runtime_info()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    precision: Precision | None = args.precision
    prec_label, kernel = precision or "default", args.kernel
    completed = _load_completed_keys(args.out) if args.resume else set()
    if not args.resume and args.out.is_file():
        args.out.unlink()

    for model_name in csv(args.models) or []:
        spec = _EXTRA_MODELS.get(model_name.lower()) or resolve_model(model_name)
        if not any((spec.spec, prec_label, kernel, t.target_id, s) not in completed for t in targets for s in seeds):
            print(f"=== Skipping {spec.spec} ({prec_label}, {kernel}): all records complete ===", flush=True)
            continue
        print(
            f"=== Loading {spec.spec} (precision={prec_label}, kernel={kernel}, "
            f"seeds={seeds}, hpf={env_info['hpf_backend']}, device={env_info['device']}) ===",
            flush=True,
        )
        with start_load(spec, weights=args.weights, precision=precision) as loaded:
            for idx, target in enumerate(targets, start=1):
                pending = [s for s in seeds if (spec.spec, prec_label, kernel, target.target_id, s) not in completed]
                if not pending:
                    continue
                if spec.family == "bioemu2" and (target.has_ligands or target.has_nucleic_acid):
                    reason = "bioemu2 supports protein-only complexes"
                    skip_rows = [
                        row for s in pending
                        for row in accuracy_record_to_rows(
                            _base_rec(
                                manifest, target, spec.spec, prec_label, kernel,
                                s, args.num_samples, "skipped", env_info, reason,
                            ),
                            runner="mufold",
                        )
                    ]
                    completed.update((spec.spec, prec_label, kernel, target.target_id, s) for s in pending)
                    upsert_parquet(args.out, skip_rows, ACCURACY_TABLE)
                    print(
                        f"[{idx:02d}/{len(targets):02d}] {spec.spec} :: {target.target_id} -> SKIPPED ({reason})",
                        flush=True,
                    )
                    continue

                files = ensure_target_files(
                    manifest, target, cache_dir=cache_dir,
                    include_msa=loaded.spec.supports_msa, local_only=args.local_only,
                )
                job = build_job(
                    manifest, target, cache_dir=cache_dir,
                    use_msa=loaded.spec.supports_msa, local_only=args.local_only,
                )
                for seed in pending:
                    print(
                        f"[{idx:02d}/{len(targets):02d}] {spec.spec} :: {target.target_id} "
                        f"(seed={seed}, {target.category}/{target.tier}, {target.num_tokens} tok)...",
                        flush=True,
                    )
                    try:
                        rec = _run_target(
                            loaded, manifest, target, truth_path=files[target.truth_path], job=job,
                            precision=precision, kernel=kernel, num_samples=args.num_samples,
                            seed=seed, save_dir=args.save_structures_dir, env_info=env_info,
                        )
                    except Exception as exc:
                        if args.fail_fast:
                            raise
                        rec = _base_rec(
                            manifest, target, spec.spec, prec_label, kernel, seed,
                            args.num_samples, "error", env_info, f"{type(exc).__name__}: {exc}",
                        )
                        print(f"        -> ERROR: {rec['error']}", flush=True)
                    else:
                        t1 = rec["top1"]
                        print(
                            f"        -> {rec['wall_s']:.1f}s | lDDT={t1['lddt_ca']:.3f} | TM={t1['tm_score']:.3f} | "
                            f"DockQ={t1['dockq'] if t1['dockq'] is not None else '-'} | "
                            f"LigRMSD={t1['ligand_rmsd'] if t1['ligand_rmsd'] is not None else '-'} | "
                            f"pTM={t1['ptm'] if t1['ptm'] is not None else '-'}",
                            flush=True,
                        )
                        completed.add((spec.spec, prec_label, kernel, target.target_id, seed))
                    upsert_parquet(args.out, accuracy_record_to_rows(rec, runner="mufold"), ACCURACY_TABLE)

    print(f"Wrote benchmark Parquet to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
