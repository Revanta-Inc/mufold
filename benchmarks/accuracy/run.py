"""Benchmark runner executing ``mufold`` models across frozen accuracy suites -> JSONL + optional .bcif."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.accuracy.manifest import (
    DEFAULT_MANIFEST_PATH,
    Manifest,
    SuiteName,
    TargetSpec,
    build_job,
    default_cache_dir,
    ensure_target_files,
    load_manifest,
)
from benchmarks.accuracy.score import ScorerBackend, primary_rank_key, score_structure
from mufold.cif import write_bcif
from mufold.cli.models import LoadedModel, ModelSpec, resolve_model, run_predict, start_load
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision
from mufold.prediction import Sample

_EXTRA_MODELS: dict[str, ModelSpec] = {
    "bioemu2": ModelSpec("bioemu2", "bioemu2", None, True, "BioEmu2 preview"),
    "protenix2": ModelSpec("protenix2", "protenix2", "protenix-v2", True, "Protenix-v2"),
}


def _resolve_benchmark_model(name: str) -> ModelSpec:
    key = name.strip().lower()
    if key in _EXTRA_MODELS:
        return _EXTRA_MODELS[key]
    return resolve_model(name)


def _target_unsupported_reason(spec: ModelSpec, target: TargetSpec) -> str | None:
    if spec.family == "bioemu2" and (target.has_ligands or target.has_nucleic_acid):
        return "bioemu2 supports protein-only complexes"
    return None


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


def _runtime_info() -> dict[str, str]:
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


def _sample_confidence(sample: Sample) -> dict[str, float | None]:
    mean_plddt: float | None = None
    if sample.plddt_atom is not None and len(sample.plddt_atom) > 0:
        mean_plddt = round(float(np.mean(sample.plddt_atom)), 4)
    elif sample.plddt_token is not None and len(sample.plddt_token) > 0:
        mean_plddt = round(float(np.mean(sample.plddt_token)), 4)
    return {
        "ptm": None if sample.ptm is None else round(float(sample.ptm), 4),
        "iptm": None if sample.iptm is None else round(float(sample.iptm), 4),
        "mean_plddt": mean_plddt,
        "ranking_score": None if sample.ranking_score is None else round(float(sample.ranking_score), 4),
    }


def _run_target(
    loaded: LoadedModel,
    manifest: Manifest,
    target: TargetSpec,
    *,
    truth_path: Path,
    job: Any,
    precision: Precision | None,
    kernel: TriangleKernel,
    num_samples: int,
    seed: int,
    scorer: ScorerBackend,
    save_dir: Path | None,
    env_info: dict[str, str],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prediction = run_predict(
        loaded,
        job,
        key=seed,
        num_samples=num_samples,
        kernel=kernel,
        precision=precision,
    )
    wall_s = time.perf_counter() - t0

    samples = list(prediction.samples())
    ranking = [int(idx) for idx in np.asarray(prediction.ranking).tolist()]
    if not ranking:
        ranking = list(range(len(samples)))
    best_idx = int(prediction.best)

    sample_scores = []
    sample_confs = []
    for sample in samples:
        sample_scores.append(score_structure(truth_path, sample.atoms, target=target, scorer=scorer))
        sample_confs.append(_sample_confidence(sample))

    if save_dir is not None:
        target_out = save_dir / target.target_id / f"seed_{seed}"
        target_out.mkdir(parents=True, exist_ok=True)
        for s_idx, s in enumerate(samples):
            write_bcif(
                s.atoms,
                target_out / f"sample_{s_idx}.bcif",
                name=f"{target.target_id}_seed{seed}_s{s_idx}",
                components=s.components,
            )

    top1_score = sample_scores[best_idx]
    top1_conf = sample_confs[best_idx]
    best5_idx = max(range(len(sample_scores)), key=lambda i: primary_rank_key(target.category, sample_scores[i]))
    best5_score = sample_scores[best5_idx]

    return {
        "schema_version": manifest.schema_version,
        "timestamp": datetime.now(UTC).isoformat(),
        "status": "ok",
        "target_id": target.target_id,
        "pdb_id": target.pdb_id,
        "category": target.category,
        "tier": target.tier,
        "smoke": target.smoke,
        "num_tokens": target.num_tokens,
        "model": loaded.spec.spec,
        "precision": precision or "default",
        "kernel": kernel,
        "scorer": scorer,
        "seed": seed,
        "num_samples": len(samples),
        "wall_s": round(wall_s, 3),
        **env_info,
        "top1": {**top1_score.to_dict(), **top1_conf},
        "best5": {**best5_score.to_dict(), **sample_confs[best5_idx]},
        "samples": [{**sc.to_dict(), **cf} for sc, cf in zip(sample_scores, sample_confs, strict=True)],
        "ranking": ranking,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run structural accuracy benchmark across mufold models.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Path to manifest.json.")
    parser.add_argument("--suite", choices=("smoke", "full"), default="smoke", help="Target suite to run.")
    parser.add_argument("--targets", type=str, default=None, help="Optional comma-separated target IDs.")
    parser.add_argument("--categories", type=str, default=None, help="Optional comma-separated category filter.")
    parser.add_argument("--models", type=str, default="boltz2", help="Comma-separated model specs.")
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default=None, help="Precision mode.")
    parser.add_argument("--kernel", choices=("auto", "xla", "highpairformer"), default="auto", help="Triangle kernel.")
    parser.add_argument("--num-samples", type=int, default=5, help="Diffusion samples per target.")
    parser.add_argument("--seed", type=int, default=42, help="Single random seed (shorthand when --seeds is omitted).")
    parser.add_argument(
        "--seeds", type=str, default=None, help="Optional comma-separated random seeds (e.g. 42,43,44)."
    )
    parser.add_argument("--scorer", choices=("builtin", "ost"), default="builtin", help="Scorer backend.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Frozen bundle cache directory.")
    parser.add_argument("--weights", type=str, default=None, help="Optional weights directory override.")
    parser.add_argument("--save-structures-dir", type=Path, default=None, help="Optional dir to save predicted .bcif.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL records path.")
    parser.add_argument(
        "--resume", action="store_true", help="Skip (model, precision, kernel, target, seed) already in --out."
    )
    parser.add_argument("--local-only", action="store_true", help="Fail instead of downloading frozen bundle files.")
    parser.add_argument("--fail-fast", action="store_true", help="Abort immediately on target prediction errors.")
    return parser.parse_args(argv)


def _load_completed_keys(path: Path) -> set[tuple[str, str, str, str, int]]:
    """Read valid records from ``path``, sanitizing any truncated partial line from preemption."""
    completed: set[tuple[str, str, str, str, int]] = set()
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
        valid_lines.append(text)
        if rec.get("status") in ("ok", "skipped"):
            completed.add(
                (
                    str(rec.get("model", "")),
                    str(rec.get("precision", "default")),
                    str(rec.get("kernel", "")),
                    str(rec.get("target_id", "")),
                    int(rec.get("seed", 0)),
                )
            )
    if dirty:
        path.write_text(("".join(f"{ln}\n" for ln in valid_lines)), encoding="utf-8")
    return completed


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest: Manifest = load_manifest(args.manifest)
    cache_dir = default_cache_dir() if args.cache_dir is None else args.cache_dir.expanduser()
    wanted_targets = [t.strip() for t in args.targets.split(",") if t.strip()] if args.targets else None
    wanted_cats = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
    suite: SuiteName = args.suite
    targets = manifest.select(suite=suite, targets=wanted_targets, categories=wanted_cats)
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else [int(args.seed)]

    env_info = _runtime_info()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    precision: Precision | None = args.precision
    precision_label = precision or "default"
    kernel: TriangleKernel = args.kernel
    completed = _load_completed_keys(args.out) if args.resume else set()
    open_mode = "a" if args.resume and args.out.is_file() else "w"

    with args.out.open(open_mode, encoding="utf-8") as handle:
        for model_name in model_names:
            spec = _resolve_benchmark_model(model_name)
            pending_any = any(
                (spec.spec, precision_label, kernel, target.target_id, seed) not in completed
                for target in targets
                for seed in seeds
            )
            if not pending_any:
                print(
                    f"=== Skipping {spec.spec} ({precision_label}, {kernel}): all records complete ===",
                    flush=True,
                )
                continue
            print(
                f"=== Loading {spec.spec} (precision={precision_label}, kernel={kernel}, "
                f"seeds={seeds}, hpf={env_info['hpf_backend']}, device={env_info['device']}) ===",
                flush=True,
            )
            with start_load(spec, weights=args.weights, precision=precision) as loaded:
                for idx, target in enumerate(targets, start=1):
                    pending_seeds = [
                        s for s in seeds if (spec.spec, precision_label, kernel, target.target_id, s) not in completed
                    ]
                    if not pending_seeds:
                        continue
                    skip_reason = _target_unsupported_reason(spec, target)
                    if skip_reason is not None:
                        for seed in pending_seeds:
                            record = {
                                "schema_version": manifest.schema_version,
                                "timestamp": datetime.now(UTC).isoformat(),
                                "status": "skipped",
                                "skip_reason": skip_reason,
                                "target_id": target.target_id,
                                "pdb_id": target.pdb_id,
                                "category": target.category,
                                "tier": target.tier,
                                "smoke": target.smoke,
                                "num_tokens": target.num_tokens,
                                "model": spec.spec,
                                "precision": precision_label,
                                "kernel": kernel,
                                "seed": seed,
                                **env_info,
                            }
                            handle.write(json.dumps(record) + "\n")
                            handle.flush()
                            os.fsync(handle.fileno())
                            completed.add((spec.spec, precision_label, kernel, target.target_id, seed))
                        print(
                            f"[{idx:02d}/{len(targets):02d}] {spec.spec} :: {target.target_id} "
                            f"-> SKIPPED ({skip_reason})",
                            flush=True,
                        )
                        continue

                    files = ensure_target_files(
                        manifest,
                        target,
                        cache_dir=cache_dir,
                        include_msa=loaded.spec.supports_msa,
                        local_only=args.local_only,
                    )
                    truth_path = files[target.truth_path]
                    job = build_job(
                        manifest,
                        target,
                        cache_dir=cache_dir,
                        use_msa=loaded.spec.supports_msa,
                        local_only=args.local_only,
                    )
                    for seed in pending_seeds:
                        print(
                            f"[{idx:02d}/{len(targets):02d}] {spec.spec} :: {target.target_id} "
                            f"(seed={seed}, {target.category}/{target.tier}, {target.num_tokens} tok)...",
                            flush=True,
                        )
                        try:
                            record = _run_target(
                                loaded,
                                manifest,
                                target,
                                truth_path=truth_path,
                                job=job,
                                precision=precision,
                                kernel=kernel,
                                num_samples=args.num_samples,
                                seed=seed,
                                scorer=args.scorer,
                                save_dir=args.save_structures_dir,
                                env_info=env_info,
                            )
                        except Exception as exc:
                            if args.fail_fast:
                                raise
                            record = {
                                "schema_version": manifest.schema_version,
                                "timestamp": datetime.now(UTC).isoformat(),
                                "status": "error",
                                "error": f"{type(exc).__name__}: {exc}",
                                "target_id": target.target_id,
                                "pdb_id": target.pdb_id,
                                "category": target.category,
                                "tier": target.tier,
                                "smoke": target.smoke,
                                "num_tokens": target.num_tokens,
                                "model": spec.spec,
                                "precision": precision_label,
                                "kernel": kernel,
                                "seed": seed,
                                **env_info,
                            }
                            print(f"        -> ERROR: {record['error']}", flush=True)
                        else:
                            t1 = record["top1"]
                            print(
                                f"        -> {record['wall_s']:.1f}s | lDDT={t1['lddt_ca']:.3f} | "
                                f"TM={t1['tm_score']:.3f} | "
                                f"DockQ={t1['dockq'] if t1['dockq'] is not None else '-'} | "
                                f"LigRMSD={t1['ligand_rmsd'] if t1['ligand_rmsd'] is not None else '-'} | "
                                f"pTM={t1['ptm'] if t1['ptm'] is not None else '-'}",
                                flush=True,
                            )
                            completed.add((spec.spec, precision_label, kernel, target.target_id, seed))
                        handle.write(json.dumps(record) + "\n")
                        handle.flush()
                        os.fsync(handle.fileno())
    print(f"Wrote benchmark records to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
