"""Shared specs, CLI plumbing, resume checks, and output normalization for upstream runners."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
type PrecisionMode = Literal["bf16", "fp32"]
ALL_CATEGORIES: tuple[str, ...] = ("monomer", "multimer", "antibody_antigen", "protein_ligand", "protein_nucleic")
PROTEIN_ONLY_CATEGORIES: tuple[str, ...] = ("monomer", "multimer", "antibody_antigen")


def model_slug(model: str) -> str:
    return model.strip().lower().replace(":", "_")


def parse_seeds(raw: str) -> tuple[int, ...]:
    if not (seeds := tuple(int(p.strip()) for p in raw.split(",") if p.strip())):
        raise ValueError("at least one seed is required")
    return seeds


@dataclass(frozen=True, slots=True)
class UpstreamModelSpec:
    model: str
    family: str
    upstream_ref: str
    checkpoint: str
    precisions: tuple[PrecisionMode, ...]
    default_precision: PrecisionMode
    categories: tuple[str, ...]
    recycling_steps: int
    sampling_steps: int


def _spec(
    model: str,
    ref: str,
    checkpoint: str,
    recycles: int,
    *,
    family: str | None = None,
    categories: tuple[str, ...] = ALL_CATEGORIES,
    steps: int = 200,
    default_precision: PrecisionMode = "bf16",
) -> UpstreamModelSpec:
    return UpstreamModelSpec(
        model,
        family or model,
        ref,
        checkpoint,
        ("bf16", "fp32"),
        default_precision,
        categories,
        recycles,
        steps,
    )


UPSTREAM_SPECS: dict[str, UpstreamModelSpec] = {
    s.model: s
    for s in (
        _spec("boltz2", "cb04aeccdd480fd4db707f0bbafde538397fa2ac", "boltz-community/boltz-2 (boltz2_conf.ckpt)", 3),
        _spec("opendde2", "19bd569566c62e19879f1fd7cf77b55490336b69", "opendde_v2", 9),
        _spec(
            "protenix2", "2475421477ab414b571149ad4a875c390ff8a35d", "protenix-v2 (authorized private checkpoint)", 9
        ),
        _spec(
            "mol1",
            "442a4df50f0b299c52dc89d0fd30491cae39f0a8",
            "mol-1-base ($MOL_ROOT_DIR/checkpoint/mol-1-base.pt)",
            19,
        ),
        _spec("esmfold2", "0e49787c701f63416d39b0007a2ee4269e740620", "biohub/ESMFold2.1", 10),
        _spec(
            "esmfold2:fast",
            "0e49787c701f63416d39b0007a2ee4269e740620",
            "biohub/ESMFold2.1-Fast",
            10,
            family="esmfold2",
        ),
        _spec("promera", "0840973a339029ac5c6ee9aef6970c6df2585b21", "promera (default HuggingFace release)", 3),
        _spec(
            "bioemu2",
            "0d58383376d717fa0192ac02629256f8aeda095a",
            "bioemu2-preview",
            3,
            categories=PROTEIN_ONLY_CATEGORIES,
        ),
        _spec(
            "simplefold2",
            "79af3612c0aa8972e4133085bbca23434b0bfb29",
            "apple/simplefold2_3b (+ simplefold2_confidence)",
            0,
            default_precision="fp32",
        ),
    )
}


@dataclass(frozen=True, slots=True)
class SampleOutput:
    source_path: Path
    source_index: int
    ranking_score: float | None = None
    ptm: float | None = None
    iptm: float | None = None
    mean_plddt: float | None = None


def coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        num = float(value.item() if hasattr(value, "item") else value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def first_float(mapping: Mapping[str, Any], *keys: str) -> float | None:
    return next((v for k in keys if (v := coerce_float(mapping.get(k))) is not None), None)


def load_first_json(paths: Iterable[Path]) -> dict[str, Any]:
    for p in paths:
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


def default_ranking_score(
    ranking: float | None, ptm: float | None, iptm: float | None, *, use_iptm: bool = True
) -> float | None:
    if ranking is not None or ptm is None:
        return ranking
    return (0.8 * iptm + 0.2 * ptm) if (use_iptm and iptm is not None) else ptm


def sample_from_conf(
    cif: Path, source_index: int, conf: Mapping[str, Any], *, infer_ranking: bool = False
) -> SampleOutput:
    ptm = first_float(conf, "complex_ptm", "ptm")
    iptm = first_float(conf, "complex_iptm", "iptm")
    plddt = first_float(conf, "complex_plddt", "avg_plddt", "mean_plddt", "plddt")
    ranking = first_float(conf, "ranking_score", "confidence_score")
    if infer_ranking:
        ranking = default_ranking_score(ranking, ptm, iptm)
    return SampleOutput(cif, source_index, ranking, ptm, iptm, plddt)


def collect_cif_samples(
    cifs: Sequence[Path],
    conf_paths: Callable[[Path, int], Iterable[Path]],
    *,
    index_re: re.Pattern[str] | None = None,
    infer_ranking: bool = False,
) -> list[SampleOutput]:
    out: list[SampleOutput] = []
    for i, cif in enumerate(cifs):
        idx = int(m.group(1)) if (index_re is not None and (m := index_re.search(cif.stem))) else i
        out.append(sample_from_conf(cif, idx, load_first_json(conf_paths(cif, idx)), infer_ranking=infer_ranking))
    return out


def normalize_plddt(value: Any) -> float | None:
    return None if (n := coerce_float(value)) is None else max(0.0, min(1.0, n / 100.0 if n > 1.0 else n))


def normalize_unit_score(value: Any) -> float | None:
    return None if (n := coerce_float(value)) is None else round(n, 4)


def seed_dir(out_dir: Path, target_id: str, seed: int) -> Path:
    return out_dir / target_id / f"seed_{seed}"


def is_seed_complete(out_dir: Path, target_id: str, seed: int, num_samples: int) -> bool:
    conf = seed_dir(out_dir, target_id, seed) / "confidence.json"
    if not conf.is_file() or conf.stat().st_size == 0:
        return False
    files = [conf.with_name(s["file"]) for s in json.loads(conf.read_text(encoding="utf-8"))["samples"]]
    return len(files) == num_samples and all(p.is_file() and p.stat().st_size > 0 for p in files)


def write_seed_outputs(
    out_dir: Path,
    *,
    target_id: str,
    model: str,
    precision: PrecisionMode,
    seed: int,
    wall_s: float,
    samples: Sequence[SampleOutput],
) -> Path:
    if not samples:
        raise ValueError(f"{target_id} seed={seed}: no predicted CIF samples produced")
    ordered = (
        sorted(
            samples,
            key=lambda s: (s.ranking_score if s.ranking_score is not None else float("-inf"), -s.source_index),
            reverse=True,
        )
        if any(s.ranking_score is not None for s in samples)
        else sorted(samples, key=lambda s: s.source_index)
    )
    sdir = seed_dir(out_dir, target_id, seed)
    sdir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for idx, s in enumerate(ordered):
        dest = sdir / f"sample_{idx}.cif"
        if s.source_path.resolve() != dest.resolve():
            shutil.copy2(s.source_path, dest)
        plddt = normalize_plddt(s.mean_plddt)
        entries.append(
            {
                "sample_index": idx,
                "source_index": s.source_index,
                "file": dest.name,
                "ranking_score": normalize_unit_score(s.ranking_score),
                "ptm": normalize_unit_score(s.ptm),
                "iptm": normalize_unit_score(s.iptm),
                "mean_plddt": None if plddt is None else round(plddt, 4),
            }
        )
    payload = {
        "schema_version": 1,
        "target_id": target_id,
        "model": model.strip().lower(),
        "precision": precision,
        "seed": seed,
        "num_samples": len(entries),
        "wall_s": round(float(wall_s), 3),
        "samples": entries,
        "ranking": list(range(len(entries))),
    }
    conf_path = sdir / "confidence.json"
    conf_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return conf_path


def load_exported_manifest(inputs_dir: Path, model: str) -> dict[str, Any]:
    root = inputs_dir.expanduser().resolve()
    nested, direct = root / model_slug(model) / "targets.json", root / "targets.json"
    path = nested if nested.is_file() else direct
    if not path.is_file():
        raise FileNotFoundError(f"missing exported targets.json for {model!r}; looked at {nested} and {direct}")
    return json.loads(path.read_text(encoding="utf-8"))


def filter_exported_targets(
    manifest_data: dict[str, Any], *, suite: str = "full", targets: Sequence[str] | None = None
) -> list[dict[str, Any]]:
    rows = list(manifest_data.get("targets", []))
    if targets:
        wanted = {t.strip().lower() for t in targets if t.strip()}
        return [r for r in rows if str(r["target_id"]).lower() in wanted or str(r.get("pdb_id", "")).lower() in wanted]
    return [r for r in rows if bool(r.get("smoke"))] if suite == "smoke" else rows


def validate_precision(model: str, precision: str) -> PrecisionMode:
    if precision not in (precs := UPSTREAM_SPECS[model].precisions):
        raise ValueError(f"{model} supports precisions {precs}, got {precision!r}")
    return precision  # type: ignore[return-value]


def add_common_args(parser: argparse.ArgumentParser, *, default_precision: PrecisionMode = "bf16") -> None:
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default=default_precision)
    parser.add_argument("--seeds", type=str, default=",".join(map(str, DEFAULT_SEEDS)))
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--suite", choices=("smoke", "full"), default="full")
    parser.add_argument("--targets", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")


def resolve_seeds_and_targets(
    args: argparse.Namespace, manifest_data: dict[str, Any]
) -> tuple[tuple[int, ...], list[dict[str, Any]]]:
    wanted = [t.strip() for t in args.targets.split(",") if t.strip()] if args.targets else None
    return parse_seeds(args.seeds), filter_exported_targets(manifest_data, suite=args.suite, targets=wanted)


def prepare_run(
    model: str, args: argparse.Namespace
) -> tuple[PrecisionMode, dict[str, Any], tuple[int, ...], list[dict[str, Any]], Path]:
    precision = validate_precision(model, args.precision)
    manifest = load_exported_manifest(args.inputs_dir, model)
    seeds, targets = resolve_seeds_and_targets(args, manifest)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    return precision, manifest, seeds, targets, out_dir


def run_per_seed_batch(
    model: str,
    args: argparse.Namespace,
    *,
    stage_subdir: str,
    src_key: str,
    ext: str,
    build_cmd: Callable[[Path, Path, PrecisionMode, int], list[str]],
    run_cmd: Callable[[list[str]], Any],
    collect: Callable[[Path, str], list[SampleOutput]],
) -> int:
    """Run one CLI subprocess per seed, staging all pending target files into one directory."""
    precision, _, seeds, targets, out_dir = prepare_run(model, args)
    for seed in seeds:
        pending = [
            t
            for t in targets
            if not (args.resume and is_seed_complete(out_dir, str(t["target_id"]), seed, args.num_samples))
        ]
        if not pending:
            print(f"{model}({precision}) seed={seed}: SKIP (all targets complete)")
            continue
        with tempfile.TemporaryDirectory(prefix=f"{model}_s{seed}_") as tmp:
            stage_dir, work_dir = Path(tmp) / stage_subdir, Path(tmp) / "out"
            stage_dir.mkdir(parents=True)
            work_dir.mkdir(parents=True)
            for t in pending:
                shutil.copy2(Path(t[src_key]), stage_dir / f"{t['target_id']}{ext}")
            cmd = build_cmd(stage_dir, work_dir, precision, seed)
            if args.dry_run:
                print(f"[DRY-RUN] {model}({precision}) seed={seed} ({len(pending)} targets): {' '.join(cmd)}")
                continue
            print(f"=== {model}({precision}) seed={seed}: {len(pending)} target(s) ===", flush=True)
            t0 = time.perf_counter()
            run_cmd(cmd)
            wall_s = time.perf_counter() - t0
            for t in pending:
                tid = str(t["target_id"])
                write_seed_outputs(
                    out_dir,
                    target_id=tid,
                    model=model,
                    precision=precision,
                    seed=seed,
                    wall_s=wall_s / max(1, len(pending)),
                    samples=collect(work_dir, tid),
                )
            print(f"    -> seed={seed} done in {wall_s:.1f}s ({len(pending)} targets)", flush=True)
    return 0


def run_inprocess_targets(
    model: str,
    args: argparse.Namespace,
    *,
    dry_run_msg: Callable[[dict[str, Any], int, PrecisionMode], str],
    load_runtime: Callable[[PrecisionMode], Any],
    prepare_target: Callable[[Any, dict[str, Any]], Any],
    run_seed: Callable[[Any, Any, dict[str, Any], int, Path], list[SampleOutput]],
    include_setup_time: bool = False,
) -> int:
    """Run an in-process Python model across pending targets and seeds with resume/dry-run handling."""
    precision, _, seeds, targets, out_dir = prepare_run(model, args)
    if args.dry_run:
        for t in targets:
            tid = str(t["target_id"])
            for s in seeds:
                done = args.resume and is_seed_complete(out_dir, tid, s, args.num_samples)
                msg = "SKIP (complete)" if done else dry_run_msg(t, s, precision)
                print(f"[DRY-RUN] {model}({precision}) {tid} seed={s}: {msg}")
        return 0

    runtime, slug = load_runtime(precision), model_slug(model)
    for i, target in enumerate(targets, start=1):
        tid = str(target["target_id"])
        pending = [s for s in seeds if not (args.resume and is_seed_complete(out_dir, tid, s, args.num_samples))]
        if not pending:
            print(f"[{i:02d}/{len(targets):02d}] {model}({precision}) {tid}: SKIP (all seeds complete)")
            continue
        t_setup = time.perf_counter()
        ctx = prepare_target(runtime, target)
        setup_s = (time.perf_counter() - t_setup) if include_setup_time else 0.0
        for seed in pending:
            with tempfile.TemporaryDirectory(prefix=f"{slug}_{tid}_s{seed}_") as tmp:
                t0 = time.perf_counter()
                samples = run_seed(runtime, ctx, target, seed, Path(tmp))
                wall_s, setup_s = setup_s + (time.perf_counter() - t0), 0.0
                write_seed_outputs(
                    out_dir,
                    target_id=tid,
                    model=model,
                    precision=precision,
                    seed=seed,
                    wall_s=wall_s,
                    samples=samples,
                )
                print(
                    f"[{i:02d}/{len(targets):02d}] {model}({precision}) {tid} s={seed} "
                    f"{wall_s:.1f}s ({len(samples)} samples)",
                    flush=True,
                )
    return 0
