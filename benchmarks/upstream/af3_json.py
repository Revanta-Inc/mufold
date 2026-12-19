"""Shared runner for AF3/Protenix-JSON upstream models (``protenix2``, ``opendde2``, ``mol1``)."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from upstream._common import (
    UPSTREAM_SPECS,
    PrecisionMode,
    SampleOutput,
    add_common_args,
    collect_cif_samples,
    is_seed_complete,
    prepare_run,
    write_seed_outputs,
)

type AF3Family = Literal["protenix2", "opendde2", "mol1"]

_SAMPLE_IDX_RE = re.compile(r"sample_(\d+)$")
_CLI_BIN: dict[AF3Family, str] = {"protenix2": "protenix", "opendde2": "opendde", "mol1": "mol"}
_MODEL_NAME: dict[AF3Family, str] = {"protenix2": "protenix-v2", "opendde2": "opendde_v2", "mol1": "mol-1-base"}
_DATA_ENV: dict[AF3Family, str] = {
    "opendde2": "OPENDDE_ROOT_DIR",
    "mol1": "MOL_ROOT_DIR",
    "protenix2": "PROTENIX_DATA_ROOT_DIR",
}


def build_af3_command(
    family: AF3Family,
    job_json: Path,
    work_dir: Path,
    *,
    precision: PrecisionMode,
    seeds: Sequence[int],
    num_samples: int,
    cycles: int,
    steps: int,
    model_name: str,
    cli_bin: str | None = None,
    checkpoint: Path | None = None,
    docker_image: str | None = None,
    data_dir: Path | None = None,
    extra_mounts: Sequence[Path] = (),
) -> list[str]:
    tail = [
        "--dtype",
        precision,
        "--seeds",
        ",".join(map(str, seeds)),
        "--sample",
        str(num_samples),
        "--cycle",
        str(cycles),
        "--step",
        str(steps),
        "--use_msa",
        "true",
        "--use_template",
        "false",
    ]
    if family == "protenix2":
        exe = cli_bin or shutil.which("protenix") or _CLI_BIN[family]
        return [exe, "pred", "--input", str(job_json), "--out_dir", str(work_dir), "--model_name", model_name, *tail]

    if family == "opendde2":
        exe = "opendde" if docker_image else (cli_bin or shutil.which("opendde") or "opendde")
        inner = [
            exe,
            "pred",
            "-i",
            str(job_json),
            "-o",
            str(work_dir),
            "-n",
            model_name,
            *tail,
            "--use_rna_msa",
            "false",
        ]
        if not docker_image:
            return inner
        seen: set[Path] = set()
        mounts: list[str] = []
        candidates = (
            (job_json.parent.resolve(), True),
            (work_dir.resolve(), False),
            *((p.resolve(), True) for p in extra_mounts if p.is_dir()),
            (Path.home() / ".cache", True),
        )
        for mpath, ro in candidates:
            if mpath.is_dir() and mpath not in seen:
                seen.add(mpath)
                mounts.extend(["-v", f"{mpath}:{mpath}{':ro' if ro else ''}"])
        if data_dir is not None:
            mounts.extend(["-v", f"{data_dir.resolve()}:/opendde_data:ro"])
        return ["docker", "run", "--rm", "--gpus", "all", *mounts, docker_image, *inner]

    exe = cli_bin or shutil.which("mol") or _CLI_BIN[family]
    cmd = [exe, "pred", "-i", str(job_json), "-o", str(work_dir), *tail]
    if checkpoint is not None:
        cmd.extend(["--load_checkpoint_path", str(checkpoint)])
    return cmd


def collect_af3_samples(work_dir: Path, target_id: str, seed: int) -> list[SampleOutput]:
    tdir = work_dir / target_id
    dirs = (tdir / f"seed_{seed}" / "predictions", tdir / f"seed_{seed}", tdir / "predictions")
    root = next((d for d in dirs if d.is_dir()), None)
    prefix = f"{target_id}_seed_{seed}_"
    cifs = (
        sorted(root.rglob("*.cif")) if root else sorted(p for p in work_dir.rglob("*.cif") if p.stem.startswith(prefix))
    )
    return collect_cif_samples(
        cifs,
        lambda cif, idx: (
            cif.parent / f"{cif.stem.replace('_sample_', '_summary_confidence_sample_')}.json",
            cif.parent / f"summary_confidence_sample_{idx}.json",
            cif.with_suffix(".json"),
        ),
        index_re=_SAMPLE_IDX_RE,
    )


def _load_job(family: AF3Family, target: dict[str, Any], all_jobs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    tid = str(target["target_id"])
    if tid in all_jobs:
        return dict(all_jobs[tid])
    if seed_jsons := target.get("seed_jsons"):
        loaded = json.loads(Path(next(iter(seed_jsons.values()))).read_text(encoding="utf-8"))
        if isinstance(loaded, list) and loaded:
            return dict(loaded[0])
    raise FileNotFoundError(f"{family}: missing exported job JSON for {tid}; re-run export_inputs --models {family}")


def run_family(family: AF3Family, args: argparse.Namespace) -> int:
    precision, manifest, seeds, targets, out_dir = prepare_run(family, args)
    all_jobs: dict[str, dict[str, Any]] = {}
    if (all_path := manifest.get("all_targets_json")) and Path(all_path).is_file():
        loaded = json.loads(Path(all_path).read_text(encoding="utf-8"))
        all_jobs = {str(e["name"]): e for e in loaded if isinstance(e, dict) and e.get("name")}

    env = os.environ.copy()
    if family == "opendde2" and precision == "fp32":
        env.setdefault("OPENDDE_KERNEL", "0")
        env.setdefault("LIFERNEL_BACKEND", "torch")
    if family == "mol1" and shutil.which("nvcc") is None:
        env.setdefault("LAYERNORM_TYPE", "torch")
    if args.data_dir is not None:
        env[_DATA_ENV[family]] = str(args.data_dir.expanduser().resolve())

    # Group pending targets by remaining seed tuple -> 1 CLI process for all targets & seeds.
    batches: dict[tuple[int, ...], list[dict[str, Any]]] = {}
    for target in targets:
        tid = str(target["target_id"])
        pending = tuple(s for s in seeds if not (args.resume and is_seed_complete(out_dir, tid, s, args.num_samples)))
        if not pending:
            print(f"{family}({precision}) {tid}: SKIP (all seeds complete)")
        else:
            batches.setdefault(pending, []).append(target)

    for bseeds, btargets in batches.items():
        tids = [str(t["target_id"]) for t in btargets]
        with tempfile.TemporaryDirectory(prefix=f"{family}_batch_") as tmp:
            batch_json, work_dir = Path(tmp) / "batch_targets.json", Path(tmp) / "out"
            work_dir.mkdir(parents=True, exist_ok=True)
            entries = [{**_load_job(family, t, all_jobs), "modelSeeds": list(bseeds)} for t in btargets]
            batch_json.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
            cmd = build_af3_command(
                family,
                batch_json,
                work_dir,
                precision=precision,
                seeds=bseeds,
                num_samples=args.num_samples,
                cycles=args.cycles,
                steps=args.sampling_steps,
                model_name=args.model_name,
                cli_bin=args.cli_bin,
                checkpoint=args.checkpoint,
                docker_image=args.docker_image,
                data_dir=args.data_dir,
                extra_mounts=(args.inputs_dir.expanduser(),),
            )
            if args.dry_run:
                print(f"[DRY-RUN] {family}({precision}) {len(tids)} targets x {len(bseeds)} seeds: {' '.join(cmd)}")
                continue
            print(f"=== {family}({precision}) batch: {len(tids)} target(s) x seeds={list(bseeds)} ===", flush=True)
            t0 = time.perf_counter()
            subprocess.run(cmd, check=True, env=env)
            wall_s = time.perf_counter() - t0
            per_run = wall_s / max(1, len(tids) * len(bseeds))
            for tid in tids:
                for seed in bseeds:
                    write_seed_outputs(
                        out_dir,
                        target_id=tid,
                        model=family,
                        precision=precision,
                        seed=seed,
                        wall_s=per_run,
                        samples=collect_af3_samples(work_dir, tid, seed),
                    )
            print(f"    -> batch done in {wall_s:.1f}s ({len(tids) * len(bseeds)} target-seeds)", flush=True)
    return 0


def build_family_parser(family: AF3Family) -> argparse.ArgumentParser:
    spec = UPSTREAM_SPECS[family]
    p = argparse.ArgumentParser(description=f"Run upstream PyTorch {family} on exported frozen inputs.")
    add_common_args(p, default_precision=spec.default_precision)
    p.add_argument("--model-name", type=str, default=_MODEL_NAME[family])
    p.add_argument("--cycles", type=int, default=spec.recycling_steps + 1)
    p.add_argument("--sampling-steps", type=int, default=spec.sampling_steps)
    p.add_argument("--cli-bin", type=str, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--docker-image", type=str, default=None)
    return p


def main_family(family: AF3Family, argv: Sequence[str] | None = None) -> int:
    return run_family(family, build_family_parser(family).parse_args(argv))
