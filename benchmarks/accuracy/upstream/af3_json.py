"""Shared runner for AF3/Protenix-JSON upstream models (``protenix2``, ``opendde2``, ``mol1``).

All three models share the Protenix-derived AF3 JSON input schema and prediction output layout:
``<work_dir>/<target_id>/seed_<seed>/predictions/<target_id>_seed_<seed>_sample_{i}.cif`` +
``..._summary_confidence_sample_{i}.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

from benchmarks.accuracy.upstream._common import (
    UPSTREAM_SPECS,
    PrecisionMode,
    SampleOutput,
    add_common_args,
    coerce_float,
    is_seed_complete,
    load_exported_manifest,
    resolve_seeds_and_targets,
    validate_precision,
    write_seed_outputs,
)

type AF3Family = Literal["protenix2", "opendde2", "mol1"]

_SAMPLE_IDX_RE = re.compile(r"sample_(\d+)$")

_DEFAULT_CLI_BIN: dict[AF3Family, str] = {
    "protenix2": "protenix",
    "opendde2": "opendde",
    "mol1": "mol",
}
_DEFAULT_MODEL_NAME: dict[AF3Family, str] = {
    "protenix2": "protenix-v2",
    "opendde2": "opendde_v2",
    "mol1": "mol-1-base",
}


def build_af3_command(
    family: AF3Family,
    job_json: Path,
    work_dir: Path,
    *,
    precision: PrecisionMode,
    seed: int,
    num_samples: int,
    cycles: int,
    steps: int,
    model_name: str,
    cli_bin: str | None = None,
    checkpoint: Path | None = None,
    docker_image: str | None = None,
    data_dir: Path | None = None,
) -> list[str]:
    """Construct the native CLI invocation for ``protenix2``, ``opendde2``, or ``mol1``."""
    if family == "protenix2":
        exe = cli_bin or shutil.which("protenix") or _DEFAULT_CLI_BIN[family]
        cmd = [
            exe,
            "pred",
            "--input",
            str(job_json),
            "--out_dir",
            str(work_dir),
            "--model_name",
            model_name,
            "--dtype",
            precision,
            "--seeds",
            str(seed),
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
        return cmd

    if family == "opendde2":
        inner = [
            cli_bin or (shutil.which("opendde") or "opendde") if docker_image is None else "opendde",
            "pred",
            "-i",
            str(job_json),
            "-o",
            str(work_dir),
            "-n",
            model_name,
            "--dtype",
            precision,
            "--seeds",
            str(seed),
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
            "--use_rna_msa",
            "false",
        ]
        if docker_image:
            mounts = [
                "-v",
                f"{job_json.parent}:{job_json.parent}:ro",
                "-v",
                f"{work_dir}:{work_dir}",
            ]
            # Mount MSA cache root if referenced paths live outside job_json.parent.
            home_cache = Path.home() / ".cache"
            if home_cache.is_dir():
                mounts.extend(["-v", f"{home_cache}:{home_cache}:ro"])
            if data_dir is not None:
                mounts.extend(["-v", f"{data_dir.resolve()}:/opendde_data:ro"])
            return ["docker", "run", "--rm", "--gpus", "all", *mounts, docker_image, *inner]
        return inner

    # family == "mol1"
    exe = cli_bin or shutil.which("mol") or _DEFAULT_CLI_BIN[family]
    cmd = [
        exe,
        "pred",
        "-i",
        str(job_json),
        "-o",
        str(work_dir),
        "--dtype",
        precision,
        "--seeds",
        str(seed),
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
    if checkpoint is not None:
        cmd.extend(["--load_checkpoint_path", str(checkpoint)])
    return cmd


def _extract_confidence(conf: dict[str, Any]) -> tuple[float | None, float | None, float | None, float | None]:
    ranking = coerce_float(conf.get("ranking_score"))
    ptm = coerce_float(conf.get("ptm"))
    iptm = coerce_float(conf.get("iptm"))
    plddt = coerce_float(conf.get("plddt"))
    if plddt is None:
        plddt = coerce_float(conf.get("mean_plddt"))
    return ranking, ptm, iptm, plddt


def collect_af3_samples(work_dir: Path, target_id: str, seed: int) -> list[SampleOutput]:
    """Collect ``.cif`` predictions and ``summary_confidence_sample_*.json`` from ``work_dir``."""
    candidate_dirs = [
        work_dir / target_id / f"seed_{seed}" / "predictions",
        work_dir / target_id / "predictions",
        work_dir,
    ]
    search_root = next((d for d in candidate_dirs if d.is_dir()), work_dir)
    cif_files = sorted(search_root.rglob("*.cif"))
    samples: list[SampleOutput] = []

    for fallback_idx, cif_path in enumerate(cif_files):
        match = _SAMPLE_IDX_RE.search(cif_path.stem)
        sample_idx = int(match.group(1)) if match else fallback_idx

        conf_candidates = [
            cif_path.parent / f"{cif_path.stem.replace('_sample_', '_summary_confidence_sample_')}.json",
            cif_path.parent / f"summary_confidence_sample_{sample_idx}.json",
            cif_path.with_suffix(".json"),
        ]
        conf: dict[str, Any] = {}
        for cpath in conf_candidates:
            if cpath.is_file():
                conf = json.loads(cpath.read_text(encoding="utf-8"))
                break
        ranking, ptm, iptm, plddt = _extract_confidence(conf)
        samples.append(
            SampleOutput(
                source_path=cif_path,
                source_index=sample_idx,
                ranking_score=ranking,
                ptm=ptm,
                iptm=iptm,
                mean_plddt=plddt,
            )
        )
    return samples


def run_family(family: AF3Family, args: argparse.Namespace) -> int:
    precision = validate_precision(family, args.precision)
    manifest_data = load_exported_manifest(args.inputs_dir, family)
    seeds, targets = resolve_seeds_and_targets(args, manifest_data)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    if family == "opendde2" and precision == "fp32":
        # OpenDDE-Kernel's bioir/sm120 backend only supports bf16; preserve upstream FP32 path.
        env.setdefault("OPENDDE_KERNEL", "0")
        env.setdefault("LIFERNEL_BACKEND", "torch")
    if family == "mol1" and shutil.which("nvcc") is None:
        # Avoid JIT-compiling the custom fast_layernorm CUDA extension when nvcc is absent.
        env.setdefault("LAYERNORM_TYPE", "torch")
    if args.data_dir is not None:
        resolved_data = str(args.data_dir.expanduser().resolve())
        if family == "opendde2":
            env["OPENDDE_ROOT_DIR"] = resolved_data
        elif family == "mol1":
            env["MOL_ROOT_DIR"] = resolved_data
        else:
            env["PROTENIX_DATA_ROOT_DIR"] = resolved_data

    for t_idx, target in enumerate(targets, start=1):
        tid = str(target["target_id"])
        seed_jsons: dict[str, str] = target.get("seed_jsons", {})
        for seed in seeds:
            if args.resume and is_seed_complete(out_dir, tid, seed, args.num_samples):
                print(f"[{t_idx:02d}/{len(targets):02d}] {family}({precision}) {tid} seed={seed}: SKIP (complete)")
                continue

            job_str = seed_jsons.get(str(seed))
            if job_str is None:
                raise FileNotFoundError(
                    f"{family}: missing exported job JSON for {tid} seed={seed}; "
                    f"re-export with --seeds including {seed}"
                )
            job_json = Path(job_str)

            with tempfile.TemporaryDirectory(prefix=f"{family}_{tid}_s{seed}_") as tmp:
                work_dir = Path(tmp)
                cmd = build_af3_command(
                    family,
                    job_json,
                    work_dir,
                    precision=precision,
                    seed=seed,
                    num_samples=args.num_samples,
                    cycles=args.cycles,
                    steps=args.sampling_steps,
                    model_name=args.model_name,
                    cli_bin=args.cli_bin,
                    checkpoint=args.checkpoint,
                    docker_image=args.docker_image,
                    data_dir=args.data_dir,
                )
                if args.dry_run:
                    print(f"[DRY-RUN] {tid} seed={seed}: {' '.join(cmd)}")
                    continue

                print(
                    f"[{t_idx:02d}/{len(targets):02d}] {family}({precision}) {tid} seed={seed} "
                    f"(cycles={args.cycles}, steps={args.sampling_steps}, n={args.num_samples})...",
                    flush=True,
                )
                t0 = time.perf_counter()
                subprocess.run(cmd, check=True, env=env)
                wall_s = time.perf_counter() - t0

                samples = collect_af3_samples(work_dir, tid, seed)
                write_seed_outputs(
                    out_dir,
                    target_id=tid,
                    model=family,
                    precision=precision,
                    seed=seed,
                    wall_s=wall_s,
                    samples=samples,
                )
                print(f"        -> done in {wall_s:.1f}s ({len(samples)} samples)", flush=True)
    return 0


def build_family_parser(family: AF3Family) -> argparse.ArgumentParser:
    spec = UPSTREAM_SPECS[family]
    parser = argparse.ArgumentParser(description=f"Run upstream PyTorch {family} on exported frozen inputs.")
    add_common_args(parser, default_precision=spec.default_precision)
    parser.add_argument(
        "--model-name",
        type=str,
        default=_DEFAULT_MODEL_NAME[family],
        help=f"Upstream checkpoint/model name (default: {_DEFAULT_MODEL_NAME[family]}).",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=spec.recycling_steps + 1,
        help=f"Total trunk passes N_cycle = recycling_steps + 1 (default: {spec.recycling_steps + 1}).",
    )
    parser.add_argument(
        "--sampling-steps",
        type=int,
        default=spec.sampling_steps,
        help=f"Diffusion sampling steps (default: {spec.sampling_steps}).",
    )
    parser.add_argument("--cli-bin", type=str, default=None, help=f"Path to upstream `{_DEFAULT_CLI_BIN[family]}` CLI.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional explicit checkpoint file path.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Optional runtime data/CCD root directory.")
    parser.add_argument(
        "--docker-image",
        type=str,
        default=None,
        help="Optional Docker image (e.g. aurekaresearch/opendde:v2) instead of local CLI.",
    )
    return parser
