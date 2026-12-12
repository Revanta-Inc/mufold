"""Upstream PyTorch Boltz-2 runner (``jwohlwend/boltz``) -> normalized multi-seed CIF + confidence.json.

Install on Linux CUDA:
    uv venv .venv-boltz2 --python 3.12
    uv pip install --python .venv-boltz2/bin/python 'boltz[cuda]'
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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

_MODEL_IDX_RE = re.compile(r"_model_(\d+)$")

_FP32_SHIM = """
import sys
import pytorch_lightning as pl

_orig_init = pl.Trainer.__init__
def _fp32_init(self, *args, **kwargs):
    kwargs["precision"] = "32-true"
    return _orig_init(self, *args, **kwargs)
pl.Trainer.__init__ = _fp32_init

from boltz.main import cli
sys.argv = ["boltz", *sys.argv[1:]]
cli()
""".strip()


def build_boltz_command(
    yaml_path: Path,
    work_dir: Path,
    *,
    precision: PrecisionMode,
    seed: int,
    num_samples: int,
    recycling_steps: int,
    sampling_steps: int,
    boltz_bin: str | None = None,
    python_bin: str | None = None,
    no_kernels: bool = False,
    cache_dir: Path | None = None,
) -> list[str]:
    """Construct the upstream Boltz-2 command for one ``(target, seed)`` run."""
    predict_args = [
        "predict",
        str(yaml_path),
        "--out_dir",
        str(work_dir),
        "--model",
        "boltz2",
        "--accelerator",
        "gpu",
        "--recycling_steps",
        str(recycling_steps),
        "--sampling_steps",
        str(sampling_steps),
        "--diffusion_samples",
        str(num_samples),
        "--seed",
        str(seed),
        "--output_format",
        "mmcif",
        "--override",
    ]
    if no_kernels:
        predict_args.append("--no_kernels")
    if cache_dir is not None:
        predict_args.extend(["--cache", str(cache_dir)])

    if precision == "fp32":
        py = python_bin or sys.executable
        return [py, "-c", _FP32_SHIM, *predict_args]

    exe = boltz_bin or shutil.which("boltz") or "boltz"
    return [exe, *predict_args]


def collect_boltz_samples(work_dir: Path, target_id: str) -> list[SampleOutput]:
    """Locate Boltz-2 prediction ``.cif`` and ``confidence_*.json`` files inside ``work_dir``."""
    pred_dirs = sorted(work_dir.glob(f"boltz_results_*/predictions/{target_id}"))
    search_root = pred_dirs[0] if pred_dirs else work_dir
    cif_files = sorted(search_root.rglob("*.cif"))
    samples: list[SampleOutput] = []
    for fallback_idx, cif_path in enumerate(cif_files):
        match = _MODEL_IDX_RE.search(cif_path.stem)
        model_idx = int(match.group(1)) if match else fallback_idx
        conf_path = cif_path.parent / f"confidence_{cif_path.stem}.json"
        conf: dict[str, Any] = {}
        if conf_path.is_file():
            conf = json.loads(conf_path.read_text(encoding="utf-8"))
        samples.append(
            SampleOutput(
                source_path=cif_path,
                source_index=model_idx,
                ranking_score=coerce_float(conf.get("confidence_score")),
                ptm=coerce_float(conf.get("ptm")),
                iptm=coerce_float(conf.get("iptm")),
                mean_plddt=coerce_float(conf.get("complex_plddt")),
            )
        )
    return samples


def run(args: argparse.Namespace) -> int:
    precision = validate_precision("boltz2", args.precision)
    manifest_data = load_exported_manifest(args.inputs_dir, "boltz2")
    seeds, targets = resolve_seeds_and_targets(args, manifest_data)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = UPSTREAM_SPECS["boltz2"]
    for t_idx, target in enumerate(targets, start=1):
        tid = str(target["target_id"])
        yaml_path = Path(target["yaml_path"])
        for seed in seeds:
            if args.resume and is_seed_complete(out_dir, tid, seed, args.num_samples):
                print(f"[{t_idx:02d}/{len(targets):02d}] boltz2({precision}) {tid} seed={seed}: SKIP (complete)")
                continue

            with tempfile.TemporaryDirectory(prefix=f"boltz2_{tid}_s{seed}_") as tmp:
                work_dir = Path(tmp)
                cmd = build_boltz_command(
                    yaml_path,
                    work_dir,
                    precision=precision,
                    seed=seed,
                    num_samples=args.num_samples,
                    recycling_steps=args.recycling_steps,
                    sampling_steps=args.sampling_steps,
                    boltz_bin=args.boltz_bin,
                    python_bin=args.python_bin,
                    no_kernels=args.no_kernels,
                    cache_dir=args.boltz_cache,
                )
                if args.dry_run:
                    print(f"[DRY-RUN] {tid} seed={seed}: {' '.join(cmd)}")
                    continue

                print(
                    f"[{t_idx:02d}/{len(targets):02d}] boltz2({precision}) {tid} seed={seed} "
                    f"(recycles={args.recycling_steps}, steps={args.sampling_steps}, n={args.num_samples})...",
                    flush=True,
                )
                t0 = time.perf_counter()
                subprocess.run(cmd, check=True)
                wall_s = time.perf_counter() - t0

                samples = collect_boltz_samples(work_dir, tid)
                write_seed_outputs(
                    out_dir,
                    target_id=tid,
                    model=spec.model,
                    precision=precision,
                    seed=seed,
                    wall_s=wall_s,
                    samples=samples,
                )
                print(f"        -> done in {wall_s:.1f}s ({len(samples)} samples)", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    spec = UPSTREAM_SPECS["boltz2"]
    parser = argparse.ArgumentParser(description="Run upstream PyTorch Boltz-2 on exported frozen inputs.")
    add_common_args(parser, default_precision=spec.default_precision)
    parser.add_argument(
        "--recycling-steps", type=int, default=spec.recycling_steps, help="Recycling steps (default 3)."
    )
    parser.add_argument("--sampling-steps", type=int, default=spec.sampling_steps, help="Sampling steps (default 200).")
    parser.add_argument("--boltz-bin", type=str, default=None, help="Path to upstream `boltz` executable.")
    parser.add_argument("--python-bin", type=str, default=None, help="Python executable for fp32 Trainer shim.")
    parser.add_argument("--boltz-cache", type=Path, default=None, help="Optional Boltz checkpoint/CCD cache dir.")
    parser.add_argument("--no-kernels", action="store_true", help="Pass --no_kernels to Boltz-2.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
