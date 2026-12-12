"""Upstream PyTorch Promera runner (``bjing2016/promera``).

Install on Linux CUDA:
    git clone https://github.com/bjing2016/promera
    uv venv .venv-promera --python 3.12
    uv pip install --python .venv-promera/bin/python -e promera

Consumes exported ``tinyprot`` schema JSONs and pre-populated ``TINYPROT_CACHE``
(``<sha256(seq + '\\n')>.a3m.gz``) so zero live MSA server calls occur.
Supports ``bf16`` (``amp=bf16``) and ``fp32`` (``amp=false``).
"""

from __future__ import annotations

import argparse
import json
import os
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

_SAMPLE_NUM_RE = re.compile(r"(\d+)$")


def build_promera_command(
    stage_dir: Path,
    work_dir: Path,
    *,
    precision: PrecisionMode,
    seed: int,
    num_samples: int,
    python_bin: str | None = None,
    extra_overrides: Sequence[str] = (),
) -> list[str]:
    """Construct the ``python -m promera`` invocation for one ``(target, seed)``."""
    py = python_bin or sys.executable
    amp_arg = "amp=bf16" if precision == "bf16" else "amp=null"
    return [
        py,
        "-m",
        "promera",
        f"input={stage_dir}",
        f"output={work_dir}",
        f"diffusion_samples={num_samples}",
        f"seed={seed}",
        "assert_msa=False",
        amp_arg,
        *extra_overrides,
    ]


def collect_promera_samples(work_dir: Path) -> list[SampleOutput]:
    """Collect Promera ``.cif`` predictions and companion ``*_conf.json`` confidence files."""
    cif_files = sorted(work_dir.rglob("*.cif"))
    samples: list[SampleOutput] = []
    for fallback_idx, cif_path in enumerate(cif_files):
        match = _SAMPLE_NUM_RE.search(cif_path.stem)
        sample_idx = int(match.group(1)) if match else fallback_idx
        conf: dict[str, Any] = {}
        for candidate in (
            cif_path.parent / f"{cif_path.stem}_conf.json",
            cif_path.with_suffix(".json"),
            cif_path.parent / f"{cif_path.stem}_confidence.json",
            cif_path.parent / "confidence.json",
        ):
            if candidate.is_file():
                conf = json.loads(candidate.read_text(encoding="utf-8"))
                break
        ptm = coerce_float(conf.get("complex_ptm"))
        if ptm is None:
            ptm = coerce_float(conf.get("ptm"))
        iptm = coerce_float(conf.get("complex_iptm"))
        if iptm is None:
            iptm = coerce_float(conf.get("iptm"))
        plddt = coerce_float(conf.get("complex_plddt"))
        if plddt is None:
            plddt = coerce_float(conf.get("plddt"))
        if plddt is None:
            plddt = coerce_float(conf.get("mean_plddt"))
        ranking = coerce_float(conf.get("ranking_score"))
        if ranking is None:
            ranking = coerce_float(conf.get("confidence_score"))
        if ranking is None and ptm is not None:
            ranking = (0.8 * iptm + 0.2 * ptm) if iptm is not None else ptm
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


def run(args: argparse.Namespace) -> int:
    precision = validate_precision("promera", args.precision)
    manifest_data = load_exported_manifest(args.inputs_dir, "promera")
    seeds, targets = resolve_seeds_and_targets(args, manifest_data)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tinyprot_cache = manifest_data.get("tinyprot_cache_dir")
    env = os.environ.copy()
    if tinyprot_cache:
        env["TINYPROT_CACHE"] = str(Path(tinyprot_cache).resolve())

    for t_idx, target in enumerate(targets, start=1):
        tid = str(target["target_id"])
        schema_path = Path(target["schema_path"])
        for seed in seeds:
            if args.resume and is_seed_complete(out_dir, tid, seed, args.num_samples):
                print(f"[{t_idx:02d}/{len(targets):02d}] promera({precision}) {tid} seed={seed}: SKIP (complete)")
                continue

            with tempfile.TemporaryDirectory(prefix=f"promera_{tid}_s{seed}_") as tmp:
                tmp_path = Path(tmp)
                stage_dir = tmp_path / "schemas"
                work_dir = tmp_path / "out"
                stage_dir.mkdir(parents=True, exist_ok=True)
                work_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(schema_path, stage_dir / schema_path.name)

                cmd = build_promera_command(
                    stage_dir,
                    work_dir,
                    precision=precision,
                    seed=seed,
                    num_samples=args.num_samples,
                    python_bin=args.python_bin,
                    extra_overrides=args.override or (),
                )
                if args.dry_run:
                    print(f"[DRY-RUN] {tid} seed={seed} (TINYPROT_CACHE={tinyprot_cache}): {' '.join(cmd)}")
                    continue

                print(
                    f"[{t_idx:02d}/{len(targets):02d}] promera({precision}) {tid} "
                    f"seed={seed} (n={args.num_samples})...",
                    flush=True,
                )
                t0 = time.perf_counter()
                subprocess.run(cmd, check=True, env=env)
                wall_s = time.perf_counter() - t0

                samples = collect_promera_samples(work_dir)
                write_seed_outputs(
                    out_dir,
                    target_id=tid,
                    model="promera",
                    precision=precision,
                    seed=seed,
                    wall_s=wall_s,
                    samples=samples,
                )
                print(f"        -> done in {wall_s:.1f}s ({len(samples)} samples)", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    spec = UPSTREAM_SPECS["promera"]
    parser = argparse.ArgumentParser(description="Run upstream PyTorch Promera on exported frozen inputs.")
    add_common_args(parser, default_precision=spec.default_precision)
    parser.add_argument("--python-bin", type=str, default=None, help="Python executable inside Promera venv.")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Additional Promera key=value override (repeatable).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
