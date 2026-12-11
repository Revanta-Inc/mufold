"""Upstream PyTorch Boltz-2 runner (``jwohlwend/boltz@v2.2.1``)."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from upstream._common import (
    UPSTREAM_SPECS,
    PrecisionMode,
    SampleOutput,
    add_common_args,
    coerce_float,
    load_first_json,
    run_per_seed_batch,
)

_MODEL_IDX_RE = re.compile(r"_model_(\d+)$")
_FP32_SHIM = (
    "import sys, pytorch_lightning as pl\n"
    "_o = pl.Trainer.__init__\n"
    "pl.Trainer.__init__ = lambda self, *a, **k: _o(self, *a, **{**k, 'precision': '32-true'})\n"
    "from boltz.main import cli; sys.argv = ['boltz', *sys.argv[1:]]; cli()"
)


def build_boltz_command(
    input_path: Path, work_dir: Path, *, precision: PrecisionMode, seed: int, num_samples: int,
    recycling_steps: int, sampling_steps: int, boltz_bin: str | None = None, python_bin: str | None = None,
    no_kernels: bool = False, cache_dir: Path | None = None,
) -> list[str]:
    args = [
        "predict", str(input_path), "--out_dir", str(work_dir), "--model", "boltz2", "--accelerator", "gpu",
        "--recycling_steps", str(recycling_steps), "--sampling_steps", str(sampling_steps),
        "--diffusion_samples", str(num_samples), "--seed", str(seed), "--output_format", "mmcif", "--override",
        *(("--no_kernels",) if no_kernels else ()),
        *(("--cache", str(cache_dir)) if cache_dir is not None else ()),
    ]
    if precision == "fp32":
        return [python_bin or sys.executable, "-c", _FP32_SHIM, *args]
    return [boltz_bin or shutil.which("boltz") or "boltz", *args]


def collect_boltz_samples(work_dir: Path, target_id: str) -> list[SampleOutput]:
    pred_dirs = sorted(work_dir.glob(f"boltz_results_*/predictions/{target_id}"))
    if pred_dirs:
        cifs = sorted(pred_dirs[0].rglob("*.cif"))
    else:
        cifs = sorted(p for p in work_dir.rglob("*.cif") if p.stem.startswith(f"{target_id}_"))
    out: list[SampleOutput] = []
    for i, cif in enumerate(cifs):
        m = _MODEL_IDX_RE.search(cif.stem)
        conf = load_first_json((cif.parent / f"confidence_{cif.stem}.json",))
        out.append(SampleOutput(
            cif, int(m.group(1)) if m else i,
            coerce_float(conf.get("confidence_score")), coerce_float(conf.get("ptm")),
            coerce_float(conf.get("iptm")), coerce_float(conf.get("complex_plddt")),
        ))
    return out


def run(args: argparse.Namespace) -> int:
    return run_per_seed_batch(
        "boltz2",
        args,
        stage_subdir="inputs",
        src_key="yaml_path",
        ext=".yaml",
        build_cmd=lambda stage, work, prec, seed: build_boltz_command(
            stage, work, precision=prec, seed=seed, num_samples=args.num_samples,
            recycling_steps=args.recycling_steps, sampling_steps=args.sampling_steps,
            boltz_bin=args.boltz_bin, python_bin=args.python_bin,
            no_kernels=args.no_kernels, cache_dir=args.boltz_cache,
        ),
        run_cmd=lambda cmd: subprocess.run(cmd, check=True),
        collect=collect_boltz_samples,
    )


def build_parser() -> argparse.ArgumentParser:
    spec = UPSTREAM_SPECS["boltz2"]
    p = argparse.ArgumentParser(description="Run upstream PyTorch Boltz-2 on exported frozen inputs.")
    add_common_args(p, default_precision=spec.default_precision)
    p.add_argument("--recycling-steps", type=int, default=spec.recycling_steps)
    p.add_argument("--sampling-steps", type=int, default=spec.sampling_steps)
    p.add_argument("--boltz-bin", type=str, default=None)
    p.add_argument("--python-bin", type=str, default=None)
    p.add_argument("--boltz-cache", type=Path, default=None)
    p.add_argument("--no-kernels", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
