"""Upstream PyTorch Promera runner (``bjing2016/promera@0840973a3390``)."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from upstream._common import (
    UPSTREAM_SPECS,
    PrecisionMode,
    SampleOutput,
    add_common_args,
    first_float,
    load_exported_manifest,
    load_first_json,
    run_per_seed_batch,
)

_SAMPLE_NUM_RE = re.compile(r"(\d+)$")


def build_promera_command(
    stage_dir: Path, work_dir: Path, *, precision: PrecisionMode, seed: int,
    num_samples: int, python_bin: str | None = None, extra_overrides: Sequence[str] = (),
) -> list[str]:
    return [
        python_bin or sys.executable, "-m", "promera", f"input={stage_dir}", f"output={work_dir}",
        f"diffusion_samples={num_samples}", f"seed={seed}", "assert_msa=False",
        "amp=bf16" if precision == "bf16" else "amp=null", *extra_overrides,
    ]


def collect_promera_samples(work_dir: Path, target_id: str | None = None) -> list[SampleOutput]:
    if target_id is None:
        cifs = sorted(work_dir.rglob("*.cif"))
    elif (work_dir / target_id).is_dir():
        cifs = sorted((work_dir / target_id).rglob("*.cif"))
    else:
        prefixes = (f"{target_id}_", f"{target_id}-", f"{target_id}.")
        cifs = sorted(
            p for p in work_dir.rglob("*.cif")
            if p.parent.name == target_id or p.stem == target_id or p.stem.startswith(prefixes)
        )
    out: list[SampleOutput] = []
    for i, cif in enumerate(cifs):
        m = _SAMPLE_NUM_RE.search(cif.stem)
        conf = load_first_json((
            cif.parent / f"{cif.stem}_conf.json", cif.with_suffix(".json"),
            cif.parent / f"{cif.stem}_confidence.json", cif.parent / "confidence.json",
        ))
        ptm = first_float(conf, "complex_ptm", "ptm")
        iptm = first_float(conf, "complex_iptm", "iptm")
        plddt = first_float(conf, "complex_plddt", "plddt", "mean_plddt")
        ranking = first_float(conf, "ranking_score", "confidence_score")
        if ranking is None and ptm is not None:
            ranking = (0.8 * iptm + 0.2 * ptm) if iptm is not None else ptm
        out.append(SampleOutput(cif, int(m.group(1)) if m else i, ranking, ptm, iptm, plddt))
    return out


def run(args: argparse.Namespace) -> int:
    env = os.environ.copy()
    if cache := load_exported_manifest(args.inputs_dir, "promera").get("tinyprot_cache_dir"):
        env["TINYPROT_CACHE"] = str(Path(cache).resolve())
    return run_per_seed_batch(
        "promera",
        args,
        stage_subdir="schemas",
        src_key="schema_path",
        ext=".json",
        build_cmd=lambda stage, work, prec, seed: build_promera_command(
            stage, work, precision=prec, seed=seed, num_samples=args.num_samples,
            python_bin=args.python_bin, extra_overrides=args.override or (),
        ),
        run_cmd=lambda cmd: subprocess.run(cmd, check=True, env=env),
        collect=collect_promera_samples,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run upstream PyTorch Promera on exported frozen inputs.")
    add_common_args(p, default_precision=UPSTREAM_SPECS["promera"].default_precision)
    p.add_argument("--python-bin", type=str, default=None)
    p.add_argument("--override", action="append", default=[])
    return p


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
