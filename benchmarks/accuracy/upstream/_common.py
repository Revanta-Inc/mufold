"""Shared specs, CLI plumbing, resume checks, and output normalization for upstream runners."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from benchmarks.accuracy.export_inputs import DEFAULT_SEEDS, model_slug, parse_seeds

type PrecisionMode = Literal["bf16", "fp32"]

ALL_CATEGORIES: tuple[str, ...] = (
    "monomer",
    "multimer",
    "antibody_antigen",
    "protein_ligand",
    "protein_nucleic",
)
PROTEIN_ONLY_CATEGORIES: tuple[str, ...] = ("monomer", "multimer", "antibody_antigen")


@dataclass(frozen=True, slots=True)
class UpstreamModelSpec:
    """Metadata, install notes, and precision support for one upstream folding baseline."""

    model: str
    family: str
    upstream_repo: str
    checkpoint: str
    precisions: tuple[PrecisionMode, ...]
    default_precision: PrecisionMode
    categories: tuple[str, ...]
    recycling_steps: int
    sampling_steps: int
    install_hint: str
    precision_note: str


UPSTREAM_SPECS: dict[str, UpstreamModelSpec] = {
    "boltz2": UpstreamModelSpec(
        model="boltz2",
        family="boltz2",
        upstream_repo="https://github.com/jwohlwend/boltz",
        checkpoint="boltz-community/boltz-2 (boltz2_conf.ckpt)",
        precisions=("bf16", "fp32"),
        default_precision="bf16",
        categories=ALL_CATEGORIES,
        recycling_steps=3,
        sampling_steps=200,
        install_hint=(
            "uv venv .venv-boltz2 --python 3.12 && uv pip install --python .venv-boltz2/bin/python 'boltz[cuda]'"
        ),
        precision_note="bf16 uses native Lightning bf16-mixed; fp32 patches Lightning Trainer precision to 32-true.",
    ),
    "opendde2": UpstreamModelSpec(
        model="opendde2",
        family="opendde2",
        upstream_repo="https://github.com/aurekaresearch/OpenDDE",
        checkpoint="opendde_v2",
        precisions=("bf16", "fp32"),
        default_precision="bf16",
        categories=ALL_CATEGORIES,
        recycling_steps=9,
        sampling_steps=200,
        install_hint="docker pull aurekaresearch/opendde:v2  # or clone OpenDDE + uv pip install -e .",
        precision_note="Native CLI flag --dtype bf16 or --dtype fp32.",
    ),
    "protenix2": UpstreamModelSpec(
        model="protenix2",
        family="protenix2",
        upstream_repo="https://github.com/bytedance/Protenix",
        checkpoint="protenix-v2 (authorized private checkpoint)",
        precisions=("bf16", "fp32"),
        default_precision="bf16",
        categories=ALL_CATEGORIES,
        recycling_steps=9,
        sampling_steps=200,
        install_hint=(
            "uv venv .venv-protenix --python 3.12 && uv pip install --python .venv-protenix/bin/python protenix"
        ),
        precision_note="Native CLI flag --dtype bf16 or --dtype fp32.",
    ),
    "mol1": UpstreamModelSpec(
        model="mol1",
        family="mol1",
        upstream_repo="https://github.com/molence/Mol-1",
        checkpoint="mol-1-base ($MOL_ROOT_DIR/checkpoint/mol-1-base.pt)",
        precisions=("bf16", "fp32"),
        default_precision="bf16",
        categories=ALL_CATEGORIES,
        recycling_steps=19,
        sampling_steps=200,
        install_hint=(
            "git clone https://github.com/molence/Mol-1 && uv venv .venv-mol1 --python 3.12 && "
            "uv pip install --python .venv-mol1/bin/python -e Mol-1"
        ),
        precision_note="Passed via --dtype bf16|fp32 (or Hydra config override dtype=bf16|fp32).",
    ),
    "esmfold2": UpstreamModelSpec(
        model="esmfold2",
        family="esmfold2",
        upstream_repo="https://github.com/Biohub/esm",
        checkpoint="biohub/ESMFold2.1",
        precisions=("bf16", "fp32"),
        default_precision="bf16",
        categories=ALL_CATEGORIES,
        recycling_steps=10,
        sampling_steps=200,
        install_hint=(
            "uv venv .venv-esmfold2 --python 3.12 && "
            "uv pip install --python .venv-esmfold2/bin/python esm transformers torch"
        ),
        precision_note="torch.bfloat16 (default, matches released ESM-C 6B bf16) or torch.float32 via dtype=.",
    ),
    "esmfold2:fast": UpstreamModelSpec(
        model="esmfold2:fast",
        family="esmfold2",
        upstream_repo="https://github.com/Biohub/esm",
        checkpoint="biohub/ESMFold2.1-Fast",
        precisions=("bf16", "fp32"),
        default_precision="bf16",
        categories=ALL_CATEGORIES,
        recycling_steps=10,
        sampling_steps=200,
        install_hint=(
            "uv venv .venv-esmfold2 --python 3.12 && "
            "uv pip install --python .venv-esmfold2/bin/python esm transformers torch"
        ),
        precision_note="torch.bfloat16 (default) or torch.float32 via dtype=; no MSA inputs.",
    ),
    "promera": UpstreamModelSpec(
        model="promera",
        family="promera",
        upstream_repo="https://github.com/bjing2016/promera",
        checkpoint="promera (default HuggingFace release)",
        precisions=("bf16", "fp32"),
        default_precision="bf16",
        categories=ALL_CATEGORIES,
        recycling_steps=3,
        sampling_steps=200,
        install_hint=(
            "git clone https://github.com/bjing2016/promera && uv venv .venv-promera --python 3.12 && "
            "uv pip install --python .venv-promera/bin/python -e promera"
        ),
        precision_note="Uses native Promera amp=bf16 vs amp=false (avoids Lightning bf16-mixed sampler collision).",
    ),
    "bioemu2": UpstreamModelSpec(
        model="bioemu2",
        family="bioemu2",
        upstream_repo="https://github.com/microsoft/bioemu2",
        checkpoint="bioemu2-preview",
        precisions=("bf16", "fp32"),
        default_precision="bf16",
        categories=PROTEIN_ONLY_CATEGORIES,
        recycling_steps=3,
        sampling_steps=200,
        install_hint="uv venv .venv-bioemu2 --python 3.12 && uv pip install --python .venv-bioemu2/bin/python bioemu2",
        precision_note="Native load_model(..., precision='bf16-mixed' | '32-true'); denoiser always runs in fp32.",
    ),
}


@dataclass(frozen=True, slots=True)
class SampleOutput:
    """One predicted sample structure and its normalized confidence metrics."""

    source_path: Path
    source_index: int
    ranking_score: float | None = None
    ptm: float | None = None
    iptm: float | None = None
    mean_plddt: float | None = None


def coerce_float(value: Any) -> float | None:
    """Convert a JSON/tensor scalar to a finite Python ``float``, else ``None``."""
    if value is None:
        return None
    try:
        if hasattr(value, "item"):
            value = value.item()
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def normalize_plddt(value: Any) -> float | None:
    """Normalize a mean pLDDT scalar onto ``[0, 1]`` (divides by 100 if on ``[0, 100]`` scale)."""
    num = coerce_float(value)
    if num is None:
        return None
    if num > 1.0:
        num /= 100.0
    return max(0.0, min(1.0, num))


def normalize_unit_score(value: Any) -> float | None:
    """Normalize a confidence scalar (pTM, ipTM, ranking_score) onto finite float."""
    num = coerce_float(value)
    if num is None:
        return None
    return round(num, 4)


def seed_dir(out_dir: Path, target_id: str, seed: int) -> Path:
    """Return canonical per-(target, seed) output directory ``<out_dir>/<target_id>/seed_<seed>``."""
    return out_dir / target_id / f"seed_{seed}"


def is_seed_complete(out_dir: Path, target_id: str, seed: int, num_samples: int) -> bool:
    """Return True when ``confidence.json`` and all ``sample_{0..n-1}.cif`` exist and are non-empty."""
    sdir = seed_dir(out_dir, target_id, seed)
    conf_path = sdir / "confidence.json"
    if not conf_path.is_file() or conf_path.stat().st_size == 0:
        return False
    for idx in range(num_samples):
        cif = sdir / f"sample_{idx}.cif"
        if not cif.is_file() or cif.stat().st_size == 0:
            return False
    return True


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
    """Write rank-sorted ``sample_{0..k-1}.cif`` and ``confidence.json`` into ``<out_dir>/<tid>/seed_<seed>/``.

    ``sample_0.cif`` is always the highest-ranked sample by ``ranking_score`` (falling back to
    ``source_index`` order when ``ranking_score`` is ``None``, e.g. BioEmu2).
    """
    if not samples:
        raise ValueError(f"{target_id} seed={seed}: no predicted CIF samples produced")

    has_ranking = any(s.ranking_score is not None for s in samples)
    ordered = (
        sorted(
            samples,
            key=lambda s: (
                s.ranking_score if s.ranking_score is not None else float("-inf"),
                -s.source_index,
            ),
            reverse=True,
        )
        if has_ranking
        else sorted(samples, key=lambda s: s.source_index)
    )

    sdir = seed_dir(out_dir, target_id, seed)
    sdir.mkdir(parents=True, exist_ok=True)

    sample_entries: list[dict[str, Any]] = []
    for rank_idx, sample in enumerate(ordered):
        dest_name = f"sample_{rank_idx}.cif"
        dest_path = sdir / dest_name
        if sample.source_path.resolve() != dest_path.resolve():
            shutil.copy2(sample.source_path, dest_path)
        plddt = normalize_plddt(sample.mean_plddt)
        sample_entries.append(
            {
                "sample_index": rank_idx,
                "source_index": sample.source_index,
                "file": dest_name,
                "ranking_score": normalize_unit_score(sample.ranking_score),
                "ptm": normalize_unit_score(sample.ptm),
                "iptm": normalize_unit_score(sample.iptm),
                "mean_plddt": None if plddt is None else round(plddt, 4),
            }
        )

    payload: dict[str, Any] = {
        "schema_version": 1,
        "target_id": target_id,
        "model": f"upstream_{model_slug(model)}",
        "precision": precision,
        "seed": seed,
        "num_samples": len(sample_entries),
        "wall_s": round(float(wall_s), 3),
        "samples": sample_entries,
        "ranking": list(range(len(sample_entries))),
    }
    conf_path = sdir / "confidence.json"
    conf_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return conf_path


def load_exported_manifest(inputs_dir: Path, model: str) -> dict[str, Any]:
    """Load ``<inputs_dir>/<model_slug>/targets.json`` (or direct ``<inputs_dir>/targets.json``)."""
    root = inputs_dir.expanduser().resolve()
    direct = root / "targets.json"
    nested = root / model_slug(model) / "targets.json"
    path = nested if nested.is_file() else direct
    if not path.is_file():
        raise FileNotFoundError(
            f"missing exported targets.json for {model!r}; looked at {nested} and {direct}. "
            f"Run `python -m benchmarks.accuracy.export_inputs --out-dir {root} --models {model}` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def filter_exported_targets(
    manifest_data: dict[str, Any],
    *,
    suite: str = "full",
    targets: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Filter exported target dicts by ``suite`` and optional target IDs."""
    rows: list[dict[str, Any]] = list(manifest_data.get("targets", []))
    if targets:
        wanted = {t.strip().lower() for t in targets if t.strip()}
        rows = [r for r in rows if str(r["target_id"]).lower() in wanted or str(r.get("pdb_id", "")).lower() in wanted]
    elif suite == "smoke":
        rows = [r for r in rows if bool(r.get("smoke"))]
    return rows


def validate_precision(model: str, precision: str) -> PrecisionMode:
    """Validate that ``precision`` is supported by ``model``."""
    spec = UPSTREAM_SPECS[model]
    if precision not in spec.precisions:
        raise ValueError(f"{model} supports precisions {spec.precisions}, got {precision!r}")
    return precision  # type: ignore[return-value]


def add_common_args(parser: argparse.ArgumentParser, *, default_precision: PrecisionMode = "bf16") -> None:
    """Attach standard upstream runner CLI options to ``parser``."""
    parser.add_argument(
        "--inputs-dir",
        type=Path,
        required=True,
        help="Exported upstream inputs root (from benchmarks.accuracy.export_inputs).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory receiving <target_id>/seed_<seed>/sample_{0..4}.cif + confidence.json.",
    )
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp32"),
        default=default_precision,
        help=f"Inference precision mode (default: {default_precision}).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Comma-separated random seeds (default: 42,43,44,45,46).",
    )
    parser.add_argument("--num-samples", type=int, default=5, help="Diffusion samples per seed (default: 5).")
    parser.add_argument("--suite", choices=("smoke", "full"), default="full", help="Target suite subset.")
    parser.add_argument("--targets", type=str, default=None, help="Optional comma-separated target IDs.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip (target_id, seed) pairs whose confidence.json and sample_{0..n-1}.cif already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned runs/commands without invoking upstream inference.",
    )


def resolve_seeds_and_targets(
    args: argparse.Namespace,
    manifest_data: dict[str, Any],
) -> tuple[tuple[int, ...], list[dict[str, Any]]]:
    """Parse CLI ``--seeds`` and filter exported targets."""
    seeds = parse_seeds(args.seeds)
    wanted = [t.strip() for t in args.targets.split(",") if t.strip()] if args.targets else None
    rows = filter_exported_targets(manifest_data, suite=args.suite, targets=wanted)
    return seeds, rows
