"""Shared specs, CLI plumbing, resume checks, and output normalization for upstream runners."""

from __future__ import annotations

import argparse
import json
import math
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
    upstream_repo: str
    upstream_ref: str
    checkpoint: str
    precisions: tuple[PrecisionMode, ...]
    default_precision: PrecisionMode
    categories: tuple[str, ...]
    recycling_steps: int
    sampling_steps: int
    install_hint: str
    precision_note: str


def _spec(
    model: str, repo: str, ref: str, checkpoint: str, recycles: int, install_hint: str, precision_note: str,
    *, family: str | None = None, categories: tuple[str, ...] = ALL_CATEGORIES, steps: int = 200,
    default_precision: PrecisionMode = "bf16",
) -> UpstreamModelSpec:
    return UpstreamModelSpec(
        model, family or model, f"https://github.com/{repo}", ref, checkpoint,
        ("bf16", "fp32"), default_precision, categories, recycles, steps, install_hint, precision_note,
    )


_ESM_INSTALL = (
    "uv venv .venv-esmfold2 --python 3.12 && "
    "uv pip install --python .venv-esmfold2/bin/python 'esm==3.5.1' transformers torch"
)

UPSTREAM_SPECS: dict[str, UpstreamModelSpec] = {
    s.model: s
    for s in (
        _spec(
            "boltz2", "jwohlwend/boltz", "cb04aeccdd480fd4db707f0bbafde538397fa2ac",
            "boltz-community/boltz-2 (boltz2_conf.ckpt)", 3,
            "uv venv .venv-boltz2 --python 3.12 && "
            "uv pip install --python .venv-boltz2/bin/python 'boltz[cuda]==2.2.1'",
            "bf16 uses native Lightning bf16-mixed; fp32 patches Lightning Trainer precision to 32-true.",
        ),
        _spec(
            "opendde2", "aurekaresearch/OpenDDE", "19bd569566c62e19879f1fd7cf77b55490336b69",
            "opendde_v2", 9,
            "docker pull aurekaresearch/opendde:v2"
            "@sha256:3d283d2cbbef944fe4c428a3ab43f980a5cad03b5cdffcd359c39bdbbfeaafcc  "
            "# or: git clone https://github.com/aurekaresearch/OpenDDE && "
            "git -C OpenDDE checkout 19bd569566c62e19879f1fd7cf77b55490336b69 && uv pip install -e OpenDDE",
            "Native CLI flag --dtype bf16 or --dtype fp32.",
        ),
        _spec(
            "protenix2", "bytedance/Protenix", "2475421477ab414b571149ad4a875c390ff8a35d",
            "protenix-v2 (authorized private checkpoint)", 9,
            "uv venv .venv-protenix --python 3.12 && "
            "uv pip install --python .venv-protenix/bin/python 'protenix==2.0.0'",
            "Native CLI flag --dtype bf16 or --dtype fp32.",
        ),
        _spec(
            "mol1", "molence/Mol-1", "442a4df50f0b299c52dc89d0fd30491cae39f0a8",
            "mol-1-base ($MOL_ROOT_DIR/checkpoint/mol-1-base.pt)", 19,
            "git clone https://github.com/molence/Mol-1 && "
            "git -C Mol-1 checkout 442a4df50f0b299c52dc89d0fd30491cae39f0a8 && "
            "uv venv .venv-mol1 --python 3.12 && uv pip install --python .venv-mol1/bin/python -e Mol-1",
            "Passed via --dtype bf16|fp32 (or Hydra config override dtype=bf16|fp32).",
        ),
        _spec(
            "esmfold2", "Biohub/esm", "0e49787c701f63416d39b0007a2ee4269e740620",
            "biohub/ESMFold2.1", 10, _ESM_INSTALL,
            "torch.bfloat16 (default, matches released ESM-C 6B bf16) or torch.float32 via dtype=.",
        ),
        _spec(
            "esmfold2:fast", "Biohub/esm", "0e49787c701f63416d39b0007a2ee4269e740620",
            "biohub/ESMFold2.1-Fast", 10, _ESM_INSTALL,
            "torch.bfloat16 (default) or torch.float32 via dtype=; no MSA inputs.", family="esmfold2",
        ),
        _spec(
            "promera", "bjing2016/promera", "0840973a339029ac5c6ee9aef6970c6df2585b21",
            "promera (default HuggingFace release)", 3,
            "git clone https://github.com/bjing2016/promera && "
            "git -C promera checkout 0840973a339029ac5c6ee9aef6970c6df2585b21 && "
            "uv venv .venv-promera --python 3.12 && uv pip install --python .venv-promera/bin/python -e promera",
            "Uses native Promera amp=bf16 vs amp=false (avoids Lightning bf16-mixed sampler collision).",
        ),
        _spec(
            "bioemu2", "microsoft/bioemu2", "0d58383376d717fa0192ac02629256f8aeda095a",
            "bioemu2-preview", 3,
            "uv venv .venv-bioemu2 --python 3.12 && "
            "uv pip install --python .venv-bioemu2/bin/python 'bioemu2==0.1.0rc0'",
            "Native load_model(..., precision='bf16-mixed' | '32-true'); denoiser always runs in fp32.",
            categories=PROTEIN_ONLY_CATEGORIES,
        ),
        _spec(
            "simplefold2", "apple-aiml-research/ml-simplefold", "79af3612c0aa8972e4133085bbca23434b0bfb29",
            "apple/simplefold2_3b (+ simplefold2_confidence)", 0,
            "git clone https://github.com/apple-aiml-research/ml-simplefold && "
            "git -C ml-simplefold checkout 79af3612c0aa8972e4133085bbca23434b0bfb29 && "
            "uv venv .venv-simplefold2 --python 3.12 && "
            "uv pip install --python .venv-simplefold2/bin/python -e ml-simplefold",
            "fp32 is upstream default (fp32 autocast + float32_matmul_precision='medium', PLMs in bf16); "
            "bf16 runs denoiser and confidence head under torch.autocast('cuda', dtype=torch.bfloat16).",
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


def normalize_plddt(value: Any) -> float | None:
    return None if (n := coerce_float(value)) is None else max(0.0, min(1.0, n / 100.0 if n > 1.0 else n))


def normalize_unit_score(value: Any) -> float | None:
    return None if (n := coerce_float(value)) is None else round(n, 4)


def seed_dir(out_dir: Path, target_id: str, seed: int) -> Path:
    return out_dir / target_id / f"seed_{seed}"


def is_seed_complete(out_dir: Path, target_id: str, seed: int, num_samples: int) -> bool:
    sdir = seed_dir(out_dir, target_id, seed)
    req = (sdir / "confidence.json", *(sdir / f"sample_{i}.cif" for i in range(num_samples)))
    return all(p.is_file() and p.stat().st_size > 0 for p in req)


def write_seed_outputs(
    out_dir: Path, *, target_id: str, model: str, precision: PrecisionMode,
    seed: int, wall_s: float, samples: Sequence[SampleOutput],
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
        entries.append({
            "sample_index": idx, "source_index": s.source_index, "file": dest.name,
            "ranking_score": normalize_unit_score(s.ranking_score), "ptm": normalize_unit_score(s.ptm),
            "iptm": normalize_unit_score(s.iptm), "mean_plddt": None if plddt is None else round(plddt, 4),
        })
    payload = {
        "schema_version": 1, "target_id": target_id, "model": f"upstream_{model_slug(model)}",
        "precision": precision, "seed": seed, "num_samples": len(entries),
        "wall_s": round(float(wall_s), 3), "samples": entries, "ranking": list(range(len(entries))),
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
            t for t in targets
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
                    out_dir, target_id=tid, model=model, precision=precision, seed=seed,
                    wall_s=wall_s / max(1, len(pending)), samples=collect(work_dir, tid),
                )
            print(f"    -> seed={seed} done in {wall_s:.1f}s ({len(pending)} targets)", flush=True)
    return 0
