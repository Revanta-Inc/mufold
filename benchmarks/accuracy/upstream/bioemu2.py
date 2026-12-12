"""Upstream PyTorch BioEmu2 runner (``microsoft/bioemu2``).

Install on Linux CUDA:
    uv venv .venv-bioemu2 --python 3.12
    uv pip install --python .venv-bioemu2/bin/python bioemu2

Runs the 16 protein-only benchmark targets (monomer, multimer, antibody_antigen) in
``bf16`` (``precision='bf16-mixed'``) or ``fp32`` (``precision='32-true'``), using frozen
local ``.a3m`` alignments and zero live MSA servers.
"""

from __future__ import annotations

import argparse
import importlib
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from benchmarks.accuracy.upstream._common import (
    UPSTREAM_SPECS,
    SampleOutput,
    add_common_args,
    is_seed_complete,
    load_exported_manifest,
    resolve_seeds_and_targets,
    validate_precision,
    write_seed_outputs,
)


def _bioemu_precision(precision: str) -> str:
    return "bf16-mixed" if precision == "bf16" else "32-true"


def _build_system_and_msa(target: dict[str, Any], bioemu: Any) -> tuple[Any, Any]:
    proteins = []
    source_map: dict[str, Path] = {}
    paired_map: dict[str, Path] = {}
    single_paths: list[Path] = []

    for entity in target["entities"]:
        if entity["kind"] != "protein":
            raise ValueError(f"bioemu2 only supports protein entities, got {entity['kind']!r}")
        cids = list(entity["chain_ids"])
        proteins.append(bioemu.Protein(sequence=entity["sequence"], asym_ids=cids))
        unpaired = entity.get("msa_unpaired")
        if unpaired:
            p = Path(unpaired)
            single_paths.append(p)
            for cid in cids:
                source_map[cid] = p
        paired = entity.get("msa_paired")
        if paired:
            pp = Path(paired)
            for cid in cids:
                paired_map[cid] = pp

    system = bioemu.System(proteins)
    if not source_map:
        return system, None
    if len(proteins) == 1:
        msa = bioemu.get_msa(system, source=single_paths[0])
        return system, msa

    # Upstream ``bioemu.get_msa(system, source=...)`` loads local A3M paths as
    # unpaired-only (``paired_a3m=None``). For heteromers with frozen paired A3Ms,
    # validate both mappings through ``get_msa`` and build ``bioemu.MSA`` with
    # both ``unpaired_a3m`` and ``paired_a3m`` to match ``mufold``.
    unpaired_msa = bioemu.get_msa(system, source=source_map)
    if not paired_map:
        return system, unpaired_msa
    if set(paired_map) != set(source_map):
        raise ValueError(
            f"bioemu2 paired MSAs must be supplied for every protein chain {sorted(source_map)}, "
            f"got {sorted(paired_map)}"
        )
    paired_msa = bioemu.get_msa(system, source=paired_map)
    msa = bioemu.MSA(unpaired_a3m=unpaired_msa.unpaired_a3m, paired_a3m=paired_msa.unpaired_a3m)
    return system, msa


def _export_frames_to_cifs(frames: Any, work_dir: Path, bioemu: Any, num_samples: int) -> list[SampleOutput]:
    """Write each sampled BioEmu2 conformation to its own ``.cif`` file."""
    if hasattr(frames, "to_mmcif"):
        cif_path = work_dir / "frame_0.cif"
        cif_path.write_text(frames.to_mmcif(), encoding="utf-8")
        return [SampleOutput(source_path=cif_path, source_index=0)]

    # BioEmu2 SampleBatch / Frames: try per-frame save_frames or indexed export.
    samples: list[SampleOutput] = []
    n_frames = len(frames) if hasattr(frames, "__len__") else num_samples
    for idx in range(n_frames):
        sub_dir = work_dir / f"frame_{idx}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        frame = frames[idx : idx + 1] if hasattr(frames, "__getitem__") else frames
        if hasattr(frame, "to_mmcif"):
            cif_path = sub_dir / f"sample_{idx}.cif"
            cif_path.write_text(frame.to_mmcif(), encoding="utf-8")
        else:
            bioemu.save_frames(frame, sub_dir)
            cifs = sorted(sub_dir.rglob("*.cif"))
            if not cifs:
                raise RuntimeError(f"bioemu2.save_frames produced no .cif file in {sub_dir}")
            cif_path = cifs[0]
        samples.append(SampleOutput(source_path=cif_path, source_index=idx))
    return samples


def run(args: argparse.Namespace) -> int:
    precision = validate_precision("bioemu2", args.precision)
    bioemu_prec = _bioemu_precision(precision)
    manifest_data = load_exported_manifest(args.inputs_dir, "bioemu2")
    seeds, targets = resolve_seeds_and_targets(args, manifest_data)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        for target in targets:
            tid = str(target["target_id"])
            for seed in seeds:
                if args.resume and is_seed_complete(out_dir, tid, seed, args.num_samples):
                    print(f"[DRY-RUN] bioemu2({precision}) {tid} seed={seed}: SKIP (complete)")
                else:
                    print(
                        f"[DRY-RUN] bioemu2({precision}) {tid} seed={seed}: "
                        f"checkpoint={args.checkpoint}, precision={bioemu_prec}, "
                        f"mode={args.mode}, samples={args.num_samples}"
                    )
        return 0

    bioemu = importlib.import_module("bioemu2")
    print(f"=== Loading {args.checkpoint} (precision={bioemu_prec}, device={args.device}) ===", flush=True)
    model = bioemu.load_model(
        checkpoint=args.checkpoint,
        device=args.device,
        precision=bioemu_prec,
    )

    for t_idx, target in enumerate(targets, start=1):
        tid = str(target["target_id"])
        pending_seeds = [s for s in seeds if not (args.resume and is_seed_complete(out_dir, tid, s, args.num_samples))]
        if not pending_seeds:
            print(f"[{t_idx:02d}/{len(targets):02d}] bioemu2({precision}) {tid}: SKIP (all seeds complete)")
            continue

        system, msa = _build_system_and_msa(target, bioemu)
        t_embed = time.perf_counter()
        session = bioemu.EmuSession(system=system, model=model, msa=msa, mode=args.mode)
        embed_s = time.perf_counter() - t_embed

        for seed in pending_seeds:
            print(
                f"[{t_idx:02d}/{len(targets):02d}] bioemu2({precision}) {tid} seed={seed} "
                f"(mode={args.mode}, n={args.num_samples})...",
                flush=True,
            )
            with tempfile.TemporaryDirectory(prefix=f"bioemu2_{tid}_s{seed}_") as tmp:
                work_dir = Path(tmp)
                t0 = time.perf_counter()
                frames = session.sample(num_samples=args.num_samples, seed=seed)
                sample_s = time.perf_counter() - t0
                wall_s = embed_s + sample_s
                embed_s = 0.0  # attribute trunk embedding once per target

                samples = _export_frames_to_cifs(frames, work_dir, bioemu, args.num_samples)
                write_seed_outputs(
                    out_dir,
                    target_id=tid,
                    model="bioemu2",
                    precision=precision,
                    seed=seed,
                    wall_s=wall_s,
                    samples=samples,
                )
                print(f"        -> done in {wall_s:.1f}s ({len(samples)} samples)", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    spec = UPSTREAM_SPECS["bioemu2"]
    parser = argparse.ArgumentParser(description="Run upstream PyTorch BioEmu2 on exported frozen inputs.")
    add_common_args(parser, default_precision=spec.default_precision)
    parser.add_argument("--checkpoint", type=str, default="bioemu2-preview", help="BioEmu2 checkpoint name.")
    parser.add_argument("--device", type=str, default="cuda", help="PyTorch device (default: cuda).")
    parser.add_argument(
        "--mode",
        choices=("equilibrium", "structure"),
        default="equilibrium",
        help="Sampling mode (default: equilibrium, matching mufold).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
