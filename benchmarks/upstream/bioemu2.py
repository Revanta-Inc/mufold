"""Upstream PyTorch BioEmu2 runner (``microsoft/bioemu2@v0.1.0rc0``)."""

from __future__ import annotations

import argparse
import importlib
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from upstream._common import (
    UPSTREAM_SPECS,
    SampleOutput,
    add_common_args,
    is_seed_complete,
    prepare_run,
    write_seed_outputs,
)


def _build_system_and_msa(target: dict[str, Any], bioemu: Any) -> tuple[Any, Any]:
    proteins, source_map, paired_map, single_paths = [], {}, {}, []
    for entity in target["entities"]:
        if entity["kind"] != "protein":
            raise ValueError(f"bioemu2 only supports protein entities, got {entity['kind']!r}")
        cids = list(entity["chain_ids"])
        proteins.append(bioemu.Protein(sequence=entity["sequence"], asym_ids=cids))
        if unpaired := entity.get("msa_unpaired"):
            p = Path(unpaired)
            single_paths.append(p)
            source_map.update(dict.fromkeys(cids, p))
        if paired := entity.get("msa_paired"):
            paired_map.update(dict.fromkeys(cids, Path(paired)))

    system = bioemu.System(proteins)
    if not source_map:
        return system, None
    if len(proteins) == 1:
        return system, bioemu.get_msa(system, source=single_paths[0])

    unpaired_msa = bioemu.get_msa(system, source=source_map)
    if not paired_map:
        return system, unpaired_msa
    if set(paired_map) != set(source_map):
        raise ValueError(
            f"bioemu2 paired MSAs must cover every protein chain {sorted(source_map)}, got {sorted(paired_map)}"
        )
    paired_msa = bioemu.get_msa(system, source=paired_map)
    return system, bioemu.MSA(unpaired_a3m=unpaired_msa.unpaired_a3m, paired_a3m=paired_msa.unpaired_a3m)


def _export_frames_to_cifs(frames: Any, work_dir: Path, bioemu: Any, num_samples: int) -> list[SampleOutput]:
    if hasattr(frames, "to_mmcif"):
        cif = work_dir / "frame_0.cif"
        cif.write_text(frames.to_mmcif(), encoding="utf-8")
        return [SampleOutput(source_path=cif, source_index=0)]

    samples: list[SampleOutput] = []
    for idx in range(len(frames) if hasattr(frames, "__len__") else num_samples):
        sub_dir = work_dir / f"frame_{idx}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        frame = frames[idx : idx + 1] if hasattr(frames, "__getitem__") else frames
        if hasattr(frame, "to_mmcif"):
            cif = sub_dir / f"sample_{idx}.cif"
            cif.write_text(frame.to_mmcif(), encoding="utf-8")
        else:
            bioemu.save_frames(frame, sub_dir)
            if not (cifs := sorted(sub_dir.rglob("*.cif"))):
                raise RuntimeError(f"bioemu2.save_frames produced no .cif file in {sub_dir}")
            cif = cifs[0]
        samples.append(SampleOutput(source_path=cif, source_index=idx))
    return samples


def run(args: argparse.Namespace) -> int:
    precision, _, seeds, targets, out_dir = prepare_run("bioemu2", args)
    bprec = "bf16-mixed" if precision == "bf16" else "32-true"
    if args.dry_run:
        for t in targets:
            tid = str(t["target_id"])
            for s in seeds:
                done = args.resume and is_seed_complete(out_dir, tid, s, args.num_samples)
                msg = "SKIP (complete)" if done else f"checkpoint={args.checkpoint} precision={bprec} mode={args.mode}"
                print(f"[DRY-RUN] bioemu2({precision}) {tid} seed={s}: {msg}")
        return 0

    bioemu = importlib.import_module("bioemu2")
    print(f"=== Loading {args.checkpoint} (precision={bprec}, device={args.device}) ===", flush=True)
    model = bioemu.load_model(checkpoint=args.checkpoint, device=args.device, precision=bprec)

    for i, target in enumerate(targets, start=1):
        tid = str(target["target_id"])
        pending = [s for s in seeds if not (args.resume and is_seed_complete(out_dir, tid, s, args.num_samples))]
        if not pending:
            print(f"[{i:02d}/{len(targets):02d}] bioemu2({precision}) {tid}: SKIP (all seeds complete)")
            continue
        system, msa = _build_system_and_msa(target, bioemu)
        t_embed = time.perf_counter()
        session = bioemu.EmuSession(system=system, model=model, msa=msa, mode=args.mode)
        embed_s = time.perf_counter() - t_embed

        for seed in pending:
            with tempfile.TemporaryDirectory(prefix=f"bioemu2_{tid}_s{seed}_") as tmp:
                t0 = time.perf_counter()
                frames = session.sample(num_samples=args.num_samples, seed=seed)
                wall_s, embed_s = embed_s + (time.perf_counter() - t0), 0.0
                samples = _export_frames_to_cifs(frames, Path(tmp), bioemu, args.num_samples)
                write_seed_outputs(
                    out_dir, target_id=tid, model="bioemu2", precision=precision,
                    seed=seed, wall_s=wall_s, samples=samples,
                )
                print(f"[{i:02d}/{len(targets):02d}] bioemu2({precision}) {tid} seed={seed}: {wall_s:.1f}s", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run upstream PyTorch BioEmu2 on exported frozen inputs.")
    add_common_args(p, default_precision=UPSTREAM_SPECS["bioemu2"].default_precision)
    p.add_argument("--checkpoint", type=str, default="bioemu2-preview")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--mode", choices=("equilibrium", "structure"), default="equilibrium")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
