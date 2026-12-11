"""Upstream PyTorch ESMFold2.1 & ESMFold2.1-Fast runner (``Biohub/esm``).

Install on Linux CUDA:
    uv venv .venv-esmfold2 --python 3.12
    uv pip install --python .venv-esmfold2/bin/python esm transformers torch

Supports both ``esmfold2`` (``biohub/ESMFold2.1``, uses merged keyed ``.a3m`` MSAs) and
``esmfold2:fast`` (``biohub/ESMFold2.1-Fast``, single-sequence, no MSAs) in ``bf16`` and ``fp32``.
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
    coerce_float,
    is_seed_complete,
    load_exported_manifest,
    resolve_seeds_and_targets,
    validate_precision,
    write_seed_outputs,
)


def _model_name(variant: str) -> str:
    return "esmfold2:fast" if variant == "fast" else "esmfold2"


def _default_checkpoint(variant: str) -> str:
    return "biohub/ESMFold2.1-Fast" if variant == "fast" else "biohub/ESMFold2.1"


def _tensor_mean(val: Any) -> float | None:
    if val is None:
        return None
    if hasattr(val, "mean"):
        try:
            val = val.float().mean()
        except Exception:
            val = val.mean()
    return coerce_float(val)


def _build_spi(target: dict[str, Any], *, use_msa: bool, esm_mod: Any, msa_cls: Any) -> Any:
    sequences: list[Any] = []
    for entity in target["entities"]:
        kind = entity["kind"]
        chain_ids: list[str] = list(entity["chain_ids"])
        if kind == "protein":
            msa_obj = None
            msa_path = entity.get("msa_merged") or entity.get("msa_unpaired")
            if use_msa and msa_path:
                msa_obj = msa_cls.from_a3m(path=str(msa_path), remove_insertions=True)
            for cid in chain_ids:
                sequences.append(esm_mod.ProteinInput(id=cid, sequence=entity["sequence"], msa=msa_obj))
        elif kind == "dna":
            for cid in chain_ids:
                sequences.append(esm_mod.DNAInput(id=cid, sequence=entity["sequence"]))
        elif kind == "rna":
            for cid in chain_ids:
                sequences.append(esm_mod.RNAInput(id=cid, sequence=entity["sequence"]))
        elif kind == "ligand":
            for cid in chain_ids:
                if entity.get("use_smiles"):
                    sequences.append(esm_mod.LigandInput(id=cid, smiles=entity["smiles"]))
                else:
                    sequences.append(esm_mod.LigandInput(id=cid, ccd=[entity["ccd"]]))
        else:
            raise ValueError(f"unsupported entity kind {kind!r}")
    return esm_mod.StructurePredictionInput(sequences=sequences)


def _extract_result_samples(result: Any, work_dir: Path, *, num_chains: int) -> list[SampleOutput]:
    items: list[Any]
    if isinstance(result, (list, tuple)):
        items = list(result)
    elif hasattr(result, "samples") and isinstance(result.samples, (list, tuple)):
        items = list(result.samples)
    elif hasattr(result, "complexes") and isinstance(result.complexes, (list, tuple)):
        items = []
        for idx, cplx in enumerate(result.complexes):
            items.append((idx, cplx))
    else:
        items = [result]

    samples: list[SampleOutput] = []
    for idx, item in enumerate(items):
        cif_path = work_dir / f"raw_sample_{idx}.cif"
        if isinstance(item, tuple):
            src_idx, cplx = item
            cif_path.write_text(cplx.to_mmcif(), encoding="utf-8")
            ptm = coerce_float(result.ptm[src_idx] if getattr(result, "ptm", None) is not None else None)
            iptm = coerce_float(result.iptm[src_idx] if getattr(result, "iptm", None) is not None else None)
            plddt = _tensor_mean(result.plddt[src_idx] if getattr(result, "plddt", None) is not None else None)
            rscore = coerce_float(
                result.ranking_score[src_idx] if getattr(result, "ranking_score", None) is not None else None
            )
        else:
            src_idx = idx
            cif_path.write_text(item.complex.to_mmcif(), encoding="utf-8")
            ptm = coerce_float(getattr(item, "ptm", None))
            iptm = coerce_float(getattr(item, "iptm", None))
            plddt = _tensor_mean(getattr(item, "plddt", None))
            rscore = coerce_float(getattr(item, "ranking_score", None))

        if rscore is None and ptm is not None:
            rscore = (0.8 * iptm + 0.2 * ptm) if (num_chains > 1 and iptm is not None) else ptm
        samples.append(
            SampleOutput(
                source_path=cif_path,
                source_index=src_idx,
                ranking_score=rscore,
                ptm=ptm,
                iptm=iptm if num_chains > 1 else None,
                mean_plddt=plddt,
            )
        )
    return samples


def run(args: argparse.Namespace) -> int:
    model_key = _model_name(args.variant)
    precision = validate_precision(model_key, args.precision)
    use_msa = args.variant != "fast"
    checkpoint = args.checkpoint or _default_checkpoint(args.variant)

    manifest_data = load_exported_manifest(args.inputs_dir, model_key)
    seeds, targets = resolve_seeds_and_targets(args, manifest_data)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        for target in targets:
            tid = str(target["target_id"])
            for seed in seeds:
                if args.resume and is_seed_complete(out_dir, tid, seed, args.num_samples):
                    print(f"[DRY-RUN] {model_key}({precision}) {tid} seed={seed}: SKIP (complete)")
                else:
                    print(
                        f"[DRY-RUN] {model_key}({precision}) {tid} seed={seed}: "
                        f"checkpoint={checkpoint}, use_msa={use_msa}, loops={args.num_loops}, "
                        f"steps={args.sampling_steps}, samples={args.num_samples}"
                    )
        return 0

    torch = importlib.import_module("torch")
    esm_mod = importlib.import_module("esm.models.esmfold2")
    msa_mod = importlib.import_module("esm.utils.msa")
    msa_cls = msa_mod.MSA

    model_cls = getattr(esm_mod, "EsmFold2Model", None) or getattr(esm_mod, "ESMFold2Model", None)
    if model_cls is None:
        tf_mod = importlib.import_module("transformers.models.esmfold2.modeling_esmfold2")
        model_cls = getattr(tf_mod, "EsmFold2Model", None) or tf_mod.ESMFold2Model

    esmc_precision = "bf16" if precision == "bf16" else "fp32"
    print(f"=== Loading {checkpoint} ({precision}, esmc={esmc_precision}, device={args.device}) ===", flush=True)
    if precision == "bf16":
        # Upstream EsmFold2Model keeps trunk/head weights in fp32 and runs the trunk under
        # bf16 autocast; passing dtype=bfloat16 breaks _distogram_logits(z.float()).
        model = model_cls.from_pretrained(checkpoint, device=args.device, esmc_precision=esmc_precision).eval()
    else:
        model = model_cls.from_pretrained(
            checkpoint,
            device=args.device,
            esmc_precision=esmc_precision,
            dtype=torch.float32,
        ).eval()
        # Disable internal bf16 autocast blocks in EsmFold2Model so fp32 runs truly in float32.
        orig_autocast = torch.amp.autocast

        def _disabled_autocast(device_type: str, *ac_args: Any, **ac_kwargs: Any) -> Any:
            ac_kwargs["enabled"] = False
            return orig_autocast(device_type, *ac_args, **ac_kwargs)

        torch.amp.autocast = _disabled_autocast  # type: ignore[assignment]
    builder = esm_mod.ESMFold2InputBuilder()

    for t_idx, target in enumerate(targets, start=1):
        tid = str(target["target_id"])
        num_chains = sum(len(e["chain_ids"]) for e in target["entities"])
        spi = _build_spi(target, use_msa=use_msa, esm_mod=esm_mod, msa_cls=msa_cls)

        for seed in seeds:
            if args.resume and is_seed_complete(out_dir, tid, seed, args.num_samples):
                print(f"[{t_idx:02d}/{len(targets):02d}] {model_key}({precision}) {tid} seed={seed}: SKIP (complete)")
                continue

            print(
                f"[{t_idx:02d}/{len(targets):02d}] {model_key}({precision}) {tid} seed={seed} "
                f"(loops={args.num_loops}, steps={args.sampling_steps}, n={args.num_samples})...",
                flush=True,
            )
            with tempfile.TemporaryDirectory(prefix=f"esmfold2_{tid}_s{seed}_") as tmp:
                work_dir = Path(tmp)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    result = builder.fold(
                        model,
                        spi,
                        num_loops=args.num_loops,
                        num_sampling_steps=args.sampling_steps,
                        num_diffusion_samples=args.num_samples,
                        seed=seed,
                    )
                samples = _extract_result_samples(result, work_dir, num_chains=num_chains)
                # Fallback if upstream release returns only top-1 for num_diffusion_samples > 1.
                if len(samples) == 1 and args.num_samples > 1:
                    for extra in range(1, args.num_samples):
                        with torch.inference_mode():
                            extra_res = builder.fold(
                                model,
                                spi,
                                num_loops=args.num_loops,
                                num_sampling_steps=args.sampling_steps,
                                num_diffusion_samples=1,
                                seed=seed * 100 + extra,
                            )
                        extra_dir = work_dir / f"extra_{extra}"
                        extra_dir.mkdir(parents=True, exist_ok=True)
                        extra_samples = _extract_result_samples(
                            extra_res,
                            extra_dir,
                            num_chains=num_chains,
                        )
                        for es in extra_samples:
                            samples.append(
                                SampleOutput(
                                    source_path=es.source_path,
                                    source_index=extra,
                                    ranking_score=es.ranking_score,
                                    ptm=es.ptm,
                                    iptm=es.iptm,
                                    mean_plddt=es.mean_plddt,
                                )
                            )
                wall_s = time.perf_counter() - t0

                write_seed_outputs(
                    out_dir,
                    target_id=tid,
                    model=model_key,
                    precision=precision,
                    seed=seed,
                    wall_s=wall_s,
                    samples=samples,
                )
                print(f"        -> done in {wall_s:.1f}s ({len(samples)} samples)", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    spec = UPSTREAM_SPECS["esmfold2"]
    parser = argparse.ArgumentParser(description="Run upstream PyTorch ESMFold2.1 / ESMFold2.1-Fast.")
    add_common_args(parser, default_precision=spec.default_precision)
    parser.add_argument(
        "--variant",
        choices=("default", "fast"),
        default="default",
        help="'default' for ESMFold2.1 (with MSA) or 'fast' for ESMFold2.1-Fast (no MSA).",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Override HuggingFace checkpoint ID.")
    parser.add_argument("--device", type=str, default="cuda", help="PyTorch device (default: cuda).")
    parser.add_argument(
        "--num-loops",
        type=int,
        default=spec.recycling_steps,
        help=f"Recycling loops (runs num_loops + 1 trunk passes, default: {spec.recycling_steps}).",
    )
    parser.add_argument(
        "--sampling-steps",
        type=int,
        default=spec.sampling_steps,
        help=f"Diffusion sampling steps (default: {spec.sampling_steps}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
