"""Upstream PyTorch ESMFold2.1 & ESMFold2.1-Fast runner (``Biohub/esm@v3.5.1``)."""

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
    coerce_float,
    is_seed_complete,
    prepare_run,
    write_seed_outputs,
)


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
    seqs: list[Any] = []
    for entity in target["entities"]:
        kind, cids = entity["kind"], list(entity["chain_ids"])
        if kind == "protein":
            msa_path = entity.get("msa_merged") or entity.get("msa_unpaired")
            msa = msa_cls.from_a3m(path=str(msa_path), remove_insertions=True) if (use_msa and msa_path) else None
            seqs.extend(esm_mod.ProteinInput(id=cid, sequence=entity["sequence"], msa=msa) for cid in cids)
        elif kind in ("dna", "rna"):
            cls = esm_mod.DNAInput if kind == "dna" else esm_mod.RNAInput
            seqs.extend(cls(id=cid, sequence=entity["sequence"]) for cid in cids)
        elif kind == "ligand":
            kw = {"smiles": entity["smiles"]} if entity.get("use_smiles") else {"ccd": [entity["ccd"]]}
            seqs.extend(esm_mod.LigandInput(id=cid, **kw) for cid in cids)
        else:
            raise ValueError(f"unsupported entity kind {kind!r}")
    return esm_mod.StructurePredictionInput(sequences=seqs)


def _idx_attr(obj: Any, attr: str, idx: int) -> Any:
    val = getattr(obj, attr, None)
    return None if val is None else val[idx]


def _extract_result_samples(result: Any, work_dir: Path, *, num_chains: int) -> list[SampleOutput]:
    if isinstance(result, (list, tuple)):
        items: list[Any] = list(result)
    elif isinstance(getattr(result, "samples", None), (list, tuple)):
        items = list(result.samples)
    elif isinstance(getattr(result, "complexes", None), (list, tuple)):
        items = list(enumerate(result.complexes))
    else:
        items = [result]

    samples: list[SampleOutput] = []
    for idx, item in enumerate(items):
        cif = work_dir / f"raw_sample_{idx}.cif"
        if isinstance(item, tuple):
            src_idx, cplx = item
            cif.write_text(cplx.to_mmcif(), encoding="utf-8")
            ptm = coerce_float(_idx_attr(result, "ptm", src_idx))
            iptm = coerce_float(_idx_attr(result, "iptm", src_idx))
            plddt = _tensor_mean(_idx_attr(result, "plddt", src_idx))
            rscore = coerce_float(_idx_attr(result, "ranking_score", src_idx))
        else:
            src_idx = idx
            cif.write_text(item.complex.to_mmcif(), encoding="utf-8")
            ptm, iptm = coerce_float(getattr(item, "ptm", None)), coerce_float(getattr(item, "iptm", None))
            plddt = _tensor_mean(getattr(item, "plddt", None))
            rscore = coerce_float(getattr(item, "ranking_score", None))
        if rscore is None and ptm is not None:
            rscore = (0.8 * iptm + 0.2 * ptm) if (num_chains > 1 and iptm is not None) else ptm
        samples.append(SampleOutput(cif, src_idx, rscore, ptm, iptm if num_chains > 1 else None, plddt))
    return samples


def run(args: argparse.Namespace) -> int:
    model_key = "esmfold2:fast" if args.variant == "fast" else "esmfold2"
    use_msa = args.variant != "fast"
    ckpt = args.checkpoint or ("biohub/ESMFold2.1-Fast" if args.variant == "fast" else "biohub/ESMFold2.1")
    precision, _, seeds, targets, out_dir = prepare_run(model_key, args)

    if args.dry_run:
        for t in targets:
            tid = str(t["target_id"])
            for s in seeds:
                done = args.resume and is_seed_complete(out_dir, tid, s, args.num_samples)
                msg = "SKIP (complete)" if done else f"ckpt={ckpt}, msa={use_msa}, loops={args.num_loops}"
                print(f"[DRY-RUN] {model_key}({precision}) {tid} seed={s}: {msg}")
        return 0

    torch = importlib.import_module("torch")
    esm_mod = importlib.import_module("esm.models.esmfold2")
    msa_cls = importlib.import_module("esm.utils.msa").MSA
    model_cls = getattr(esm_mod, "EsmFold2Model", None) or getattr(esm_mod, "ESMFold2Model", None)
    if model_cls is None:
        tf_mod = importlib.import_module("transformers.models.esmfold2.modeling_esmfold2")
        model_cls = getattr(tf_mod, "EsmFold2Model", None) or tf_mod.ESMFold2Model

    print(f"=== Loading {ckpt} ({precision}, device={args.device}) ===", flush=True)
    if precision == "bf16":
        model = model_cls.from_pretrained(ckpt, device=args.device, esmc_precision="bf16").eval()
    else:
        model = model_cls.from_pretrained(ckpt, device=args.device, esmc_precision="fp32", dtype=torch.float32).eval()
        orig_ac = torch.amp.autocast
        torch.amp.autocast = lambda dt, *a, **k: orig_ac(dt, *a, **{**k, "enabled": False})  # type: ignore[assignment]
    builder = esm_mod.ESMFold2InputBuilder()

    for i, target in enumerate(targets, start=1):
        tid = str(target["target_id"])
        nchains = sum(len(e["chain_ids"]) for e in target["entities"])
        spi = _build_spi(target, use_msa=use_msa, esm_mod=esm_mod, msa_cls=msa_cls)
        for seed in seeds:
            if args.resume and is_seed_complete(out_dir, tid, seed, args.num_samples):
                print(f"[{i:02d}/{len(targets):02d}] {model_key}({precision}) {tid} seed={seed}: SKIP (complete)")
                continue
            with tempfile.TemporaryDirectory(prefix=f"esmfold2_{tid}_s{seed}_") as tmp:
                wdir = Path(tmp)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    res = builder.fold(
                        model, spi, num_loops=args.num_loops, num_sampling_steps=args.sampling_steps,
                        num_diffusion_samples=args.num_samples, seed=seed,
                    )
                samples = _extract_result_samples(res, wdir, num_chains=nchains)
                if len(samples) == 1 and args.num_samples > 1:
                    for extra in range(1, args.num_samples):
                        with torch.inference_mode():
                            eres = builder.fold(
                                model, spi, num_loops=args.num_loops, num_sampling_steps=args.sampling_steps,
                                num_diffusion_samples=1, seed=seed * 100 + extra,
                            )
                        edir = wdir / f"extra_{extra}"
                        edir.mkdir(parents=True)
                        for es in _extract_result_samples(eres, edir, num_chains=nchains):
                            samples.append(SampleOutput(
                                es.source_path, extra, es.ranking_score, es.ptm, es.iptm, es.mean_plddt,
                            ))
                wall_s = time.perf_counter() - t0
                write_seed_outputs(
                    out_dir, target_id=tid, model=model_key, precision=precision,
                    seed=seed, wall_s=wall_s, samples=samples,
                )
                print(f"[{i:02d}/{len(targets):02d}] {model_key}({precision}) {tid} s={seed} {wall_s:.1f}s", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    spec = UPSTREAM_SPECS["esmfold2"]
    p = argparse.ArgumentParser(description="Run upstream PyTorch ESMFold2.1 / ESMFold2.1-Fast.")
    add_common_args(p, default_precision=spec.default_precision)
    p.add_argument("--variant", choices=("default", "fast"), default="default")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--num-loops", type=int, default=spec.recycling_steps)
    p.add_argument("--sampling-steps", type=int, default=spec.sampling_steps)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
