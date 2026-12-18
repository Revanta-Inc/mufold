"""Upstream PyTorch SimpleFold2 runner (``apple-aiml-research/ml-simplefold@79af3612``)."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import re
import tempfile
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from upstream._common import (
    UPSTREAM_SPECS,
    PrecisionMode,
    SampleOutput,
    add_common_args,
    coerce_float,
    first_float,
    is_seed_complete,
    load_first_json,
    prepare_run,
    write_seed_outputs,
)

_SEED_DIR_RE = re.compile(r"^seed_(\d+)$")


def sample_seeds_for_seed(seed: int, num_samples: int) -> list[int]:
    """Deterministic, disjoint upstream SimpleFold2 seeds for one benchmark ``(target, seed)``."""
    return [seed * 100 + i for i in range(num_samples)]


def collect_simplefold2_samples(
    work_dir: Path, target_id: str, sample_seeds: Sequence[int] | None = None
) -> list[SampleOutput]:
    """Collect upstream SimpleFold2 mmCIFs and confidence JSONs under ``work_dir/<target_id>/seed_<s>/``."""
    qdir = work_dir / target_id
    seed_order: list[int]
    if sample_seeds is not None:
        seed_order = [int(s) for s in sample_seeds]
    else:
        found = []
        if qdir.is_dir():
            for child in sorted(qdir.iterdir()):
                if child.is_dir() and (m := _SEED_DIR_RE.match(child.name)):
                    found.append(int(m.group(1)))
        seed_order = sorted(found)

    samples: list[SampleOutput] = []
    for idx, s in enumerate(seed_order):
        sdir = qdir / f"seed_{s}"
        cif = sdir / f"{target_id}_seed_{s}_sample_0.cif"
        if not cif.is_file():
            cifs = sorted(sdir.glob("*.cif")) if sdir.is_dir() else []
            if not cifs:
                continue
            cif = cifs[0]
        conf = load_first_json(
            (
                sdir / f"{target_id}_seed_{s}_confidences.json",
                cif.with_name(f"{cif.stem.removesuffix('_sample_0')}_confidences.json"),
            )
        )
        samples.append(
            SampleOutput(
                source_path=cif,
                source_index=idx,
                ranking_score=coerce_float(conf.get("ranking_score")),
                ptm=coerce_float(conf.get("ptm")),
                iptm=coerce_float(conf.get("iptm")),
                mean_plddt=first_float(conf, "avg_plddt", "mean_plddt", "plddt"),
            )
        )
    return samples


@contextlib.contextmanager
def _bf16_autocast_override(torch: Any, layers_mod: Any, enabled: bool) -> Iterator[None]:
    """When ``enabled``, run upstream denoiser/confidence under ``bfloat16`` autocast and align QK norm dtypes."""
    if not enabled:
        yield
        return
    orig_ac = torch.autocast
    orig_sdpa = torch.nn.functional.scaled_dot_product_attention
    orig_flex = layers_mod._flex_local_attention

    def _patched_ac(device_type: str, dtype: Any = None, *args: Any, **kwargs: Any) -> Any:
        if device_type == "cuda" and dtype is torch.float32:
            dtype = torch.bfloat16
        return orig_ac(device_type, dtype, *args, **kwargs)

    def _patched_sdpa(q: Any, k: Any, v: Any, *args: Any, **kwargs: Any) -> Any:
        if q.dtype != v.dtype or k.dtype != v.dtype:
            q, k = q.to(v.dtype), k.to(v.dtype)
        return orig_sdpa(q, k, v, *args, **kwargs)

    def _patched_flex(q: Any, k: Any, v: Any, *args: Any, **kwargs: Any) -> Any:
        if q.dtype != v.dtype or k.dtype != v.dtype:
            q, k = q.to(v.dtype), k.to(v.dtype)
        return orig_flex(q, k, v, *args, **kwargs)

    torch.autocast = _patched_ac
    torch.nn.functional.scaled_dot_product_attention = _patched_sdpa
    layers_mod._flex_local_attention = _patched_flex
    try:
        yield
    finally:
        torch.autocast = orig_ac
        torch.nn.functional.scaled_dot_product_attention = orig_sdpa
        layers_mod._flex_local_attention = orig_flex


def run(args: argparse.Namespace) -> int:
    precision: PrecisionMode
    precision, _, seeds, targets, out_dir = prepare_run("simplefold2", args)

    if args.dry_run:
        for t in targets:
            tid = str(t["target_id"])
            for s in seeds:
                done = args.resume and is_seed_complete(out_dir, tid, s, args.num_samples)
                s_seeds = sample_seeds_for_seed(s, args.num_samples)
                msg = "SKIP (complete)" if done else f"model={args.model_name}, sample_seeds={s_seeds}"
                print(f"[DRY-RUN] simplefold2({precision}) {tid} seed={s}: {msg}")
        return 0

    import sys

    # Prevent benchmarks/upstream/simplefold2.py from shadowing the installed simplefold2 package.
    here = str(Path(__file__).resolve().parent)
    sys.path = [p for p in sys.path if p != here]
    torch = importlib.import_module("torch")
    sf2_mod = importlib.import_module("simplefold2.model.sf2")
    layers_mod = importlib.import_module("simplefold2.model.layers")
    pred_mod = importlib.import_module("simplefold2.predict")
    scorer_mod = importlib.import_module("simplefold2.confidence.scorer")

    print(
        f"=== Loading upstream {args.model_name} (precision={precision}, "
        f"matmul={args.matmul_precision}, device={args.device}, confidence={not args.no_confidence}) ===",
        flush=True,
    )
    confidence_model = None
    if not args.no_confidence:
        confidence_model = scorer_mod.ConfidenceScorer.from_pretrained(
            args.confidence_model or scorer_mod.DEFAULT_CONFIDENCE_MODEL,
            device="cpu" if args.offload_plm else args.device,
            cache_dir=args.cache_dir,
            matmul_precision=args.matmul_precision,
        )
        if args.atom_attention is not None:
            confidence_model.set_atom_attention(args.atom_attention)

    model = sf2_mod.SF2Model.from_pretrained(
        args.model_name,
        device=args.device,
        esmc=args.esmc,
        e1=args.e1,
        cache_dir=args.cache_dir,
        matmul_precision=args.matmul_precision,
        offload_plm=args.offload_plm,
    )
    if args.atom_attention is not None:
        model.set_atom_attention(args.atom_attention)
    model.sampler.progress = False
    predictor = pred_mod.Predictor(model, offload_plm=args.offload_plm, confidence_model=confidence_model)

    for i, target in enumerate(targets, start=1):
        tid = str(target["target_id"])
        qpath = Path(target["query_path"])
        for seed in seeds:
            if args.resume and is_seed_complete(out_dir, tid, seed, args.num_samples):
                print(f"[{i:02d}/{len(targets):02d}] simplefold2({precision}) {tid} seed={seed}: SKIP (complete)")
                continue
            s_seeds = sample_seeds_for_seed(seed, args.num_samples)
            with tempfile.TemporaryDirectory(prefix=f"simplefold2_{tid}_s{seed}_") as tmp:
                wdir = Path(tmp)
                t0 = time.perf_counter()
                with _bf16_autocast_override(torch, layers_mod, precision == "bf16"):
                    results = predictor.run(
                        qpath,
                        wdir,
                        seeds=s_seeds,
                        msa_mode="auto",
                        force=True,
                        overwrite=True,
                        smiles_to_ccd=True,
                    )
                wall_s = time.perf_counter() - t0
                if tid in results and "error" in results[tid]:
                    raise RuntimeError(f"upstream simplefold2 failed on {tid}: {results[tid]['error']}")
                samples = collect_simplefold2_samples(wdir, tid, sample_seeds=s_seeds)
                write_seed_outputs(
                    out_dir,
                    target_id=tid,
                    model="simplefold2",
                    precision=precision,
                    seed=seed,
                    wall_s=wall_s,
                    samples=samples,
                )
                print(
                    f"[{i:02d}/{len(targets):02d}] simplefold2({precision}) {tid} s={seed} "
                    f"{wall_s:.1f}s ({len(samples)} samples)",
                    flush=True,
                )
    return 0


def build_parser() -> argparse.ArgumentParser:
    spec = UPSTREAM_SPECS["simplefold2"]
    p = argparse.ArgumentParser(description="Run upstream PyTorch SimpleFold2 on exported frozen inputs.")
    add_common_args(p, default_precision=spec.default_precision)
    p.add_argument("--model-name", type=str, default="simplefold2_3b")
    p.add_argument("--confidence-model", type=str, default=None)
    p.add_argument("--no-confidence", action="store_true")
    p.add_argument("--esmc", type=str, default=None)
    p.add_argument("--e1", type=str, default=None)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--matmul-precision", choices=("medium", "high", "highest"), default="medium")
    p.add_argument("--atom-attention", choices=("flex", "sdpa"), default=None)
    p.add_argument("--offload-plm", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
