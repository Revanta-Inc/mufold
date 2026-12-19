"""Compare cold, warm-cache, and steady-state ESMFold2 design-gradient timings."""

import argparse
import gzip
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from mufold.benchmark import (
    common_sweep_args,
    design_bench_parser,
    design_inputs,
    design_objective,
    random_model_tree,
    run_design_bench,
    synthetic_design_job,
    synthetic_sequence,
)
from mufold.benchmark import sweep as sweep_benchmark

KERNELS = ("xla", "highpairformer")
OBJECTIVES = ("contact", "confidence")
# name -> (ESM-C scanned, trunk precision)
VARIANTS = {"base": (False, "fp32"), "scan": (True, "fp32"), "bf16": (False, "bf16"), "scan+bf16": (True, "bf16")}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = design_bench_parser(
        __doc__,
        kernels=KERNELS,
        objectives=OBJECTIVES,
        precision=True,
        precision_default=None,
        precision_help="the pair trunk's precision (default: the model's)",
        tiny_help="a tiny model and ESM-C (a smoke test of this script)",
        microbatch=True,
        microbatch_default=None,
        microbatch_help="designs differentiated at once (None: all)",
        recycling_steps=1,
        sampling_steps=1,
        sweep_kernels=KERNELS,
        sweep_variants=tuple(VARIANTS),
        sweep_default_variants="base",
        triton_cache_dir=True,
    )
    parser.add_argument("--model", default="esmfold2_experimental", help="a catalog name; random weights of its shapes")
    parser.add_argument("--lm-input", choices=("soft", "hard"), default="hard")
    parser.add_argument("--esmc-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--esmc-scan", action="store_true", help="ESM-C's blocks stacked and run as a scan")
    parser.add_argument(
        "--ccd", default=None, help="the converted CCD store (default: $ESMFOLD2_CCD_STORE, else weights/)"
    )
    parser.add_argument("--predict", action="store_true", help="time predict's stages instead of the design step")
    parser.add_argument("--length", type=int, default=256, help="--predict: residues of the protein")
    parser.add_argument("--loops", type=int, default=None, help="--predict: recycling steps (default: predict's)")
    parser.add_argument("--sampler-steps", type=int, default=None, help="--predict: requested sampler steps")
    parser.add_argument("--profile", default=None, help="trace one steady call into this directory and summarize it")
    parser.add_argument("--top", type=int, default=30, help="--profile: kernels to list")
    return parser.parse_args(argv)


def random_esmc(dtype: Any, key: Any) -> Any:
    from mufold.models.esmc.config import EsmcConfig
    from mufold.models.esmc.model import EsmcModel

    return random_model_tree(EsmcModel, EsmcConfig(), key=key, scale=0.02, dtype=dtype)


def _assemble_model(
    args: argparse.Namespace, k_fold: Any, k_esmc: Any, *, tiny_type: str | None = None, esmc_scan: bool = False
) -> Any:
    import equinox as eqx
    import jax.numpy as jnp

    from mufold.models.esmfold2.catalog import CATALOG
    from mufold.models.esmfold2.model.experimental import ESMFold2Experimental
    from mufold.models.esmfold2.model.release import ESMFold2

    if args.tiny:
        from mufold.models.esmc.config import EsmcConfig
        from mufold.models.esmc.model import EsmcModel
        from mufold.models.esmfold2.config import ModelConfig
        from mufold.models.esmfold2.tests._tiny import LM_LAYERS, LM_WIDTH, tiny_config

        kind = tiny_type or CATALOG[args.model].config().type
        config = ModelConfig.from_json(tiny_config(kind))
        esmc = EsmcModel(
            EsmcConfig(hidden_size=LM_WIDTH, num_attention_heads=4, num_hidden_layers=LM_LAYERS), key=k_esmc
        )
    else:
        config = CATALOG[args.model].config()
        esmc = random_esmc(jnp.dtype(args.esmc_dtype), k_esmc)
    cls = ESMFold2 if config.type == "release" else ESMFold2Experimental
    if esmc_scan:
        esmc = esmc.prestacked()
    return eqx.tree_at(lambda m: m.esmc, cls(config, key=k_fold), esmc, is_leaf=lambda x: x is None)


def build(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    import jax

    from mufold.models.esmfold2.data import features_for_job
    from mufold.models.esmfold2.design import ESMFold2DesignLoss
    from mufold.models.esmfold2.design_features import ESMFold2DesignFeatures, build_atom_templates

    ccd = args.ccd
    k_fold, k_esmc, k_x = jax.random.split(jax.random.key(args.seed), 3)
    model = _assemble_model(args, k_fold, k_esmc, tiny_type="experimental", esmc_scan=args.esmc_scan)
    job = features_for_job(synthetic_design_job(args.binder_length, args.target_length, args.seed), ccd=ccd)
    rows = np.flatnonzero(np.asarray(job.features["asym_id"]) == 0)
    features = ESMFold2DesignFeatures(job, rows, templates=build_atom_templates(ccd), ccd=ccd)
    loss = ESMFold2DesignLoss(
        model,
        features,
        output_loss=design_objective(args.objective),
        kernel=args.kernel,
        trunk_precision=args.precision,
        remat=not args.no_remat,
        recycling_steps=args.recycling_steps,
        sampling_steps=args.sampling_steps,
        num_samples=1,
        batch_size=args.microbatch,
        lm_input=args.lm_input,
    )
    x, keys = design_inputs(k_x, args.designs, args.binder_length, args.seed)
    return loss, x, keys


def run_one(args: argparse.Namespace) -> dict[str, Any]:
    report = run_design_bench(
        build,
        args,
        fields=("kernel", "objective", "esmc_scan", "lm_input", "model", "target_length", "binder_length", "designs"),
        extra=lambda loss: {"precision": loss.trunk_precision},
        profile_dir=args.profile,
    )
    if args.profile:
        print_trace_summary(Path(args.profile), args.top)
    return report


def build_model(args: argparse.Namespace) -> Any:
    import jax

    from mufold.models.esmfold2.inference import prepare

    k_fold, k_esmc = jax.random.split(jax.random.key(args.seed))
    return prepare(_assemble_model(args, k_fold, k_esmc))


def run_predict(args: argparse.Namespace) -> dict[str, Any]:
    import jax

    from mufold.job import Assembly, Protein
    from mufold.models.esmfold2.data import features_for_job
    from mufold.models.esmfold2.inference import (
        FoldOptions,
        SamplerConfig,
        _executables,
        _post_trunk_features,
        _prepare,
        predict,
    )
    from mufold.nn.stages import partition_params

    t0 = time.perf_counter()
    model = build_model(args)
    job = features_for_job(Assembly([Protein(synthetic_sequence(args.length, args.seed))]), ccd=args.ccd)
    jax.block_until_ready(model)
    build_s = time.perf_counter() - t0
    options: FoldOptions = {"kernel": args.kernel}
    if args.precision is not None:
        options["precision"] = args.precision
    if args.loops is not None:
        options["recycling_steps"] = args.loops
    if args.sampler_steps is not None:
        options["sampler"] = SamplerConfig(num_steps=args.sampler_steps)
    key = jax.random.key(args.seed + 1)

    t0 = time.perf_counter()
    first = predict(model, job, key=key, **options)
    jax.block_until_ready(first.coords)
    first_call_s = time.perf_counter() - t0

    arrays, statics = _prepare(model, job, key, options)
    lm, _, f, intra, k_trunk, k_sample = arrays
    params, _ = partition_params(model)
    lm_stage, trunk_stage, sample_stage, confidence_stage = _executables(model, arrays, statics)

    def stages(trace: Path | None = None) -> dict[str, float]:
        """Run the four stages one after the other, each synchronized (and traced into ``trace/<stage>``)."""
        took = {}

        def run(name: str, stage: Any, *stage_args: Any) -> Any:
            t = time.perf_counter()
            if trace is None:
                out = jax.block_until_ready(stage(*stage_args))
            else:
                with jax.profiler.trace(str(trace / name), create_perfetto_trace=True):
                    out = jax.block_until_ready(stage(*stage_args))
            took[name] = time.perf_counter() - t
            return out

        states = run("esmc", lm_stage, params, *lm)
        x_inputs, token_mask, z, _ = run("trunk", trunk_stage, params, f, states, k_trunk)
        f_post = _post_trunk_features(f)
        coords = run("sampler", sample_stage, params, f_post, x_inputs, token_mask, z, k_sample)
        run("confidence", confidence_stage, params, f_post, x_inputs, token_mask, z, coords, intra)
        return took

    runs = [stages() for _ in range(args.runs)]
    calls = []
    for _ in range(args.runs):
        t = time.perf_counter()
        jax.block_until_ready(predict(model, job, key=key, **options).coords)
        calls.append(time.perf_counter() - t)
    if args.profile:
        stages(Path(args.profile))
        for name in ("esmc", "trunk", "sampler", "confidence"):
            print(f"\n#### {name}", flush=True)
            print_trace_summary(Path(args.profile) / name, args.top)
    stats = jax.local_devices()[0].memory_stats() or {}
    return {
        "mode": "predict",
        "model": args.model,
        "kernel": args.kernel,
        "precision": statics["precision"],
        "length": args.length,
        "loops": statics["recycling_steps"],
        "sampler_steps": statics["sampler"].num_steps,
        "device": jax.local_devices()[0].device_kind,
        "build_s": round(build_s, 2),
        "first_call_s": round(first_call_s, 2),
        "steady_s": round(statistics.median(calls), 4),
        "stages_s": {k: round(statistics.median(r[k] for r in runs), 4) for k in runs[0]},
        "peak_gb": round(stats.get("peak_bytes_in_use", 0) / 2**30, 2),
        "plddt": float(np.asarray(first.confidence.plddt_atom).mean()),
        "finite": bool(np.isfinite(np.asarray(first.coords)).all()),
    }


def print_trace_summary(directory: Path, top: int) -> None:
    trace = next(directory.rglob("*.trace.json.gz"))
    with gzip.open(trace, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    processes = {e["pid"]: e["args"]["name"] for e in events if e.get("ph") == "M" and e.get("name") == "process_name"}
    threads = {
        (e["pid"], e["tid"]): e["args"]["name"] for e in events if e.get("ph") == "M" and e.get("name") == "thread_name"
    }
    kernels = [
        e
        for e in events
        if e.get("ph") == "X"
        and "GPU" in processes.get(e["pid"], "")
        and threads.get((e["pid"], e["tid"]), "").startswith("Stream")
    ]
    total = sum(e["dur"] for e in kernels)
    by_name: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    for e in kernels:
        by_name[e["name"]] += e["dur"]
        counts[e["name"]] += 1
    print(f"== {total / 1e3:.1f} ms of kernels, {len(kernels)} launches", flush=True)
    for name, dur in by_name.most_common(top):
        print(f"{dur / 1e3:9.2f} ms {100 * dur / total:5.1f}% x{counts[name]:<6} {name[:150]}", flush=True)


def sweep(args: argparse.Namespace) -> None:
    forwarded = [
        *common_sweep_args(args),
        *("--model", args.model, "--lm-input", args.lm_input, "--esmc-dtype", args.esmc_dtype),
        *(("--ccd", args.ccd) if args.ccd else ()),
    ]
    sweep_benchmark(
        "mufold.models.esmfold2.bench",
        args,
        forwarded=forwarded,
        variants={
            name: ["--precision", precision, *(["--esmc-scan"] if scan else [])]
            for name, (scan, precision) in VARIANTS.items()
        },
        baseline="base",
    )


def main() -> None:
    args = parse_args()
    if args.triton_cache_dir:
        os.environ["TRITON_CACHE_DIR"] = args.triton_cache_dir
    if args.sweep:
        sweep(args)
    elif args.predict:
        print(json.dumps(run_predict(args)))
    else:
        print(json.dumps(run_one(args)))


if __name__ == "__main__":
    main()
