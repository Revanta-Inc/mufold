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

from mufold.benchmark import sweep as sweep_benchmark

KERNELS = ("xla", "highpairformer")
OBJECTIVES = ("contact", "confidence")
# name -> (ESM-C scanned, trunk precision)
VARIANTS = {"base": (False, "fp32"), "scan": (True, "fp32"), "bf16": (False, "bf16"), "scan+bf16": (True, "bf16")}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", action="store_true", help="every kernel and objective, cold then warm")
    parser.add_argument("--kernel", choices=KERNELS, default="xla")
    parser.add_argument("--kernels", default=",".join(KERNELS), help="--sweep: comma-separated kernels")
    parser.add_argument("--objective", choices=OBJECTIVES, default="contact")
    parser.add_argument("--objectives", default=",".join(OBJECTIVES), help="--sweep: comma-separated objectives")
    parser.add_argument("--model", default="esmfold2_experimental", help="a catalog name; random weights of its shapes")
    parser.add_argument("--tiny", action="store_true", help="a tiny model and ESM-C (a smoke test of this script)")
    parser.add_argument("--target-length", type=int, default=150)
    parser.add_argument("--binder-length", type=int, default=100)
    parser.add_argument("--designs", type=int, default=1, help="designs per step (the leading axis of [B, L, 20])")
    parser.add_argument("--microbatch", type=int, default=None, help="designs differentiated at once (None: all)")
    parser.add_argument("--recycling-steps", type=int, default=1)
    parser.add_argument("--sampling-steps", type=int, default=1)
    parser.add_argument("--lm-input", choices=("soft", "hard"), default="hard")
    parser.add_argument("--esmc-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--no-remat", action="store_true")
    parser.add_argument("--esmc-scan", action="store_true", help="ESM-C's blocks stacked and run as a scan")
    parser.add_argument(
        "--precision",
        choices=("fp32", "bf16"),
        default=None,
        help="the pair trunk's precision (default: the model's)",
    )
    parser.add_argument("--variants", default="base", help="--sweep: comma-separated of " + ",".join(VARIANTS))
    parser.add_argument("--runs", type=int, default=5, help="steady-state calls to time")
    parser.add_argument(
        "--ccd", default=None, help="the converted CCD store (default: $ESMFOLD2_CCD_STORE, else weights/)"
    )
    parser.add_argument("--cache-dir", default=None, help="JAX compilation cache directory (this process)")
    parser.add_argument("--triton-cache-dir", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--predict", action="store_true", help="time predict's stages instead of the design step")
    parser.add_argument("--length", type=int, default=256, help="--predict: residues of the protein")
    parser.add_argument("--loops", type=int, default=None, help="--predict: recycling steps (default: predict's)")
    parser.add_argument("--sampler-steps", type=int, default=None, help="--predict: requested sampler steps")
    parser.add_argument("--profile", default=None, help="trace one steady call into this directory and summarize it")
    parser.add_argument("--top", type=int, default=30, help="--profile: kernels to list")
    return parser.parse_args(argv)


def random_esmc(dtype: Any, key: Any) -> Any:
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    from mufold.models.esmc.config import EsmcConfig
    from mufold.models.esmc.model import EsmcModel

    shape = eqx.filter_eval_shape(EsmcModel, EsmcConfig(), key=key)
    leaves, structure = jax.tree.flatten(shape)
    keys = jax.random.split(key, len(leaves))
    filled = [
        0.02 * jax.random.normal(k, leaf.shape, jnp.float32).astype(dtype)
        if isinstance(leaf, jax.ShapeDtypeStruct) and jnp.issubdtype(leaf.dtype, jnp.floating)
        else leaf
        for leaf, k in zip(leaves, keys, strict=True)
    ]
    return jax.tree.unflatten(structure, filled)


def build(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    from mufold.alphabet import AMINO_ACIDS
    from mufold.design import BinderTargetContact, BinderTargetPAE, IPTMLoss, PLDDTLoss, WithinBinderContact
    from mufold.job import Assembly, Protein
    from mufold.models.esmfold2.catalog import CATALOG
    from mufold.models.esmfold2.data import features_for_job
    from mufold.models.esmfold2.design import ESMFold2DesignLoss
    from mufold.models.esmfold2.design_features import ESMFold2DesignFeatures, build_atom_templates
    from mufold.models.esmfold2.model.experimental import ESMFold2Experimental
    from mufold.models.esmfold2.model.release import ESMFold2

    ccd = args.ccd
    key = jax.random.key(args.seed)
    k_fold, k_esmc, k_x = jax.random.split(key, 3)
    if args.tiny:
        from mufold.models.esmc.config import EsmcConfig
        from mufold.models.esmc.model import EsmcModel
        from mufold.models.esmfold2.config import ModelConfig
        from mufold.models.esmfold2.tests._tiny import LM_LAYERS, LM_WIDTH, tiny_config

        config = ModelConfig.from_json(tiny_config("experimental"))
        esmc = EsmcModel(
            EsmcConfig(hidden_size=LM_WIDTH, num_attention_heads=4, num_hidden_layers=LM_LAYERS), key=k_esmc
        )
    else:
        config = CATALOG[args.model].config()
        esmc = random_esmc(jnp.dtype(args.esmc_dtype), k_esmc)
    cls = ESMFold2 if config.type == "release" else ESMFold2Experimental
    if args.esmc_scan:
        esmc = esmc.prestacked()
    model = eqx.tree_at(lambda m: m.esmc, cls(config, key=k_fold), esmc, is_leaf=lambda x: x is None)

    rng = np.random.default_rng(args.seed)
    target = "".join(rng.choice(list(AMINO_ACIDS), args.target_length))
    job = features_for_job(
        Assembly([Protein("G" * args.binder_length, ids="B"), Protein(target, ids="T")], name="bench"), ccd=ccd
    )
    rows = np.flatnonzero(np.asarray(job.features["asym_id"]) == 0)
    features = ESMFold2DesignFeatures(job, rows, templates=build_atom_templates(ccd), ccd=ccd)
    objective = (
        BinderTargetContact() + WithinBinderContact()
        if args.objective == "contact"
        else PLDDTLoss() + BinderTargetPAE() + IPTMLoss()
    )
    loss = ESMFold2DesignLoss(
        model,
        features,
        output_loss=objective,
        kernel=args.kernel,
        trunk_precision=args.precision,
        remat=not args.no_remat,
        recycling_steps=args.recycling_steps,
        sampling_steps=args.sampling_steps,
        num_samples=1,
        batch_size=args.microbatch,
        lm_input=args.lm_input,
    )
    x = jax.nn.softmax(jax.random.normal(k_x, (args.designs, args.binder_length, 20)))
    return loss, x, jax.random.split(jax.random.key(args.seed + 1), args.designs)


def run_one(args: argparse.Namespace) -> dict[str, Any]:
    from mufold.benchmark import time_design_step

    loss, report = time_design_step(
        lambda: build(args), runs=args.runs, cache_dir=args.cache_dir, profile_dir=args.profile
    )
    if args.profile:
        print_trace_summary(Path(args.profile), args.top)
    return {
        "kernel": args.kernel,
        "objective": args.objective,
        "esmc_scan": args.esmc_scan,
        "precision": loss.trunk_precision,
        "lm_input": args.lm_input,
        "model": args.model,
        "target_length": args.target_length,
        "binder_length": args.binder_length,
        "designs": args.designs,
    } | report


def build_model(args: argparse.Namespace) -> Any:
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    from mufold.models.esmfold2.catalog import CATALOG
    from mufold.models.esmfold2.inference import prepare
    from mufold.models.esmfold2.model.experimental import ESMFold2Experimental
    from mufold.models.esmfold2.model.release import ESMFold2

    k_fold, k_esmc = jax.random.split(jax.random.key(args.seed))
    config = CATALOG[args.model].config()
    if args.tiny:
        from mufold.models.esmc.config import EsmcConfig
        from mufold.models.esmc.model import EsmcModel
        from mufold.models.esmfold2.config import ModelConfig
        from mufold.models.esmfold2.tests._tiny import LM_LAYERS, LM_WIDTH, tiny_config

        config = ModelConfig.from_json(tiny_config(config.type))
        esmc = EsmcModel(
            EsmcConfig(hidden_size=LM_WIDTH, num_attention_heads=4, num_hidden_layers=LM_LAYERS), key=k_esmc
        )
    else:
        esmc = random_esmc(jnp.dtype(args.esmc_dtype), k_esmc)
    cls = ESMFold2 if config.type == "release" else ESMFold2Experimental
    model = eqx.tree_at(lambda m: m.esmc, cls(config, key=k_fold), esmc, is_leaf=lambda x: x is None)
    return prepare(model)


def run_predict(args: argparse.Namespace) -> dict[str, Any]:
    import jax

    from mufold.alphabet import AMINO_ACIDS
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
    rng = np.random.default_rng(args.seed)
    sequence = "".join(rng.choice(list(AMINO_ACIDS), args.length))
    job = features_for_job(Assembly([Protein(sequence)], name="bench"), ccd=args.ccd)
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
        *("--model", args.model),
        *("--target-length", str(args.target_length)),
        *("--binder-length", str(args.binder_length)),
        *("--designs", str(args.designs)),
        *("--recycling-steps", str(args.recycling_steps)),
        *("--sampling-steps", str(args.sampling_steps)),
        *("--lm-input", args.lm_input),
        *("--esmc-dtype", args.esmc_dtype),
        *("--runs", str(args.runs)),
        *("--seed", str(args.seed)),
    ]
    if args.microbatch is not None:
        forwarded += ["--microbatch", str(args.microbatch)]
    if args.no_remat:
        forwarded.append("--no-remat")
    if args.tiny:
        forwarded.append("--tiny")
    if args.ccd:
        forwarded += ["--ccd", args.ccd]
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
