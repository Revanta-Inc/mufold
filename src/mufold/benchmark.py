import argparse
import itertools
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

EVENTS = {
    "/jax/core/compile/jaxpr_trace_duration": "trace_s",
    "/jax/core/compile/jaxpr_to_mlir_module_duration": "lower_s",
    "/jax/core/compile/backend_compile_duration": "xla_compile_s",
    "/jax/compilation_cache/cache_retrieval_time_sec": "cache_retrieval_s",
}

DEFAULT_REPORT_FIELDS = (
    "kernel",
    "objective",
    "tiny",
    "target_length",
    "binder_length",
    "designs",
    "recycling_steps",
    "sampling_steps",
)


def design_bench_parser(
    description: str | None,
    *,
    kernels: Sequence[str] = ("xla", "auto", "highpairformer"),
    objectives: Sequence[str] = ("contact", "confidence"),
    precision: bool = False,
    precision_default: str | None = "auto",
    precision_help: str = "the trunk's precision",
    kernel_help: str | None = None,
    tiny_help: str = "a tiny model (a smoke test of this script)",
    microbatch: bool = False,
    microbatch_default: int | None = None,
    microbatch_help: str = "designs differentiated at once (default: 1)",
    recycling_steps: int = 0,
    sampling_steps: int = 1,
    sampling_steps_help: str | None = None,
    sweep_kernels: Sequence[str] | None = None,
    sweep_variants: Sequence[str] | None = None,
    sweep_default_variants: str | None = None,
    sweep_help: str = "every kernel and objective, cold then warm",
    triton_cache_dir: bool = False,
) -> argparse.ArgumentParser:
    """Common CLI options shared by model design-gradient benchmark scripts."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    if sweep_kernels is not None:
        parser.add_argument("--sweep", action="store_true", help=sweep_help)
    parser.add_argument("--kernel", choices=tuple(kernels), default="xla", help=kernel_help)
    if sweep_kernels is not None:
        parser.add_argument("--kernels", default=",".join(sweep_kernels), help="--sweep: comma-separated kernels")
    parser.add_argument("--objective", choices=tuple(objectives), default=objectives[0])
    if sweep_kernels is not None:
        parser.add_argument("--objectives", default=",".join(objectives), help="--sweep: comma-separated objectives")
    if precision:
        if precision_default == "auto":
            from mufold.nn.precision import default_precision

            resolved_precision: str | None = default_precision(non_mlx="fp32")
        else:
            resolved_precision = precision_default
        parser.add_argument("--precision", choices=("fp32", "bf16"), default=resolved_precision, help=precision_help)
    if sweep_variants is not None:
        default_variants = ",".join(sweep_variants) if sweep_default_variants is None else sweep_default_variants
        parser.add_argument(
            "--variants", default=default_variants, help="--sweep: comma-separated of " + ",".join(sweep_variants)
        )
    parser.add_argument("--tiny", action="store_true", help=tiny_help)
    parser.add_argument("--target-length", type=int, default=150)
    parser.add_argument("--binder-length", type=int, default=100)
    parser.add_argument("--designs", type=int, default=1, help="designs per step (the leading axis of [B, L, 20])")
    if microbatch:
        parser.add_argument("--microbatch", type=int, default=microbatch_default, help=microbatch_help)
    parser.add_argument("--recycling-steps", type=int, default=recycling_steps)
    parser.add_argument("--sampling-steps", type=int, default=sampling_steps, help=sampling_steps_help)
    parser.add_argument("--no-remat", action="store_true")
    parser.add_argument("--runs", type=int, default=5, help="steady-state calls to time")
    parser.add_argument("--cache-dir", default=None, help="JAX compilation cache directory (this process)")
    if triton_cache_dir:
        parser.add_argument("--triton-cache-dir", default=None)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def random_model_tree(
    cls: Callable[..., Any],
    *args: Any,
    key: Any,
    scale: float | None = None,
    dtype: Any = None,
    **kwargs: Any,
) -> Any:
    """Materialize an Equinox module with random floating leaves via `filter_eval_shape`."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    shape = eqx.filter_eval_shape(cls, *args, key=key, **kwargs)
    leaves, structure = jax.tree.flatten(shape)
    keys = jax.random.split(key, len(leaves))

    def fill(leaf: Any, k: Any) -> Any:
        if not (isinstance(leaf, jax.ShapeDtypeStruct) and jnp.issubdtype(leaf.dtype, jnp.floating)):
            return leaf
        if scale is not None:
            arr = scale * jax.random.normal(k, leaf.shape, jnp.float32)
        else:
            fan = leaf.shape[-1] if leaf.shape else 1
            std = 1.0 / max(1, fan) ** 0.5 + 0.3 * (len(leaf.shape) == 1)
            arr = std * jax.random.normal(k, leaf.shape)
        return arr.astype(dtype) if dtype is not None else arr

    return jax.tree.unflatten(structure, [fill(leaf, k) for leaf, k in zip(leaves, keys, strict=True)])


def synthetic_sequence(length: int, seed: int) -> str:
    """A reproducible random amino-acid sequence of `length`."""
    import numpy as np

    from mufold.alphabet import AMINO_ACIDS

    return "".join(np.random.default_rng(seed).choice(list(AMINO_ACIDS), length))


def synthetic_design_job(
    binder_length: int,
    target_length: int,
    seed: int,
    *,
    ids: tuple[str, str] | None = ("B", "T"),
    unpaired_msa: str | None = None,
) -> Any:
    """A two-chain binder (poly-G) + random-target `Assembly`."""
    from mufold.job import Assembly, Protein

    target = synthetic_sequence(target_length, seed)
    binder_kw: dict[str, Any] = {} if unpaired_msa is None else {"unpaired_msa": unpaired_msa}
    target_kw: dict[str, Any] = {} if unpaired_msa is None else {"unpaired_msa": unpaired_msa}
    if ids is not None:
        binder_kw["ids"] = ids[0]
        target_kw["ids"] = ids[1]
    return Assembly([Protein("G" * binder_length, **binder_kw), Protein(target, **target_kw)])


def design_inputs(key: Any, designs: int, binder_length: int, seed: int) -> tuple[Any, Any]:
    """Random softmax sequence probabilities `[B, L, 20]` and per-design PRNG keys."""
    import jax

    x = jax.nn.softmax(jax.random.normal(key, (designs, binder_length, 20)))
    return x, jax.random.split(jax.random.key(seed + 1), designs)


def design_objective(name: str) -> Any:
    """Standard benchmark design objective for `'contact'`, `'confidence'`, or `'sampled'`."""
    from mufold.design import (
        BinderTargetContact,
        BinderTargetPAE,
        IPTMLoss,
        PLDDTLoss,
        SampledBinderTargetContact,
        WithinBinderContact,
    )

    if name == "contact":
        return BinderTargetContact() + WithinBinderContact()
    if name == "confidence":
        return PLDDTLoss() + BinderTargetPAE() + IPTMLoss()
    if name == "sampled":
        return SampledBinderTargetContact()
    raise ValueError(f"unknown benchmark objective: {name!r}")


def run_design_bench(
    build: Callable[[argparse.Namespace], tuple[Any, Any, Any]],
    args: argparse.Namespace,
    *,
    fields: Sequence[str] = DEFAULT_REPORT_FIELDS,
    extra: Callable[[Any], Mapping[str, Any]] | None = None,
    profile_dir: str | None = None,
) -> dict[str, Any]:
    """Time `build(args)` and prefix the report with selected `args` fields and `extra(loss)`."""
    loss, report = time_design_step(
        lambda: build(args), runs=args.runs, cache_dir=args.cache_dir, profile_dir=profile_dir
    )
    header: dict[str, Any] = {name: getattr(args, name) for name in fields}
    if extra is not None:
        header |= dict(extra(loss))
    return header | report


def time_design_step(
    build: Callable[[], tuple], *, runs: int, cache_dir: str | None = None, profile_dir: str | None = None
) -> tuple[Any, dict]:
    """`build()`'s `(loss, x, keys)`: the loss and a report of `batch_value_and_grad` on them."""
    import jax
    import numpy as np

    from mufold.design.optimizers import batch_value_and_grad

    if cache_dir:
        jax.config.update("jax_compilation_cache_dir", cache_dir)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    durations: dict[str, float] = defaultdict(float)

    def listen(event: str, duration_secs: float, **_: str | int) -> None:
        if event in EVENTS:
            durations[EVENTS[event]] += duration_secs

    jax.monitoring.register_event_duration_secs_listener(listen)

    def step() -> tuple[float, Any]:
        t0 = time.perf_counter()
        result = jax.block_until_ready(batch_value_and_grad(loss, x, keys))
        return time.perf_counter() - t0, result

    try:
        t0 = time.perf_counter()
        loss, x, keys = build()
        jax.block_until_ready((loss, x))
        build_s = time.perf_counter() - t0
        durations.clear()  # building the inputs is not the step's compile
        first_call_s, ((values, _), grad) = step()
        compile_events = dict(durations)
    finally:
        jax.monitoring.unregister_event_duration_listener(listen)
    times = [step()[0] for _ in range(runs)]
    steady_s = statistics.median(times) if times else 0.0
    if profile_dir:
        with jax.profiler.trace(profile_dir, create_perfetto_trace=True):
            step()

    device = jax.local_devices()[0]
    grad = np.asarray(grad)
    centered = grad - grad.mean(axis=-1, keepdims=True)
    return loss, {
        "backend": jax.default_backend(),
        "device": device.device_kind,
        "build_s": round(build_s, 2),
        "first_call_s": round(first_call_s, 2),
        "compile_s": round(max(first_call_s - steady_s, 0.0), 2),
        "steady_s": round(steady_s, 4),
        "steady_min_s": round(min(times), 4) if times else None,
        "breakdown_s": {k: round(v, 2) for k, v in sorted(compile_events.items())},
        "peak_gb": round((device.memory_stats() or {}).get("peak_bytes_in_use", 0) / 2**30, 2),
        "loss": [float(v) for v in np.asarray(values)],
        "grad_norm": [float(v) for v in np.sqrt(np.sum(centered**2, axis=(-2, -1)))],
        "finite": bool(np.isfinite(np.asarray(values)).all() and np.isfinite(grad).all()),
    }


def _child(module: str, argv: Sequence[str], cache: Path, labels: dict[str, str]) -> dict[str, Any]:
    started = time.perf_counter()
    done = subprocess.run(
        [sys.executable, "-m", module, *argv],
        env=os.environ | {"TRITON_CACHE_DIR": str(cache / "triton")},
        capture_output=True,
        text=True,
        check=False,
    )
    wall = time.perf_counter() - started
    lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
    if done.returncode or not lines:
        error = " | ".join((done.stderr or done.stdout).strip().splitlines()[-6:]) or "no result"
        print(f"FAILED {'/'.join(labels.values())}: {error}", flush=True)
        return labels | {"error": error}
    result = json.loads(lines[-1]) | labels | {"process_s": round(wall, 1)}
    print(json.dumps(result), flush=True)
    return result


def _report(results: list[dict[str, Any]], baseline: str) -> None:
    reports = {(r["objective"], r["kernel"], r["variant"], r["phase"]): r for r in results}
    columns = [
        "objective",
        "kernel",
        "variant",
        "cold first call",
        "cold compile",
        "warm first call",
        "warm compile",
        "steady step",
        "peak GB",
    ]
    rows = ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)]
    comparisons = []
    for (objective, kernel, variant, phase), cold in reports.items():
        if phase != "cold":
            continue
        warm = reports.get((objective, kernel, variant, "warm"))
        failed = next(
            (r["error"] if r is not None else "no result" for r in (cold, warm) if r is None or "error" in r), None
        )
        if failed is not None:
            rows.append(f"| {objective} | {kernel} | {variant} | failed: {failed[:80]} |")
        else:
            assert warm is not None
            rows.append(
                f"| {objective} | {kernel} | {variant} | {cold['first_call_s']:.1f} s | {cold['compile_s']:.1f} s | "
                f"{warm['first_call_s']:.1f} s | {warm['compile_s']:.1f} s | {warm['steady_s'] * 1e3:.0f} ms | "
                f"{cold['peak_gb']:.1f} |"
            )
        base = reports.get((objective, "xla", baseline, "cold"))
        if (kernel, variant) == ("xla", baseline) or base is None or "loss" not in base or "loss" not in cold:
            continue
        differences = [
            max(abs(x - y) / max(abs(y), 1e-9) for x, y in zip(cold[key], base[key], strict=True))
            for key in ("loss", "grad_norm")
        ]
        comparisons.append(
            f"{objective}/{kernel}/{variant} vs xla/{baseline}: loss rel diff {differences[0]:.1e}, "
            f"grad-norm rel diff {differences[1]:.1e}"
        )
    print("\n" + "\n".join(rows))
    for line in comparisons:
        print(line)
    print("\nJSON:", json.dumps(results))


def common_sweep_args(args: argparse.Namespace) -> list[str]:
    """Forward the shared `design_bench_parser` options into a `--sweep` subprocess."""
    out = [
        "--target-length",
        str(args.target_length),
        "--binder-length",
        str(args.binder_length),
        "--designs",
        str(args.designs),
        "--recycling-steps",
        str(args.recycling_steps),
        "--sampling-steps",
        str(args.sampling_steps),
        "--runs",
        str(args.runs),
        "--seed",
        str(args.seed),
    ]
    if getattr(args, "microbatch", None) is not None:
        out += ["--microbatch", str(args.microbatch)]
    if args.no_remat:
        out.append("--no-remat")
    if args.tiny:
        out.append("--tiny")
    return out


def sweep(
    module: str,
    args: argparse.Namespace,
    *,
    forwarded: Sequence[str],
    variants: Mapping[str, Sequence[str]],
    baseline: str,
) -> None:
    kernels = [k for k in args.kernels.split(",") if k]
    objectives = [o for o in args.objectives.split(",") if o]
    selected = {v: variants[v] for v in args.variants.split(",") if v}
    results = []
    with tempfile.TemporaryDirectory(prefix=module.replace(".", "-") + "-") as root:
        for objective, kernel, variant in itertools.product(objectives, kernels, selected):
            cache = Path(root) / f"{objective}-{kernel}-{variant}"
            argv = [
                *forwarded,
                "--kernel",
                kernel,
                "--objective",
                objective,
                "--cache-dir",
                str(cache / "jax"),
                *selected[variant],
            ]
            for phase in ("cold", "warm"):
                labels = {"kernel": kernel, "objective": objective, "variant": variant, "phase": phase}
                results.append(_child(module, argv, cache, labels))
    _report(results, baseline)
