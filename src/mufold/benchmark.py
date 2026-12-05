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
