import contextlib
import ctypes
import gc
import sys
from collections.abc import Callable, Hashable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import equinox as eqx
import jax
from highpairformer import jax as hpf_jax
from jax.core import Tracer

from mufold.nn.kernels import fast_inference_state, mlx_available
from mufold.progress import check_aborted, progress_observer, step_callbacks_enabled

__all__ = [
    "CompilationRecord",
    "StageArgs",
    "StageCache",
    "compile_stages",
    "partition_params",
    "stage_compiler_options",
    "staged_executables",
    "trim_host_memory",
]


def _load_malloc_trim() -> Callable[[int], int] | None:
    if sys.platform != "linux":
        return None
    with contextlib.suppress(OSError, AttributeError):
        fn = ctypes.CDLL("libc.so.6").malloc_trim
        fn.argtypes = (ctypes.c_size_t,)
        fn.restype = ctypes.c_int
        return fn
    return None


_MALLOC_TRIM = _load_malloc_trim()


def trim_host_memory() -> None:
    gc.collect()
    if _MALLOC_TRIM is not None:
        _MALLOC_TRIM(0)


type Options = dict[str, Any] | None
type StageArgs = Callable[[Sequence[Any]], tuple[Any, ...] | None]


@dataclass(frozen=True)
class CompilationRecord:
    """Stage preparation times; the public HighPairformer JIT compiles lazily on MLX."""

    stage_seconds: tuple[float | None, ...]
    wall_seconds: float  # lowering plus concurrent compilation
    token_count: int | None = None


class StageCache:
    """Executables and their cold compilation costs. Clearing releases both, without clearing JAX's other caches."""

    def __init__(self) -> None:
        self._executables: dict[Hashable, tuple[Any, ...]] = {}
        self._records: dict[tuple[Any, ...], CompilationRecord] = {}

    def __len__(self) -> int:
        return len(self._executables)

    def clear(self) -> None:
        self._executables.clear()
        self._records.clear()
        trim_host_memory()

    def history(self) -> tuple[CompilationRecord, ...]:
        """One record per cached signature, in compilation order."""
        return tuple(self._records.values())

    def record(self, executables: tuple[Any, ...]) -> CompilationRecord | None:
        """The cold cost of these executables, or None for stage bodies composed under a trace."""
        return self._records.get(executables)


def partition_params(model: Any) -> tuple[Any, Any]:
    return eqx.partition(
        model,
        lambda leaf: eqx.is_array(leaf) or isinstance(leaf, jax.ShapeDtypeStruct) or hpf_jax.is_mlx_array(leaf),
    )


def stage_compiler_options(
    n_stages: int, *, tuned: int | None = None, autotune_all: bool = False
) -> tuple[dict[str, Any] | None, ...]:
    """XLA options for each stage: None off CUDA; on CUDA, Triton GEMM autotuning off, and the rest only for `tuned`."""
    if jax.default_backend() != "gpu":
        return (None,) * n_stages
    if autotune_all:
        return ({},) * n_stages
    keep = {
        "xla_gpu_enable_triton_gemm": False,
        "xla_disable_hlo_passes": "cublas-pad-for-gemms,dot-merger",
    }
    off = {**keep, "xla_gpu_autotune_level": 0}
    return tuple(keep if i == tuned else off for i in range(n_stages))


def compile_stages(
    stages: Sequence[Callable[..., Any]],
    options: Sequence[Options],
    args: Sequence[StageArgs],
    *,
    timings: list[float | None] | None = None,
) -> tuple[Any, ...]:
    """Lower the stages in order, compiling each as soon as it is lowered, on threads."""
    obs = progress_observer()
    check_aborted()
    stage_names = tuple(getattr(stage, "__name__", f"stage_{i}") for i, stage in enumerate(stages))
    if mlx_available():
        results: list[tuple[Any, float | None]] = []
        outs_mlx: list[Any] = []
        obs.on_compile_start(stage_names, cached=False, lazy=True)
        for index, (stage, make_args) in enumerate(zip(stages, args, strict=True)):
            check_aborted()
            stage_args = make_args(outs_mlx)
            if stage_args is None:
                results.append((None, None))
                outs_mlx.append(None)
                continue
            obs.on_compile_stage_start(index, stage_names[index])
            started = perf_counter()
            executable = hpf_jax.jit(stage)
            outs_mlx.append(jax.eval_shape(stage, *hpf_jax.to_abstract(stage_args)))
            elapsed = perf_counter() - started
            results.append((executable, elapsed))
            obs.on_compile_stage_done(index, stage_names[index], elapsed)
        obs.on_compile_done(cached=False)
        if timings is not None:
            timings.extend(seconds for _, seconds in results)
        return tuple(executable for executable, _ in results)

    tuned = [o is not None and o.get("xla_gpu_autotune_level") != 0 for o in options]
    jitted = [jax.jit(f, compiler_options=o) for f, o in zip(stages, options, strict=True)]
    compiling: list[Future[Any] | None] = []
    outs: list[Any] = []

    obs.on_compile_start(stage_names, cached=False, lazy=False)

    def compile_one(index: int, name: str, lowered: Any) -> tuple[Any, float]:
        check_aborted()
        started = perf_counter()
        executable = lowered.compile()
        elapsed = perf_counter() - started
        obs.on_compile_stage_done(index, name, elapsed)
        return executable, elapsed

    with ThreadPoolExecutor(max_workers=len(stages)) as pool, ThreadPoolExecutor(max_workers=1) as tuned_pool:
        for index, (stage, make_args) in enumerate(zip(jitted, args, strict=True)):
            check_aborted()
            stage_args = make_args(outs)
            if stage_args is None:
                compiling.append(None)
                outs.append(None)
                continue
            name = stage_names[index]
            obs.on_compile_stage_start(index, name)
            lowered = stage.lower(*stage_args)
            compiling.append((tuned_pool if tuned[index] else pool).submit(compile_one, index, name, lowered))
            outs.append(lowered.out_info)
        results = [((None, None) if future is None else future.result()) for future in compiling]
    obs.on_compile_done(cached=False)
    # XLA's C++ compiler threads leave gigabytes of freed IR arenas in glibc unless trimmed.
    trim_host_memory()
    if timings is not None:
        timings.extend(seconds for _, seconds in results)
    return tuple(executable for executable, _ in results)


def staged_executables(
    cache: StageCache,
    model: Any,
    arrays: tuple[Any, ...],
    statics: Mapping[str, Hashable],
    *,
    bind: Callable[[Any, Mapping[str, Hashable]], tuple[Callable[..., Any], ...]],
    options: Sequence[Options],
    plan: Callable[[Any, tuple[Any, ...]], Sequence[StageArgs]],
    token_count: int | None = None,
) -> tuple[Any, ...]:
    """The stages for these inputs, compiled once per signature into `cache` (or the bound bodies under a trace)."""
    check_aborted()
    params, static = partition_params(model)
    flat = (params, *arrays)
    leaves = jax.tree.leaves(flat)
    if any(isinstance(leaf, Tracer) for leaf in leaves):
        return bind(static, statics)
    static_leaves, static_def = jax.tree.flatten(static)
    signature = (
        static_def,
        tuple(static_leaves),
        jax.tree.structure(flat),
        tuple((a.shape, a.dtype) for a in hpf_jax.to_abstract(leaves)),
        tuple(statics.items()),
        tuple(None if o is None else tuple(sorted(o.items())) for o in options),
        mlx_available(),
        hpf_jax.active_backend(),
        jax.config.jax_default_matmul_precision,
        step_callbacks_enabled(),
        fast_inference_state(),
    )
    if signature not in cache._executables:
        started = perf_counter()
        timings: list[float | None] = []
        executables = compile_stages(bind(static, statics), options, plan(params, arrays), timings=timings)
        cache._executables[signature] = executables
        cache._records[executables] = CompilationRecord(tuple(timings), perf_counter() - started, token_count)
    else:
        obs = progress_observer()
        obs.on_compile_start((), cached=True, lazy=mlx_available())
        obs.on_compile_done(cached=True)
    return cache._executables[signature]
