import contextlib
import ctypes
import gc
import sys
import weakref
from collections.abc import Callable, Hashable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax
from jax.core import Tracer

from mufold.nn.kernels import fast_inference_state, is_stage_array, stage_backend_available
from mufold.nn.precision import compute_dtype, large_n_above, stream_above, stream_confidence, threshold_cache_key
from mufold.progress import check_aborted, progress_observer, run_stage, stage_scope, step_callbacks_enabled

__all__ = [
    "NO_TRITON_GEMM_OPTIONS",
    "XLA_CUDA_COMPILER_OPTIONS",
    "CompilationRecord",
    "StageArgs",
    "StageCache",
    "call_consuming",
    "compile_stages",
    "concat_host_tree",
    "leaf_to_host_numpy",
    "map_samples",
    "offload_distogram",
    "offload_to_cpu",
    "partition_params",
    "release_device_weights",
    "run_confidence_samples",
    "slice_stage_array",
    "stage_compiler_options",
    "staged_executables",
    "streamed_coords_spec",
    "to_host_numpy",
    "to_jax_arrays",
    "trim_host_memory",
    "widen_float32",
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


def widen_float32[T](tree: T) -> T:
    """Cast floating-point array leaves of ``tree`` to float32."""
    return jax.tree.map(lambda x: x.astype(jnp.float32) if jnp.issubdtype(x.dtype, jnp.floating) else x, tree)


def map_samples[T](fn: Callable[[jax.Array], T], xs: jax.Array) -> T:
    """Map ``fn`` across leading sample axis of ``xs``, avoiding ``lax.map`` overhead for a single sample."""
    if int(xs.shape[0]) == 1:
        return jax.tree.map(lambda a: a[None], fn(xs[0]))
    return jax.lax.map(fn, xs)


def leaf_to_host_numpy(leaf: Any) -> Any:
    """Convert a single JAX, MLX (including bfloat16), or CUDA-runtime stage array leaf onto host NumPy."""
    if leaf is None or isinstance(leaf, (bool, int, float, str, bytes, np.ndarray, np.generic)):
        return leaf
    if hpf_jax.is_mlx_array(leaf):
        import ml_dtypes
        import mlx.core as mx

        if leaf.dtype == mx.bfloat16:
            return np.asarray(leaf.view(mx.uint16)).view(ml_dtypes.bfloat16)
        return np.asarray(leaf)
    to_numpy = getattr(leaf, "to_numpy", None)
    if callable(to_numpy):
        return np.asarray(to_numpy())
    if isinstance(leaf, jax.Array) or eqx.is_array(leaf) or is_stage_array(leaf):
        return np.asarray(jax.device_get(leaf))
    return leaf


def to_host_numpy[T](tree: T) -> T:
    """Copy a pytree of JAX, MLX, or CUDA-runtime stage arrays onto host NumPy arrays."""
    return jax.tree.map(leaf_to_host_numpy, tree)


def _is_foreign_stage_array(leaf: Any) -> bool:
    if leaf is None or isinstance(leaf, (jax.Array, bool, int, float, str, bytes, np.ndarray, np.generic)):
        return False
    return callable(getattr(leaf, "to_numpy", None)) or is_stage_array(leaf)


def _leaf_to_jax_array(leaf: Any) -> Any:
    return jnp.asarray(leaf_to_host_numpy(leaf)) if _is_foreign_stage_array(leaf) else leaf


def to_jax_arrays[T](tree: T) -> T:
    """Convert foreign stage-runtime arrays (e.g. ``CudaArray``) into JAX arrays, leaving JAX trees untouched."""
    if not any(_is_foreign_stage_array(leaf) for leaf in jax.tree.leaves(tree)):
        return tree
    return jax.tree.map(_leaf_to_jax_array, tree)


def slice_stage_array(value: Any, *slices: slice) -> Any:
    """Slice leading axes of a JAX/NumPy array or a ``slice_view``-backed stage array."""
    if not slices:
        return value
    idx = slices[0] if len(slices) == 1 else slices
    slice_view = getattr(value, "slice_view", None)
    if callable(slice_view):
        shape = tuple(int(d) for d in value.shape)
        if len(slices) > len(shape):
            raise IndexError(f"too many indices for {len(shape)}-dimensional array (got {len(slices)})")
        resolved = [s.indices(d) for s, d in zip(slices, shape, strict=False)]
        if any(step != 1 for _, _, step in resolved):
            return leaf_to_host_numpy(value)[idx]
        starts = tuple(a for a, _, _ in resolved) + (0,) * (len(shape) - len(resolved))
        limits = tuple(b for _, b, _ in resolved) + shape[len(resolved) :]
        return value if (starts == (0,) * len(shape) and limits == shape) else slice_view(starts, limits)
    if _is_foreign_stage_array(value) and not hasattr(value, "__getitem__"):
        value = leaf_to_host_numpy(value)
    return value[idx]


def call_consuming(stage_fn: Any, args: list[Any]) -> Any:
    """Invoke ``stage_fn`` via ``call_consuming(args)`` when supported, else ``stage_fn(*args)``."""
    consume = getattr(stage_fn, "call_consuming", None)
    if consume is not None:
        return consume(args)
    out = stage_fn(*args)
    args.clear()
    return out


def offload_to_cpu(arr: Any) -> Any:
    """Copy a device array to host NumPy and wrap on CPU JAX when a CPU device is available."""
    host = np.asarray(to_host_numpy(arr))
    cpus = jax.devices("cpu")
    return jax.device_put(host, cpus[0]) if cpus else jnp.asarray(host)


def offload_distogram(distogram: Any, n_tokens: int, n_real: int | None = None) -> Any:
    """Offload a trunk distogram to CPU when ``n_tokens > stream_above()``, trimming first if ``n_real`` is set."""
    if n_tokens <= stream_above():
        return distogram
    return offload_to_cpu(
        slice_stage_array(distogram, slice(None, n_real), slice(None, n_real)) if n_real is not None else distogram
    )


def concat_host_tree[T](parts: Sequence[T], *, to_cpu: bool = True) -> T:
    """Concatenate a sequence of single-sample host pytrees along axis 0 (optionally wrapping on CPU JAX)."""
    cpus = jax.devices("cpu") if to_cpu else []

    def cat(*xs: Any) -> Any:
        arr = (
            np.asarray(to_host_numpy(xs[0]))
            if len(xs) == 1
            else np.concatenate([np.asarray(to_host_numpy(x)) for x in xs], axis=0)
        )
        if not to_cpu:
            return arr
        return jax.device_put(arr, cpus[0]) if cpus else jnp.asarray(arr)

    return jax.tree.map(cat, *parts)


def streamed_coords_spec(coords: Any, n_tokens: int, *, single_sample: bool = False) -> Any:
    """Single-sample ``ShapeDtypeStruct`` when confidence will stream, else ``coords`` unchanged."""
    if stream_confidence(n_tokens, int(coords.shape[0]), single_sample=single_sample):
        return jax.ShapeDtypeStruct((1, *coords.shape[1:]), coords.dtype)
    return coords


def run_confidence_samples[T](
    coords: Any,
    run_chunk: Callable[[Any, bool], T],
    *,
    n_tokens: int,
    single_sample: bool = False,
    trim: Callable[[T], T] | None = None,
    to_cpu: bool = True,
) -> tuple[T, bool]:
    """Run confidence over ``coords``, streaming one sample at a time above ``stream_above()``.

    Returns ``(result, streamed)``. ``run_chunk(coords_slice, is_last)`` receives either a single-sample
    slice when streaming or the full ``coords`` tensor otherwise.
    """
    n_out = int(coords.shape[0])
    if stream_confidence(n_tokens, n_out, single_sample=single_sample):
        parts: list[T] = []
        with stage_scope("confidence", total=n_out, unit="samples") as step:
            for i in range(n_out):
                part = run_chunk(slice_stage_array(coords, slice(i, i + 1)), i == n_out - 1)
                if trim is not None:
                    part = trim(part)
                parts.append(to_host_numpy(part))
                step(i + 1)
        return concat_host_tree(parts, to_cpu=to_cpu), True
    return run_stage("confidence", lambda: run_chunk(coords, True), total=n_out, unit="samples"), False


def release_device_weights(tree: Any, *, n_tokens: int) -> bool:
    """Evict cached CUDA stage-runtime buffers and graphs above ``large_n_above()`` (no-op off cuda_rt)."""
    if n_tokens <= large_n_above():
        return False
    hpf_jax.evict_cached_arrays(tree)
    hpf_jax.evict_stage_graphs()
    return True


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
        _PARTITION_CACHE.clear()
        trim_host_memory()

    def history(self) -> tuple[CompilationRecord, ...]:
        """One record per cached signature, in compilation order."""
        return tuple(self._records.values())

    def record(self, executables: tuple[Any, ...]) -> CompilationRecord | None:
        """The cold cost of these executables, or None for stage bodies composed under a trace."""
        return self._records.get(executables)


_PARTITION_CACHE: dict[
    int, tuple[weakref.ref[Any], Any, Any, tuple[Any, ...], Any, Any, tuple[tuple[Any, Any], ...]]
] = {}


def _partition_cached_elem(obj: Any) -> tuple[Any, Any, tuple[Any, ...], Any, Any, tuple[tuple[Any, Any], ...]]:
    """Cache immutable Equinox module partitioning and signature metadata via weak references."""
    is_module = isinstance(obj, eqx.Module)
    if is_module:
        key = id(obj)
        hit = _PARTITION_CACHE.get(key)
        if hit is not None and hit[0]() is obj:
            return hit[1], hit[2], hit[3], hit[4], hit[5], hit[6]
    params, static = eqx.partition(
        obj,
        lambda leaf: eqx.is_array(leaf) or isinstance(leaf, jax.ShapeDtypeStruct) or is_stage_array(leaf),
    )
    p_leaves, p_def = jax.tree.flatten(params)
    s_leaves, s_def = jax.tree.flatten(static)
    has_tracer = any(isinstance(leaf, Tracer) for leaf in p_leaves)
    p_abs = () if has_tracer else tuple((a.shape, a.dtype) for a in hpf_jax.to_abstract(p_leaves))
    res = (params, static, tuple(s_leaves), s_def, p_def, p_abs)
    if is_module and not has_tracer:
        if len(_PARTITION_CACHE) >= 32:
            _PARTITION_CACHE.clear()
        with contextlib.suppress(TypeError):
            ref = weakref.ref(obj, lambda _r, k=key: _PARTITION_CACHE.pop(k, None))
            _PARTITION_CACHE[key] = (ref, *res)
    return res


def partition_params(model: Any) -> tuple[Any, Any]:
    if isinstance(model, tuple):
        parts = [_partition_cached_elem(m) for m in model]
        return tuple(p[0] for p in parts), tuple(p[1] for p in parts)
    p = _partition_cached_elem(model)
    return p[0], p[1]


NO_TRITON_GEMM_OPTIONS: dict[str, Any] = {"xla_gpu_enable_triton_gemm": False}
XLA_CUDA_COMPILER_OPTIONS: dict[str, Any] = {
    **NO_TRITON_GEMM_OPTIONS,
    "xla_disable_hlo_passes": "cublas-pad-for-gemms,dot-merger",
}


def stage_compiler_options(
    n_stages: int, *, tuned: int | None = None, autotune_all: bool = False
) -> tuple[dict[str, Any] | None, ...]:
    """XLA options for each stage: None off CUDA; on CUDA, Triton GEMM autotuning off, and the rest only for `tuned`."""
    if jax.default_backend() != "gpu":
        return (None,) * n_stages
    if autotune_all:
        return ({},) * n_stages
    keep = dict(XLA_CUDA_COMPILER_OPTIONS)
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
    if stage_backend_available():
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
    if isinstance(model, tuple):
        parts = [_partition_cached_elem(m) for m in model]
        params = tuple(p[0] for p in parts)
        static = tuple(p[1] for p in parts)
        static_sig = tuple((p[3], p[2]) for p in parts)
        params_sig = tuple((p[4], p[5]) for p in parts)
        has_param_tracer = any(p[5] == () and jax.tree.leaves(p[0]) for p in parts)
    else:
        p = _partition_cached_elem(model)
        params, static = p[0], p[1]
        static_sig = (p[3], p[2])
        params_sig = (p[4], p[5])
        has_param_tracer = p[5] == () and bool(jax.tree.leaves(p[0]))
    arr_leaves, arr_def = jax.tree.flatten(arrays)
    if has_param_tracer or any(isinstance(leaf, Tracer) for leaf in arr_leaves):
        return bind(static, statics)
    arr_abs = tuple((a.shape, a.dtype) for a in hpf_jax.to_abstract(arr_leaves))
    active_dtype = compute_dtype()
    signature = (
        static_sig,
        params_sig,
        arr_def,
        arr_abs,
        tuple(statics.items()),
        tuple(None if o is None else tuple(sorted(o.items())) for o in options),
        stage_backend_available(),
        hpf_jax.active_backend(),
        jax.config.jax_default_matmul_precision,
        None if active_dtype is None else str(jnp.dtype(active_dtype)),
        step_callbacks_enabled(),
        fast_inference_state(),
        threshold_cache_key(),
    )
    if signature not in cache._executables:
        started = perf_counter()
        timings: list[float | None] = []
        executables = compile_stages(bind(static, statics), options, plan(params, arrays), timings=timings)
        cache._executables[signature] = executables
        cache._records[executables] = CompilationRecord(tuple(timings), perf_counter() - started, token_count)
    else:
        obs = progress_observer()
        obs.on_compile_start((), cached=True, lazy=stage_backend_available())
        obs.on_compile_done(cached=True)
    return cache._executables[signature]
