"""XLA compilation, bounded LRU ``FunctionCache``, and PyTree evaluation for ``FunctionIR``."""

import contextlib
import ctypes
import gc
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ._eval import (
    _IR_TO_JNP_DTYPE,
    _IR_TO_NP_DTYPE,
    _array_matches_spec,
    _eval_skeleton,
    decode_const_value,
)
from .encode import _is_tensor_leaf, _require_supported_jax
from .schema import (
    FLOAT_DTYPES,
    ConstValue,
    FunctionIR,
    FunctionSkeleton,
    TensorSpec,
    TreeDict,
    TreeLeaf,
    TreeList,
    TreeNode,
    TreeNone,
    TreeTuple,
    make_fn_id,
    sanitize_fn_name,
)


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


def _trim_host_memory() -> None:
    gc.collect()
    if _MALLOC_TRIM is not None:
        _MALLOC_TRIM(0)


def ir_compiler_options() -> dict[str, Any] | None:
    """Fast-compile XLA GPU flags; ``None`` on CPU/MLX backends where GPU XLA flags are invalid."""
    if jax.default_backend() == "gpu":
        return {
            "xla_gpu_enable_triton_gemm": False,
            "xla_gpu_autotune_level": 0,
        }
    return None


class CompiledFunction:
    """XLA-compiled ``FunctionSkeleton`` taking dynamic ``const_values`` so constant updates never recompile."""

    def __init__(self, skeleton: FunctionSkeleton) -> None:
        _require_supported_jax()
        self.skeleton = skeleton
        self.digest = skeleton.digest()
        self._const_specs = skeleton.all_const_specs()
        self._out_avals = skeleton.output_avals()
        self._in_is_float = tuple(sp.dtype in FLOAT_DTYPES for sp in skeleton.inputs)
        self._out_is_float = tuple(dt in FLOAT_DTYPES for _, dt in self._out_avals)
        self._out_dtypes = tuple(dt for _, dt in self._out_avals)
        self._num_float_outs = sum(self._out_is_float)

        opts = ir_compiler_options()

        def raw_fwd(c_dict: dict[str, jax.Array], flat_ins: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
            return _eval_skeleton(skeleton, c_dict, *flat_ins)

        self._jit_fwd = jax.jit(raw_fwd, compiler_options=opts)

        in_is_fl = self._in_is_float
        out_is_fl = self._out_is_float

        def raw_fwd_with_vjp(
            c_dict: dict[str, jax.Array],
            flat_ins: tuple[jax.Array, ...],
        ) -> tuple[tuple[jax.Array, ...], Any]:
            float_ins = tuple(x for x, is_fl in zip(flat_ins, in_is_fl, strict=True) if is_fl)
            nonfloat_ins = tuple(x for x, is_fl in zip(flat_ins, in_is_fl, strict=True) if not is_fl)

            def diff_fn(*f_ins: jax.Array) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
                f_it = iter(f_ins)
                nf_it = iter(nonfloat_ins)
                merged = [next(f_it) if fl else next(nf_it) for fl in in_is_fl]
                all_outs = _eval_skeleton(skeleton, c_dict, *merged)
                f_outs = tuple(o for o, fl in zip(all_outs, out_is_fl, strict=True) if fl)
                nf_outs = tuple(o for o, fl in zip(all_outs, out_is_fl, strict=True) if not fl)
                return f_outs, nf_outs

            f_outs, vjp_fn, nf_outs = jax.vjp(diff_fn, *float_ins, has_aux=True)
            fo_it = iter(f_outs)
            nfo_it = iter(nf_outs)
            full_outs = tuple(next(fo_it) if fl else next(nfo_it) for fl in out_is_fl)
            return full_outs, vjp_fn

        def raw_bwd(vjp_fn: Any, float_cts: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
            return vjp_fn(float_cts)

        self._jit_fwd_with_vjp = jax.jit(raw_fwd_with_vjp, compiler_options=opts)
        self._jit_bwd = jax.jit(raw_bwd, compiler_options=opts)

    @property
    def in_is_float(self) -> tuple[bool, ...]:
        return self._in_is_float

    @property
    def out_is_float(self) -> tuple[bool, ...]:
        return self._out_is_float

    @property
    def out_dtypes(self) -> tuple[str, ...]:
        return self._out_dtypes

    def materialize_consts(
        self,
        const_values: Mapping[str, ConstValue | jax.Array],
    ) -> dict[str, jax.Array]:
        missing = set(self._const_specs) - set(const_values)
        extra = set(const_values) - set(self._const_specs)
        if missing:
            raise ValueError(f"missing const_values for {sorted(missing)}")
        if extra:
            raise ValueError(f"unexpected const_values keys {sorted(extra)}")
        out: dict[str, jax.Array] = {}
        for cname, cspec in self._const_specs.items():
            raw = const_values[cname]
            if isinstance(raw, jax.Array):
                if not _array_matches_spec(raw, cspec):
                    raise ValueError(
                        f"constant {cname!r} array shape/dtype {raw.shape}/{raw.dtype} "
                        f"does not match spec {cspec.dtype}{list(cspec.shape)}"
                    )
                out[cname] = raw
            else:
                out[cname] = decode_const_value(cspec, raw)
        return out

    def _prepare_inputs(self, flat_inputs: Sequence[Any]) -> tuple[jax.Array, ...]:
        if len(flat_inputs) != len(self.skeleton.inputs):
            raise ValueError(f"expected {len(self.skeleton.inputs)} inputs, got {len(flat_inputs)}")
        prepared: list[jax.Array] = []
        for idx, (spec, val) in enumerate(zip(self.skeleton.inputs, flat_inputs, strict=True)):
            if spec.dtype == "prng_key":
                if not (isinstance(val, jax.Array) and jax.dtypes.issubdtype(val.dtype, jax.dtypes.prng_key)):
                    raise ValueError(f"input {idx} ({spec.name}) expected typed PRNG key, got {type(val).__name__}")
                arr = val
            elif isinstance(val, jax.Array):
                arr = val
            else:
                arr = jnp.asarray(val)
            if not _array_matches_spec(arr, spec):
                raise ValueError(
                    f"input {idx} ({spec.name}) expected {spec.dtype}{list(spec.shape)}, "
                    f"got {arr.dtype}{list(arr.shape)}"
                )
            prepared.append(arr)
        return tuple(prepared)

    def fwd(
        self,
        const_values: Mapping[str, ConstValue | jax.Array],
        *flat_inputs: Any,
    ) -> tuple[jax.Array, ...]:
        """Run the XLA-compiled forward pass."""
        c_dict = self.materialize_consts(const_values)
        ins = self._prepare_inputs(flat_inputs)
        return self._jit_fwd(c_dict, ins)

    def fwd_with_vjp(
        self,
        const_values: Mapping[str, ConstValue | jax.Array],
        *flat_inputs: Any,
    ) -> tuple[tuple[jax.Array, ...], Any]:
        """Run the XLA-compiled forward pass and return ``(flat_outputs, vjp_pytree)``."""
        c_dict = self.materialize_consts(const_values)
        ins = self._prepare_inputs(flat_inputs)
        return self._jit_fwd_with_vjp(c_dict, ins)

    def bwd(
        self,
        vjp_pytree: Any,
        *flat_cotangents: Any,
    ) -> tuple[jax.Array | None, ...]:
        """Evaluate the XLA-compiled VJP pullback returning one cotangent (or ``None`` for non-float) per input."""
        if len(flat_cotangents) == len(self._out_avals):
            raw_float_cts = [ct for ct, is_fl in zip(flat_cotangents, self._out_is_float, strict=True) if is_fl]
        elif len(flat_cotangents) == self._num_float_outs:
            raw_float_cts = list(flat_cotangents)
        else:
            raise ValueError(
                f"expected {len(self._out_avals)} (or {self._num_float_outs} float) cotangents, "
                f"got {len(flat_cotangents)}"
            )

        float_avals = [(s, dt) for (s, dt), fl in zip(self._out_avals, self._out_is_float, strict=True) if fl]
        checked_cts: list[jax.Array] = []
        for ct, (oshape, odt) in zip(raw_float_cts, float_avals, strict=True):
            target_dt = _IR_TO_JNP_DTYPE[odt]
            if ct is None:
                checked_cts.append(jnp.zeros(oshape, dtype=target_dt))
            else:
                arr = ct if isinstance(ct, jax.Array) else jnp.asarray(ct, dtype=target_dt)
                if tuple(arr.shape) != oshape or np.dtype(arr.dtype) != np.dtype(_IR_TO_NP_DTYPE[odt]):
                    raise ValueError(f"cotangent expected {odt}{list(oshape)}, got {arr.dtype}{list(arr.shape)}")
                checked_cts.append(arr)

        float_in_cts = self._jit_bwd(vjp_pytree, tuple(checked_cts))
        f_it = iter(float_in_cts)
        return tuple(next(f_it) if is_fl else None for is_fl in self._in_is_float)


class FunctionCache:
    """Thread-safe bounded LRU cache of ``CompiledFunction`` executables keyed by ``skeleton.digest()``."""

    def __init__(self, maxsize: int = 256) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = maxsize
        self._fn_id_maxsize = maxsize * 4
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, CompiledFunction] = OrderedDict()
        self._fn_ids: OrderedDict[str, str] = OrderedDict()
        self._name_digest_to_fn_id: dict[tuple[str, str], str] = {}
        self.compile_count = 0
        self.hit_count = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def _purge_digest_locked(self, evicted_digest: str) -> None:
        stale_fids = [fid for fid, dig in self._fn_ids.items() if dig == evicted_digest]
        for fid in stale_fids:
            del self._fn_ids[fid]
        stale_keys = [nd for nd in self._name_digest_to_fn_id if nd[1] == evicted_digest]
        for nd in stale_keys:
            del self._name_digest_to_fn_id[nd]

    def get_or_compile(self, skeleton: FunctionSkeleton) -> CompiledFunction:
        digest = skeleton.digest()
        with self._lock:
            existing = self._entries.get(digest)
            if existing is not None:
                self._entries.move_to_end(digest)
                self.hit_count += 1
                return existing

        compiled = CompiledFunction(skeleton)
        evicted = False
        with self._lock:
            existing = self._entries.get(digest)
            if existing is not None:
                self._entries.move_to_end(digest)
                self.hit_count += 1
                return existing
            self._entries[digest] = compiled
            self.compile_count += 1
            while len(self._entries) > self.maxsize:
                evicted_digest = next(iter(self._entries))
                del self._entries[evicted_digest]
                self._purge_digest_locked(evicted_digest)
                evicted = True
        if evicted:
            _trim_host_memory()
        return compiled

    def register(self, fn_ir: FunctionIR, *, token: str | None = None) -> tuple[str, CompiledFunction]:
        """Compile/deduplicate ``fn_ir.skeleton`` and bind a session-scoped ``<name>:<base32>`` ``FnId``."""
        compiled = self.get_or_compile(fn_ir.skeleton)
        clean_name = sanitize_fn_name(fn_ir.name)
        digest = compiled.digest
        key = (clean_name, digest)
        evicted = False
        with self._lock:
            if digest not in self._entries:
                self._entries[digest] = compiled
                while len(self._entries) > self.maxsize:
                    evicted_digest = next(iter(self._entries))
                    del self._entries[evicted_digest]
                    self._purge_digest_locked(evicted_digest)
                    evicted = True
            else:
                self._entries.move_to_end(digest)

            if token is None:
                existing_id = self._name_digest_to_fn_id.get(key)
                if existing_id is not None and self._fn_ids.get(existing_id) == digest:
                    self._fn_ids.move_to_end(existing_id)
                    result_id = existing_id
                else:
                    result_id = make_fn_id(clean_name)
                    while result_id in self._fn_ids:
                        result_id = make_fn_id(clean_name)
                    self._fn_ids[result_id] = digest
                    self._name_digest_to_fn_id[key] = result_id
            else:
                result_id = make_fn_id(clean_name, token=token)
                self._fn_ids[result_id] = digest
                self._fn_ids.move_to_end(result_id)
                if key not in self._name_digest_to_fn_id:
                    self._name_digest_to_fn_id[key] = result_id

            while len(self._fn_ids) > self._fn_id_maxsize:
                old_fid, _ = self._fn_ids.popitem(last=False)
                stale_nd = [nd for nd, fid in self._name_digest_to_fn_id.items() if fid == old_fid]
                for nd in stale_nd:
                    del self._name_digest_to_fn_id[nd]
        if evicted:
            _trim_host_memory()
        return result_id, compiled

    def get(self, fn_id: str) -> CompiledFunction | None:
        """Look up a registered ``FnId`` via ``_entries`` without retaining strong refs outside the LRU."""
        with self._lock:
            digest = self._fn_ids.get(fn_id)
            if digest is None:
                return None
            compiled = self._entries.get(digest)
            if compiled is None:
                self._fn_ids.pop(fn_id, None)
                return None
            self._fn_ids.move_to_end(fn_id)
            self._entries.move_to_end(digest)
            return compiled

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._fn_ids.clear()
            self._name_digest_to_fn_id.clear()
        _trim_host_memory()


_DEFAULT_CACHE = FunctionCache(maxsize=256)


def compile(
    skeleton: FunctionSkeleton,
    *,
    cache: FunctionCache | None = None,
) -> CompiledFunction:
    """Compile a ``FunctionSkeleton`` into a ``CompiledFunction`` (deduplicated by ``skeleton.digest()``)."""
    _require_supported_jax()
    active_cache = _DEFAULT_CACHE if cache is None else cache
    return active_cache.get_or_compile(skeleton)


def _unflatten_tree_node(node: TreeNode, flat_outputs: Sequence[jax.Array]) -> Any:
    if isinstance(node, TreeNone):
        return None
    if isinstance(node, TreeLeaf):
        return flat_outputs[node.index]
    if isinstance(node, TreeTuple):
        return tuple(_unflatten_tree_node(item, flat_outputs) for item in node.items)
    if isinstance(node, TreeList):
        return [_unflatten_tree_node(item, flat_outputs) for item in node.items]
    if isinstance(node, TreeDict):
        return {k: _unflatten_tree_node(v, flat_outputs) for k, v in node.items.items()}
    raise TypeError(f"unsupported TreeNode {type(node).__name__}")


def _normalize_eval_leaf(leaf: Any, spec: TensorSpec) -> jax.Array:
    if spec.dtype == "prng_key":
        if isinstance(leaf, jax.Array) and jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            return leaf
        raise ValueError(f"expected typed PRNG key for {spec.name!r}, got {type(leaf).__name__}")
    if isinstance(leaf, jax.Array):
        target_np = np.dtype(_IR_TO_NP_DTYPE[spec.dtype])
        if np.dtype(leaf.dtype) != target_np and np.dtype(leaf.dtype) in (np.dtype("int64"), np.dtype("uint64")):
            return leaf.astype(_IR_TO_JNP_DTYPE[spec.dtype])
        return leaf
    return jnp.asarray(leaf, dtype=_IR_TO_JNP_DTYPE[spec.dtype])


_MISSING = object()


def _extract_leaves_with_in_tree(in_tree: TreeNode, root_obj: Any, num_inputs: int) -> list[Any]:
    """Validate runtime ``(args, kwargs)`` against ``in_tree`` and extract leaves in ``skeleton.inputs`` order."""
    slots: list[Any] = [_MISSING] * num_inputs

    def walk(node: TreeNode, cur: Any) -> None:
        if isinstance(node, TreeNone):
            if cur is not None:
                raise ValueError(f"input PyTree mismatch: expected None, got {type(cur).__name__}")
            return
        if isinstance(node, TreeLeaf):
            if not _is_tensor_leaf(cur):
                raise ValueError(
                    f"input PyTree mismatch at leaf {node.index}: expected tensor/scalar leaf, got {type(cur).__name__}"
                )
            slots[node.index] = cur
            return
        if isinstance(node, TreeTuple):
            if type(cur) is not tuple or len(cur) != len(node.items):
                raise ValueError(
                    f"input PyTree mismatch: expected tuple of length {len(node.items)}, got {type(cur).__name__}"
                )
            for child_node, child_val in zip(node.items, cur, strict=True):
                walk(child_node, child_val)
            return
        if isinstance(node, TreeList):
            if type(cur) is not list or len(cur) != len(node.items):
                raise ValueError(
                    f"input PyTree mismatch: expected list of length {len(node.items)}, got {type(cur).__name__}"
                )
            for child_node, child_val in zip(node.items, cur, strict=True):
                walk(child_node, child_val)
            return
        if isinstance(node, TreeDict):
            if type(cur) is not dict or set(cur.keys()) != set(node.items.keys()):
                raise ValueError(
                    f"input PyTree mismatch: expected dict with keys {sorted(node.items)}, got {type(cur).__name__}"
                )
            for key, child_node in node.items.items():
                walk(child_node, cur[key])
            return
        raise TypeError(f"unsupported TreeNode {type(node).__name__}")

    walk(in_tree, root_obj)
    if any(item is _MISSING for item in slots):
        raise ValueError("in_tree did not populate all skeleton input leaves")
    return slots


def evaluate(
    fn_ir: FunctionIR,
    *args: Any,
    cache: FunctionCache | None = None,
    **kwargs: Any,
) -> Any:
    """Compile (or fetch from ``FunctionCache``) and evaluate ``fn_ir`` with PyTree inputs/outputs.

    Differentiable directly with ``jax.grad`` / ``jax.vjp`` / ``jax.jvp``.
    """
    compiled = compile(fn_ir.skeleton, cache=cache)
    if fn_ir.in_tree is not None:
        raw_leaves = _extract_leaves_with_in_tree(fn_ir.in_tree, (args, kwargs), len(fn_ir.skeleton.inputs))
    else:
        raw_leaves = jax.tree.leaves((args, kwargs), is_leaf=_is_tensor_leaf)
        if len(raw_leaves) != len(fn_ir.skeleton.inputs):
            raise ValueError(f"expected {len(fn_ir.skeleton.inputs)} input leaves, got {len(raw_leaves)}")
    norm_leaves = [
        _normalize_eval_leaf(leaf, spec) for leaf, spec in zip(raw_leaves, fn_ir.skeleton.inputs, strict=True)
    ]
    flat_outs = compiled.fwd(fn_ir.const_values, *norm_leaves)
    if fn_ir.out_tree is not None:
        return _unflatten_tree_node(fn_ir.out_tree, flat_outs)
    if len(flat_outs) == 1:
        return flat_outs[0]
    return flat_outs


__all__ = [
    "CompiledFunction",
    "FunctionCache",
    "compile",
    "decode_const_value",
    "evaluate",
    "ir_compiler_options",
]
