"""Stage-backend JIT compilation, bounded LRU ``FunctionCache``, and PyTree evaluation for ``FunctionIR``."""

import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.nn.stages import stage_compiler_options, trim_host_memory

from ._eval import (
    _IR_TO_JNP_DTYPE,
    _IR_TO_NP_DTYPE,
    _array_matches_spec,
    _eval_skeleton,
    decode_const_value,
)
from ._types import (
    FLOAT_DTYPES,
    ConstValue,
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
from .encode import _is_tensor_leaf, _require_supported_jax
from .schema import FunctionIR, FunctionSkeleton


def _aval(arr: Any) -> Any:
    return hpf_jax.to_abstract(arr) if hpf_jax.is_stage_array(arr) else arr


def _is_device_array(obj: Any) -> bool:
    return isinstance(obj, jax.Array) or hpf_jax.is_stage_array(obj)


def _is_eval_leaf(obj: Any) -> bool:
    return _is_tensor_leaf(obj) or hpf_jax.is_stage_array(obj)


def ir_compiler_options() -> dict[str, Any] | None:
    """Fast-compile XLA GPU flags; ``None`` on CPU/MLX backends where GPU XLA flags are invalid."""
    return stage_compiler_options(1)[0]


class CompiledFunction:
    """Compiled ``FunctionSkeleton`` taking dynamic ``const_values`` so constant updates never recompile."""

    def __init__(self, skeleton: FunctionSkeleton) -> None:
        _require_supported_jax()
        self.skeleton = skeleton
        self.digest = skeleton.digest()
        self._const_specs = skeleton.all_const_specs()
        self._out_avals = skeleton.output_avals()
        self.in_is_float = tuple(sp.dtype in FLOAT_DTYPES for sp in skeleton.inputs)
        self.out_is_float = tuple(dt in FLOAT_DTYPES for _, dt in self._out_avals)
        self.out_dtypes = tuple(dt for _, dt in self._out_avals)
        self._num_float_outs = sum(self.out_is_float)

        opts = ir_compiler_options()

        def raw_fwd(c_dict: dict[str, jax.Array], flat_ins: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
            return _eval_skeleton(skeleton, c_dict, *flat_ins)

        self._jit_fwd = hpf_jax.jit(raw_fwd, compiler_options=opts)

        in_is_fl = self.in_is_float
        out_is_fl = self.out_is_float

        def raw_fwd_with_vjp(
            c_dict: dict[str, jax.Array],
            flat_ins: tuple[jax.Array, ...],
        ) -> tuple[tuple[jax.Array, ...], Any]:
            float_ins = tuple(x for x, is_fl in zip(flat_ins, in_is_fl, strict=True) if is_fl)
            nonfloat_ins = tuple(x for x, is_fl in zip(flat_ins, in_is_fl, strict=True) if not is_fl)

            def diff_fn(*f_ins: jax.Array) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
                f_it, nf_it = iter(f_ins), iter(nonfloat_ins)
                merged = [next(f_it) if fl else next(nf_it) for fl in in_is_fl]
                all_outs = _eval_skeleton(skeleton, c_dict, *merged)
                f_outs = tuple(o for o, fl in zip(all_outs, out_is_fl, strict=True) if fl)
                nf_outs = tuple(o for o, fl in zip(all_outs, out_is_fl, strict=True) if not fl)
                return f_outs, nf_outs

            f_outs, vjp_fn, nf_outs = jax.vjp(diff_fn, *float_ins, has_aux=True)
            fo_it, nfo_it = iter(f_outs), iter(nf_outs)
            return tuple(next(fo_it) if fl else next(nfo_it) for fl in out_is_fl), vjp_fn

        self._jit_fwd_with_vjp = hpf_jax.jit(raw_fwd_with_vjp, compiler_options=opts)
        self._jit_bwd = hpf_jax.jit(lambda vjp_fn, float_cts: vjp_fn(float_cts), compiler_options=opts)

    def materialize_consts(
        self,
        const_values: Mapping[str, ConstValue | jax.Array],
    ) -> dict[str, Any]:
        missing = set(self._const_specs) - set(const_values)
        extra = set(const_values) - set(self._const_specs)
        if missing:
            raise ValueError(f"missing const_values for {sorted(missing)}")
        if extra:
            raise ValueError(f"unexpected const_values keys {sorted(extra)}")
        out: dict[str, Any] = {}
        for cname, cspec in self._const_specs.items():
            raw = const_values[cname]
            if isinstance(raw, jax.Array) or hpf_jax.is_stage_array(raw):
                av = _aval(raw)
                if not _array_matches_spec(av, cspec):
                    raise ValueError(
                        f"constant {cname!r} array shape/dtype {av.shape}/{av.dtype} "
                        f"does not match spec {cspec.dtype}{list(cspec.shape)}"
                    )
                out[cname] = raw
            else:
                out[cname] = decode_const_value(cspec, raw)
        return out

    def _prepare_inputs(self, flat_inputs: Sequence[Any]) -> tuple[Any, ...]:
        if len(flat_inputs) != len(self.skeleton.inputs):
            raise ValueError(f"expected {len(self.skeleton.inputs)} inputs, got {len(flat_inputs)}")
        prepared: list[Any] = []
        for idx, (spec, val) in enumerate(zip(self.skeleton.inputs, flat_inputs, strict=True)):
            if spec.dtype == "prng_key":
                if not (isinstance(val, jax.Array) and jax.dtypes.issubdtype(val.dtype, jax.dtypes.prng_key)):
                    raise ValueError(f"input {idx} ({spec.name}) expected typed PRNG key, got {type(val).__name__}")
                arr = val
            elif _is_device_array(val):
                arr = val
            else:
                arr = jnp.asarray(val)
            av = _aval(arr)
            if not _array_matches_spec(av, spec):
                raise ValueError(
                    f"input {idx} ({spec.name}) expected {spec.dtype}{list(spec.shape)}, "
                    f"got {av.dtype}{list(av.shape)}"
                )
            prepared.append(arr)
        return tuple(prepared)

    def fwd(
        self,
        const_values: Mapping[str, ConstValue | jax.Array],
        *flat_inputs: Any,
    ) -> tuple[Any, ...]:
        """Run the compiled forward pass."""
        c_dict = self.materialize_consts(const_values)
        ins = self._prepare_inputs(flat_inputs)
        return self._jit_fwd(c_dict, ins)

    def fwd_with_vjp(
        self,
        const_values: Mapping[str, ConstValue | jax.Array],
        *flat_inputs: Any,
    ) -> tuple[tuple[Any, ...], Any]:
        """Run the compiled forward pass and return ``(flat_outputs, vjp_pytree)``."""
        c_dict = self.materialize_consts(const_values)
        ins = self._prepare_inputs(flat_inputs)
        return self._jit_fwd_with_vjp(c_dict, ins)

    def bwd(
        self,
        vjp_pytree: Any,
        *flat_cotangents: Any,
    ) -> tuple[Any | None, ...]:
        """Evaluate the compiled VJP pullback returning one cotangent (or ``None`` for non-float) per input."""
        if len(flat_cotangents) == len(self._out_avals):
            raw_float_cts = [ct for ct, is_fl in zip(flat_cotangents, self.out_is_float, strict=True) if is_fl]
        elif len(flat_cotangents) == self._num_float_outs:
            raw_float_cts = list(flat_cotangents)
        else:
            raise ValueError(
                f"expected {len(self._out_avals)} (or {self._num_float_outs} float) cotangents, "
                f"got {len(flat_cotangents)}"
            )

        float_avals = [(s, dt) for (s, dt), fl in zip(self._out_avals, self.out_is_float, strict=True) if fl]
        checked_cts: list[Any] = []
        for ct, (oshape, odt) in zip(raw_float_cts, float_avals, strict=True):
            target_dt = _IR_TO_JNP_DTYPE[odt]
            if ct is None:
                checked_cts.append(jnp.zeros(oshape, dtype=target_dt))
            else:
                arr = ct if _is_device_array(ct) else jnp.asarray(ct, dtype=target_dt)
                av = _aval(arr)
                if tuple(av.shape) != oshape or np.dtype(av.dtype) != np.dtype(_IR_TO_NP_DTYPE[odt]):
                    raise ValueError(f"cotangent expected {odt}{list(oshape)}, got {av.dtype}{list(av.shape)}")
                checked_cts.append(arr)

        float_in_cts = self._jit_bwd(vjp_pytree, tuple(checked_cts))
        f_it = iter(float_in_cts)
        return tuple(next(f_it) if is_fl else None for is_fl in self.in_is_float)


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

    def _evict_if_needed_locked(self) -> bool:
        evicted = False
        while len(self._entries) > self.maxsize:
            evicted_digest, _ = self._entries.popitem(last=False)
            self._purge_digest_locked(evicted_digest)
            evicted = True
        return evicted

    def get_or_compile(self, skeleton: FunctionSkeleton) -> CompiledFunction:
        digest = skeleton.digest()
        with self._lock:
            existing = self._entries.get(digest)
            if existing is not None:
                self._entries.move_to_end(digest)
                self.hit_count += 1
                return existing

        compiled = CompiledFunction(skeleton)
        with self._lock:
            existing = self._entries.get(digest)
            if existing is not None:
                self._entries.move_to_end(digest)
                self.hit_count += 1
                return existing
            self._entries[digest] = compiled
            self.compile_count += 1
            evicted = self._evict_if_needed_locked()
        if evicted:
            trim_host_memory()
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
                evicted = self._evict_if_needed_locked()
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
            trim_host_memory()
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
        trim_host_memory()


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


def _normalize_eval_leaf(leaf: Any, spec: TensorSpec) -> Any:
    if spec.dtype == "prng_key":
        if isinstance(leaf, jax.Array) and jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            return leaf
        raise ValueError(f"expected typed PRNG key for {spec.name!r}, got {type(leaf).__name__}")
    if hpf_jax.is_stage_array(leaf):
        av = hpf_jax.to_abstract(leaf)
        target_np = np.dtype(_IR_TO_NP_DTYPE[spec.dtype])
        if np.dtype(av.dtype) != target_np and np.dtype(av.dtype) in (np.dtype("int64"), np.dtype("uint64")):
            return hpf_jax.cast_array(leaf, _IR_TO_JNP_DTYPE[spec.dtype])
        return leaf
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
            if not _is_eval_leaf(cur):
                raise ValueError(
                    f"input PyTree mismatch at leaf {node.index}: expected tensor/scalar leaf, got {type(cur).__name__}"
                )
            slots[node.index] = cur
            return
        if isinstance(node, (TreeTuple, TreeList)):
            expected_type = tuple if isinstance(node, TreeTuple) else list
            if type(cur) is not expected_type or len(cur) != len(node.items):
                raise ValueError(
                    f"input PyTree mismatch: expected {expected_type.__name__} of length {len(node.items)}, "
                    f"got {type(cur).__name__}"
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
        raw_leaves = jax.tree.leaves((args, kwargs), is_leaf=_is_eval_leaf)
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
