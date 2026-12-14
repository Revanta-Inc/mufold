"""Multi-model stage registry and ``2F + 1B`` precompiled stage executor cache."""

import itertools
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Collection, Hashable, Mapping
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any, Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.nn.kernels import fast_inference, fast_inference_state, stage_backend_available
from mufold.nn.precision import Precision, compute_dtype, threshold_cache_key
from mufold.nn.stages import stage_compiler_options, to_jax_arrays, trim_host_memory

__all__ = [
    "ModelStages",
    "OpaqueHandle",
    "PortSpec",
    "StageExecutorCache",
    "StageSpec",
    "StageVjpHandle",
    "get_model_stages_cls",
    "register_model_stages",
    "registered_stage_models",
    "unwrap_opaque",
]

type PortDict = Mapping[str, Any]
type Params = PortDict | None
type Ports = Collection[str] | None
type StageFn = Callable[[Any, dict[str, Any]], dict[str, Any]]
type DiffFn = Callable[..., tuple[tuple[Any, ...], tuple[Any, ...]]]


@dataclass(frozen=True, slots=True)
class PortSpec:
    """Declarative specification for one named input or output port of a model stage."""

    name: str
    shape: tuple[int | str, ...] | None = None
    dtype: str | None = None
    differentiable: bool = False
    opaque: bool = False
    opaque_kind: str | None = None
    optional: bool = False
    default_initial: bool = False
    shape_from: str | None = None
    enabled_if: str | None = None

    def document(self) -> dict[str, Any]:
        fields = {
            "name": self.name,
            "differentiable": self.differentiable,
            "opaque": self.opaque,
            "optional": self.optional,
            "default_initial": self.default_initial,
            "opaque_kind": self.opaque_kind,
            "shape": None if self.shape is None else list(self.shape),
            "shape_from": self.shape_from,
            "enabled_if": self.enabled_if,
            "dtype": self.dtype,
        }
        return {k: v for k, v in fields.items() if v is not None}


@dataclass(frozen=True, slots=True)
class StageSpec:
    """Machine-readable specification for a named model stage."""

    name: str
    args: tuple[PortSpec, ...] = ()
    out: tuple[PortSpec, ...] = ()
    deterministic: bool = True
    supports_fast_inference: bool = True
    supports_vjp: bool = True
    default_params: PortDict = field(default_factory=dict)

    @property
    def arg_map(self) -> dict[str, PortSpec]:
        return {p.name: p for p in self.args}

    @property
    def out_map(self) -> dict[str, PortSpec]:
        return {p.name: p for p in self.out}

    def document(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "args": [p.document() for p in self.args],
            "out": [p.document() for p in self.out],
            "deterministic": self.deterministic,
            "supports_fast_inference": self.supports_fast_inference,
            "supports_vjp": self.supports_vjp,
            "default_params": _jsonify(self.default_params),
        }


@dataclass(frozen=True, slots=True)
class OpaqueHandle:
    """Server-internal composite PyTree tagged with its producing binding and kind."""

    kind: str
    binding: str
    value: Any


jax.tree_util.register_pytree_node(
    OpaqueHandle,
    lambda h: ((h.value,), (h.kind, h.binding)),
    lambda aux, children: OpaqueHandle(aux[0], aux[1], children[0]),
)


def unwrap_opaque(handle: Any, *, kind: str, binding: str) -> Any:
    """Validate and unwrap an :class:`OpaqueHandle`, rejecting wrong kind or cross-binding leaks."""
    if not isinstance(handle, OpaqueHandle):
        raise ValueError(f"expected OpaqueHandle(kind={kind!r}), got {type(handle).__name__}")
    if handle.kind != kind:
        raise ValueError(f"expected opaque handle kind {kind!r}, got {handle.kind!r}")
    if handle.binding != binding:
        raise ValueError(f"cross-binding opaque handle rejected: expected binding {binding!r}, got {handle.binding!r}")
    return handle.value


def _is_opaque(node: Any) -> bool:
    return isinstance(node, OpaqueHandle)


def _retag_opaque(tree: Any, binding: str) -> Any:
    return jax.tree.map(
        lambda x: OpaqueHandle(x.kind, binding, _retag_opaque(x.value, binding)) if isinstance(x, OpaqueHandle) else x,
        tree,
        is_leaf=_is_opaque,
    )


class ModelStages(Protocol):
    """Protocol implemented by every model-family stage adapter (e.g. ``Boltz2Stages``)."""

    model_id: str
    binding: str
    precision: Precision
    bucket_key: Hashable

    def stages(self) -> dict[str, StageSpec]: ...
    def stage_callable(self, name: str, *, params: Params = None) -> Callable[[dict[str, Any]], dict[str, Any]]: ...
    def initial_handles(self) -> dict[str, Any]: ...
    def metadata(self) -> dict[str, Any]: ...


_MODEL_STAGES_REGISTRY: dict[str, type[Any] | tuple[str, str]] = {
    "boltz2": ("mufold.models.boltz2.stages", "Boltz2Stages"),
}


def register_model_stages(model_id: str, cls: type[Any]) -> type[Any]:
    _MODEL_STAGES_REGISTRY[model_id] = cls
    return cls


def get_model_stages_cls(model_id: str) -> type[Any]:
    entry = _MODEL_STAGES_REGISTRY.get(model_id)
    if entry is None:
        raise KeyError(f"unknown stage model {model_id!r}; registered: {registered_stage_models()}")
    if isinstance(entry, tuple):
        entry = getattr(import_module(entry[0]), entry[1])
        _MODEL_STAGES_REGISTRY[model_id] = entry
    return entry


def registered_stage_models() -> tuple[str, ...]:
    return tuple(sorted(_MODEL_STAGES_REGISTRY))


_INSTANCE_LOCK = threading.Lock()
_INSTANCE_TOKENS: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()
_INSTANCE_COUNTER = itertools.count(1)


def _instance_token(obj: Any) -> tuple[str, int]:
    with _INSTANCE_LOCK:
        if (token := _INSTANCE_TOKENS.get(obj)) is None:
            token = next(_INSTANCE_COUNTER)
            _INSTANCE_TOKENS[obj] = token
        return ("instance", token)


def _jsonify(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {str(k): _jsonify(x) for k, x in v.items()}
    if isinstance(v, (tuple, list, set, frozenset)):
        return [_jsonify(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v.item() if isinstance(v, np.generic) else v


def _freeze(v: Any) -> Any:
    if isinstance(v, Mapping):
        return tuple(sorted((str(k), _freeze(x)) for k, x in v.items()))
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    if isinstance(v, (set, frozenset)):
        return frozenset(_freeze(x) for x in v)
    if isinstance(v, np.ndarray):
        return ("ndarray", v.shape, str(v.dtype), v.tobytes())
    return v.item() if isinstance(v, np.generic) else v


def _is_array_leaf(leaf: Any) -> bool:
    return isinstance(leaf, (jax.Array, np.ndarray, jax.ShapeDtypeStruct)) or eqx.is_array(leaf)


def _tree_signature(tree: Any) -> tuple[Any, tuple[Any, ...]]:
    leaves, treedef = jax.tree.flatten(tree)
    return treedef, tuple(
        ("arr", tuple(int(d) for d in x.shape), str(x.dtype))
        if _is_array_leaf(x)
        else ("py", type(x).__qualname__, _freeze(x))
        for x in leaves
    )


def _extract_inexact_specs(tree: Any) -> Any:
    return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), eqx.partition(tree, eqx.is_inexact_array)[0])


def _align_cotangent(port: str, ct: Any, expected_specs: Any) -> Any:
    got_leaves, got_def = jax.tree.flatten(eqx.partition(ct, eqx.is_inexact_array)[0])
    exp_leaves, exp_def = jax.tree.flatten(expected_specs)
    if got_def != exp_def or len(got_leaves) != len(exp_leaves):
        raise ValueError(f"cotangent for port {port!r} does not match expected differentiable output structure")
    aligned = []
    for got, exp in zip(got_leaves, exp_leaves, strict=True):
        if tuple(int(d) for d in got.shape) != tuple(int(d) for d in exp.shape):
            raise ValueError(f"cotangent shape mismatch on port {port!r}: got {got.shape}, expected {exp.shape}")
        aligned.append(got.astype(exp.dtype) if got.dtype != exp.dtype else got)
    return jax.tree.unflatten(exp_def, aligned)


def _validate_port(stage: str, binding: str, port: PortSpec, val: Any) -> None:
    if not port.opaque:
        if any(isinstance(x, OpaqueHandle) for x in jax.tree.leaves(val, is_leaf=_is_opaque)):
            raise ValueError(f"port {port.name!r} on stage {stage!r} does not accept an OpaqueHandle")
        return
    if not isinstance(val, OpaqueHandle):
        raise ValueError(f"port {port.name!r} on stage {stage!r} requires an OpaqueHandle")
    if val.binding != binding:
        raise ValueError(
            f"cross-binding opaque handle on port {port.name!r}: expected {binding!r}, got {val.binding!r}"
        )
    if port.opaque_kind is not None and val.kind != port.opaque_kind:
        raise ValueError(
            f"wrong opaque handle kind on port {port.name!r}: expected {port.opaque_kind!r}, got {val.kind!r}"
        )


def _validate_args(stages: ModelStages, spec: StageSpec, args: PortDict, *, out_ports: Ports = None) -> tuple[str, ...]:
    arg_map = spec.arg_map
    if unknown := sorted(set(args) - set(arg_map)):
        raise ValueError(f"stage {spec.name!r} received unknown input ports: {unknown}")
    if missing := [p.name for p in spec.args if not p.optional and p.name not in args]:
        raise ValueError(f"stage {spec.name!r} missing required input ports: {missing}")
    present = tuple(p.name for p in spec.args if p.name in args)
    for name in present:
        _validate_port(spec.name, stages.binding, arg_map[name], args[name])
    if out_ports is not None and (unknown_out := sorted(set(out_ports) - set(spec.out_map))):
        raise ValueError(f"stage {spec.name!r} has no output ports: {unknown_out}")
    return present


def _prep_cts(
    stage: str,
    binding: str,
    out_map: Mapping[str, PortSpec],
    cts: PortDict,
    *,
    norm: bool,
    align: Mapping[str, Any] | None = None,
) -> tuple[tuple[str, ...], tuple[Any, ...]]:
    allowed = set(align) if align is not None else {p for p, s in out_map.items() if s.differentiable}
    if unknown := sorted(set(cts) - allowed):
        raise ValueError(
            f"cotangents supplied for non-differentiable or absent output ports {unknown} on stage {stage!r}"
        )
    present = tuple(p for p in out_map if p in cts)
    out = []
    for p in present:
        ct = cts[p]
        _validate_port(stage, binding, out_map[p], ct)
        ct = _retag_opaque(ct, "") if norm else ct
        out.append(
            _align_cotangent(p, ct, align[p]) if align is not None else eqx.partition(ct, eqx.is_inexact_array)[0]
        )
    return present, tuple(out)


@dataclass(frozen=True, slots=True)
class _VjpPlan:
    out_map: dict[str, PortSpec]
    wrt_ports: tuple[str, ...]
    prefix: tuple[Any, ...]
    diff_ins: tuple[Any, ...]
    static_arrs: Any
    make_diff_fn: Callable[[Any], DiffFn]
    norm: bool


@dataclass(frozen=True, slots=True)
class StageVjpHandle:
    """Saved ``jax.vjp`` pullback handle from ``run_fwd_with_res`` for ``2F + 1B`` backward."""

    model_id: str
    stage_name: str
    binding: str
    wrt_ports: tuple[str, ...]
    diff_out_specs: Mapping[str, Any]
    out_port_specs: Mapping[str, PortSpec]
    vjp_fn: Any
    _cache_key_prefix: tuple[Any, ...]
    _vjp_sig: Any
    _normalize_binding: bool

    @property
    def out_port_order(self) -> tuple[str, ...]:
        return tuple(self.out_port_specs)

    @property
    def diff_out_ports(self) -> tuple[str, ...]:
        return tuple(self.diff_out_specs)


class StageExecutorCache:
    """Bounded LRU cache compiling ``(fwd_fast, fwd_with_res, bwd_from_res, remat_vjp)`` per stage."""

    def __init__(self, *, max_entries: int = 128, compiler_options: dict[str, Any] | None = None) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self._max_entries, self._compiler_options = max_entries, compiler_options
        self._entries: OrderedDict[Hashable, Any] = OrderedDict()
        self._lock = threading.RLock()
        self.compile_count = self.hit_count = self.eviction_count = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
        trim_host_memory()

    def _jit(self, key: Hashable, fn: Callable[..., Any], *, use_stage_backend: bool = False) -> Any:
        evicted = False
        with self._lock:
            if (hit := self._entries.get(key)) is not None:
                self._entries.move_to_end(key)
                self.hit_count += 1
                return hit
            opts = self._compiler_options if self._compiler_options is not None else stage_compiler_options(1)[0]
            compiled = (
                hpf_jax.filter_jit(fn, compiler_options=opts)
                if use_stage_backend
                else jax.jit(fn, compiler_options=opts)
            )
            self._entries[key] = compiled
            self.compile_count += 1
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
                self.eviction_count += 1
                evicted = True
        if evicted:
            trim_host_memory()
        return compiled

    def _bind_key(
        self, stages: ModelStages, name: str, params: PortDict, present: tuple[str, ...], args: PortDict
    ) -> tuple[StageFn, Any, dict[str, Any], tuple[Any, ...], bool]:
        with_state, get_state = (
            getattr(stages, "stage_callable_with_state", None),
            getattr(stages, "dynamic_state", None),
        )
        if callable(with_state) and callable(get_state):
            dyn_state = get_state()
            stage_fn, state_sig, norm = with_state(name, params=params), _tree_signature(dyn_state), True
        else:
            plain = stages.stage_callable(name, params=params)
            stage_fn, dyn_state, state_sig, norm = (lambda _st, d: plain(d)), None, _instance_token(stages), False
        norm_args = {p: _retag_opaque(args[p], "") if norm else args[p] for p in present}
        dt = compute_dtype()
        prefix = (
            stages.model_id,
            name,
            stages.bucket_key,
            stages.precision,
            fast_inference_state(),
            hpf_jax.active_backend(),
            jax.config.jax_default_matmul_precision,
            None if dt is None else str(jnp.dtype(dt)),
            threshold_cache_key(),
            _freeze(params),
            (present, _tree_signature(tuple(norm_args[p] for p in present))),
            state_sig,
        )
        return stage_fn, dyn_state, norm_args, prefix, norm

    def _resolve(self, stages: ModelStages, name: str, params: Params) -> tuple[StageSpec, dict[str, Any]]:
        specs = stages.stages()
        if name not in specs:
            raise KeyError(f"model {stages.model_id!r} has no stage {name!r}; available: {sorted(specs)}")
        spec = specs[name]
        return spec, {**spec.default_params, **(params or {})}

    def _lower(self, jitted: Any, call_args: tuple[Any, ...]) -> Any:
        with fast_inference(False):
            return jitted.lower(*call_args)

    def _exec_bwd(
        self, jitted: Any, call_args: tuple[Any, ...], wrt: tuple[str, ...], binding: str, norm: bool
    ) -> dict[str, Any]:
        with fast_inference(False):
            in_cts = to_jax_arrays(jitted(*call_args))
        return dict(zip(wrt, _retag_opaque(in_cts, binding) if norm else in_cts, strict=True))

    def _plan_vjp(
        self, stages: ModelStages, name: str, args: PortDict, params: Params, wrt: Ports, out_ports: Ports = None
    ) -> _VjpPlan:
        spec, effective = self._resolve(stages, name, params)
        if not spec.supports_vjp:
            raise ValueError(f"stage {name!r} on model {stages.model_id!r} does not support VJP")
        present = _validate_args(stages, spec, args, out_ports=out_ports)
        arg_map, out_map = spec.arg_map, spec.out_map
        wrt_set = set(present) if wrt is None else set(wrt)
        if missing := sorted(wrt_set - set(present)):
            raise ValueError(f"wrt ports {missing} are not present in stage {name!r} inputs")
        if wrt is not None and (non_diff := sorted(p for p in wrt_set if not arg_map[p].differentiable)):
            raise ValueError(f"ports {non_diff} on stage {name!r} are not differentiable")
        wrt_ports = tuple(p for p in present if p in wrt_set and arg_map[p].differentiable)
        if not wrt_ports:
            raise ValueError(f"stage {name!r} has no differentiable input ports in wrt={wrt!r}")
        wrt_port_set = set(wrt_ports)
        non_wrt = tuple(p for p in present if p not in wrt_port_set)
        effective_ad = {**effective, "fast_inference": False}

        with fast_inference(False):
            stage_fn, dyn_state, norm_args, prefix, norm = self._bind_key(stages, name, effective_ad, present, args)
            diff_ins, wrt_nd = eqx.partition(tuple(norm_args[p] for p in wrt_ports), eqx.is_inexact_array)
            static_arrs, static_py = eqx.partition(
                (dyn_state, wrt_nd, tuple(norm_args[p] for p in non_wrt)), _is_array_leaf
            )

        def make_diff_fn(sa: Any) -> DiffFn:
            st, w_nd, nw_vals = eqx.combine(sa, static_py)

            def fn(*d_ins: Any) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
                arg_dict = {p: eqx.combine(d, nd) for p, d, nd in zip(wrt_ports, d_ins, w_nd, strict=True)} | dict(
                    zip(non_wrt, nw_vals, strict=True)
                )
                raw = stage_fn(st, arg_dict)
                pairs = [
                    eqx.partition(raw[o], eqx.is_inexact_array) if o in raw and s.differentiable else (None, raw.get(o))
                    for o, s in out_map.items()
                ]
                return tuple(d for d, _ in pairs), tuple(a for _, a in pairs)

            return fn

        return _VjpPlan(out_map, wrt_ports, prefix, diff_ins, static_arrs, make_diff_fn, norm)

    def run_fwd_fast(
        self, stages: ModelStages, name: str, args: PortDict, *, params: Params = None, out_ports: Ports = None
    ) -> dict[str, Any]:
        spec, effective = self._resolve(stages, name, params)
        present = _validate_args(stages, spec, args, out_ports=out_ports)
        hook = getattr(stages, "stream_fwd_fast", None)
        if callable(hook) and (streamed := hook(self, name, args, params=effective, out_ports=out_ports)) is not None:
            return streamed
        want_fast = bool(effective.get("fast_inference", True)) and spec.supports_fast_inference
        use_stage_backend = want_fast and stage_backend_available()
        with fast_inference(want_fast):
            stage_fn, dyn_state, norm_args, prefix, norm = self._bind_key(stages, name, effective, present, args)
            arr_args, py_args = eqx.partition((dyn_state, tuple(norm_args[p] for p in present)), _is_array_leaf)

            def raw_fwd(dyn: Any) -> dict[str, Any]:
                st, ins = eqx.combine(dyn, py_args)
                return stage_fn(st, dict(zip(present, ins, strict=True)))

            compiled = self._jit(
                (*prefix, "fwd_fast", want_fast, use_stage_backend), raw_fwd, use_stage_backend=use_stage_backend
            )
            outs = to_jax_arrays(compiled(arr_args))
        outs = _retag_opaque(outs, stages.binding) if norm else outs
        return outs if out_ports is None else {k: v for k, v in outs.items() if k in set(out_ports)}

    def _prep_fwd_res(
        self, stages: ModelStages, name: str, args: PortDict, params: Params, wrt: Ports, out_ports: Ports = None
    ) -> tuple[Any, tuple[Any, ...], _VjpPlan]:
        plan = self._plan_vjp(stages, name, args, params, wrt, out_ports)

        def raw_fwd(d_ins: tuple[Any, ...], static_arrs: Any) -> tuple[dict[str, Any], Any]:
            diff_outs, vjp_fn, aux_outs = jax.vjp(plan.make_diff_fn(static_arrs), *d_ins, has_aux=True)
            full_outs = {
                o: a_o if d_o is None else eqx.combine(d_o, a_o)
                for o, d_o, a_o in zip(plan.out_map, diff_outs, aux_outs, strict=True)
                if not (d_o is None and a_o is None)
            }
            return full_outs, vjp_fn

        return (
            self._jit((*plan.prefix, "fwd_with_res", plan.wrt_ports), raw_fwd),
            (plan.diff_ins, plan.static_arrs),
            plan,
        )

    def lower_fwd_with_res(
        self, stages: ModelStages, name: str, args: PortDict, *, params: Params = None, wrt: Ports = None
    ) -> Any:
        jitted, call_args, _ = self._prep_fwd_res(stages, name, args, params, wrt)
        return self._lower(jitted, call_args)

    def run_fwd_with_res(
        self,
        stages: ModelStages,
        name: str,
        args: PortDict,
        *,
        params: Params = None,
        wrt: Ports = None,
        out_ports: Ports = None,
    ) -> tuple[dict[str, Any], StageVjpHandle]:
        jitted, call_args, plan = self._prep_fwd_res(stages, name, args, params, wrt, out_ports)
        with fast_inference(False):
            full_outs, vjp_fn = jitted(*call_args)
        full_outs = to_jax_arrays(full_outs)
        diff_specs = {
            o: _extract_inexact_specs(full_outs[o])
            for o, s in plan.out_map.items()
            if o in full_outs and s.differentiable
        }
        handle = StageVjpHandle(
            stages.model_id,
            name,
            stages.binding,
            plan.wrt_ports,
            diff_specs,
            plan.out_map,
            vjp_fn,
            plan.prefix,
            _tree_signature(vjp_fn),
            plan.norm,
        )
        outs = _retag_opaque(full_outs, stages.binding) if plan.norm else full_outs
        return (outs if out_ports is None else {k: v for k, v in outs.items() if k in set(out_ports)}), handle

    def _prep_bwd(self, h: StageVjpHandle, out_cotangents: PortDict) -> tuple[Any, tuple[Any, ...]]:
        present, aligned = _prep_cts(
            h.stage_name, h.binding, h.out_port_specs, out_cotangents, norm=h._normalize_binding, align=h.diff_out_specs
        )
        key = (*h._cache_key_prefix, "bwd_from_res", h.wrt_ports, present, h._vjp_sig, _tree_signature(aligned))
        out_order, diff_specs = h.out_port_order, h.diff_out_specs

        def raw_bwd(vjp_fn: Any, present_cts: tuple[Any, ...]) -> tuple[Any, ...]:
            ct_map = dict(zip(present, present_cts, strict=True))
            return vjp_fn(
                tuple(
                    ct_map[o]
                    if o in ct_map
                    else jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), diff_specs[o])
                    if o in diff_specs
                    else None
                    for o in out_order
                )
            )

        return self._jit(key, raw_bwd), (h.vjp_fn, aligned)

    def lower_bwd_from_res(self, vjp_handle: StageVjpHandle, out_cotangents: PortDict) -> Any:
        return self._lower(*self._prep_bwd(vjp_handle, out_cotangents))

    def run_bwd_from_res(self, vjp_handle: StageVjpHandle, out_cotangents: PortDict) -> dict[str, Any]:
        jitted, call_args = self._prep_bwd(vjp_handle, out_cotangents)
        return self._exec_bwd(
            jitted, call_args, vjp_handle.wrt_ports, vjp_handle.binding, vjp_handle._normalize_binding
        )

    def _prep_remat(
        self, stages: ModelStages, name: str, args: PortDict, cts: PortDict, params: Params, wrt: Ports
    ) -> tuple[Any, tuple[Any, ...], _VjpPlan]:
        plan = self._plan_vjp(stages, name, args, params, wrt)
        present, ct_inexact = _prep_cts(name, stages.binding, plan.out_map, cts, norm=plan.norm)
        key = (*plan.prefix, "remat_vjp", plan.wrt_ports, (present, _tree_signature(ct_inexact)))

        def raw_remat(d_ins: tuple[Any, ...], static_arrs: Any, present_cts: tuple[Any, ...]) -> tuple[Any, ...]:
            diff_outs, vjp_fn, _ = jax.vjp(plan.make_diff_fn(static_arrs), *d_ins, has_aux=True)
            ct_map = dict(zip(present, present_cts, strict=True))
            full_cts: list[Any] = []
            for o, d_o in zip(plan.out_map, diff_outs, strict=True):
                if o not in ct_map:
                    full_cts.append(None if d_o is None else jax.tree.map(jnp.zeros_like, d_o))
                elif d_o is None:
                    raise ValueError(
                        f"cotangent supplied for absent or non-differentiable output port {o!r} on stage {name!r}"
                    )
                else:
                    full_cts.append(_align_cotangent(o, ct_map[o], _extract_inexact_specs(d_o)))
            return vjp_fn(tuple(full_cts))

        return self._jit(key, raw_remat), (plan.diff_ins, plan.static_arrs, ct_inexact), plan

    def lower_remat_vjp(
        self,
        stages: ModelStages,
        name: str,
        args: PortDict,
        out_cotangents: PortDict,
        *,
        params: Params = None,
        wrt: Ports = None,
    ) -> Any:
        jitted, call_args, _ = self._prep_remat(stages, name, args, out_cotangents, params, wrt)
        return self._lower(jitted, call_args)

    def run_remat_vjp(
        self,
        stages: ModelStages,
        name: str,
        args: PortDict,
        out_cotangents: PortDict,
        *,
        params: Params = None,
        wrt: Ports = None,
    ) -> dict[str, Any]:
        jitted, call_args, plan = self._prep_remat(stages, name, args, out_cotangents, params, wrt)
        return self._exec_bwd(jitted, call_args, plan.wrt_ports, stages.binding, plan.norm)
