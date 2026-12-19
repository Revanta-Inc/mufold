"""Direct JAX-tracing DAG client, combinators, and in-process ``LocalBackend`` session."""

import functools
import weakref
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from itertools import count
from typing import Any, Literal, Protocol, Self, cast, overload

import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax
from jax._src import core as jax_core

from mufold._dag_prims import (
    _ACTIVE_SESSION_REF,
    Handle,
    OpaqueToken,
    TracedDag,
    _allowed_stage_params,
    _tracing_session,
    bind_stage_call,
    grad,
    loop,
    map,
    ref,
    value_and_grad,
)
from mufold._dag_trace import trace_dag
from mufold.dag_exec import LoopEvent, MissingFunctionsError, execute_dag
from mufold.ir._encode_ops import _jax_dtype_to_ir
from mufold.ir.decode import FunctionCache
from mufold.ir.encode import _check_and_normalize_input_leaf, _is_tensor_leaf
from mufold.ir.schema import DagIR
from mufold.stages import ModelStages, OpaqueHandle, StageExecutorCache, StageSpec

__all__ = [
    "BackendDagResult",
    "Handle",
    "LocalBackend",
    "LoopEvent",
    "MissingFunctionsError",
    "OpaqueToken",
    "Session",
    "SessionBackend",
    "StageBinding",
    "TracedDag",
    "grad",
    "loop",
    "map",
    "ref",
    "trace_dag",
    "value_and_grad",
]


@dataclass(frozen=True, slots=True)
class BackendDagResult:
    """Session-backend outputs, fetched host arrays, cached ``FnId``s, and released handle IDs."""

    outputs: dict[str, Handle]
    fetched: dict[str, np.ndarray]
    cached_functions: tuple[str, ...]
    released: tuple[str, ...]


class SessionBackend(Protocol):
    """Transport-agnostic session backend interface for ``Session``."""

    def binding_names(self) -> tuple[str, ...]: ...
    def stage_specs(self, binding: str) -> dict[str, StageSpec]: ...
    def initial_handles(self, binding: str) -> dict[str, Handle]: ...
    def metadata(self, binding: str) -> dict[str, Any]: ...
    def put(self, value: Any) -> Handle: ...
    def fetch(self, handle_id: str) -> np.ndarray: ...
    def release(self, handle_ids: Sequence[str]) -> tuple[str, ...]: ...
    def run_dag(
        self,
        dag: DagIR,
        *,
        on_event: Callable[[LoopEvent], None] | None = None,
    ) -> BackendDagResult: ...


class StageBinding:
    """Client-side stage proxy supporting traced calls inside ``session.run`` and eager calls outside."""

    def __init__(
        self,
        name: str,
        specs: Mapping[str, StageSpec],
        metadata: Mapping[str, Any],
        *,
        _session_ref: weakref.ref["Session"] | None = None,
        _default_options: Mapping[str, Any] | None = None,
    ) -> None:
        self._name = name
        self._specs = dict(specs)
        self._metadata = dict(metadata)
        self._session_ref = _session_ref
        self._default_options: dict[str, Any] = dict(_default_options) if _default_options else {}
        self._options_var: ContextVar[dict[str, Any] | None] = ContextVar(f"mufold_stage_options_{name}", default=None)

    @property
    def name(self) -> str:
        return self._name

    @property
    def specs(self) -> dict[str, StageSpec]:
        return dict(self._specs)

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def _require_session(self) -> "Session":
        if self._session_ref is None:
            raise RuntimeError(f"StageBinding {self._name!r} is detached from any Session")
        sess = self._session_ref()
        if sess is None or sess._closed:
            raise RuntimeError(f"Session for binding {self._name!r} is closed or no longer alive")
        return sess

    def _validate_options(self, defaults: Mapping[str, Any]) -> None:
        valid = {p for s in self._specs.values() for p in _allowed_stage_params(s)}
        if unknown := sorted(set(defaults) - valid):
            raise ValueError(f"binding {self._name!r} has no stage parameter(s) {unknown}; available: {sorted(valid)}")

    def with_options(self, **defaults: Any) -> "StageBinding":
        """Return a new ``StageBinding`` carrying merged default static stage parameters."""
        self._validate_options(defaults)
        active_opts = self._options_var.get() or {}
        return StageBinding(
            self._name,
            self._specs,
            self._metadata,
            _session_ref=self._session_ref,
            _default_options={**self._default_options, **active_opts, **defaults},
        )

    @contextmanager
    def options(self, **defaults: Any) -> Generator[None]:
        """Context manager supplying default static stage params for calls inside the block."""
        self._validate_options(defaults)
        token = self._options_var.set({**(self._options_var.get() or {}), **defaults})
        try:
            yield
        finally:
            self._options_var.reset(token)

    def __getattr__(self, stage_name: str) -> Callable[..., dict[str, Any]]:
        spec = self._specs.get(stage_name)
        if spec is None:
            raise AttributeError(
                f"binding {self._name!r} has no stage {stage_name!r}; available: {sorted(self._specs)}"
            )
        allowed_params = _allowed_stage_params(spec)

        def call_stage(**kwargs: Any) -> dict[str, Any]:
            active_ref = _ACTIVE_SESSION_REF.get()
            if active_ref is not None:
                if (
                    self._session_ref is not None
                    and (active := active_ref()) is not None
                    and self._session_ref() is not active
                ):
                    raise ValueError(f"binding {self._name!r} belongs to a different Session")
                defaults = {**self._default_options, **(self._options_var.get() or {})}
                merged = {k: v for k, v in defaults.items() if k in allowed_params}
                merged.update(kwargs)
                missing_defaults = [p.name for p in spec.args if p.default_initial and p.name not in merged]
                if missing_defaults and self._session_ref is not None:
                    init_map = self._require_session().initial_handles(self._name)
                    for pname in missing_defaults:
                        if pname in init_map:
                            merged[pname] = init_map[pname]
                return bind_stage_call(binding=self._name, spec=spec, kwargs=merged)
            if any(isinstance(x, jax_core.Tracer) for x in jax.tree.leaves(kwargs)) or not isinstance(
                jax_core.trace_ctx.trace, jax_core.EvalTrace
            ):
                raise RuntimeError("stage calls inside jax.jit/jax.grad must be traced via session.run or @session.fn")
            return self._require_session().run(call_stage)(**kwargs)

        call_stage.__name__ = stage_name
        return call_stage

    def __repr__(self) -> str:
        return f"StageBinding(name={self._name!r}, stages={sorted(self._specs)})"


def _normalize_bindings(bindings: ModelStages | Mapping[str, ModelStages]) -> dict[str, ModelStages]:
    if isinstance(bindings, Mapping):
        if not bindings:
            raise ValueError("bindings mapping must be non-empty")
        return dict(bindings)
    return {bindings.binding: bindings}


def _describe_handle(hid: str, val: Any) -> Handle:
    if isinstance(val, OpaqueHandle):
        return Handle(id=hid, shape=None, dtype=None, opaque_kind=val.kind, binding=val.binding)
    if hpf_jax.is_stage_array(val):
        av = hpf_jax.to_abstract(val)
        return Handle(id=hid, shape=tuple(int(d) for d in av.shape), dtype=_jax_dtype_to_ir(av.dtype))
    arr = val if isinstance(val, jax.Array) else jnp.asarray(val)
    return Handle(id=hid, shape=tuple(int(d) for d in arr.shape), dtype=_jax_dtype_to_ir(arr.dtype))


class LocalBackend:
    """In-process ``SessionBackend`` combining handle store, ``FunctionCache``, and ``StageExecutorCache``."""

    def __init__(
        self,
        bindings: ModelStages | Mapping[str, ModelStages],
        *,
        fn_cache: FunctionCache | None = None,
        stage_cache: StageExecutorCache | None = None,
        max_saved_vjp_stages: int | None = 1,
    ) -> None:
        self._bindings = _normalize_bindings(bindings)
        self._fn_cache = FunctionCache() if fn_cache is None else fn_cache
        self._stage_cache = StageExecutorCache() if stage_cache is None else stage_cache
        self._max_saved_vjp_stages = max_saved_vjp_stages
        self._handles: dict[str, Any] = {}
        self._handle_counter = count(0)
        self._initial_by_binding: dict[str, dict[str, Handle]] = {}

    @property
    def fn_cache(self) -> FunctionCache:
        return self._fn_cache

    @property
    def stage_cache(self) -> StageExecutorCache:
        return self._stage_cache

    @property
    def handle_ids(self) -> tuple[str, ...]:
        return tuple(self._handles)

    def _require_binding(self, binding: str) -> ModelStages:
        if binding not in self._bindings:
            raise KeyError(f"unknown binding {binding!r}; available: {sorted(self._bindings)}")
        return self._bindings[binding]

    def _store(self, val: Any, *, prefix: str = "h") -> Handle:
        hid = f"{prefix}_{next(self._handle_counter)}"
        self._handles[hid] = val
        return _describe_handle(hid, val)

    def binding_names(self) -> tuple[str, ...]:
        return tuple(self._bindings)

    def stage_specs(self, binding: str) -> dict[str, StageSpec]:
        return self._require_binding(binding).stages()

    def initial_handles(self, binding: str) -> dict[str, Handle]:
        cached = self._initial_by_binding.get(binding)
        if cached is not None and all(h.id in self._handles for h in cached.values()):
            return dict(cached)
        stages = self._require_binding(binding)
        init_fn: Any = stages.initial_handles
        with jax.ensure_compile_time_eval():
            try:
                raw = init_fn(cache=self._stage_cache)
            except TypeError:
                raw = init_fn()
            handles = {k: self._store(v, prefix="init") for k, v in raw.items()}
        self._initial_by_binding[binding] = handles
        return dict(handles)

    def metadata(self, binding: str) -> dict[str, Any]:
        return self._require_binding(binding).metadata()

    def put(self, value: Any) -> Handle:
        if isinstance(value, jax.ShapeDtypeStruct):
            raise TypeError("put expects a concrete array, scalar, or OpaqueHandle, not ShapeDtypeStruct")
        if isinstance(value, OpaqueHandle):
            return self._store(value)
        if hpf_jax.is_stage_array(value):
            raw_dt = str(getattr(value, "dtype", ""))
            if any(b in raw_dt for b in ("float64", "complex", "int64", "uint64")):
                norm = _check_and_normalize_input_leaf(hpf_jax.to_numpy(value))
                return self._store(norm if isinstance(norm, jax.Array) else jnp.asarray(norm))
            _check_and_normalize_input_leaf(hpf_jax.to_abstract(value))
            return self._store(value)
        norm = _check_and_normalize_input_leaf(value)
        return self._store(norm if isinstance(norm, jax.Array) else jnp.asarray(norm))

    def fetch(self, handle_id: str) -> np.ndarray:
        if handle_id not in self._handles:
            raise KeyError(f"unknown handle {handle_id!r}")
        val = self._handles[handle_id]
        if isinstance(val, OpaqueHandle):
            raise ValueError(f"cannot host-fetch opaque handle {handle_id!r}")
        return hpf_jax.to_numpy(val)

    def release(self, handle_ids: Sequence[str]) -> tuple[str, ...]:
        return tuple(hid for hid in handle_ids if self._handles.pop(hid, None) is not None)

    def run_dag(
        self,
        dag: DagIR,
        *,
        on_event: Callable[[LoopEvent], None] | None = None,
    ) -> BackendDagResult:
        actually_released: set[str] = set()

        def _release_hook(ids: Sequence[str]) -> None:
            actually_released.update(self.release(ids))

        res = execute_dag(
            dag,
            inputs=self._handles,
            bindings=self._bindings,
            fn_cache=self._fn_cache,
            stage_cache=self._stage_cache,
            max_saved_vjp_stages=self._max_saved_vjp_stages,
            on_event=on_event,
            on_release=_release_hook,
        )
        out_handles = {var: self._store(val) for var, val in res.outputs.items()}
        released = tuple(hid for hid in res.released if hid in actually_released)
        return BackendDagResult(
            outputs=out_handles,
            fetched=dict(res.fetched),
            cached_functions=res.cached_functions,
            released=released,
        )


def _collect_handle_ids(items: Sequence[Any]) -> tuple[str, ...]:
    ids: list[str] = []
    seen: set[str] = set()
    for item in items:
        for leaf in jax.tree.leaves(item, is_leaf=lambda x: isinstance(x, (Handle, str))):
            hid = leaf.id if isinstance(leaf, Handle) else leaf if isinstance(leaf, str) else None
            if hid is not None and hid not in seen:
                seen.add(hid)
                ids.append(hid)
    return tuple(ids)


@dataclass(frozen=True, slots=True)
class _DynSlot:
    index: int


def _is_dynamic_kw_leaf(obj: Any) -> bool:
    return isinstance(
        obj, (Handle, OpaqueHandle, jax.Array, np.ndarray, np.generic, jax.ShapeDtypeStruct)
    ) or hpf_jax.is_stage_array(obj)


def _bind_kwargs(
    fn: Callable[..., Any], args: tuple[Any, ...], kwargs: Mapping[str, Any]
) -> tuple[Any, tuple[Any, ...]]:
    if not kwargs:
        return fn, args
    dyn_vals: list[Any] = []

    def extract(leaf: Any) -> Any:
        if _is_dynamic_kw_leaf(leaf):
            slot = _DynSlot(len(dyn_vals))
            dyn_vals.append(leaf)
            return slot
        return leaf

    kw_tmpl = jax.tree.map(extract, dict(kwargs), is_leaf=_is_dynamic_kw_leaf)
    n_pos = len(args)

    @functools.wraps(fn)
    def bound(*all_args: Any) -> Any:
        pos_a, dyn_a = all_args[:n_pos], all_args[n_pos:]
        rebuilt_kw = jax.tree.map(
            lambda x: dyn_a[x.index] if isinstance(x, _DynSlot) else x,
            kw_tmpl,
            is_leaf=lambda x: isinstance(x, _DynSlot),
        )
        return fn(*pos_a, **rebuilt_kw)

    return bound, (*args, *dyn_vals)


def _upload_tree(pytree: Any, backend: SessionBackend, *, on_put: Callable[[Handle], Handle]) -> Any:
    def upload(leaf: Any) -> Any:
        if isinstance(leaf, Handle):
            return leaf
        if _is_tensor_leaf(leaf) or isinstance(leaf, OpaqueHandle) or hpf_jax.is_stage_array(leaf):
            return on_put(backend.put(leaf))
        return leaf

    return jax.tree.map(
        upload,
        pytree,
        is_leaf=lambda x: isinstance(x, (Handle, OpaqueHandle)) or _is_tensor_leaf(x) or hpf_jax.is_stage_array(x),
    )


def _enqueue_handle_release(sess_ref: weakref.ref["Session"], hid: str) -> None:
    sess = sess_ref()
    if sess is not None and not sess._closed and hid in sess._owned_handles and hid not in sess._initial_handle_ids:
        sess._pending_releases.add(hid)


class _RunDecorator(Protocol):
    @overload
    def __call__(self, fn: Callable[..., jax.Array]) -> Callable[..., Handle]: ...
    @overload
    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]: ...


class _FetchDecorator(Protocol):
    @overload
    def __call__(self, fn: Callable[..., jax.Array]) -> Callable[..., np.ndarray]: ...
    @overload
    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]: ...


class Session:
    """User-facing DAG tracing & execution session with GC-backed handle lifecycle and warm ``FnId`` caching."""

    def __init__(self, backend: SessionBackend) -> None:
        self._backend = backend
        self._owned_handles: set[str] = set()
        self._initial_handle_ids: set[str] = set()
        self._live_handles: weakref.WeakValueDictionary[str, Handle] = weakref.WeakValueDictionary()
        self._pending_releases: set[str] = set()
        self._fn_ids_by_digest: dict[str, str] = {}
        self._proxies: dict[str, StageBinding] = {}
        self._self_ref: weakref.ref[Session] = weakref.ref(self)
        self._closed = False

    @classmethod
    def local(
        cls,
        bindings: ModelStages | Mapping[str, ModelStages],
        *,
        fn_cache: FunctionCache | None = None,
        stage_cache: StageExecutorCache | None = None,
        max_saved_vjp_stages: int | None = 1,
    ) -> "Session":
        """Create an in-process session backed by ``LocalBackend``."""
        return cls(
            LocalBackend(
                bindings,
                fn_cache=fn_cache,
                stage_cache=stage_cache,
                max_saved_vjp_stages=max_saved_vjp_stages,
            )
        )

    @property
    def backend(self) -> SessionBackend:
        return self._backend

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("Session is closed")

    def _check_handles_owned(self, *trees: Any) -> None:
        for tree in trees:
            for leaf in jax.tree.leaves(tree, is_leaf=lambda x: isinstance(x, Handle)):
                if isinstance(leaf, Handle) and leaf._session_ref is not None and leaf._session_ref() is not self:
                    raise ValueError(f"handle {leaf.id!r} belongs to a different Session")

    def _attach(self, handle: Handle, *, initial: bool = False) -> Handle:
        if initial:
            self._initial_handle_ids.add(handle.id)
        self._pending_releases.discard(handle.id)
        self._owned_handles.add(handle.id)
        if (existing := self._live_handles.get(handle.id)) is not None:
            return existing
        attached = replace(handle, _session_ref=self._self_ref)
        self._live_handles[handle.id] = attached
        if handle.id not in self._initial_handle_ids:
            fin = weakref.finalize(attached, _enqueue_handle_release, self._self_ref, handle.id)
            fin.atexit = False
        return attached

    def flush_releases(self) -> tuple[str, ...]:
        """Immediately release all GC-queued handles on the backend."""
        self._require_open()
        if not self._pending_releases:
            return ()
        ids = tuple(sorted(self._pending_releases))
        released = self._backend.release(ids)
        self._pending_releases.difference_update(ids)
        self._owned_handles.difference_update(ids)
        return released

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> tuple[str, ...]:
        """Release all handles owned by this session."""
        self._closed = True
        ids = tuple(sorted(self._owned_handles | self._pending_releases))
        self._owned_handles.clear()
        self._pending_releases.clear()
        self._initial_handle_ids.clear()
        self._live_handles.clear()
        return self._backend.release(ids) if ids else ()

    def _resolve_binding(self, name: str | None) -> str:
        names = self._backend.binding_names()
        if name is None:
            if len(names) != 1:
                raise ValueError(f"binding name required when session has multiple bindings: {list(names)}")
            return names[0]
        if name not in names:
            raise KeyError(f"unknown binding {name!r}; available: {list(names)}")
        return name

    @overload
    def binding[T](self, name: str | None = None, *, as_type: type[T], **default_options: Any) -> T: ...

    @overload
    def binding(self, name: str | None = None, *, as_type: None = None, **default_options: Any) -> StageBinding: ...

    def binding(self, name: str | None = None, *, as_type: type[Any] | None = None, **default_options: Any) -> Any:
        self._require_open()
        bname = self._resolve_binding(name)
        proxy = self._proxies.get(bname)
        if proxy is None:
            proxy = StageBinding(
                bname,
                self._backend.stage_specs(bname),
                self._backend.metadata(bname),
                _session_ref=self._self_ref,
            )
            self._proxies[bname] = proxy
        out = proxy.with_options(**default_options) if default_options else proxy
        return cast(Any, out) if as_type is not None else out

    def __getitem__(self, name: str) -> StageBinding:
        return self.binding(name)

    @property
    def stage_proxy(self) -> StageBinding:
        """Shorthand for ``session.binding()`` when the session has a single model binding."""
        return self.binding()

    def initial_handles(self, binding: str | None = None) -> dict[str, Handle]:
        self._require_open()
        with jax.ensure_compile_time_eval():
            raw = self._backend.initial_handles(self._resolve_binding(binding))
        return {k: self._attach(h, initial=True) for k, h in raw.items()}

    def metadata(self, binding: str | None = None) -> dict[str, Any]:
        return self._backend.metadata(self._resolve_binding(binding))

    @overload
    def put(self, pytree: jax.Array | np.ndarray | np.generic | OpaqueHandle | Handle) -> Handle: ...

    @overload
    def put(
        self, pytree: Mapping[str, jax.Array | np.ndarray | np.generic | OpaqueHandle | Handle]
    ) -> dict[str, Handle]: ...

    @overload
    def put(self, pytree: Any) -> Any: ...

    def put(self, pytree: Any) -> Any:
        self._require_open()
        self._check_handles_owned(pytree)
        return _upload_tree(pytree, self._backend, on_put=self._attach)

    @overload
    def fetch(self, pytree_of_handles: Handle) -> np.ndarray: ...

    @overload
    def fetch(self, pytree_of_handles: Mapping[str, Handle]) -> dict[str, np.ndarray]: ...

    @overload
    def fetch(self, pytree_of_handles: Any) -> Any: ...

    def fetch(self, pytree_of_handles: Any) -> Any:
        self._require_open()
        self._check_handles_owned(pytree_of_handles)

        def download(leaf: Any) -> Any:
            if isinstance(leaf, Handle):
                return self._backend.fetch(leaf.id)
            raise TypeError(f"session.fetch expected Handle leaves, got {type(leaf).__name__}")

        return jax.tree.map(download, pytree_of_handles, is_leaf=lambda x: isinstance(x, Handle))

    def release(self, *handles_or_pytrees: Any) -> tuple[str, ...]:
        self._require_open()
        self._check_handles_owned(*handles_or_pytrees)
        ids = _collect_handle_ids(handles_or_pytrees)
        released = self._backend.release(ids)
        self._owned_handles.difference_update(ids)
        self._pending_releases.difference_update(ids)
        self._initial_handle_ids.difference_update(ids)
        return released

    def trace(
        self,
        fn: Callable[..., Any],
        *,
        fetch: bool = False,
        release: Sequence[Any] = (),
    ) -> Callable[..., TracedDag]:
        """Trace ``fn`` into a ``TracedDag`` without executing it on the backend."""
        self._require_open()
        self._check_handles_owned(*release)
        rel_ids = _collect_handle_ids(release)

        def tracer(*args: Any, **kwargs: Any) -> TracedDag:
            self._require_open()
            target, all_args = _bind_kwargs(fn, args, kwargs)
            self._check_handles_owned(all_args)
            with _tracing_session(self._self_ref):
                return trace_dag(target, all_args, fetch=fetch, release=rel_ids, known_fn_ids=self._fn_ids_by_digest)

        return tracer

    @overload
    def run(
        self,
        fn: Callable[..., jax.Array],
        *,
        fetch: Literal[False] = False,
        release: Sequence[Any] = (),
        on_event: Callable[[LoopEvent], None] | None = None,
    ) -> Callable[..., Handle]: ...

    @overload
    def run(
        self,
        fn: Callable[..., jax.Array],
        *,
        fetch: Literal[True],
        release: Sequence[Any] = (),
        on_event: Callable[[LoopEvent], None] | None = None,
    ) -> Callable[..., np.ndarray]: ...

    @overload
    def run(
        self,
        fn: Callable[..., Any],
        *,
        fetch: bool = False,
        release: Sequence[Any] = (),
        on_event: Callable[[LoopEvent], None] | None = None,
    ) -> Callable[..., Any]: ...

    def run(
        self,
        fn: Callable[..., Any],
        *,
        fetch: bool = False,
        release: Sequence[Any] = (),
        on_event: Callable[[LoopEvent], None] | None = None,
    ) -> Callable[..., Any]:
        """Trace and execute ``fn`` on the session backend with warm ``FnId`` reuse and 1-shot retry."""
        self._require_open()
        self._check_handles_owned(*release)
        user_release = _collect_handle_ids(release)

        @functools.wraps(fn)
        def runner(*args: Any, **kwargs: Any) -> Any:
            self._require_open()
            target, all_args = _bind_kwargs(fn, args, kwargs)
            self._check_handles_owned(all_args)
            temp_ids: list[str] = []

            def _record_temp(h: Handle) -> Handle:
                temp_ids.append(h.id)
                return h

            prepared_args = tuple(_upload_tree(a, self._backend, on_put=_record_temp) for a in all_args)
            base_release = (*user_release, *temp_ids)

            traced: TracedDag | None = None
            res: BackendDagResult | None = None
            auto_rel: list[str] = []
            try:
                for attempt in range(2):
                    with _tracing_session(self._self_ref):
                        traced = trace_dag(
                            target,
                            prepared_args,
                            fetch=fetch,
                            release=base_release,
                            known_fn_ids=self._fn_ids_by_digest,
                        )
                    auto_rel = sorted(self._pending_releases - set(traced.dag_ir.inputs.values()))
                    dag_ir = (
                        traced.dag_ir.model_copy(
                            update={"release": tuple(dict.fromkeys((*traced.dag_ir.release, *auto_rel)))}
                        )
                        if auto_rel
                        else traced.dag_ir
                    )
                    try:
                        res = self._backend.run_dag(dag_ir, on_event=on_event)
                        break
                    except MissingFunctionsError as err:
                        if attempt == 1:
                            raise
                        missing = set(err.missing_functions)
                        for dig in [d for d, fid in self._fn_ids_by_digest.items() if fid in missing]:
                            del self._fn_ids_by_digest[dig]
            except BaseException:
                if temp_ids:
                    self._backend.release(temp_ids)
                raise

            assert traced is not None
            assert res is not None
            if traced.dag_ir.functions and res.cached_functions:
                for fn_ir, fid in zip(traced.dag_ir.functions.values(), res.cached_functions, strict=True):
                    self._fn_ids_by_digest[fn_ir.skeleton.digest()] = fid

            dropped = (*res.released, *auto_rel)
            self._owned_handles.difference_update(dropped)
            self._pending_releases.difference_update(dropped)
            self._initial_handle_ids.difference_update(res.released)
            out_map: Mapping[str, Any] = res.fetched if fetch else {v: self._attach(h) for v, h in res.outputs.items()}
            return traced.out_treedef.unflatten([out_map[v] for v in traced.out_vars])

        return runner

    @overload
    def fn(
        self,
        fn: Callable[..., jax.Array],
        *,
        fetch: Literal[False] = False,
        release: Sequence[Any] = (),
        on_event: Callable[[LoopEvent], None] | None = None,
    ) -> Callable[..., Handle]: ...

    @overload
    def fn(
        self,
        fn: Callable[..., jax.Array],
        *,
        fetch: Literal[True],
        release: Sequence[Any] = (),
        on_event: Callable[[LoopEvent], None] | None = None,
    ) -> Callable[..., np.ndarray]: ...

    @overload
    def fn(
        self,
        fn: Callable[..., Any],
        *,
        fetch: bool = False,
        release: Sequence[Any] = (),
        on_event: Callable[[LoopEvent], None] | None = None,
    ) -> Callable[..., Any]: ...

    @overload
    def fn(
        self,
        fn: None = None,
        *,
        fetch: Literal[False] = False,
        release: Sequence[Any] = (),
        on_event: Callable[[LoopEvent], None] | None = None,
    ) -> _RunDecorator: ...

    @overload
    def fn(
        self,
        fn: None = None,
        *,
        fetch: Literal[True],
        release: Sequence[Any] = (),
        on_event: Callable[[LoopEvent], None] | None = None,
    ) -> _FetchDecorator: ...

    @overload
    def fn(
        self,
        fn: None = None,
        *,
        fetch: bool = False,
        release: Sequence[Any] = (),
        on_event: Callable[[LoopEvent], None] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]: ...

    def fn(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        fetch: bool = False,
        release: Sequence[Any] = (),
        on_event: Callable[[LoopEvent], None] | None = None,
    ) -> Callable[..., Any]:
        """Decorator turning ``fn`` into a reusable session-executed callable."""
        if fn is not None:
            return self.run(fn, fetch=fetch, release=release, on_event=on_event)
        return lambda target: self.run(target, fetch=fetch, release=release, on_event=on_event)
