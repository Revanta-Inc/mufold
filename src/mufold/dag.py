"""Direct JAX-tracing DAG client, combinators, and in-process ``LocalBackend`` session."""

import functools
import weakref
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from itertools import count
from typing import Any, Protocol, Self, overload

import jax
import jax.numpy as jnp
import numpy as np

from mufold._dag_prims import (
    Handle,
    OpaqueToken,
    TracedDag,
    _tracing_session,
    bind_stage_call,
    grad,
    loop,
    map,
    value_and_grad,
)
from mufold._dag_trace import trace_dag
from mufold.dag_exec import LoopEvent, MissingFunctionsError, execute_dag
from mufold.ir._encode_ops import _jax_dtype_to_ir
from mufold.ir.decode import FunctionCache
from mufold.ir.encode import _check_and_normalize_input_leaf, _is_tensor_leaf
from mufold.ir.schema import DagIR
from mufold.nn.stages import to_host_numpy, to_jax_arrays
from mufold.stages import ModelStages, OpaqueHandle, StageExecutorCache, StageSpec

__all__ = [
    "BackendDagResult",
    "Handle",
    "HandleScope",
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


def _allowed_stage_params(spec: StageSpec) -> set[str]:
    return set(spec.default_params) | ({"fast_inference"} if spec.supports_fast_inference else set())


class StageBinding:
    """Client-side stage proxy: ``fold.trunk_step(...)`` binds ``stage_call_p`` during JAX tracing."""

    def __init__(
        self,
        name: str,
        specs: Mapping[str, StageSpec],
        metadata: Mapping[str, Any],
        *,
        _initial_handles: Callable[[], Mapping[str, Handle]] | None = None,
    ) -> None:
        self._name = name
        self._specs = dict(specs)
        self._metadata = dict(metadata)
        self._initial_handles = _initial_handles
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

    @contextmanager
    def options(self, **defaults: Any) -> Generator[None]:
        """Context manager supplying default static stage params for calls inside the block."""
        valid = {p for s in self._specs.values() for p in _allowed_stage_params(s)}
        if unknown := sorted(set(defaults) - valid):
            raise ValueError(f"binding {self._name!r} has no stage parameter(s) {unknown}; available: {sorted(valid)}")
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
            active_opts = self._options_var.get()
            merged: dict[str, Any] = (
                {k: v for k, v in active_opts.items() if k in allowed_params} if active_opts else {}
            )
            merged.update(kwargs)
            missing_defaults = [p.name for p in spec.args if p.default_initial and p.name not in merged]
            if missing_defaults and self._initial_handles is not None:
                init_map = self._initial_handles()
                for pname in missing_defaults:
                    if pname in init_map:
                        merged[pname] = init_map[pname]
            return bind_stage_call(binding=self._name, spec=spec, kwargs=merged)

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
        if not isinstance(val, OpaqueHandle):
            val = to_jax_arrays(val)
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
        norm = _check_and_normalize_input_leaf(value)
        return self._store(norm if isinstance(norm, jax.Array) else jnp.asarray(norm))

    def fetch(self, handle_id: str) -> np.ndarray:
        if handle_id not in self._handles:
            raise KeyError(f"unknown handle {handle_id!r}")
        val = self._handles[handle_id]
        if isinstance(val, OpaqueHandle):
            raise ValueError(f"cannot host-fetch opaque handle {handle_id!r}")
        return to_host_numpy(val)

    def release(self, handle_ids: Sequence[str]) -> tuple[str, ...]:
        return tuple(hid for hid in handle_ids if self._handles.pop(hid, None) is not None)

    def run_dag(
        self,
        dag: DagIR,
        *,
        on_event: Callable[[LoopEvent], None] | None = None,
    ) -> BackendDagResult:
        res = execute_dag(
            dag,
            inputs=self._handles,
            bindings=self._bindings,
            fn_cache=self._fn_cache,
            stage_cache=self._stage_cache,
            max_saved_vjp_stages=self._max_saved_vjp_stages,
            on_event=on_event,
        )
        out_handles = {var: self._store(val) for var, val in res.outputs.items()}
        released = self.release(res.released)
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
    return isinstance(obj, (Handle, OpaqueHandle, jax.Array, np.ndarray, np.generic, jax.ShapeDtypeStruct))


def _bind_kwargs(
    fn: Callable[..., Any], args: tuple[Any, ...], kwargs: Mapping[str, Any]
) -> tuple[Any, tuple[Any, ...]]:
    """Lift dynamic Handle/array kwargs into positional traced args while keeping static config kwargs in closure."""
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


def _upload_tree(
    pytree: Any,
    backend: SessionBackend,
    *,
    record: Callable[[str], None],
    bind: Callable[[Handle], Handle] | None = None,
) -> Any:
    def upload(leaf: Any) -> Any:
        if isinstance(leaf, Handle):
            return leaf
        if _is_tensor_leaf(leaf) or isinstance(leaf, OpaqueHandle):
            h = backend.put(leaf)
            record(h.id)
            return h if bind is None else bind(h)
        return leaf

    return jax.tree.map(upload, pytree, is_leaf=lambda x: isinstance(x, (Handle, OpaqueHandle)) or _is_tensor_leaf(x))


class HandleScope:
    """Scoped handle lifetime tracker returned by :meth:`Session.scope`."""

    def __init__(self, session: "Session") -> None:
        self._session = session
        self._allocated: set[str] = set()
        self._kept: set[str] = set()
        self._token: Token[tuple[HandleScope, ...]] | None = None
        self._exited = False

    def keep[T](self, tree: T) -> T:
        """Mark all :class:`Handle` leaves in ``tree`` as kept beyond this scope and return ``tree``."""
        if self._exited:
            raise RuntimeError("HandleScope has already exited")
        self._session._check_handles_owned(tree)
        for leaf in jax.tree.leaves(tree, is_leaf=lambda x: isinstance(x, Handle)):
            if isinstance(leaf, Handle):
                self._kept.add(leaf.id)
        return tree

    def __enter__(self) -> Self:
        self._session._require_open()
        if self._exited:
            raise RuntimeError("HandleScope cannot be re-entered after exit")
        if self._token is not None:
            raise RuntimeError("HandleScope is already active")
        self._token = self._session._scopes_var.set((*self._session._scopes_var.get(), self))
        return self

    def __exit__(self, *exc: object) -> None:
        if self._token is not None:
            self._session._scopes_var.reset(self._token)
            self._token = None
        self._exited = True
        unkept = tuple(hid for hid in self._allocated if hid not in self._kept)
        kept_owned = self._allocated & self._kept
        self._allocated.clear()
        self._kept.clear()
        if unkept and not self._session._closed:
            self._session.release(*unkept)
        if parent_scopes := self._session._scopes_var.get():
            parent_scopes[-1]._allocated.update(kept_owned)


class Session:
    """User-facing DAG tracing & execution session with handle lifecycle and warm ``FnId`` caching."""

    def __init__(self, backend: SessionBackend) -> None:
        self._backend = backend
        self._owned_handles: set[str] = set()
        self._fn_ids_by_digest: dict[str, str] = {}
        self._proxies: dict[str, StageBinding] = {}
        self._scopes_var: ContextVar[tuple[HandleScope, ...]] = ContextVar(
            f"mufold_session_scopes_{id(self)}", default=()
        )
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

    def _bind_handle(self, handle: Handle) -> Handle:
        return replace(handle, _session_ref=self._self_ref)

    def _record_owned_id(self, hid: str) -> None:
        self._owned_handles.add(hid)
        if scopes := self._scopes_var.get():
            scopes[-1]._allocated.add(hid)

    def scope(self) -> HandleScope:
        """Create a handle scope that releases un-kept handles allocated inside it on exit."""
        self._require_open()
        return HandleScope(self)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> tuple[str, ...]:
        """Release all handles owned by this session."""
        self._closed = True
        if not self._owned_handles:
            return ()
        ids = tuple(self._owned_handles)
        self._owned_handles.clear()
        return self._backend.release(ids)

    def _resolve_binding(self, name: str | None) -> str:
        names = self._backend.binding_names()
        if name is None:
            if len(names) != 1:
                raise ValueError(f"binding name required when session has multiple bindings: {list(names)}")
            return names[0]
        if name not in names:
            raise KeyError(f"unknown binding {name!r}; available: {list(names)}")
        return name

    def binding(self, name: str | None = None) -> StageBinding:
        self._require_open()
        bname = self._resolve_binding(name)
        proxy = self._proxies.get(bname)
        if proxy is None:
            sess_ref = self._self_ref

            def _get_init() -> dict[str, Handle]:
                sess = sess_ref()
                if sess is None or sess._closed:
                    raise RuntimeError(f"Session for binding {bname!r} is closed or no longer alive")
                return sess.initial_handles(bname)

            proxy = StageBinding(
                bname,
                self._backend.stage_specs(bname),
                self._backend.metadata(bname),
                _initial_handles=_get_init,
            )
            self._proxies[bname] = proxy
        return proxy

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
        handles = {k: self._bind_handle(h) for k, h in raw.items()}
        self._owned_handles.update(h.id for h in handles.values())
        return handles

    def metadata(self, binding: str | None = None) -> dict[str, Any]:
        return self._backend.metadata(self._resolve_binding(binding))

    def put(self, pytree: Any) -> Any:
        self._require_open()
        self._check_handles_owned(pytree)
        return _upload_tree(pytree, self._backend, record=self._record_owned_id, bind=self._bind_handle)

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
            prepared_args = tuple(_upload_tree(a, self._backend, record=temp_ids.append) for a in all_args)
            all_release = (*user_release, *temp_ids)

            traced: TracedDag | None = None
            res: BackendDagResult | None = None
            try:
                for attempt in range(2):
                    with _tracing_session(self._self_ref):
                        traced = trace_dag(
                            target,
                            prepared_args,
                            fetch=fetch,
                            release=all_release,
                            known_fn_ids=self._fn_ids_by_digest,
                        )
                    try:
                        res = self._backend.run_dag(traced.dag_ir, on_event=on_event)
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

            self._owned_handles.difference_update(res.released)
            if fetch:
                return traced.out_treedef.unflatten([res.fetched[v] for v in traced.out_vars])
            bound_outputs = {v: self._bind_handle(h) for v, h in res.outputs.items()}
            for h in bound_outputs.values():
                self._record_owned_id(h.id)
            return traced.out_treedef.unflatten([bound_outputs[v] for v in traced.out_vars])

        return runner

    @overload
    def fn(self, fn: Callable[..., Any]) -> Callable[..., Any]: ...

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

        def decorator(target: Callable[..., Any]) -> Callable[..., Any]:
            return self.run(target, fetch=fetch, release=release, on_event=on_event)

        return decorator
