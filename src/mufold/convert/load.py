from collections.abc import Callable, Iterator, Sequence
from typing import Any

import equinox as eqx
import jax
import numpy as np
import tensorferry.jax as tfj
from highpairformer import jax as hpf_jax
from jax.tree_util import GetAttrKey, SequenceKey
from jaxtyping import PyTree
from tensorferry import CheckpointMismatchError, Pending, Source
from tensorferry.cache import CacheLike
from tensorferry.jax import state_dict_key
from tensorferry.plan import Ignore

from mufold.nn.kernels import is_stage_array, mlx_available

__all__ = [
    "CheckpointMismatchError",
    "KeyFn",
    "cast_projections",
    "check_weight_precision",
    "default_backend",
    "has_bf16_weights",
    "is_parameter",
    "load_prepare",
    "load_weights",
    "load_weights_async",
    "prepare_model",
    "projection_dtype",
    "stacked_keys",
    "state_dict_key",
    "to_numpy",
    "tree_keys",
]


def is_parameter(leaf: Any) -> bool:
    return eqx.is_inexact_array(leaf) or isinstance(leaf, jax.ShapeDtypeStruct) or is_stage_array(leaf)


def default_backend() -> Any | None:
    """Return ``MlxBackend()`` when MLX is active so weights load directly without a host copy."""
    if not mlx_available():
        return None
    from tensorferry.mlx import MlxBackend

    return MlxBackend()


def to_numpy(value: Any) -> np.ndarray:
    """Convert a JAX, MLX (including bfloat16), CUDA RT, or NumPy array leaf to a host NumPy array."""
    if hpf_jax.is_mlx_array(value):
        import ml_dtypes
        import mlx.core as mx

        if value.dtype == mx.bfloat16:
            return np.asarray(value.view(mx.uint16)).view(ml_dtypes.bfloat16)
    is_cuda = getattr(hpf_jax, "is_cuda_array", None)
    if is_cuda is not None and is_cuda(value):
        return value.to_numpy()
    return np.asarray(value)


type KeyFn = Callable[[tuple[Any, ...]], str]


def stacked_keys(tree: PyTree, *, prefix: str = "") -> Callable[[tuple[Any, ...], Any], Any]:
    from tensorferry import Concat, Part, Spec, Stack

    from mufold.nn.scan import Grouped, Stacked
    from mufold.nn.transition import PackedTransition

    stacks: dict[tuple[Any, ...], Spec] = {}
    flat = jax.tree_util.tree_flatten_with_path(
        tree, is_leaf=lambda x: isinstance(x, (Grouped, Stacked, PackedTransition))
    )[0]
    nodes = []
    for path, node in flat:
        if isinstance(node, Grouped):
            nodes.extend(
                ((*path, GetAttrKey("groups"), SequenceKey(i)), group, path) for i, group in enumerate(node.groups)
            )
        else:
            nodes.append((path, node, path))
    for path, node, source_path in nodes:
        if isinstance(node, PackedTransition):
            head = f"{state_dict_key(path)}." if path else ""
            stacks[(*path, GetAttrKey("fc12_weight"))] = Concat(
                [f"{prefix}{head}fc1.weight", f"{prefix}{head}fc2.weight"]
            )
            continue
        if not isinstance(node, Stacked):
            continue
        head = f"{state_dict_key(source_path)}." if source_path else ""
        indices = node.checkpoint_indices
        packed = {
            (*sub, GetAttrKey("fc12_weight"))
            for sub, module in jax.tree_util.tree_flatten_with_path(
                node.params, is_leaf=lambda x: isinstance(x, PackedTransition)
            )[0]
            if isinstance(module, PackedTransition)
        }
        for sub, leaf in jax.tree_util.tree_flatten_with_path(node.params)[0]:
            tail = state_dict_key(sub)
            target = (*path, GetAttrKey("params"), *sub)
            if tuple(sub) in packed:
                parent = state_dict_key(sub[:-1])
                parent = f"{parent}." if parent else ""
                hidden = leaf.shape[-2] // 2
                stacks[target] = [
                    Part(
                        f"{prefix}{head}{source_index}.{parent}fc{projection + 1}.weight",
                        (i, slice(projection * hidden, (projection + 1) * hidden)),
                    )
                    for i, source_index in enumerate(indices if indices is not None else range(leaf.shape[0]))
                    for projection in range(2)
                ]
            else:
                keys = [f"{prefix}{head}{i}.{tail}" for i in (indices if indices is not None else range(leaf.shape[0]))]
                stacks[target] = Stack(keys)

    def keys(path: tuple[Any, ...], _: Any) -> Any:
        return stacks.get(tuple(path)) or f"{prefix}{state_dict_key(path)}"

    return keys


def tree_keys(tree: PyTree, *, key_fn: KeyFn = state_dict_key) -> Iterator[tuple[str, jax.Array]]:
    """Yield `(checkpoint key, leaf)` for every array leaf in `tree`."""
    params = eqx.filter(tree, is_parameter)
    for path, leaf in jax.tree_util.tree_leaves_with_path(params):
        yield key_fn(path), leaf


def cast_projections[T](tree: T, dtype: Any, *, skip: Callable[[Any], bool] | None = None) -> T:
    """Cast projection weights (`Linear` with `precision is None` and `PackedTransition`) to `dtype`.

    Recurses through `Stacked` views while leaving `LayerNorm`, `Embedding`, `FourierEmbedding(fp32_phase=True)`,
    explicit-precision `Linear`, modules declaring `fp32_weights = True` or `_fp32_subtrees()`, and any subtree
    matched by `skip` untouched. `_fp32_subtrees()` skips by object identity, so it must return direct/unstacked
    descendants or be declared on the stacked block class itself (since `Stacked.transform` recreates combined
    block instances). Used in load-time `prepare` so TensorFerry casts and caches converted arrays once instead
    of emitting runtime `fp32 -> bf16` fusions in XLA.
    """
    if dtype is None:
        return tree
    import jax.numpy as jnp

    from mufold.nn.conditioning import FourierEmbedding
    from mufold.nn.linear import Linear
    from mufold.nn.scan import Stacked
    from mufold.nn.transition import PackedTransition

    target = jnp.dtype(dtype)

    def _cast_leaf(x: Any) -> Any:
        if x is None:
            return None
        if isinstance(x, jax.ShapeDtypeStruct):
            if x.dtype != target and jnp.issubdtype(x.dtype, jnp.floating):
                return jax.ShapeDtypeStruct(x.shape, target, sharding=x.sharding)
            return x
        if hpf_jax.is_mlx_array(x):
            import mlx.core as mx

            mx_target = mx.bfloat16 if target == jnp.dtype(jnp.bfloat16) else mx.float32
            if x.dtype != mx_target and mx.issubdtype(x.dtype, mx.floating):
                return x.astype(mx_target)
            return x
        if eqx.is_inexact_array(x) and x.dtype != target:
            return x.astype(target)
        return x

    def _apply(sub: Any, skip_ids: frozenset[int]) -> Any:
        def _is_skipped(node: Any) -> bool:
            return (
                id(node) in skip_ids or bool(getattr(node, "fp32_weights", False)) or (skip is not None and skip(node))
            )

        def _is_leaf(node: Any) -> bool:
            return (
                _is_skipped(node)
                or hasattr(node, "_fp32_subtrees")
                or isinstance(node, (FourierEmbedding, Linear, PackedTransition, Stacked))
            )

        def _walk(node: Any) -> Any:
            if _is_skipped(node):
                return node
            if hasattr(node, "_fp32_subtrees"):
                sub_skip = frozenset(id(s) for s in node._fp32_subtrees() if s is not None)
                next_skip = skip_ids | sub_skip
                children, treedef = jax.tree_util.tree_flatten(node, is_leaf=lambda x: x is not node)
                return jax.tree_util.tree_unflatten(
                    treedef,
                    [c if id(c) in next_skip else _apply(c, next_skip) for c in children],
                )
            if isinstance(node, FourierEmbedding):
                return node if node.fp32_phase else eqx.tree_at(lambda m: m.proj, node, _walk(node.proj))
            if isinstance(node, Linear):
                if node.precision is not None:
                    return node
                return eqx.tree_at(
                    lambda m: (m.weight, m.bias),
                    node,
                    (_cast_leaf(node.weight), _cast_leaf(node.bias)),
                    is_leaf=lambda x: x is None,
                )
            if isinstance(node, PackedTransition):
                return eqx.tree_at(
                    lambda m: (m.fc12_weight, m.fc3),
                    node,
                    (_cast_leaf(node.fc12_weight), _walk(node.fc3)),
                )
            if isinstance(node, Stacked):
                return node.transform(lambda combined: _apply(combined, skip_ids))
            return node

        return jax.tree.map(_walk, sub, is_leaf=_is_leaf)

    return _apply(tree, frozenset())


def projection_dtype(precision: Any, *, default: Any = None) -> Any:
    """Load-time projection weight dtype for `precision` (`bfloat16` for `'bf16'`, else `None`)."""
    import jax.numpy as jnp

    from mufold.nn.precision import resolve_precision

    return jnp.bfloat16 if resolve_precision(precision, default=default) == "bf16" else None


def has_bf16_weights(tree: Any) -> bool:
    """True when `tree` holds any `bfloat16` parameter leaf (e.g. from load-time `bf16` casting)."""
    return any(str(leaf.dtype).endswith("bfloat16") for leaf in jax.tree.leaves(eqx.filter(tree, is_parameter)))


def check_weight_precision(tree: Any, precision: Any) -> None:
    """Reject running `fp32` against a model whose projection weights were pre-cast to `bf16`."""
    if precision == "fp32" and has_bf16_weights(tree):
        raise ValueError(
            f"model weights were loaded in bfloat16; pass precision={precision!r} to load_model() to run in {precision}"
        )


def prepare_model[T](
    model: T,
    block_lists: Callable[[T], Sequence[Any]] | None = None,
    *,
    pack: bool = False,
    dtype: Any = None,
    skip: Callable[[Any], bool] | None = None,
) -> T:
    """Pre-stack scanned block lists, optionally pack SwiGLU transitions, and cast autocast projections."""
    from mufold.nn.scan import prestack
    from mufold.nn.transition import pack_transitions

    if block_lists is not None:
        model = prestack(model, block_lists)
    if pack:
        model = pack_transitions(model)
    return cast_projections(model, dtype, skip=skip)


def load_prepare[T](
    prepare_fn: Callable[..., T],
    *,
    stacked: bool = True,
    precision: Any = None,
    default: Any = None,
    skip: Callable[[Any], bool] | None = None,
    cast: bool = True,
) -> Callable[[T], T] | None:
    """Build the `prepare` callback for `load_weights_async` from `stacked` and `precision`."""
    from functools import partial

    weight_dtype = projection_dtype(precision, default=default) if cast else None
    if stacked:
        return (
            partial(prepare_fn, dtype=weight_dtype, skip=skip)
            if skip is not None
            else partial(prepare_fn, dtype=weight_dtype)
        )
    if weight_dtype is not None:
        return partial(cast_projections, dtype=weight_dtype, skip=skip)
    return None


def load_weights(model: PyTree, source: Source | Sequence[Source], **options: Any) -> PyTree:
    return load_weights_async(model, source, **options).result()


def load_weights_async(
    model: PyTree,
    source: Source | Sequence[Source],
    *,
    prefix: str = "",
    strict: bool = True,
    dtype: Any = None,
    as_numpy: bool = False,
    key_fn: KeyFn | None = None,
    prepare: Callable[[PyTree], PyTree] | None = None,
    ignore: Ignore = (),
    cache: CacheLike = None,
) -> Pending[PyTree]:
    """Fill a tree through TensorFerry, returning its shapes before the arrays arrive."""
    if prepare is not None:
        if key_fn is not None:
            raise ValueError("prepare and key_fn cannot be combined")
        model = eqx.filter_eval_shape(prepare, model)
        keys = stacked_keys(model, prefix=prefix)
        prefix = ""
    else:
        keys = None if key_fn is None else lambda path, _: key_fn(tuple(path))
    return tfj.load(
        model,
        source,
        keys=keys,
        prefix=prefix,
        strict=strict,
        ignore=ignore,
        dtype=dtype,
        device="host" if as_numpy else None,
        is_slot=is_parameter,
        backend=None if as_numpy else default_backend(),
        cache=cache,
    )
