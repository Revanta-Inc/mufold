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

from mufold.nn.kernels import mlx_available

__all__ = [
    "CheckpointMismatchError",
    "KeyFn",
    "default_backend",
    "is_parameter",
    "load_weights",
    "load_weights_async",
    "stacked_keys",
    "state_dict_key",
    "to_numpy",
    "tree_keys",
]


def is_parameter(leaf: Any) -> bool:
    return eqx.is_inexact_array(leaf) or isinstance(leaf, jax.ShapeDtypeStruct) or hpf_jax.is_mlx_array(leaf)


def default_backend(*, as_numpy: bool = False) -> Any | None:
    """Return ``tensorferry.mlx.MlxBackend()`` when MLX is active so weights load directly without a JAX copy."""
    if as_numpy or not mlx_available():
        return None
    try:
        from tensorferry.mlx import MlxBackend
    except ImportError:
        return None
    return MlxBackend()


def to_numpy(value: Any) -> np.ndarray:
    """Convert a JAX, MLX (including bfloat16), or NumPy array leaf to a host NumPy array."""
    if hpf_jax.is_mlx_array(value):
        import ml_dtypes
        import mlx.core as mx

        if value.dtype == mx.bfloat16:
            return np.asarray(value.view(mx.uint16)).view(ml_dtypes.bfloat16).reshape(tuple(value.shape))
    return np.asarray(value)


type KeyFn = Callable[[tuple[Any, ...]], str]


def stacked_keys(tree: PyTree) -> Callable[[tuple[Any, ...], Any], Any]:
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
            stacks[(*path, GetAttrKey("fc12_weight"))] = Concat([f"{head}fc1.weight", f"{head}fc2.weight"])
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
                        f"{head}{source_index}.{parent}fc{projection + 1}.weight",
                        (i, slice(projection * hidden, (projection + 1) * hidden)),
                    )
                    for i, source_index in enumerate(indices if indices is not None else range(leaf.shape[0]))
                    for projection in range(2)
                ]
            else:
                keys = [f"{head}{i}.{tail}" for i in (indices if indices is not None else range(leaf.shape[0]))]
                stacks[target] = Stack(keys)

    def keys(path: tuple[Any, ...], _: Any) -> Any:
        return stacks.get(tuple(path)) or state_dict_key(path)

    return keys


def tree_keys(tree: PyTree, *, key_fn: KeyFn = state_dict_key) -> Iterator[tuple[str, jax.Array]]:
    """Yield `(checkpoint key, leaf)` for every array leaf in `tree`."""
    params = eqx.filter(tree, is_parameter)
    for path, leaf in jax.tree_util.tree_leaves_with_path(params):
        yield key_fn(path), leaf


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
        keys = stacked_keys(model)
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
        backend=default_backend(as_numpy=as_numpy),
        cache=cache,
    )
