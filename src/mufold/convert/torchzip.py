"""Read tensor storage from torch ZIP checkpoints without importing PyTorch."""

import builtins
import collections
import pickle
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mufold.convert.dump import _contiguous

__all__ = ["TensorRef", "read_torch_zip"]

_STORAGE_DTYPES = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}


@dataclass(frozen=True)
class TensorRef:
    storage_key: str
    dtype: Any
    offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]


class _Stub:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args, self.kwargs = args, kwargs

    def __setstate__(self, state: Any) -> None:
        self.state = state


def _rebuild_tensor(storage: tuple, offset: int, shape: tuple, stride: tuple, *_: Any) -> TensorRef:
    dtype, key = storage
    return TensorRef(key, dtype, offset, tuple(shape), tuple(stride))


def _rebuild_parameter(data: TensorRef, *_: Any) -> TensorRef:
    return data


class _Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor
        if module == "torch._utils" and name == "_rebuild_parameter":
            return _rebuild_parameter
        if module == "torch" and name in _STORAGE_DTYPES:
            return _STORAGE_DTYPES[name]
        if module == "collections" and name in ("OrderedDict", "defaultdict"):
            return getattr(collections, name)
        if module == "builtins" and name in ("dict", "list", "tuple", "set", "int", "float"):
            return getattr(builtins, name)
        return type(name, (_Stub,), {"__module__": module})

    def persistent_load(self, pid: tuple) -> tuple:
        kind, storage_type, key, _location, _numel = pid
        if kind != "storage":
            raise pickle.UnpicklingError(f"unsupported persistent id {kind!r}")
        if isinstance(storage_type, str) or storage_type not in _STORAGE_DTYPES.values():
            raise pickle.UnpicklingError(f"unsupported storage type {storage_type!r}")
        return storage_type, key


def read_torch_zip(
    source: Path | str, select: Callable[[Mapping[str, Any]], Mapping[str, Any]]
) -> dict[str, np.ndarray]:
    with zipfile.ZipFile(source) as archive:
        (pkl,) = [n for n in archive.namelist() if n.endswith("/data.pkl")]
        root = pkl.removesuffix("/data.pkl")
        with archive.open(pkl) as handle:
            checkpoint = _Unpickler(handle).load()
        storages: dict[str, np.ndarray] = {}
        out: dict[str, np.ndarray] = {}
        for name, ref in select(checkpoint).items():
            if not isinstance(ref, TensorRef):
                raise TypeError(f"{name} is not a tensor: {type(ref).__name__}")
            if ref.storage_key not in storages:
                raw = archive.read(f"{root}/data/{ref.storage_key}")
                storages[ref.storage_key] = np.frombuffer(raw, dtype=ref.dtype)
            flat = storages[ref.storage_key]
            itemsize = flat.itemsize
            view = np.lib.stride_tricks.as_strided(
                flat[ref.offset :],
                shape=ref.shape,
                strides=tuple(s * itemsize for s in ref.stride),
                writeable=False,
            )
            out[name] = _contiguous(view)
    return out
