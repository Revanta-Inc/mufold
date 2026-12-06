import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "DDP_PREFIX",
    "MAX_SHARD_BYTES",
    "plan_shards",
    "read_torch_checkpoint",
    "repack_safetensors",
    "sha256",
    "to_numpy_state_dict",
    "write_safetensors",
]

DDP_PREFIX = "module."
# Comfortably under Cloudflare R2 CDN's 512 MiB (536,870,912 B) cacheable object limit.
MAX_SHARD_BYTES = 450 << 20
_INDEX_SUFFIX = ".safetensors.index.json"
_SINGLE_SUFFIX = ".safetensors"


def sha256(path: Path, *, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def to_numpy_state_dict(
    state_dict: Mapping[str, Any],
    *,
    strip_prefix: str = DDP_PREFIX,
    preserve_dtype: bool = False,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for key, value in state_dict.items():
        name = key.removeprefix(strip_prefix)
        if hasattr(value, "detach"):
            array = value.detach().cpu()
            if preserve_dtype and str(array.dtype) == "torch.bfloat16":
                import ml_dtypes
                import torch  # ty: ignore[import-not-found]  (the optional 'convert' extra)

                array = array.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
            elif preserve_dtype:
                array = array.numpy()
            else:
                array = (array.float() if array.is_floating_point() else array).numpy()
        else:
            array = np.asarray(value)
        out[name] = np.ascontiguousarray(array)
    return out


def read_torch_checkpoint(
    source: Path,
    select: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    *,
    expected_sha256: str | None = None,
    strip_prefix: str = DDP_PREFIX,
    preserve_dtype: bool = False,
) -> dict[str, np.ndarray]:
    # Deliberately a local import: this keeps torch off every import path.
    import torch  # ty: ignore[import-not-found]  (the optional 'convert' extra)

    if expected_sha256 is not None:
        actual = sha256(source)
        if actual != expected_sha256:
            raise ValueError(f"{source} sha256 is {actual}, expected {expected_sha256}")
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    return to_numpy_state_dict(select(checkpoint), strip_prefix=strip_prefix, preserve_dtype=preserve_dtype)


def _safetensors_stem(destination: Path) -> tuple[str, bool]:
    """Return ``(stem, force_index)`` for a ``.safetensors`` or ``.safetensors.index.json`` path."""
    name = destination.name
    if name.endswith(_INDEX_SUFFIX):
        return name.removesuffix(_INDEX_SUFFIX), True
    if name.endswith(_SINGLE_SUFFIX):
        return name.removesuffix(_SINGLE_SUFFIX), False
    raise ValueError(f"{destination}: expected {_SINGLE_SUFFIX} or {_INDEX_SUFFIX}")


def _base_header_bytes(metadata: Mapping[str, str]) -> int:
    # 8-byte length prefix + JSON object + up to 7 bytes of 8-byte alignment padding.
    if not metadata:
        return 8 + 2 + 8
    meta_json = json.dumps({"__metadata__": dict(metadata)}, separators=(",", ":")).encode("utf-8")
    return 8 + len(meta_json) + 8


def _entry_header_bytes(key: str, shape: Sequence[int], max_offset: int) -> int:
    # Upper bound for one JSON entry (including the separating comma and longest dtype code).
    entry = json.dumps(
        {key: {"dtype": "F8_E4M3", "shape": [int(d) for d in shape], "data_offsets": [max_offset, max_offset]}},
        separators=(",", ":"),
    ).encode("utf-8")
    return len(entry) + 1


def plan_shards(
    specs: Sequence[tuple[str, Sequence[int], int]],
    max_shard_bytes: int,
    metadata: Mapping[str, str] | None = None,
) -> list[list[str]]:
    """Pack `(key, shape, nbytes)` items in order into shards each strictly <= `max_shard_bytes`."""
    if max_shard_bytes <= 0:
        raise ValueError(f"max_shard_bytes must be positive, got {max_shard_bytes}")
    base = _base_header_bytes(metadata or {})
    if not specs:
        return [[]]
    shards: list[list[str]] = [[]]
    used = base
    for key, shape, nbytes in specs:
        cost = _entry_header_bytes(key, shape, max_shard_bytes) + nbytes
        if base + cost > max_shard_bytes:
            raise ValueError(f"{key!r} ({nbytes} bytes) exceeds max_shard_bytes={max_shard_bytes}")
        if shards[-1] and used + cost > max_shard_bytes:
            shards.append([])
            used = base
        shards[-1].append(key)
        used += cost
    return shards


def _clean_stale_shards(directory: Path, stem: str, keep: set[str]) -> None:
    for old in directory.glob(f"{stem}-*-of-*.safetensors"):
        if old.name not in keep:
            old.unlink()


def _write_index(
    directory: Path,
    stem: str,
    weight_map: dict[str, str],
    total_size: int,
    metadata: Mapping[str, str],
) -> Path:
    index_path = directory / f"{stem}{_INDEX_SUFFIX}"
    index_meta: dict[str, Any] = {**metadata, "total_size": total_size}
    payload = {"metadata": index_meta, "weight_map": weight_map}
    partial = index_path.with_suffix(".json.partial")
    partial.write_text(json.dumps(payload, indent=2) + "\n")
    partial.replace(index_path)
    return index_path


def _contiguous(array: np.ndarray) -> np.ndarray:
    """Return a C-contiguous array without promoting 0-D scalars to 1-D."""
    return array if array.ndim == 0 or array.flags.c_contiguous else np.ascontiguousarray(array)


def write_safetensors(
    tensors: Mapping[str, np.ndarray],
    destination: Path,
    metadata: Mapping[str, str] | None = None,
    *,
    max_shard_bytes: int = MAX_SHARD_BYTES,
) -> Path:
    from safetensors.numpy import save_file

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stem, force_index = _safetensors_stem(destination)
    meta = {str(k): str(v) for k, v in (metadata or {}).items()}
    arrays = {k: _contiguous(v) for k, v in tensors.items()}

    specs = [(k, v.shape, v.nbytes) for k, v in arrays.items()]
    shards = plan_shards(specs, max_shard_bytes, meta)

    if len(shards) == 1 and not force_index:
        out = destination.with_name(f"{stem}{_SINGLE_SUFFIX}")
        save_file(arrays, str(out), metadata=meta or None)
        if out.stat().st_size > max_shard_bytes:
            raise ValueError(f"{out.name} is {out.stat().st_size} bytes, exceeding max_shard_bytes={max_shard_bytes}")
        return out

    shard_names = [f"{stem}-{i + 1:05d}-of-{len(shards):05d}{_SINGLE_SUFFIX}" for i in range(len(shards))]
    weight_map: dict[str, str] = {}
    for shard_name, keys in zip(shard_names, shards, strict=True):
        shard_path = destination.parent / shard_name
        save_file({k: arrays[k] for k in keys}, str(shard_path), metadata=meta or None)
        if shard_path.stat().st_size > max_shard_bytes:
            raise ValueError(
                f"{shard_path.name} is {shard_path.stat().st_size} bytes, exceeding max_shard_bytes={max_shard_bytes}"
            )
        for k in keys:
            weight_map[k] = shard_name
    _clean_stale_shards(destination.parent, stem, set(shard_names))
    total_size = sum(v.nbytes for v in arrays.values())
    return _write_index(destination.parent, stem, weight_map, total_size, meta)


def _verify_shard_file(shard_path: Path, expected: Mapping[str, np.ndarray]) -> None:
    from safetensors import safe_open

    with safe_open(str(shard_path), framework="numpy") as handle:
        got_keys = set(handle.keys())
        if got_keys != set(expected):
            raise ValueError(f"{shard_path.name}: key mismatch after write")
        for key, want in expected.items():
            got = handle.get_tensor(key)
            if got.shape != want.shape or got.dtype != want.dtype:
                raise ValueError(f"{shard_path.name}:{key}: {got.dtype}{got.shape} != {want.dtype}{want.shape}")
            if not np.array_equal(
                _contiguous(got).reshape(-1).view(np.uint8),
                _contiguous(want).reshape(-1).view(np.uint8),
            ):
                raise ValueError(f"{shard_path.name}:{key}: tensor bytes differ after write")


def repack_safetensors(
    source: str | Path,
    destination: Path,
    *,
    max_shard_bytes: int = MAX_SHARD_BYTES,
    verify: bool = True,
    on_shard: Callable[[Path], None] | None = None,
) -> Path:
    """Losslessly repack any local or remote safetensors checkpoint into shards <= `max_shard_bytes`."""
    import tensorferry as tf
    from safetensors.numpy import save_file

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stem, force_index = _safetensors_stem(destination)

    idx = tf.index(source)
    meta: dict[str, str] = {}
    for file_meta in idx.metadata.values():
        for k, v in file_meta.items():
            meta.setdefault(str(k), str(v))

    specs = [(k, t.shape, t.nbytes) for k, t in idx.items()]
    shards = plan_shards(specs, max_shard_bytes, meta)

    if len(shards) == 1 and not force_index:
        arrays = {k: _contiguous(v) for k, v in tf.load_arrays(source, names=shards[0], cache=False).result().items()}
        out = destination.with_name(f"{stem}{_SINGLE_SUFFIX}")
        save_file(arrays, str(out), metadata=meta or None)
        if out.stat().st_size > max_shard_bytes:
            raise ValueError(f"{out.name} is {out.stat().st_size} bytes, exceeding max_shard_bytes={max_shard_bytes}")
        if verify:
            _verify_shard_file(out, arrays)
        if on_shard is not None:
            on_shard(out)
        return out

    shard_names = [f"{stem}-{i + 1:05d}-of-{len(shards):05d}{_SINGLE_SUFFIX}" for i in range(len(shards))]
    weight_map: dict[str, str] = {}
    for shard_name, keys in zip(shard_names, shards, strict=True):
        arrays = {k: _contiguous(v) for k, v in tf.load_arrays(source, names=keys, cache=False).result().items()}
        shard_path = destination.parent / shard_name
        save_file(arrays, str(shard_path), metadata=meta or None)
        if shard_path.stat().st_size > max_shard_bytes:
            raise ValueError(
                f"{shard_path.name} is {shard_path.stat().st_size} bytes, exceeding max_shard_bytes={max_shard_bytes}"
            )
        if verify:
            _verify_shard_file(shard_path, arrays)
        for k in keys:
            weight_map[k] = shard_name
        del arrays
        if on_shard is not None:
            on_shard(shard_path)

    _clean_stale_shards(destination.parent, stem, set(shard_names))
    return _write_index(destination.parent, stem, weight_map, idx.nbytes, meta)
