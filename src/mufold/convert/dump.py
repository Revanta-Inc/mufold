import argparse
import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

__all__ = [
    "DDP_PREFIX",
    "MAX_SHARD_BYTES",
    "checkpoint_cli_parser",
    "convert_torch_to_safetensors",
    "plan_shards",
    "read_torch_checkpoint",
    "repack_safetensors",
    "run_checkpoint_cli",
    "sha256",
    "to_numpy_state_dict",
    "verify_sha256",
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


def verify_sha256(path: Path | str, expected: str | None = None) -> str:
    """Compute SHA-256 of `path`, raising `ValueError` if `expected` is given and mismatches."""
    path = Path(path)
    digest = sha256(path)
    if expected is not None and digest != expected:
        raise ValueError(f"{path} sha256 is {digest}, expected {expected}")
    return digest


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
            if not preserve_dtype and np.issubdtype(array.dtype, np.floating):
                array = array.astype(np.float32, copy=False)
        out[name] = _contiguous(array)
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
        verify_sha256(source, expected_sha256)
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
    shard = re.compile(re.escape(stem) + r"-\d{5}-of-\d{5}\.safetensors")
    for old in directory.iterdir():
        if shard.fullmatch(old.name) and old.name not in keep:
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


def _write_sharded(
    destination: Path,
    specs: Sequence[tuple[str, Sequence[int], int]],
    load_shard: Callable[[Sequence[str]], dict[str, np.ndarray]],
    total_size: int,
    metadata: Mapping[str, str],
    *,
    max_shard_bytes: int = MAX_SHARD_BYTES,
    verify: bool = False,
    on_shard: Callable[[Path], None] | None = None,
) -> Path:
    from safetensors.numpy import save_file

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stem, force_index = _safetensors_stem(destination)
    meta = {str(k): str(v) for k, v in metadata.items()}
    shards = plan_shards(specs, max_shard_bytes, meta)

    def write_one(path: Path, keys: Sequence[str]) -> None:
        arrays = load_shard(keys)
        save_file(arrays, str(path), metadata=meta or None)
        if path.stat().st_size > max_shard_bytes:
            raise ValueError(f"{path.name} is {path.stat().st_size} bytes, exceeding max_shard_bytes={max_shard_bytes}")
        if verify:
            _verify_shard_file(path, arrays)
        del arrays
        if on_shard is not None:
            on_shard(path)

    if len(shards) == 1 and not force_index:
        out = destination.with_name(f"{stem}{_SINGLE_SUFFIX}")
        write_one(out, shards[0])
        return out

    shard_names = [f"{stem}-{i + 1:05d}-of-{len(shards):05d}{_SINGLE_SUFFIX}" for i in range(len(shards))]
    weight_map: dict[str, str] = {}
    for shard_name, keys in zip(shard_names, shards, strict=True):
        write_one(destination.parent / shard_name, keys)
        for k in keys:
            weight_map[k] = shard_name
    _clean_stale_shards(destination.parent, stem, set(shard_names))
    return _write_index(destination.parent, stem, weight_map, total_size, meta)


def write_safetensors(
    tensors: Mapping[str, np.ndarray],
    destination: Path,
    metadata: Mapping[str, str] | None = None,
    *,
    max_shard_bytes: int = MAX_SHARD_BYTES,
) -> Path:
    arrays = {k: _contiguous(v) for k, v in tensors.items()}
    specs = [(k, v.shape, v.nbytes) for k, v in arrays.items()]
    return _write_sharded(
        destination,
        specs,
        lambda keys: {k: arrays[k] for k in keys},
        sum(v.nbytes for v in arrays.values()),
        metadata or {},
        max_shard_bytes=max_shard_bytes,
    )


def repack_safetensors(
    source: str | Path,
    destination: Path,
    *,
    dtypes: Mapping[str, Any] | None = None,
    metadata: Mapping[str, str] | None = None,
    max_shard_bytes: int = MAX_SHARD_BYTES,
    verify: bool = True,
    on_shard: Callable[[Path], None] | None = None,
) -> Path:
    """Repack any local or remote safetensors checkpoint into shards <= `max_shard_bytes`, optionally casting keys."""
    import tensorferry as tf

    idx = tf.index(source)
    meta: dict[str, str] = {}
    for file_meta in idx.metadata.values():
        for k, v in file_meta.items():
            meta.setdefault(str(k), str(v))
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})
    target_dtypes = {k: np.dtype(v) for k, v in dtypes.items()} if dtypes else {}
    if unknown := sorted(set(target_dtypes) - set(idx)):
        raise KeyError(f"dtypes specifies unknown tensor key(s): {unknown[:5]}")
    specs = [
        (k, t.shape, math.prod(t.shape) * target_dtypes[k].itemsize if k in target_dtypes else t.nbytes)
        for k, t in idx.items()
    ]

    def load_shard(keys: Sequence[str]) -> dict[str, np.ndarray]:
        raw = tf.load_arrays(source, names=keys, cache=False).result()
        return {
            k: _contiguous(v.astype(target_dtypes[k], copy=False) if k in target_dtypes else v) for k, v in raw.items()
        }

    return _write_sharded(
        destination,
        specs,
        load_shard,
        sum(nbytes for _, _, nbytes in specs),
        meta,
        max_shard_bytes=max_shard_bytes,
        verify=verify,
        on_shard=on_shard,
    )


def convert_torch_to_safetensors(
    source: str | Path,
    destination: str | Path,
    select: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    *,
    reader: Literal["torchzip", "torch"] = "torchzip",
    expected_sha256: str | None = None,
    strip_prefix: str = DDP_PREFIX,
    preserve_dtype: bool = False,
    format_name: str | None = None,
    metadata: Mapping[str, str] | Callable[[dict[str, np.ndarray], str], Mapping[str, str]] | None = None,
    transform: Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]] | None = None,
    max_shard_bytes: int = MAX_SHARD_BYTES,
) -> dict[str, np.ndarray]:
    """Verify `source`, read a Torch checkpoint, optionally transform tensors, and write safetensors."""
    source, destination = Path(source), Path(destination)
    digest = verify_sha256(source, expected_sha256)
    if reader == "torchzip":
        from mufold.convert.torchzip import read_torch_zip

        raw = read_torch_zip(source, select)
        tensors = to_numpy_state_dict(raw, strip_prefix=strip_prefix, preserve_dtype=preserve_dtype)
    elif reader == "torch":
        tensors = read_torch_checkpoint(source, select, strip_prefix=strip_prefix, preserve_dtype=preserve_dtype)
    else:
        raise ValueError(f"unsupported checkpoint reader: {reader!r}")
    if transform is not None:
        tensors = transform(tensors)
    meta: dict[str, str] = {}
    if format_name is not None:
        meta = {
            "format": format_name,
            "source_name": source.name,
            "source_sha256": digest,
            "n_parameters": str(sum(a.size for a in tensors.values())),
        }
    if metadata is not None:
        extra = metadata if isinstance(metadata, Mapping) else metadata(tensors, digest)
        meta = {**meta, **extra}
    write_safetensors(tensors, destination, meta, max_shard_bytes=max_shard_bytes)
    return tensors


def checkpoint_cli_parser(
    description: str | None,
    *,
    default_sha256: str | None = None,
    include_sha256: bool = True,
    source_help: str | None = None,
    destination_help: str | None = None,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help=source_help)
    parser.add_argument("destination", type=Path, help=destination_help)
    if include_sha256:
        sha_help = "expected digest of the source ('' to skip)" if default_sha256 else "expected digest of the source"
        parser.add_argument("--sha256", default=default_sha256, help=sha_help)
    parser.add_argument(
        "--max-shard-bytes",
        type=int,
        default=MAX_SHARD_BYTES,
        help="maximum bytes per shard (default 450 MiB)",
    )
    return parser


def run_checkpoint_cli(
    convert: Callable[..., dict[str, int]],
    description: str | None,
    *,
    default_sha256: str | None = None,
) -> None:
    args = checkpoint_cli_parser(description, default_sha256=default_sha256).parse_args()
    sizes = convert(
        args.source,
        args.destination,
        expected_sha256=args.sha256 or None,
        max_shard_bytes=args.max_shard_bytes,
    )
    print(f"wrote {args.destination} ({len(sizes)} tensors, {sum(sizes.values()):,} parameters)")
