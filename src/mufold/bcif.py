"""Pure-NumPy + MessagePack BinaryCIF (v0.3.0) reader and lossless writer."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from os import PathLike
from pathlib import Path
from typing import IO, Any

import msgpack
import numpy as np

__all__ = [
    "Column",
    "MaskValue",
    "dumps",
    "loads",
    "read",
    "write",
]

VERSION = "0.3.0"


class MaskValue(IntEnum):
    """BinaryCIF per-element presence mask (matches wwPDB BinaryCIF spec)."""

    PRESENT = 0
    INAPPLICABLE = 1  # "."
    MISSING = 2  # "?"


# BinaryCIF ByteArray / srcType numeric codes (little-endian).
_CODE_TO_DTYPE: dict[int, np.dtype[Any]] = {
    1: np.dtype("<i1"),
    2: np.dtype("<i2"),
    3: np.dtype("<i4"),
    4: np.dtype("<u1"),
    5: np.dtype("<u2"),
    6: np.dtype("<u4"),
    32: np.dtype("<f4"),
    33: np.dtype("<f8"),
}
_DTYPE_TO_CODE: dict[np.dtype[Any], int] = {dtype: code for code, dtype in _CODE_TO_DTYPE.items()}
_FIXED_POINT_FACTORS = (1, 10, 100, 1000, 10000)


@dataclass(frozen=True, slots=True)
class Column:
    """One BinaryCIF column: a 1D NumPy array plus an optional uint8 `MaskValue` array."""

    array: np.ndarray
    mask: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.array)

    def as_item(self) -> str:
        arr = self.as_array(str)
        if len(arr) != 1:
            raise ValueError(f"Expected 1 item in Column, got {len(arr)}")
        return str(arr[0])

    def as_array(self, dtype: Any = str, masked_value: Any = None) -> np.ndarray:
        """Return column values cast to `dtype`, substituting '.'/'?' for masked strings."""
        arr = np.asarray(self.array)
        target = np.dtype(dtype)
        if np.issubdtype(target, np.str_):
            out = arr.astype(str)
            if self.mask is not None:
                inapp = self.mask == MaskValue.INAPPLICABLE
                miss = self.mask == MaskValue.MISSING
                if inapp.any() or miss.any():
                    width = max(int(out.dtype.itemsize // 4), 1)
                    out = out.astype(f"<U{width}")
                    out[inapp] = "." if masked_value is None else str(masked_value)
                    out[miss] = "?" if masked_value is None else str(masked_value)
            return out.astype(target) if target.itemsize else out
        if self.mask is not None and (masked := self.mask != MaskValue.PRESENT).any():
            fill = masked_value if masked_value is not None else (np.nan if np.issubdtype(target, np.floating) else 0)
            out = np.full(len(arr), fill, dtype=target)
            present = ~masked
            if present.any():
                out[present] = arr[present].astype(target)
            return out
        return arr.astype(target)


# ---------------------------------------------------------------------------
# Decoding (BinaryCIF -> NumPy)
# ---------------------------------------------------------------------------


def _as_str(value: str | bytes | bytearray) -> str:
    return value.decode("utf-8") if isinstance(value, (bytes, bytearray)) else str(value)


def _decode_byte_array(data: bytes, enc: Mapping[str, Any]) -> np.ndarray:
    dtype = _CODE_TO_DTYPE[int(enc["type"])]
    return np.frombuffer(data, dtype=dtype).copy()


def _decode_fixed_point(arr: np.ndarray, enc: Mapping[str, Any]) -> np.ndarray:
    dtype = _CODE_TO_DTYPE[int(enc["srcType"])]
    return (arr.astype(np.float64) / float(enc["factor"])).astype(dtype)


def _decode_interval_quantization(arr: np.ndarray, enc: Mapping[str, Any]) -> np.ndarray:
    dtype = _CODE_TO_DTYPE[int(enc["srcType"])]
    lo = float(enc["min"])
    hi = float(enc["max"])
    steps = int(enc["numSteps"])
    delta = (hi - lo) / (steps - 1) if steps > 1 else 0.0
    return (arr.astype(np.float64) * delta + lo).astype(dtype)


def _decode_run_length(arr: np.ndarray, enc: Mapping[str, Any]) -> np.ndarray:
    dtype = _CODE_TO_DTYPE[int(enc["srcType"])]
    src_size = int(enc["srcSize"])
    if len(arr) % 2 != 0:
        raise ValueError(f"RunLength buffer length must be even, got {len(arr)}")
    if len(arr) == 0:
        if src_size != 0:
            raise ValueError(f"RunLength decoded 0 elements, expected {src_size}")
        return np.empty(0, dtype=dtype)
    values = arr[0::2].astype(dtype)
    counts = arr[1::2].astype(np.intp)
    if (counts < 0).any() or int(counts.sum(dtype=np.int64)) != src_size:
        raise ValueError(f"RunLength counts do not match srcSize={src_size}")
    return np.repeat(values, counts)


def _decode_delta(arr: np.ndarray, enc: Mapping[str, Any]) -> np.ndarray:
    dtype = _CODE_TO_DTYPE[int(enc["srcType"])]
    if len(arr) == 0:
        return np.empty(0, dtype=dtype)
    out = np.cumsum(arr, dtype=dtype)
    origin = int(enc["origin"])
    if origin:
        out = (out + dtype.type(origin)).astype(dtype)
    return out


def _decode_integer_packing(arr: np.ndarray, enc: Mapping[str, Any]) -> np.ndarray:
    byte_count = int(enc["byteCount"])
    if byte_count not in (1, 2):
        raise ValueError(f"Unsupported IntegerPacking byteCount={byte_count!r}")
    is_unsigned = bool(enc["isUnsigned"])
    src_size = int(enc["srcSize"])
    if src_size == 0:
        return np.empty(0, dtype=np.int32)
    packed = arr.astype(np.int64, copy=False)
    if len(packed) == src_size:
        return packed.astype(np.int32)
    if is_unsigned:
        upper = (1 << (8 * byte_count)) - 1
        at_limit = packed == upper
    else:
        upper = (1 << (8 * byte_count - 1)) - 1
        lower = -(1 << (8 * byte_count - 1))
        at_limit = (packed == upper) | (packed == lower)
    # Each original integer ends at the first element that is not a saturation sentinel.
    ends = np.flatnonzero(~at_limit)
    if len(ends) != src_size or (len(packed) > 0 and ends[-1] != len(packed) - 1):
        raise ValueError(f"Corrupt IntegerPacking buffer: decoded {len(ends)} values, expected {src_size}")
    starts = np.empty_like(ends)
    starts[0] = 0
    starts[1:] = ends[:-1] + 1
    return np.add.reduceat(packed, starts).astype(np.int32)


def _decode_string_array(data: bytes, enc: Mapping[str, Any]) -> np.ndarray:
    indices = _decode_steps(data, enc["dataEncoding"]).astype(np.intp)
    offsets = _decode_steps(enc["offsets"], enc["offsetEncoding"]).astype(np.intp)
    text = _as_str(enc["stringData"])
    n_unique = max(len(offsets) - 1, 0)
    unique = [text[offsets[i] : offsets[i + 1]] for i in range(n_unique)]
    table = np.array(unique, dtype=str) if unique else np.empty(0, dtype="<U1")
    out = np.full(len(indices), "", dtype=table.dtype)
    valid = indices >= 0
    if valid.any():
        out[valid] = table[indices[valid]]
    return out


def _decode_steps(data: bytes, encodings: Sequence[Mapping[str, Any]]) -> np.ndarray:
    if not encodings:
        raise ValueError("BinaryCIF column has no encodings")
    if len(encodings) == 1 and encodings[0]["kind"] == "StringArray":
        return _decode_string_array(data, encodings[0])
    inner = encodings[-1]
    if inner["kind"] != "ByteArray":
        raise ValueError(f"Expected innermost ByteArray encoding, got {inner['kind']!r}")
    current = _decode_byte_array(data, inner)
    for enc in reversed(encodings[:-1]):
        kind = enc["kind"]
        if kind == "FixedPoint":
            current = _decode_fixed_point(current, enc)
        elif kind == "IntervalQuantization":
            current = _decode_interval_quantization(current, enc)
        elif kind == "RunLength":
            current = _decode_run_length(current, enc)
        elif kind == "Delta":
            current = _decode_delta(current, enc)
        elif kind == "IntegerPacking":
            current = _decode_integer_packing(current, enc)
        else:
            raise ValueError(f"Unsupported BinaryCIF encoding kind: {kind!r}")
    return current


def loads(data: bytes | bytearray | memoryview) -> dict[str, dict[str, dict[str, Column]]]:
    """Decode BinaryCIF bytes into ``{block_name: {category_name: {column_name: Column}}}``."""
    raw = msgpack.unpackb(data, raw=False)
    blocks: dict[str, dict[str, dict[str, Column]]] = {}
    for block in raw["dataBlocks"]:
        header = _as_str(block["header"])
        categories: dict[str, dict[str, Column]] = {}
        for cat in block["categories"]:
            cat_name = _as_str(cat["name"]).lstrip("_")
            cols: dict[str, Column] = {}
            for col in cat["columns"]:
                col_name = _as_str(col["name"])
                arr = _decode_steps(col["data"]["data"], col["data"]["encoding"])
                mask_obj = col.get("mask")
                mask = (
                    None if mask_obj is None else _decode_steps(mask_obj["data"], mask_obj["encoding"]).astype(np.uint8)
                )
                cols[col_name] = Column(arr, mask)
            categories[cat_name] = cols
        blocks[header] = categories
    return blocks


def read(
    source: PathLike[str] | str | bytes | bytearray | memoryview | IO[bytes],
) -> dict[str, dict[str, dict[str, Column]]]:
    """Read a BinaryCIF file from a path, raw bytes, or binary stream."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return loads(bytes(source))
    if isinstance(source, (str, PathLike)):
        return loads(Path(source).read_bytes())
    return loads(source.read())


# ---------------------------------------------------------------------------
# Encoding (NumPy -> BinaryCIF, lossless)
# ---------------------------------------------------------------------------


def _encoded_size(data: bytes, encodings: Sequence[Mapping[str, Any]]) -> int:
    return len(data) + len(msgpack.packb(encodings, use_bin_type=True))


def _to_byte_array(arr: np.ndarray) -> tuple[bytes, dict[str, Any]]:
    le = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
    code = _DTYPE_TO_CODE[le.dtype]
    return le.tobytes(), {"kind": "ByteArray", "type": code}


def _pack_integers(arr: np.ndarray) -> tuple[bytes, list[dict[str, Any]]]:
    """Encode a 1D integer array using IntegerPacking (1- or 2-byte) or raw ByteArray, picking smallest."""
    arr32 = arr.astype(np.int32, copy=False)
    raw_bytes, raw_enc = _to_byte_array(arr32)
    best: tuple[bytes, list[dict[str, Any]]] = (raw_bytes, [raw_enc])
    best_size = _encoded_size(*best)
    if len(arr32) == 0:
        return best

    lo = int(arr32.min())
    hi = int(arr32.max())
    unsigned = lo >= 0

    for byte_count in (1, 2):
        if unsigned:
            upper = (1 << (8 * byte_count)) - 1
            target = np.dtype("<u1") if byte_count == 1 else np.dtype("<u2")
            if hi < upper:
                packed_bytes, ba = _to_byte_array(arr32.astype(target))
                enc = {"kind": "IntegerPacking", "byteCount": byte_count, "isUnsigned": True, "srcSize": len(arr32)}
                cand = (packed_bytes, [enc, ba])
                if (size := _encoded_size(*cand)) < best_size:
                    best, best_size = cand, size
                break
            reps = arr32 // upper + 1
            total = int(reps.sum(dtype=np.int64))
            if total * byte_count >= best_size:
                continue
            out = np.full(total, upper, dtype=target)
            ends = np.cumsum(reps, dtype=np.int64) - 1
            out[ends] = (arr32 % upper).astype(target)
        else:
            upper = (1 << (8 * byte_count - 1)) - 1
            lower = -(1 << (8 * byte_count - 1))
            target = np.dtype("<i1") if byte_count == 1 else np.dtype("<i2")
            if lo > lower and hi < upper:
                packed_bytes, ba = _to_byte_array(arr32.astype(target))
                enc = {"kind": "IntegerPacking", "byteCount": byte_count, "isUnsigned": False, "srcSize": len(arr32)}
                cand = (packed_bytes, [enc, ba])
                if (size := _encoded_size(*cand)) < best_size:
                    best, best_size = cand, size
                break
            arr64 = arr32.astype(np.int64)
            pos_over = np.maximum(arr64, 0) // upper
            neg_over = np.maximum(-arr64, 0) // (-lower)
            reps = pos_over + neg_over + 1
            total = int(reps.sum(dtype=np.int64))
            if total * byte_count >= best_size:
                continue
            out = np.empty(total, dtype=target)
            ends = np.cumsum(reps, dtype=np.int64) - 1
            is_pos = arr64 >= 0
            sentinel = np.where(is_pos, upper, lower).astype(target)
            out[:] = np.repeat(sentinel, reps)
            rem = np.where(is_pos, arr64 - pos_over * upper, arr64 - neg_over * lower)
            out[ends] = rem.astype(target)

        packed_bytes, ba = _to_byte_array(out)
        enc = {"kind": "IntegerPacking", "byteCount": byte_count, "isUnsigned": unsigned, "srcSize": len(arr32)}
        cand = (packed_bytes, [enc, ba])
        if (size := _encoded_size(*cand)) < best_size:
            best, best_size = cand, size
    return best


def _encode_run_length(arr: np.ndarray) -> tuple[bytes, list[dict[str, Any]]] | None:
    if len(arr) < 4:
        return None
    if arr.dtype == np.uint32 and int(arr.max()) >= (1 << 31):
        return None
    changes = np.flatnonzero(arr[1:] != arr[:-1]) + 1
    if len(changes) + 1 >= len(arr) // 2:
        return None
    starts = np.empty(len(changes) + 1, dtype=np.intp)
    starts[0] = 0
    starts[1:] = changes
    counts = np.diff(np.append(starts, len(arr))).astype(np.int32)
    interleaved = np.empty(2 * len(starts), dtype=np.int32)
    interleaved[0::2] = arr[starts].astype(np.int32)
    interleaved[1::2] = counts
    src_code = _DTYPE_TO_CODE[arr.dtype.newbyteorder("<")]
    packed_bytes, encs = _pack_integers(interleaved)
    rle = {"kind": "RunLength", "srcType": src_code, "srcSize": len(arr)}
    return packed_bytes, [rle, *encs]


def _encode_delta(arr: np.ndarray) -> tuple[bytes, list[dict[str, Any]]] | None:
    if len(arr) < 2:
        return None
    arr64 = arr.astype(np.int64, copy=False)
    diffs = np.empty(len(arr64), dtype=np.int64)
    diffs[0] = 0
    diffs[1:] = arr64[1:] - arr64[:-1]
    if diffs.min() < -(1 << 31) or diffs.max() >= (1 << 31):
        return None
    origin = int(arr64[0])
    src_code = _DTYPE_TO_CODE[arr.dtype.newbyteorder("<")]
    delta_enc = {"kind": "Delta", "origin": origin, "srcType": src_code}
    diffs32 = diffs.astype(np.int32)
    best = _pack_integers(diffs32)
    if (rle := _encode_run_length(diffs32)) is not None and _encoded_size(*rle) < _encoded_size(*best):
        best = rle
    return best[0], [delta_enc, *best[1]]


def _normalize_int_dtype(arr: np.ndarray) -> np.ndarray:
    """Narrow integer arrays to a BinaryCIF-supported little-endian integer dtype."""
    if arr.dtype == np.bool_:
        return arr.astype("<u1")
    if len(arr) == 0:
        return arr.astype("<i4")
    lo, hi = int(arr.min()), int(arr.max())
    if lo >= 0 and hi <= 255:
        return arr.astype("<u1")
    if lo >= -128 and hi <= 127:
        return arr.astype("<i1")
    if lo >= 0 and hi <= 65535:
        return arr.astype("<u2")
    if lo >= -32768 and hi <= 32767:
        return arr.astype("<i2")
    if lo >= -(1 << 31) and hi < (1 << 31):
        return arr.astype("<i4")
    if lo >= 0 and hi < (1 << 32):
        return arr.astype("<u4")
    raise ValueError(f"Integer column values [{lo}, {hi}] exceed BinaryCIF 32-bit range")


def _encode_int_array(arr: np.ndarray, *, preserve_dtype: bool = False) -> tuple[bytes, list[dict[str, Any]]]:
    le_dtype = arr.dtype.newbyteorder("<")
    if preserve_dtype and le_dtype in _DTYPE_TO_CODE:
        norm = arr.astype(le_dtype, copy=False)
    else:
        norm = _normalize_int_dtype(arr)

    best_bytes, ba = _to_byte_array(norm)
    best: tuple[bytes, list[dict[str, Any]]] = (best_bytes, [ba])
    best_size = _encoded_size(*best)

    if norm.dtype == np.dtype("<i4") and len(norm) > 0:
        packed = _pack_integers(norm)
        if (size := _encoded_size(*packed)) < best_size:
            best, best_size = packed, size
    if (rle := _encode_run_length(norm)) is not None and (size := _encoded_size(*rle)) < best_size:
        best, best_size = rle, size
    if (delta := _encode_delta(norm)) is not None and (size := _encoded_size(*delta)) < best_size:
        best, best_size = delta, size
    return best


def _encode_float_array(arr: np.ndarray) -> tuple[bytes, list[dict[str, Any]]]:
    """Encode floats losslessly: FixedPoint + Delta/RLE/Packing only if bit-exact, else raw ByteArray."""
    f = arr.astype("<f4" if arr.dtype.itemsize <= 4 else "<f8", copy=False)
    raw_bytes, raw_enc = _to_byte_array(f)
    best: tuple[bytes, list[dict[str, Any]]] = (raw_bytes, [raw_enc])
    best_size = _encoded_size(*best)
    if len(f) == 0 or not np.isfinite(f).all():
        return best

    bits_dtype = np.uint32 if f.dtype.itemsize == 4 else np.uint64
    f_bits = f.view(bits_dtype)
    src_code = _DTYPE_TO_CODE[f.dtype]
    max_abs = float(np.abs(f).max())
    for factor in _FIXED_POINT_FACTORS:
        if max_abs * factor >= 2_147_483_000.0:
            break
        scaled_i32 = np.rint(f.astype(np.float64) * factor).astype("<i4")
        # Verify exact bit-pattern round-trip from int32 (preserving -0.0 sign bits and float64 division).
        reconstructed = (scaled_i32.astype(np.float64) / float(factor)).astype(f.dtype)
        if not np.array_equal(reconstructed.view(bits_dtype), f_bits):
            continue
        fp_enc = {"kind": "FixedPoint", "factor": factor, "srcType": src_code}
        cand_bytes, cand_encs = _encode_int_array(scaled_i32, preserve_dtype=True)
        cand = (cand_bytes, [fp_enc, *cand_encs])
        if (size := _encoded_size(*cand)) < best_size:
            best, best_size = cand, size
        break
    return best


def _encode_string_array(arr: np.ndarray, mask: np.ndarray | None) -> tuple[bytes, list[dict[str, Any]]]:
    strings = arr.astype(str)
    n = len(strings)
    if n == 0:
        idx_bytes, idx_encs = _to_byte_array(np.empty(0, dtype="<i4"))
        off_bytes, off_encs = _to_byte_array(np.zeros(1, dtype="<i4"))
        return idx_bytes, [
            {
                "kind": "StringArray",
                "dataEncoding": [idx_encs],
                "stringData": "",
                "offsetEncoding": [off_encs],
                "offsets": off_bytes,
            }
        ]

    if mask is not None and (masked := mask != MaskValue.PRESENT).any():
        present = ~masked
        indices = np.full(n, -1, dtype=np.int32)
        if present.any():
            unique, inv = np.unique(strings[present], return_inverse=True)
            indices[present] = inv.astype(np.int32)
        else:
            unique = np.empty(0, dtype="<U1")
    else:
        unique, inv = np.unique(strings, return_inverse=True)
        indices = inv.astype(np.int32)

    unique_list = unique.tolist()
    string_data = "".join(unique_list)
    offsets = np.empty(len(unique_list) + 1, dtype="<i4")
    offsets[0] = 0
    if unique_list:
        offsets[1:] = np.cumsum([len(s) for s in unique_list], dtype="<i4")

    idx_bytes, idx_encs = _encode_int_array(indices)
    off_bytes, off_encs = _encode_int_array(offsets)
    enc = {
        "kind": "StringArray",
        "dataEncoding": idx_encs,
        "stringData": string_data,
        "offsetEncoding": off_encs,
        "offsets": off_bytes,
    }
    return idx_bytes, [enc]


def _normalize_column(value: Column | np.ndarray | Sequence[Any] | str | int | float) -> Column:
    if isinstance(value, Column):
        arr = np.atleast_1d(np.asarray(value.array))
        mask = None if value.mask is None else np.atleast_1d(np.asarray(value.mask, dtype=np.uint8))
        return Column(arr, mask)
    if isinstance(value, (str, bytes, int, float, np.generic)):
        arr = np.array([value])
    else:
        arr = np.atleast_1d(np.asarray(value))
    mask = None
    if arr.dtype.kind in ("U", "S", "O"):
        strings = arr.astype(str)
        inapp = strings == "."
        miss = strings == "?"
        if inapp.any() or miss.any():
            mask = np.zeros(len(strings), dtype=np.uint8)
            mask[inapp] = MaskValue.INAPPLICABLE
            mask[miss] = MaskValue.MISSING
        arr = strings
    return Column(arr, mask)


def _encode_column(name: str, col: Column) -> dict[str, Any]:
    arr = col.array
    mask = col.mask
    if mask is not None and not (mask != MaskValue.PRESENT).any():
        mask = None

    if arr.dtype.kind in ("U", "S", "O"):
        data_bytes, encodings = _encode_string_array(arr, mask)
    elif arr.dtype.kind == "f":
        data_bytes, encodings = _encode_float_array(arr)
    elif arr.dtype.kind in ("i", "u", "b"):
        data_bytes, encodings = _encode_int_array(arr)
    else:
        raise TypeError(f"Unsupported BinaryCIF column dtype {arr.dtype} for {name!r}")

    mask_obj: dict[str, Any] | None = None
    if mask is not None:
        m_bytes, m_encs = _encode_int_array(mask.astype("<u1", copy=False), preserve_dtype=True)
        mask_obj = {"data": m_bytes, "encoding": m_encs}

    return {
        "name": name,
        "data": {"data": data_bytes, "encoding": encodings},
        "mask": mask_obj,
    }


def dumps(
    blocks: Mapping[str, Mapping[str, Mapping[str, Column | np.ndarray | Sequence[Any] | str | int | float]]],
    *,
    encoder: str = "mufold",
) -> bytes:
    """Serialize blocks/categories/columns to lossless compressed BinaryCIF bytes."""
    data_blocks = []
    for header, categories in blocks.items():
        cat_list = []
        for cat_name, columns in categories.items():
            norm_cols = {col_name: _normalize_column(val) for col_name, val in columns.items()}
            row_count = len(next(iter(norm_cols.values())).array) if norm_cols else 0
            for col_name, col in norm_cols.items():
                if col.array.ndim != 1:
                    raise ValueError(
                        f"Category {cat_name!r} column {col_name!r} must be 1D, got shape {col.array.shape}"
                    )
                if len(col.array) != row_count:
                    raise ValueError(
                        f"Category {cat_name!r} column {col_name!r} has length {len(col.array)}, expected {row_count}"
                    )
                if col.mask is not None and (col.mask.ndim != 1 or len(col.mask) != row_count):
                    raise ValueError(
                        f"Category {cat_name!r} column {col_name!r} mask shape {col.mask.shape} != ({row_count},)"
                    )
            cat_list.append(
                {
                    "name": cat_name if cat_name.startswith("_") else f"_{cat_name}",
                    "rowCount": row_count,
                    "columns": [_encode_column(col_name, col) for col_name, col in norm_cols.items()],
                }
            )
        data_blocks.append({"header": header, "categories": cat_list})

    payload = {"version": VERSION, "encoder": encoder, "dataBlocks": data_blocks}
    return bytes(msgpack.packb(payload, use_bin_type=True))


def write(
    blocks: Mapping[str, Mapping[str, Mapping[str, Column | np.ndarray | Sequence[Any] | str | int | float]]],
    dest: PathLike[str] | str | IO[bytes],
    *,
    encoder: str = "mufold",
) -> None:
    """Write BinaryCIF blocks to a filesystem path or binary stream."""
    raw = dumps(blocks, encoder=encoder)
    if isinstance(dest, (str, PathLike)):
        Path(dest).write_bytes(raw)
    else:
        dest.write(raw)
