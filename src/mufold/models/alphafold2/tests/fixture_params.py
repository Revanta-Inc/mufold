import hashlib
import math
import zlib

import numpy as np

_BIAS_NAMES = frozenset({"offset", "bias", "output_b", "gating_b"})


def _one(key: str, shape: tuple[int, ...], seed: int, salt: int) -> np.ndarray:
    name = key.rsplit("//", 1)[-1]
    rng = np.random.default_rng([seed, zlib.crc32(key.encode()), salt])
    z = rng.standard_normal(shape)
    if name == "scale":
        value = 1.0 + 0.2 * z
    elif name in _BIAS_NAMES or len(shape) <= 1:
        value = 0.2 * z
    else:
        fan_in = shape[0] * (shape[1] if name == "output_w" else 1)
        value = z / math.sqrt(fan_in)
    return value.astype(np.float32)


def noise(key: str, shape: tuple[int, ...], *, seed: int, stacked: bool) -> np.ndarray:
    shape = tuple(int(d) for d in shape)
    if stacked:
        return np.stack([_one(key, shape[1:], seed, i + 1) for i in range(shape[0])])
    return _one(key, shape, seed, 0)


def checksum(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value, dtype=np.float32).tobytes()).hexdigest()
