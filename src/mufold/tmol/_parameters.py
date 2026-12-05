from functools import cache

import numpy as np
import zstandard
from tensorferry import load_arrays, resolve
from tensorferry.cache import resolve_cache

from mufold.weights import path

REFERENCE_REVISION = "33fd3e9eed8b497638d8a7bf32955dcde0c181fd"


@cache
def parameter_bytes(name: str) -> bytes:
    """Read an asset, decompressing Zstandard frames without changing their content."""
    source = resolve(path("tmol", REFERENCE_REVISION, name))
    storage = resolve_cache(None)
    if storage is not None:
        source = storage.wrap(source)
    content = source.fetch_exact(0, source.size()).tobytes()
    return zstandard.ZstdDecompressor().decompress(content) if name.endswith(".zst") else content


def parameter_arrays(name: str) -> dict[str, np.ndarray]:
    return load_arrays(path("tmol", REFERENCE_REVISION, name)).result()
