import hashlib

import numpy as np


def parameter(name: str, shape: tuple[int, ...]) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    values = np.random.default_rng(seed).normal(0, 0.045, shape).astype(np.float32)
    if "norm" in name and name.endswith("weight"):
        values += 1
    return values
