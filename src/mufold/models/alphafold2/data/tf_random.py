import functools
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "DEFAULT_GRAPH_SEED",
    "StatefulRandom",
    "categorical",
    "categorical_colabfold",
    "op_seeds",
    "random_shuffle",
    "shard_starts",
    "uniform",
    "uniform_int32",
]

_MAXINT32 = 2**31 - 1
DEFAULT_GRAPH_SEED = 87654321  # random_seed.DEFAULT_GRAPH_SEED

# Philox-4x32-10 (random::PhiloxRandom).
_MUL_A = np.uint64(0xD2511F53)
_MUL_B = np.uint64(0xCD9E8D57)
_KEY_A = 0x9E3779B9
_KEY_B = 0xBB67AE85
_LO = np.uint64(0xFFFFFFFF)
_32 = np.uint64(32)


def op_seeds(graph_seed: int | None, op_seed: int) -> tuple[int, int]:
    """`random_seed.get_seed` in graph mode: the `(seed, seed2)` an op is built with."""
    if graph_seed is None:
        seeds = (DEFAULT_GRAPH_SEED, op_seed % _MAXINT32)
    else:
        seeds = (graph_seed % _MAXINT32, op_seed % _MAXINT32)
    # (0, 0) means "nondeterministic" to the kernels, so TF avoids it.
    return (0, _MAXINT32) if seeds == (0, 0) else seeds


def _philox(seed: int, seed2: int, blocks: np.ndarray) -> np.ndarray:
    """Philox-4x32-10 output for 128-bit counters `blocks` (as offsets): `[n, 4]` uint32."""
    blocks = np.asarray(blocks, dtype=np.uint64)
    c0 = (blocks & _LO).astype(np.uint32)
    c1 = (blocks >> _32).astype(np.uint32)
    c2 = np.full(blocks.shape, seed2 & 0xFFFFFFFF, dtype=np.uint32)
    c3 = np.full(blocks.shape, (seed2 >> 32) & 0xFFFFFFFF, dtype=np.uint32)
    k0, k1 = seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF
    for round_ in range(10):
        p0 = c0.astype(np.uint64) * _MUL_A
        p1 = c2.astype(np.uint64) * _MUL_B
        hi0, lo0 = (p0 >> _32).astype(np.uint32), (p0 & _LO).astype(np.uint32)
        hi1, lo1 = (p1 >> _32).astype(np.uint32), (p1 & _LO).astype(np.uint32)
        c0, c1, c2, c3 = hi1 ^ c1 ^ np.uint32(k0), lo1, hi0 ^ c3 ^ np.uint32(k1), lo0
        if round_ < 9:  # bump the key (uint32 wrap-around)
            k0, k1 = (k0 + _KEY_A) & 0xFFFFFFFF, (k1 + _KEY_B) & 0xFFFFFFFF
    return np.stack([c0, c1, c2, c3], axis=-1)


@dataclass
class StatefulRandom:
    seed: int
    seed2: int
    offset: int = field(default=0, init=False)  # next free 128-bit block

    def reserve(self, blocks: int) -> int:
        """Advance by `blocks` and return where the caller starts."""
        start = self.offset
        self.offset += blocks
        return start

    def words(self, start: int, positions: np.ndarray) -> np.ndarray:
        """The uint32 at `positions` of the stream beginning at block `start`."""
        positions = np.asarray(positions, dtype=np.int64)
        blocks, lanes = np.divmod(positions, 4)
        unique, inverse = np.unique(blocks, return_inverse=True)
        out = _philox(self.seed, self.seed2, unique.astype(np.uint64) + np.uint64(start))
        return out[inverse.reshape(positions.shape), lanes]

    def stream(self, start: int, n: int) -> np.ndarray:
        """`n` consecutive uint32 (block-major, as ``FillPhiloxRandom`` lays them out)."""
        nblocks = -(-n // 4)
        blocks = np.arange(nblocks, dtype=np.uint64) + np.uint64(start)
        return _philox(self.seed, self.seed2, blocks).reshape(-1)[:n]


def uniform(gen: StatefulRandom, shape: tuple[int, ...]) -> np.ndarray:
    n = int(np.prod(shape, dtype=np.int64))
    start = gen.reserve(n * 256)
    bits = (gen.stream(start, n) & np.uint32(0x7FFFFF)) | np.uint32(0x3F800000)
    return (bits.view(np.float32) - np.float32(1.0)).reshape(shape)


def uniform_int32(gen: StatefulRandom, shape: tuple[int, ...], minval: int, maxval: int) -> np.ndarray:
    n = int(np.prod(shape, dtype=np.int64))
    start = gen.reserve(n * 256)
    lo = np.uint32(minval & 0xFFFFFFFF)
    span = np.uint32((maxval - minval) & 0xFFFFFFFF)
    if span == 0:
        raise ValueError("uniform_int32 needs minval < maxval")
    return (lo + gen.stream(start, n) % span).view(np.int32).reshape(shape)


def random_shuffle(gen: StatefulRandom, n: int) -> np.ndarray:
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    start = gen.reserve((n - 1 + 3) // 4)
    words = gen.stream(start, n - 1).astype(np.int64)
    offsets = (words % (n - np.arange(n - 1))).tolist()
    perm = list(range(n))
    for i, off in enumerate(offsets):
        j = i + off
        perm[i], perm[j] = perm[j], perm[i]
    return np.asarray(perm, dtype=np.int64)


def _divup(a: int, b: int) -> int:
    return -(-a // b)


def shard_starts(rows: int, cost_per_row: int, threads: int) -> np.ndarray:
    zeros = np.zeros(rows, dtype=np.int64)
    if rows <= 1 or threads <= 1:
        return zeros
    total = float(rows) * cost_per_row
    if min(threads, max(1, int((total - 100000) / 100000 + 0.9))) == 1:
        return zeros
    block_size_f = 1.0 / (cost_per_row / 40000)
    block_size = min(rows, max(_divup(rows, 4 * threads), int(block_size_f)))
    max_block_size = min(rows, 2 * block_size)
    block_count = _divup(rows, block_size)
    max_efficiency = block_count / (_divup(block_count, threads) * threads)
    prev_block_count = block_count
    while max_efficiency < 1.0 and prev_block_count > 1:
        coarser_block_size = _divup(rows, prev_block_count - 1)
        if coarser_block_size > max_block_size:
            break
        coarser_block_count = _divup(rows, coarser_block_size)
        prev_block_count = coarser_block_count
        coarser_efficiency = coarser_block_count / (_divup(coarser_block_count, threads) * threads)
        if coarser_efficiency + 0.01 >= max_efficiency:
            block_size, block_count = coarser_block_size, coarser_block_count
            max_efficiency = max(max_efficiency, coarser_efficiency)
    return np.arange(rows, dtype=np.int64) // block_size * block_size


def categorical(
    gen: StatefulRandom,
    logits: np.ndarray,
    *,
    threads: int = 1,
    rows: np.ndarray | None = None,
    num_rows: int | None = None,
) -> np.ndarray:
    """Draws one class index per row. The thread count affects the random stream."""
    logits = np.asarray(logits, dtype=np.float32)
    num_classes = logits.shape[1]
    if rows is None:
        num_rows = logits.shape[0]
        index = np.arange(num_rows, dtype=np.int64)
    else:
        if num_rows is None:
            raise ValueError("categorical(rows=...) needs num_rows")
        index = np.asarray(rows, dtype=np.int64)
    start = gen.reserve(num_rows * 8 * 256)
    cost = int(50 * (np.log(num_classes) / np.log(2) + num_classes))
    shard = shard_starts(num_rows, cost, threads)[index]
    first = 4 * shard + 2 * (index - shard)
    x0 = gen.words(start, first)
    x1 = gen.words(start, first + 1)
    mantissa = ((x0 & np.uint32(0xFFFFF)).astype(np.uint64) << _32) | x1.astype(np.uint64)
    rand = (mantissa | (np.uint64(1023) << np.uint64(52))).view(np.float64) - 1.0
    selected = logits.astype(np.float64)
    finite = np.isfinite(selected)
    peak = np.max(np.where(finite, selected, -np.inf), axis=-1, keepdims=True)
    cdf = np.cumsum(np.where(finite, np.exp(selected - peak), 0.0), axis=-1)
    to_find = rand * cdf[:, -1]
    return np.sum(cdf <= to_find[:, None], axis=-1).astype(np.int32)


def categorical_colabfold(gen: StatefulRandom, logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float32)
    num_rows = logits.shape[0]
    start = gen.reserve(num_rows * 8 * 256)
    words = gen.stream(start, 2 * num_rows)
    x0, x1 = words[0::2], words[1::2]
    mantissa = ((x0 & np.uint32(0xFFFFF)).astype(np.uint64) << _32) | x1.astype(np.uint64)
    doubles = (mantissa | (np.uint64(1023) << np.uint64(52))).view(np.float64) - 1.0
    # ColabFold hands float64 numpy arrays to jit; jax canonicalizes them to float32.
    out = _colabfold_categorical_inner(logits, doubles.astype(np.float32).reshape(num_rows, 1))
    return np.asarray(out)[:, 0]


@functools.cache
def _colabfold_inner() -> Callable:
    import jax
    import jax.numpy as jnp

    @jax.jit
    def inner(logits: jax.Array, doubles: jax.Array) -> jax.Array:
        e = jnp.exp(logits - logits.max(axis=1, keepdims=True))
        cdf = jnp.cumsum(e, axis=1)
        to_find = doubles * cdf[:, -1:]
        return (cdf[:, None, :] > to_find[:, :, None]).argmax(axis=2).astype(jnp.int32)

    return inner


def _colabfold_categorical_inner(logits: np.ndarray, doubles: np.ndarray) -> np.ndarray:
    """Runs on CPU regardless of the default device."""
    import jax

    cpu = jax.local_devices(backend="cpu")[0]
    return _colabfold_inner()(jax.device_put(logits, cpu), jax.device_put(doubles, cpu))
