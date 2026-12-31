import os
import string
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture
def fp32_reference() -> Iterator[None]:
    """Match the compute precision used to capture reference outputs."""
    import jax.numpy as jnp

    from mufold.nn.precision import autocast

    with autocast(jnp.float32):
        yield


@pytest.fixture(autouse=True)
def _bounded_compiled_code() -> Iterator[None]:
    """Drop JAX's compiled code before the process runs out of memory maps.

    Every XLA CPU executable holds several. Linux allows a process 65,530, and a worker that reaches the limit fails to
    compile in whichever test comes next.
    """
    yield
    maps = Path("/proc/self/maps")
    if "jax" not in sys.modules or not maps.exists():
        return
    with maps.open() as lines:
        crowded = sum(1 for _ in lines) > 30_000
    if crowded:
        sys.modules["jax"].clear_caches()


@pytest.fixture
def any_letters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Some reference fixtures use letters that jobs refuse."""
    monkeypatch.setattr("mufold.requests._LETTERS", dict.fromkeys(("protein", "dna", "rna"), string.ascii_letters))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    eager = [item for item in items if item.get_closest_marker("eager")]
    if not eager or os.environ.get("RUN_EAGER_ON_GPU") == "1":
        return
    import jax

    if jax.default_backend() != "gpu":
        return
    skip = pytest.mark.skip(reason="eager gradient through a whole network: out of memory on CUDA, runs on CPU")
    for item in eager:
        item.add_marker(skip)


@pytest.fixture
def on_cpu() -> Iterator[None]:
    import jax

    try:
        cpu = jax.devices("cpu")[0]
    except RuntimeError:
        pytest.skip("needs the CPU backend: JAX_PLATFORMS excludes it")
    with jax.default_device(cpu):
        yield
