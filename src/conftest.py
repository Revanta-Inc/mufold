import os
import string
from collections.abc import Iterator

import pytest


@pytest.fixture
def fp32_reference() -> Iterator[None]:
    """Match the compute precision used to capture reference outputs."""
    import jax.numpy as jnp

    from mufold.nn.precision import autocast

    with autocast(jnp.float32):
        yield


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
