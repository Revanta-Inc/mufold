import pytest

from mufold.weights import root


@pytest.fixture
def weights_root() -> str:
    return str(root())


@pytest.fixture(autouse=True)
def float32_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from mufold.nn import precision

    monkeypatch.setattr(precision, "default_precision", lambda *, non_mlx=None: "fp32")
