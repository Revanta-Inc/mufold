import hashlib
import os
import shutil
import tempfile
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tensorferry as tf
from tensorferry.cache import CacheLike

from mufold import __version__

__all__ = [
    "AUTO",
    "ENV",
    "USER_AGENT",
    "Auto",
    "Checkpoint",
    "checkpoint_path",
    "combine_pending",
    "fetch_file",
    "fetch_files",
    "load_params",
    "path",
    "repo_path",
    "resolve_catalog_checkpoint",
    "resolve_model",
    "root",
]

ENV = "MUFOLD_WEIGHTS"
USER_AGENT = f"mufold/{__version__} {tf.default_user_agent()}"


def _configure_user_agent() -> None:
    if not os.environ.get("TENSORFERRY_USER_AGENT", "").strip() and tf.user_agent() == tf.default_user_agent():
        tf.set_user_agent(USER_AGENT)


_configure_user_agent()


DEFAULT_ROOT = "https://mufold.revanta.bio/v1/weights/"


@dataclass(frozen=True, slots=True)
class Checkpoint[Config]:
    name: str
    file: str
    config: Callable[[], Config]


def root() -> str:
    """MUFOLD_WEIGHTS overrides the public weights URL with a directory or another URL."""
    return os.environ.get(ENV) or DEFAULT_ROOT


def path(*names: str) -> str | Path:
    return tf.join(root(), *names)


def repo_path(*names: str) -> str | Path:
    return path(*names)


_WEIGHT_SUFFIXES = (".safetensors", ".safetensors.index.json", ".npz")


def checkpoint_path(source: str | Path | None, *default: str) -> str | Path:
    """Resolve a file or directory override; defaults follow the weights root at call time."""
    if source is None:
        return path(*default)
    if str(source).endswith(_WEIGHT_SUFFIXES):
        return source
    return tf.join(source, default[-1])


class Auto:
    def __repr__(self) -> str:
        return "AUTO"


AUTO = Auto()


def resolve_catalog_checkpoint[Entry: Checkpoint[Any]](
    weights: str | Path | None, *, family: str, catalog: Mapping[str, Entry], default: str
) -> tuple[Entry | None, str | Path]:
    """Resolve a catalog key, CLI spec alias, or path/URL; reject unknown bare names."""
    if weights is None:
        entry = catalog[default]
        return entry, checkpoint_path(None, family, entry.file)
    if isinstance(weights, str):
        key = weights.strip().lower()
        from mufold.registry import MODELS

        spec = MODELS.get(key)
        entry = (
            catalog.get(weights)
            or catalog.get(key)
            or (catalog.get(spec.weight_name) if spec and spec.family == family and spec.weight_name else None)
        )
        if entry is not None:
            return entry, checkpoint_path(None, family, entry.file)
        if not (
            key
            and (
                any(s in weights for s in ("://", "/", "\\"))
                or weights.endswith(_WEIGHT_SUFFIXES)
                or Path(weights).exists()
            )
        ):
            aliases = sorted(
                s.spec
                for s in MODELS.values()
                if s.family == family and s.weight_name in catalog and s.spec not in catalog
            )
            opts = ", ".join((*catalog, *aliases))
            raise ValueError(f"unknown {family} checkpoint {weights!r}; expected one of {opts}, or a path/URL")
    return None, checkpoint_path(weights, family, catalog[default].file)


class _CompositePending[Model](tf.Pending[Model]):
    def __init__(
        self, work: Callable[[tf.Pending[Model]], Model], *, shape: Any, owned: Sequence[tf.Pending[Any]]
    ) -> None:
        self._owned = tuple(owned)

        def guarded(pending: tf.Pending[Model]) -> Model:
            if pending._cancelled.is_set():
                raise CancelledError
            try:
                value = work(pending)
            except BaseException:
                for child in self._owned:
                    child.cancel()
                raise
            if pending._cancelled.is_set():
                raise CancelledError
            return value

        super().__init__(guarded, shape=shape)

    @property
    def progress(self) -> tuple[int, int | None]:
        if not self._owned:
            return super().progress
        parts = [c.progress for c in self._owned]
        totals = [t for _, t in parts]
        return sum(d for d, _ in parts), None if any(t is None for t in totals) else sum(
            t for t in totals if t is not None
        )

    def cancel(self) -> None:
        super().cancel()
        for c in self._owned:
            c.cancel()

    def close(self) -> None:
        super().close()
        for c in self._owned:
            c.close()


def combine_pending[Model](
    work: Callable[[tf.Pending[Model]], Model], *, shape: Any, owned: Sequence[tf.Pending[Any]] = ()
) -> tf.Pending[Model]:
    """Wrap a composed load so cancel/close/progress propagate to owned child handles."""
    return _CompositePending(work, shape=shape, owned=owned)


def resolve_model[Model](model: Model | tf.Pending[Model]) -> Model:
    """Wait for a Pending model if needed, or return an already-loaded model as is."""
    return model.result() if isinstance(model, tf.Pending) else model


def load_params[Model](
    source: tf.Source, build: Callable[[dict[str, Any]], Model], *, cache: CacheLike = None
) -> tf.Pending[Model]:
    """Load a parameter dictionary onto JAX's default device and build its native model and shape view."""
    import tensorferry.jax as tfj

    arrays = tfj.load_arrays(source, device=None, cache=cache)
    return arrays.then(build, shape=build(arrays.shape))


def _verify_file(file: Path, expected: str) -> None:
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {file.name}")


def fetch_file(key: str, target: Path, *, sha256: str | None, local_only: bool = False) -> Path:
    if target.is_file():
        if sha256 is not None:
            _verify_file(target, sha256)
        return target
    if local_only:
        raise FileNotFoundError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        partial = Path(staging) / target.name
        base = root()
        if "://" not in base:
            shutil.copyfile(Path(base) / key, partial)
        else:
            url = f"{base.rstrip('/')}/{key}"
            request = urllib.request.Request(url, headers={"User-Agent": tf.user_agent()})
            with urllib.request.urlopen(request, timeout=180) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output, length=1 << 20)
                length = response.headers.get("Content-Length")
                if length is not None and output.tell() != int(length):
                    raise EOFError(f"Incomplete download of {key}")
        if sha256 is not None:
            _verify_file(partial, sha256)
        partial.replace(target)
    return target


def fetch_files(
    family: str, directory: Path, checksums: Mapping[str, str], *, verify: bool = True, local_only: bool = False
) -> None:
    """Install the files in order, with the shard index last."""
    for name, expected in checksums.items():
        fetch_file(f"{family}/{name}", directory / name, sha256=expected if verify else None, local_only=local_only)
