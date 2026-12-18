import hashlib
import os
import shutil
import tempfile
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tensorferry as tf
from tensorferry.cache import CacheLike

from mufold import __version__

__all__ = [
    "ENV",
    "USER_AGENT",
    "Checkpoint",
    "checkpoint_path",
    "fetch_file",
    "fetch_files",
    "load_params",
    "path",
    "repo_path",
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


def checkpoint_path(source: str | Path | None, *default: str) -> str | Path:
    """Resolve a file or directory override; defaults follow the weights root at call time."""
    if source is None:
        return path(*default)
    if str(source).endswith((".safetensors", ".safetensors.index.json", ".npz")):
        return source
    return tf.join(source, default[-1])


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
