"""Fetch and validate released ESM-2 weights."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import jax
from tensorferry import Pending, is_url
from tensorferry.cache import CacheLike

from mufold.convert import load_weights, load_weights_async
from mufold.weights import checkpoint_path, fetch_files
from mufold.weights import path as weights_path

from .config import Esm2Config, esm2_t6_8m, esm2_t12_35m, esm2_t33_650m
from .model import Esm2ForMaskedLM, build

__all__ = [
    "CHECKPOINTS",
    "DEFAULT_NAME",
    "UNUSED_KEYS",
    "Checkpoint",
    "fetch",
    "load_esm2",
    "load_esm2_async",
]

DEFAULT_NAME = "esm2_t33_650M_UR50D"

# Checkpoint keys omitted from the encoder.
UNUSED_KEYS = frozenset(
    {
        "esm.embeddings.position_embeddings.weight",
        "esm.embeddings.position_ids",
        "esm.contact_head.regression.weight",
        "esm.contact_head.regression.bias",
    }
)


@dataclass(frozen=True, slots=True)
class Checkpoint:
    repo_id: str
    revision: str
    sha256: str
    size: int
    config: Esm2Config
    sharded: bool = False


CHECKPOINTS: dict[str, Checkpoint] = {
    "esm2_t33_650M_UR50D": Checkpoint(
        "facebook/esm2_t33_650M_UR50D",
        "08e4846e537177426273712802403f7ba8261b6c",
        "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0",
        2_609_506_392,
        esm2_t33_650m(),
        sharded=True,
    ),
    "esm2_t12_35M_UR50D": Checkpoint(
        "facebook/esm2_t12_35M_UR50D",
        "6fbf070e65b0b7291e7bbcd451118c216cff79d8",
        "e35647818e0e064351d4531ed480d225a002567b4b2b93ad3a9246d753150fc0",
        136_008_798,
        esm2_t12_35m(),
    ),
    "esm2_t6_8M_UR50D": Checkpoint(
        "facebook/esm2_t6_8M_UR50D",
        "c731040fcd8d73dceaa04b0a8e6329b345b0f5df",
        "24c5fa474c48f3b754b86efe752d5f189d2bcd88190fa2270fc92b2ef3034189",
        31_384_292,
        esm2_t6_8m(),
    ),
}


# SHA-256 pins for the CDN layout, in publication order.
_SHARDED_650M = {
    f"{DEFAULT_NAME}-00001-of-00006.safetensors": "d4e5e46c60ea33ef41a9105e8a2caf268e4dadcd9d78e583571f582d455e0ddb",
    f"{DEFAULT_NAME}-00002-of-00006.safetensors": "45d3ee4c54f8321d9d6a8e4a8b9a4e1cdddc65502ff2128b769d44905d1d5e6d",
    f"{DEFAULT_NAME}-00003-of-00006.safetensors": "36f1f73e918ef656402ce22f174dcc1742556f21759e157331a05b732f571192",
    f"{DEFAULT_NAME}-00004-of-00006.safetensors": "79798697bbae921252653ea65106552f9d14f74bd2e54322008872460e5bb2fc",
    f"{DEFAULT_NAME}-00005-of-00006.safetensors": "d32267629767321dfbb12776aef0117cce8093f5b6fc7068a5b38f80bc6a0fd9",
    f"{DEFAULT_NAME}-00006-of-00006.safetensors": "ad81e381b42d3aae0ab516a80c6b0246a6dddc029237b775909bfc3369ebf9a1",
    f"{DEFAULT_NAME}.safetensors.index.json": "f69988d273fdb9a494623b50699e807f983a44eed5e3c97bb4095fe4b65ff5c9",
}


def fetch(
    name: str = DEFAULT_NAME,
    destination: str | Path = "weights/esm2",
    *,
    verify: bool = True,
    local_only: bool = False,
) -> Path:
    """Return the checkpoint file or shard index in the local destination."""
    checkpoint = CHECKPOINTS[name]
    directory = Path(destination)
    filename = f"{name}.safetensors"
    if checkpoint.sharded and not (directory / filename).is_file():
        fetch_files("esm2", directory, _SHARDED_650M, verify=verify, local_only=local_only)
        return directory / f"{filename}.index.json"
    fetch_files("esm2", directory, {filename: checkpoint.sha256}, verify=verify, local_only=local_only)
    return directory / filename


def load_esm2(
    source: str | Path | None = None,
    *,
    name: str = DEFAULT_NAME,
    config: Esm2Config | None = None,
    verify: bool = False,
    cache: CacheLike = None,
) -> Esm2ForMaskedLM:
    return load_esm2_async(source, name=name, config=config, verify=verify, cache=cache).result()


def load_esm2_async(
    source: str | Path | None = None,
    *,
    name: str = DEFAULT_NAME,
    config: Esm2Config | None = None,
    verify: bool = False,
    cache: CacheLike = None,
) -> Pending[Esm2ForMaskedLM]:
    """Start the released-model load, exposing its shape before checkpoint bytes arrive."""
    shape = build(config or CHECKPOINTS[name].config)
    if source is None and not is_url(folder := weights_path("esm2")):
        device, x64 = jax.config.jax_default_device, jax.config.jax_enable_x64

        def load(_: Pending[Esm2ForMaskedLM]) -> Esm2ForMaskedLM:
            with jax.default_device(device), jax.enable_x64(x64):
                return load_weights(shape, fetch(name, folder, verify=verify), ignore=UNUSED_KEYS, cache=cache)

        return Pending(load, shape=shape)
    suffix = ".safetensors.index.json" if CHECKPOINTS[name].sharded else ".safetensors"
    if source is not None and not is_url(source) and Path(source).is_dir():
        directory = Path(source)
        if (directory / f"{name}.safetensors.index.json").is_file():
            suffix = ".safetensors.index.json"
        elif (directory / f"{name}.safetensors").is_file():
            suffix = ".safetensors"
    return load_weights_async(
        shape, checkpoint_path(source, "esm2", f"{name}{suffix}"), ignore=UNUSED_KEYS, cache=cache
    )


load_model = load_esm2_async


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, nargs="?", default=Path("weights/esm2"))
    parser.add_argument("--name", choices=sorted(CHECKPOINTS), default=DEFAULT_NAME)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()
    weights = fetch(args.name, args.destination, verify=not args.no_verify)
    checked = "sha256 verified" if not args.no_verify else "not verified"
    print(f"{weights}, {checked}")


if __name__ == "__main__":
    main()
