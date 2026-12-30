"""Repack upstream's Promera-2 safetensors checkpoints into shards."""

import argparse
from collections.abc import Collection
from pathlib import Path

import tensorferry as tf

from mufold.convert.dump import MAX_SHARD_BYTES, repack_safetensors
from mufold.models.promera2.catalog import CATALOG, HF_REPO

__all__ = ["HF_BASE_URL", "convert_all", "convert_checkpoint"]

HF_BASE_URL = f"https://huggingface.co/{HF_REPO}/resolve/main"


def convert_checkpoint(source: str | Path, destination: Path, *, max_shard_bytes: int = MAX_SHARD_BYTES) -> Path:
    """Repack one local or remote `.safetensors` file; the path of the written index."""
    return repack_safetensors(
        source,
        destination,
        metadata={"format": "promera2-jax/v1", "source_name": str(source).rsplit("/", 1)[-1]},
        max_shard_bytes=max_shard_bytes,
    )


def convert_all(
    destination: Path,
    names: Collection[str] = (),
    *,
    source: str | Path = HF_BASE_URL,
    max_shard_bytes: int = MAX_SHARD_BYTES,
) -> dict[str, Path]:
    """Repack the named catalog checkpoints (default: all) from a copy of the upstream repository."""
    if unknown := sorted(set(names) - set(CATALOG)):
        raise ValueError(f"unknown promera2 checkpoints {', '.join(unknown)}; expected any of {', '.join(CATALOG)}")
    return {
        name: convert_checkpoint(
            tf.join(source, CATALOG[name].upstream_file),
            destination / CATALOG[name].file,
            max_shard_bytes=max_shard_bytes,
        )
        for name in names or CATALOG
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="directory for the converted checkpoints")
    parser.add_argument("names", nargs="*", metavar="name", help="catalog checkpoints to convert (default: all)")
    parser.add_argument("--source", default=HF_BASE_URL, help="directory or URL with upstream's files")
    parser.add_argument("--max-shard-bytes", type=int, default=MAX_SHARD_BYTES)
    args = parser.parse_args()
    written = convert_all(args.destination, args.names, source=args.source, max_shard_bytes=args.max_shard_bytes)
    for path in written.values():
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
