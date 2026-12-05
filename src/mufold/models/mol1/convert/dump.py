"""Convert a Mol-1 ZIP checkpoint to safetensors."""

import argparse
from pathlib import Path

from mufold.convert.dump import DDP_PREFIX, MAX_SHARD_BYTES, sha256, write_safetensors
from mufold.convert.torchzip import read_torch_zip

__all__ = ["MOL1_BASE_SHA256", "convert_checkpoint"]

MOL1_BASE_SHA256 = "d5b83a86884aa6870565b1a249e8f13c232dfc6dfa311089ab0c7868212b6bd6"


def convert_checkpoint(
    source: Path,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    max_shard_bytes: int = MAX_SHARD_BYTES,
) -> dict[str, int]:
    """Copy native `(out, in)` weights, stripping only the DDP wrapper prefix."""
    digest = sha256(source)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"{source} sha256 is {digest}, expected {expected_sha256}")
    tensors = {k.removeprefix(DDP_PREFIX): v for k, v in read_torch_zip(source, lambda c: c["model"]).items()}
    write_safetensors(
        tensors,
        destination,
        {
            "format": "mol1-jax/v1",
            "source_name": source.name,
            "source_sha256": digest,
            "n_parameters": str(sum(a.size for a in tensors.values())),
        },
        max_shard_bytes=max_shard_bytes,
    )
    return {name: array.size for name, array in tensors.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--sha256", default=MOL1_BASE_SHA256, help="expected source digest ('' to skip)")
    parser.add_argument(
        "--max-shard-bytes",
        type=int,
        default=MAX_SHARD_BYTES,
        help="maximum bytes per shard (default 450 MiB)",
    )
    args = parser.parse_args()
    sizes = convert_checkpoint(
        args.source,
        args.destination,
        expected_sha256=args.sha256 or None,
        max_shard_bytes=args.max_shard_bytes,
    )
    print(f"wrote {args.destination} ({len(sizes)} tensors, {sum(sizes.values()):,} parameters)")


if __name__ == "__main__":
    main()
