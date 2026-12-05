"""Convert a Protenix checkpoint to safetensors."""

import argparse
from pathlib import Path

from mufold.convert.dump import DDP_PREFIX, MAX_SHARD_BYTES, sha256, write_safetensors
from mufold.convert.torchzip import read_torch_zip

__all__ = ["PROTENIX_V2_SHA256", "convert_checkpoint"]

PROTENIX_V2_SHA256 = "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599"


def convert_checkpoint(
    source: Path,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    max_shard_bytes: int = MAX_SHARD_BYTES,
) -> dict[str, int]:
    """Write `source` out as safetensors (sharded when > ``max_shard_bytes``); returns each tensor's element count."""
    digest = sha256(source)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"{source} sha256 is {digest}, expected {expected_sha256}")
    tensors = {k.removeprefix(DDP_PREFIX): v for k, v in read_torch_zip(source, lambda c: c["model"]).items()}
    write_safetensors(
        tensors,
        destination,
        {
            "format": "protenix2-jax/v1",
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
    parser.add_argument("--sha256", default=PROTENIX_V2_SHA256, help="expected digest of the source ('' to skip)")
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
