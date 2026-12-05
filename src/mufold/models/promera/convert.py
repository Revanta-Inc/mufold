"""Convert a Promera checkpoint to safetensors."""

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mufold.convert.dump import MAX_SHARD_BYTES, read_torch_checkpoint, sha256, write_safetensors

__all__ = ["PROMERA_2606_SHA256", "convert_checkpoint"]

PROMERA_2606_SHA256 = "d0de203fba4c0f98338577605359bc2b01d0466ac50b55eac3fa4ef31766fdb8"


def _weights(checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
    if "ema" in checkpoint:
        return checkpoint["ema"]["params"]
    return checkpoint["state_dict"]


def convert_checkpoint(
    source: Path,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    max_shard_bytes: int = MAX_SHARD_BYTES,
) -> dict[str, int]:
    tensors = read_torch_checkpoint(source, _weights, expected_sha256=expected_sha256)
    write_safetensors(
        tensors,
        destination,
        {
            "format": "promera-jax/v1",
            "source_name": source.name,
            "source_sha256": expected_sha256 or sha256(source),
            "n_parameters": str(sum(a.size for a in tensors.values())),
        },
        max_shard_bytes=max_shard_bytes,
    )
    return {name: array.size for name, array in tensors.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--sha256", default=PROMERA_2606_SHA256)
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
    print(f"wrote {args.destination} ({len(sizes)} tensors, {sum(sizes.values()) / 1e6:.2f}M)")


if __name__ == "__main__":
    main()
