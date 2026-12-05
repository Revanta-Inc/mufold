"""Convert an OpenDDE checkpoint to safetensors."""

import argparse
import json
from pathlib import Path

from mufold.convert.dump import (
    MAX_SHARD_BYTES,
    read_torch_checkpoint,
    sha256,
    write_safetensors,
)

__all__ = ["convert_checkpoint"]


def convert_checkpoint(
    source: Path,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    max_shard_bytes: int = MAX_SHARD_BYTES,
    preserve_dtype: bool = False,
) -> dict[str, int]:
    """Write `source` out as safetensors (sharded when > `max_shard_bytes`) and report what was converted."""
    # Released checkpoints wrap the weights alongside optimizer/EMA state.
    tensors = read_torch_checkpoint(
        source,
        lambda ckpt: ckpt.get("model", ckpt),
        expected_sha256=expected_sha256,
        preserve_dtype=preserve_dtype,
    )
    dtypes = sorted({str(a.dtype) for a in tensors.values()})
    metadata = {
        "format": "opendde-jax/v1",
        "source_name": source.name,
        "source_sha256": expected_sha256 or sha256(source),
        "n_parameters": str(sum(a.size for a in tensors.values())),
        "dtypes": ",".join(dtypes),
    }
    write_safetensors(tensors, destination, metadata, max_shard_bytes=max_shard_bytes)
    return {name: array.size for name, array in tensors.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="path to opendde.pt")
    parser.add_argument("destination", type=Path, help="path to write .safetensors (or .safetensors.index.json)")
    parser.add_argument("--sha256", default=None, help="expected digest of the source")
    parser.add_argument("--manifest", type=Path, default=None, help="write a key/shape listing here")
    parser.add_argument(
        "--max-shard-bytes",
        type=int,
        default=MAX_SHARD_BYTES,
        help="maximum bytes per shard (default 450 MiB)",
    )
    parser.add_argument(
        "--preserve-dtype",
        action="store_true",
        help="keep native half-precision checkpoint dtypes (e.g. bf16 on v2 checkpoints) instead of widening to fp32",
    )
    args = parser.parse_args()

    sizes = convert_checkpoint(
        args.source,
        args.destination,
        expected_sha256=args.sha256,
        max_shard_bytes=args.max_shard_bytes,
        preserve_dtype=args.preserve_dtype,
    )
    total = sum(sizes.values())
    print(f"wrote {args.destination} ({len(sizes)} tensors, {total / 1e6:.2f}M parameters)")
    if args.manifest is not None:
        args.manifest.write_text(json.dumps(sizes, indent=2, sort_keys=True))
        print(f"wrote {args.manifest}")


if __name__ == "__main__":
    main()
