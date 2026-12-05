"""Convert BioEmu2 exponential-moving-average weights to safetensors."""

import argparse
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from mufold.convert.dump import MAX_SHARD_BYTES, write_safetensors
from mufold.convert.torchzip import read_torch_zip

SOURCE_REVISION = "621fbe4d4338548ec8d0c74f4f16ea9e1d779232"
HF_REVISION = "dd4b0c1b69984b68edcb6200a544213be4d75242"
CHECKPOINT_SHA256 = "3b4ba9236b7b458f47b40b694847b6bb4110c744becd6d2c53de7b1d04c07a81"


def convert(
    source: str | Path,
    destination: str | Path,
    *,
    max_shard_bytes: int = MAX_SHARD_BYTES,
) -> dict[str, tuple[int, ...]]:
    """Verify the released file, strip only AveragedModel's module prefix, copy its layout."""
    source, destination = Path(source), Path(destination)
    with source.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError(f"BioEmu2 checkpoint SHA-256 mismatch: {digest}")

    def select(checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
        ema = checkpoint["model_ema"]
        return {name.removeprefix("module."): value for name, value in ema.items() if name.startswith("module.")}

    arrays = read_torch_zip(source, select)
    if not arrays:
        raise ValueError("checkpoint has no EMA model tensors")
    arrays = {
        name: np.ascontiguousarray(value.astype(np.float32) if value.dtype.kind == "f" else value)
        for name, value in arrays.items()
    }
    write_safetensors(
        arrays,
        destination,
        metadata={
            "source": "microsoft/bioemu2",
            "source_revision": SOURCE_REVISION,
            "hf_revision": HF_REVISION,
            "sha256": digest,
        },
        max_shard_bytes=max_shard_bytes,
    )
    return {name: tuple(value.shape) for name, value in arrays.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--max-shard-bytes",
        type=int,
        default=MAX_SHARD_BYTES,
        help="maximum bytes per shard (default 450 MiB)",
    )
    args = parser.parse_args()
    shapes = convert(args.source, args.destination, max_shard_bytes=args.max_shard_bytes)
    print(f"Converted {len(shapes)} EMA tensors to {args.destination}")


if __name__ == "__main__":
    main()
