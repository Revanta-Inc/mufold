"""Convert a Genie 3 checkpoint to safetensors."""

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mufold.convert.dump import read_torch_checkpoint, sha256, write_safetensors

__all__ = ["GENIE3_V1_SHA256", "convert_checkpoint"]

GENIE3_V1_SHA256 = "57039afcd4e5a66e58c52ba1ece256bc311a4294a31c37fca7301dd3a4c4479e"

# Present in the checkpoint, absent from this port by design.
SKIP_PREFIXES = ("sequence_net.",)


def _weights(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    state = checkpoint["state_dict"]
    out: dict[str, Any] = {}
    for key, value in state.items():
        name = key.replace("_orig_mod.", "").replace(".linear_motif_template.", ".linear_cond_template.")
        if not name.startswith("model."):
            continue
        name = name.removeprefix("model.")
        if name.startswith(SKIP_PREFIXES):
            continue
        out[name] = value
    return out


def convert_checkpoint(source: Path, destination: Path, *, expected_sha256: str | None = None) -> dict[str, int]:
    tensors = read_torch_checkpoint(source, _weights, expected_sha256=expected_sha256)
    write_safetensors(
        tensors,
        destination,
        {
            "format": "genie3-jax/v1",
            "source_name": source.name,
            "source_sha256": expected_sha256 or sha256(source),
            "n_parameters": str(sum(a.size for a in tensors.values())),
        },
    )
    return {name: array.size for name, array in tensors.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--sha256", default=None, help="verify the source digest first")
    args = parser.parse_args()
    sizes = convert_checkpoint(args.source, args.destination, expected_sha256=args.sha256)
    print(f"wrote {args.destination} ({len(sizes)} tensors, {sum(sizes.values()) / 1e6:.2f}M)")


if __name__ == "__main__":
    main()
