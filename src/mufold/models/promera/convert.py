"""Convert a Promera checkpoint to safetensors."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mufold.convert.dump import MAX_SHARD_BYTES, convert_torch_to_safetensors, run_checkpoint_cli

__all__ = ["PROMERA_2606_SHA256", "convert_checkpoint"]

PROMERA_2606_SHA256 = "d0de203fba4c0f98338577605359bc2b01d0466ac50b55eac3fa4ef31766fdb8"


def _weights(checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
    return checkpoint["ema"]["params"] if "ema" in checkpoint else checkpoint["state_dict"]


def convert_checkpoint(
    source: Path,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    max_shard_bytes: int = MAX_SHARD_BYTES,
) -> dict[str, int]:
    tensors = convert_torch_to_safetensors(
        source,
        destination,
        _weights,
        reader="torch",
        expected_sha256=expected_sha256,
        format_name="promera-jax/v1",
        max_shard_bytes=max_shard_bytes,
    )
    return {name: array.size for name, array in tensors.items()}


def main() -> None:
    run_checkpoint_cli(convert_checkpoint, __doc__, default_sha256=PROMERA_2606_SHA256)


if __name__ == "__main__":
    main()
