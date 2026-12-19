"""Convert a Protenix checkpoint to safetensors."""

from pathlib import Path

from mufold.convert.dump import MAX_SHARD_BYTES, convert_torch_to_safetensors, run_checkpoint_cli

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
    tensors = convert_torch_to_safetensors(
        source,
        destination,
        lambda c: c["model"],
        expected_sha256=expected_sha256,
        format_name="protenix2-jax/v1",
        max_shard_bytes=max_shard_bytes,
    )
    return {name: array.size for name, array in tensors.items()}


def main() -> None:
    run_checkpoint_cli(convert_checkpoint, __doc__, default_sha256=PROTENIX_V2_SHA256)


if __name__ == "__main__":
    main()
