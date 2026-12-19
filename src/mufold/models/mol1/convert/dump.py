"""Convert a Mol-1 ZIP checkpoint to safetensors."""

from pathlib import Path

from mufold.convert.dump import MAX_SHARD_BYTES, convert_torch_to_safetensors, run_checkpoint_cli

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
    tensors = convert_torch_to_safetensors(
        source,
        destination,
        lambda c: c["model"],
        expected_sha256=expected_sha256,
        format_name="mol1-jax/v1",
        max_shard_bytes=max_shard_bytes,
    )
    return {name: array.size for name, array in tensors.items()}


def main() -> None:
    run_checkpoint_cli(convert_checkpoint, __doc__, default_sha256=MOL1_BASE_SHA256)


if __name__ == "__main__":
    main()
