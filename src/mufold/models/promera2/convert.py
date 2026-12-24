"""Repack Promera-2 safetensors checkpoints into < 512 MiB sharded checkpoints."""

import argparse
from collections.abc import Callable
from pathlib import Path

from mufold.convert.dump import MAX_SHARD_BYTES, repack_safetensors, verify_sha256
from mufold.models.promera2.catalog import CATALOG, HF_REPO

__all__ = ["HF_BASE_URL", "convert_all", "convert_checkpoint"]

HF_BASE_URL = f"https://huggingface.co/{HF_REPO}/resolve/main"


def convert_checkpoint(
    source: str | Path,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    max_shard_bytes: int = MAX_SHARD_BYTES,
    verify: bool = True,
    on_shard: Callable[[Path], None] | None = None,
) -> Path:
    """Repack a local or remote Promera-2 `.safetensors` file into shards <= `max_shard_bytes` (default 450 MiB)."""
    destination = Path(destination)
    if destination.suffix == ".safetensors":
        destination = destination.with_name(f"{destination.name}.index.json")
    source_str = str(source)
    if expected_sha256 is not None:
        if "://" in source_str:
            raise ValueError("expected_sha256 verification requires a local source file")
        verify_sha256(source_str, expected_sha256)
    return repack_safetensors(
        source,
        destination,
        metadata={"format": "promera2-jax/v1", "source_name": Path(source_str).name},
        max_shard_bytes=max_shard_bytes,
        verify=verify,
        on_shard=on_shard,
    )


def convert_all(
    destination_dir: Path,
    *,
    source_root: str | Path | None = None,
    names: tuple[str, ...] | None = None,
    max_shard_bytes: int = MAX_SHARD_BYTES,
    verify: bool = True,
) -> dict[str, Path]:
    """Repack all (or selected) catalog checkpoints into `<destination_dir>/<name>.safetensors.index.json`."""
    destination_dir = Path(destination_dir)
    selected = tuple(CATALOG) if names is None else names
    if unknown := [name for name in selected if name not in CATALOG]:
        raise ValueError(f"unknown promera2 checkpoint(s): {', '.join(unknown)}; expected one of {', '.join(CATALOG)}")
    base = HF_BASE_URL if source_root is None else str(source_root).rstrip("/")
    written: dict[str, Path] = {}
    for name in selected:
        entry = CATALOG[name]
        source: str | Path = f"{base}/{entry.upstream_file}" if "://" in base else Path(base) / entry.upstream_file
        written[name] = convert_checkpoint(
            source,
            destination_dir / entry.file,
            max_shard_bytes=max_shard_bytes,
            verify=verify,
        )
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "source",
        nargs="?",
        help="local .safetensors file or URL (with destination file), or local PROMERA2_WEIGHTS dir with --all",
    )
    parser.add_argument(
        "destination",
        type=Path,
        help="output .safetensors.index.json path, or destination directory when using --all",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help=(
            "repack all 6 catalog checkpoints into destination directory (from source dir, or Hugging Face if omitted)"
        ),
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        choices=tuple(CATALOG),
        help="subset of catalog checkpoints to repack with --all",
    )
    parser.add_argument("--sha256", default=None, help="expected SHA-256 of a local single-file source")
    parser.add_argument(
        "--max-shard-bytes",
        type=int,
        default=MAX_SHARD_BYTES,
        help="maximum bytes per shard (default 450 MiB, strictly under 512 MiB)",
    )
    parser.add_argument("--no-verify", action="store_true", help="skip reading back each written shard to verify bytes")
    args = parser.parse_args()
    if args.all:
        written = convert_all(
            args.destination,
            source_root=args.source,
            names=tuple(args.checkpoints) if args.checkpoints else None,
            max_shard_bytes=args.max_shard_bytes,
            verify=not args.no_verify,
        )
        for name, index_path in written.items():
            print(f"wrote {name} -> {index_path}")
        return
    if not args.source:
        parser.error("source is required unless --all is specified")
    out = convert_checkpoint(
        args.source,
        args.destination,
        expected_sha256=args.sha256,
        max_shard_bytes=args.max_shard_bytes,
        verify=not args.no_verify,
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
