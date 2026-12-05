"""Fetch and verify released Nesso-1 weights."""

import argparse
from pathlib import Path

from mufold.weights import fetch_files

__all__ = [
    "FILE_NAME",
    "NESSO1_SHA256",
    "REPO_ID",
    "REVISION",
    "WEIGHTS_NAME",
    "fetch",
]

# Original release of the checkpoint distributed by MuFold.
REPO_ID = "recursionpharma/nesso"
REVISION = "v1.0.0"
WEIGHTS_NAME = "model.safetensors"
FILE_NAME = "nesso1.safetensors"
NESSO1_SHA256 = "9928a8a824d147d665e76656804af1cd91c86731516d0b561f9fd1c91ee45622"


def fetch(destination: str | Path = "weights/nesso", *, verify: bool = True) -> Path:
    directory = Path(destination)
    fetch_files("nesso", directory, {FILE_NAME: NESSO1_SHA256}, verify=verify)
    return directory / FILE_NAME


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, nargs="?", default=Path("weights/nesso"))
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()
    weights = fetch(args.destination, verify=not args.no_verify)
    checked = "sha256 verified" if not args.no_verify else "not verified"
    print(f"{weights} ({weights.stat().st_size / 1e6:.1f} MB), {checked}")


if __name__ == "__main__":
    main()
