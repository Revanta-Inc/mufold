"""Fetch the sharded RFD4 checkpoint from MuFold and verify each file."""

import argparse
from pathlib import Path

from mufold.weights import fetch_files

_FILES = {
    "config.json": "154ea927ab8005b7eac2d047a792147fb4606ab4878e496aa8414b6b40dad368",
    "model-00001-of-00004.safetensors": "1e58fb30cce4ac7d1d9b621a72113b8227d81d43e06d2ed82dcf8f5fd4f7f73d",
    "model-00002-of-00004.safetensors": "a4e11a8b9026d9e6baa8d0eda462eedbf0de7712e66e006020eedcff9f6fc292",
    "model-00003-of-00004.safetensors": "6d56b665a7677b4e3f7a96a1bb65c13cdf5c41e2fe7209660a2fcb4b2b18dbeb",
    "model-00004-of-00004.safetensors": "2b83660eadd8d69d16ce52c2190d3437ed7f9152ef5251d218fec7ca41dffa59",
    "provenance.json": "fd139226f0d18202a012434c40cb94ed2c3c429f525774095262b4bc56b7aca6",
    "model.safetensors.index.json": "fba2cea16c2ebcc54f37b1a3f17380b34497b7f56f2131b5b1f0aafac545685f",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", type=Path, default=Path("weights/rfd4"))
    args = parser.parse_args()
    fetch_files("rfd4", args.destination, _FILES)
    print(args.destination / "model.safetensors.index.json")


if __name__ == "__main__":
    main()
