"""Convert the Mol-1 chemical component snapshot to a NumPy conformer store."""

import argparse
from pathlib import Path

from mufold.ccd import ConformerStore
from mufold.convert.dump import sha256
from mufold.models.protenix2.convert.conformers import convert_conformers as _convert_conformers

__all__ = ["convert_conformers"]

CCD_SHA256 = "64f53e4d72c8f919d9d2afd34183df7c0b6211929dfe0eeb865fad82cd1374d5"
CONFORMERS_SHA256 = "b59c9ec2ee52b8e695d8669096d0496933ff374b8bf7d2e56025387d22df863a"


def convert_conformers(source: Path, destination: Path, *, components_cif: Path) -> ConformerStore:
    """Verify Mol-1's CCD snapshot before the shared offline converter unpickles it."""
    for path, expected in ((source, CONFORMERS_SHA256), (components_cif, CCD_SHA256)):
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f"{path} sha256 is {actual}, expected {expected}")
    return _convert_conformers(source, destination, components_cif=components_cif)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--components-cif", type=Path, required=True)
    args = parser.parse_args()
    store = convert_conformers(args.source, args.destination, components_cif=args.components_cif)
    print(f"wrote {args.destination}: {len(store)} components, {len(store.coords)} heavy atoms")


if __name__ == "__main__":
    main()
