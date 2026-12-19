"""Convert the Mol-1 chemical component snapshot to a NumPy conformer store."""

from pathlib import Path

from mufold.ccd import ConformerStore, conformer_cli_main, convert_heavy_conformers

__all__ = ["convert_conformers"]

CCD_SHA256 = "64f53e4d72c8f919d9d2afd34183df7c0b6211929dfe0eeb865fad82cd1374d5"
CONFORMERS_SHA256 = "b59c9ec2ee52b8e695d8669096d0496933ff374b8bf7d2e56025387d22df863a"


def convert_conformers(source: Path, destination: Path, *, components_cif: Path) -> ConformerStore:
    """Verify Mol-1's CCD snapshot before the shared offline converter unpickles it."""
    return convert_heavy_conformers(
        source,
        destination,
        components_cif=components_cif,
        expected_source_sha256=CONFORMERS_SHA256,
        expected_cif_sha256=CCD_SHA256,
    )


def main() -> None:
    conformer_cli_main(convert_conformers, __doc__, cif_required=True, atom_label="heavy atoms")


if __name__ == "__main__":
    main()
