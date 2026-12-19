"""Combine CCD records and a trusted conformer pickle into a NumPy store."""

from pathlib import Path
from typing import Any

from mufold.ccd import ConformerStore, conformer_cli_main, convert_heavy_conformers
from mufold.ccd import read_conformer_pickle as read_pickle

__all__ = ["CCD_FILES", "convert_conformers", "read_pickle"]

CCD_FILES: dict[str, dict[str, Any]] = {
    "components.cif": {
        "url": "https://protenix.tos-cn-beijing.volces.com/common/components.cif",
        "bytes": 490_777_362,
        "sha256": "bb31ae5cf6c8bc669924313077cb4231ee5ffefd3a20118cd14f3ec89f8bb6a5",
        "etag": "f0d602b59730d1229ad9cd160c3d55ae-30",
    },
    "components.cif.rdkit_mol.pkl": {
        "url": "https://protenix.tos-cn-beijing.volces.com/common/components.cif.rdkit_mol.pkl",
        "bytes": 142_498_117,
        "sha256": "d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35",
        "etag": "98927bb216978ded42c445e685f26cb4-9",
    },
}


def convert_conformers(source: Path, destination: Path, *, components_cif: Path) -> ConformerStore:
    return convert_heavy_conformers(source, destination, components_cif=components_cif)


def main() -> None:
    conformer_cli_main(convert_conformers, __doc__, cif_required=True, atom_label="heavy atoms")


if __name__ == "__main__":
    main()
