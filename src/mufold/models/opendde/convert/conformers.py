"""Convert a trusted conformer pickle and chemical component records to a NumPy store."""

from pathlib import Path

import numpy as np

from mufold.ccd import ConformerStore, conformer_cli_main, read_components
from mufold.ccd import read_conformer_pickle as read_pickle

__all__ = ["convert_conformers", "read_cif_metadata", "read_pickle"]


def read_cif_metadata(path: Path) -> dict[str, tuple[dict[str, bool], list[tuple[str, str]]]]:
    return {
        code: (
            dict(zip(record.atom_name.tolist(), record.leaving.tolist(), strict=True)),
            list(record.bonds),
        )
        for code, record in read_components(path).items()
    }


def convert_conformers(source: Path, destination: Path, *, components_cif: Path | None = None) -> ConformerStore:
    molecules = read_pickle(source)
    metadata = read_cif_metadata(components_cif) if components_cif else {}

    components = {}
    for code in sorted(molecules):
        mol = molecules[code]
        n_atoms = mol.GetNumAtoms()
        if n_atoms == 0:  # e.g. UNL, which carries no atoms
            continue
        # `atom_map` is name -> index; invert it so atoms stay in molecule order.
        by_index = {index: name for name, index in mol.atom_map.items()}
        atom_names = [by_index.get(i, "") for i in range(n_atoms)]
        flags, cif_bonds = metadata.get(code, ({}, []))
        position_of = {name: i for i, name in enumerate(atom_names)}
        components[code] = {
            "atom_name": np.asarray(atom_names),
            "element": np.asarray([atom.GetSymbol().upper() for atom in mol.GetAtoms()]),
            "charge": np.asarray([atom.GetFormalCharge() for atom in mol.GetAtoms()]),
            "coord": np.asarray(mol.GetConformer(mol.ref_conf_id).GetPositions(), np.float32),
            "mask": np.asarray(mol.ref_mask, bool),
            "leaving": np.asarray([flags.get(name, False) for name in atom_names]),
            "bonds": np.asarray(
                [(position_of[a], position_of[b]) for a, b in cif_bonds if a in position_of and b in position_of]
            ).reshape(-1, 2),
        }

    store = ConformerStore.from_components(components)
    store.save(destination)
    return store


def main() -> None:
    conformer_cli_main(convert_conformers, __doc__, cif_required=False, atom_label="atoms")


if __name__ == "__main__":
    main()
