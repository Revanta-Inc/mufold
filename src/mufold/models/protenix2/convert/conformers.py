"""Combine CCD records and a trusted conformer pickle into a NumPy store."""

import argparse
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from mufold.ccd import ConformerStore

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
_HYDROGENS = ("H", "D")


def read_pickle(path: Path) -> dict[str, Any]:
    import pickle

    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def _item(block: Any, category: str, field: str) -> str:
    if category not in block or field not in block[category]:
        return "?"
    return str(block[category][field].as_item())


def _component(cif: Any, code: str) -> dict[str, np.ndarray] | None:
    """``get_component_atom_array(code, keep_leaving_atoms=True, keep_hydrogens=False)``, as arrays."""
    import biotite
    import biotite.structure.io.pdbx as pdbx

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            comp = pdbx.get_component(cif, data_block=code, use_ideal_coord=True, allow_missing_coord=True)
    except biotite.InvalidFileError:
        return None
    atoms = cif[code]["chem_comp_atom"]
    leaving = atoms["pdbx_leaving_atom_flag"].as_array() == "Y"
    heavy = ~np.isin(comp.element, _HYDROGENS)
    comp, leaving = comp[heavy], leaving[heavy]
    bonds = comp.bonds.as_array()[:, :2] if comp.bonds is not None else np.zeros((0, 2), np.int64)
    return {
        "atom_name": np.asarray(comp.atom_name, str),
        "element": np.asarray(comp.element, str),
        "leaving": np.asarray(leaving, bool),
        "bonds": np.asarray(bonds, np.int32).reshape(-1, 2),
    }


def _conformer(mol: Any, names: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Coordinates, formal charges and mask for `names`, looked up by name."""
    n = len(names)
    coords, charges, mask = np.zeros((n, 3), np.float32), np.zeros(n, np.int16), np.zeros(n, bool)
    if mol is None or mol.GetNumAtoms() == 0:
        return coords, charges, mask, False
    positions = mol.GetConformer(mol.ref_conf_id).GetPositions()
    formal = np.array([atom.GetFormalCharge() for atom in mol.GetAtoms()])
    ref_mask = np.asarray(mol.ref_mask, bool)
    for i, name in enumerate(names):
        index = mol.atom_map.get(str(name))
        if index is None:  # Leave residues with missing records masked.
            continue
        coords[i], charges[i], mask[i] = positions[index], formal[index], ref_mask[index]
    return coords, charges, mask, True


def convert_conformers(source: Path, destination: Path, *, components_cif: Path) -> ConformerStore:
    import biotite.structure.io.pdbx as pdbx

    molecules = read_pickle(source)
    cif = pdbx.CIFFile.read(str(components_cif))

    components: dict[str, dict[str, np.ndarray]] = {}
    chem_types, one_letter, has_conformer = [], [], []
    for code in sorted(cif.keys()):
        parts = _component(cif, code)
        if parts is None:
            continue
        coords, charges, mask, found = _conformer(molecules.get(code), parts["atom_name"])
        components[code] = {**parts, "coord": coords, "charge": charges, "mask": mask}
        block = cif[code]
        chem_types.append(_item(block, "chem_comp", "type").upper())
        one_letter.append(_item(block, "chem_comp", "one_letter_code"))
        has_conformer.append(found)

    store = ConformerStore.from_components(components)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        **{name: getattr(store, name) for name in ConformerStore.__slots__ if name != "_index"},
        chem_types=np.asarray(chem_types),
        one_letter_codes=np.asarray(one_letter),
        has_conformer=np.asarray(has_conformer, bool),
    )
    return store


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="components.cif.rdkit_mol.pkl")
    parser.add_argument("destination", type=Path, help="path to write the .npz store")
    parser.add_argument("--components-cif", type=Path, required=True, help="components.cif")
    args = parser.parse_args()

    store = convert_conformers(args.source, args.destination, components_cif=args.components_cif)
    size_mb = args.destination.stat().st_size / 1e6
    print(f"wrote {args.destination}: {len(store)} components, {len(store.coords)} heavy atoms, {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
