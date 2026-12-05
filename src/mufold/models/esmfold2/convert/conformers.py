"""Convert a trusted CCD pickle to a NumPy conformer store."""

import argparse
import os
import pickle
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from mufold.ccd import ConformerStore

__all__ = ["CCD_FILENAME", "CCD_REPO", "component_arrays", "convert_conformers", "default_pickle_path", "verify_store"]

CCD_REPO = "biohub/ESMFold2"
CCD_FILENAME = "ccd.pkl"


def default_pickle_path() -> Path:
    if source := os.environ.get("ESMCFOLD_CCD_PATH"):
        return Path(source)
    raise FileNotFoundError("Supply a local CCD pickle with --source or ESMCFOLD_CCD_PATH for verification.")


def read_pickle(path: Path) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        return pickle.load(handle) or {}


def _name(atom: Any) -> str | None:
    name = atom.GetPropsAsDict().get("name")
    return name if isinstance(name, str) and name else None


def component_arrays(mol: Any) -> dict[str, np.ndarray] | None:
    from rdkit import Chem

    if mol.GetNumConformers() == 0:
        return None
    # Prefer the Computed conformer, then Ideal, then the first available conformer.
    labels = [conformer.GetPropsAsDict().get("name") for conformer in mol.GetConformers()]
    conf_idx = next((labels.index(label) for label in ("Computed", "Ideal") if label in labels), 0)
    mol_no_h = Chem.RemoveHs(mol, sanitize=False)
    if mol_no_h.GetNumConformers() == 0:
        return None
    conformer = mol_no_h.GetConformer(min(conf_idx, mol_no_h.GetNumConformers() - 1))

    atoms = [atom for atom in mol_no_h.GetAtoms() if _name(atom)]
    if not atoms:
        return None
    names = [_name(atom) for atom in atoms]

    # Resolve bonds by atom name. The last duplicate name wins.
    index = {name: i for i, name in enumerate(names)}
    bonds = []
    for bond in mol_no_h.GetBonds():
        a, b = _name(bond.GetBeginAtom()), _name(bond.GetEndAtom())
        if a is not None and b is not None and a in index and b in index:
            bonds.append((index[a], index[b]))

    leaving_names = {
        atom.GetProp("name")
        for atom in mol.GetAtoms()
        if atom.HasProp("leaving_atom") and atom.GetProp("leaving_atom") == "1" and atom.HasProp("name")
    }
    return {
        "atom_name": np.asarray(names),
        "element": np.asarray([atom.GetSymbol().upper() for atom in atoms]),
        "charge": np.asarray([atom.GetFormalCharge() for atom in atoms]),
        "coord": conformer.GetPositions()[[atom.GetIdx() for atom in atoms]].astype(np.float32),
        "leaving": np.asarray([name in leaving_names for name in names]),
        "bonds": np.asarray(bonds).reshape(-1, 2),
    }


def convert_conformers(
    source: Path | None,
    destination: Path,
    *,
    progress: Callable[[str], None] | None = print,
) -> ConformerStore:
    if source is None and not os.environ.get("ESMCFOLD_CCD_PATH"):
        from mufold.weights import fetch_file

        fetch_file(
            "esmfold2/ccd.npz",
            destination,
            sha256="2c48c6c5dbb900a62e57b30940cb90f5d62926922b4720ec2c6eb0fe2247a33b",
        )
        with np.load(destination, allow_pickle=False) as arrays:
            return ConformerStore(**dict(arrays))
    molecules = read_pickle(source or default_pickle_path())
    parsed = {code: component_arrays(molecules[code]) for code in sorted(molecules)}
    components = {code: arrays for code, arrays in parsed.items() if arrays is not None}
    store = ConformerStore.from_components(components)
    store.save(destination)
    if progress is not None:
        duplicated = [
            code for code, a in components.items() if len(set(a["atom_name"].tolist())) != len(a["atom_name"])
        ]
        progress(
            f"{len(store)} components, {len(store.coords)} atoms; skipped {len(molecules) - len(store)} without a "
            f"usable conformer; {len(duplicated)} with repeated atom names {duplicated[:5]}"
        )
    return store


def verify_store(store: ConformerStore, source: Path | None = None, *, limit: int | None = None) -> dict[str, int]:
    """Check atom names, elements, charges, and coordinates against the source molecules."""
    from esm.models.esmfold2 import conformers as ref  # ty: ignore[unresolved-import]

    ref._CCD_MOLECULES = read_pickle(source or default_pickle_path())
    checked, absent = 0, Counter[str]()
    for code in sorted(ref._CCD_MOLECULES)[:limit]:
        atoms = ref.get_ligand_ccd_atoms_with_charges(code)
        entry = store.get(code)
        if atoms is None:
            assert entry is None, f"{code}: reference has no atoms but the store does"
            absent["no atoms"] += 1
            continue
        assert entry is not None, f"{code}: missing from the store"
        names = entry["atom_name"].tolist()
        got = list(zip(names, entry["element"].tolist(), entry["charge"].tolist(), strict=True))
        assert got == [(n, e.upper(), c) for n, e, c in atoms], f"{code}: atoms differ"
        conformer = ref.get_ccd_conformer(code)
        assert conformer is not None
        for name, xyz in zip(names, entry["coord"], strict=True):
            np.testing.assert_array_equal(xyz, conformer[name], err_msg=f"{code} {name}")
        leaving = {name for name, flag in zip(names, entry["leaving"], strict=True) if flag}
        assert leaving == ref.get_ccd_leaving_atoms(code) & set(names), f"{code}: leaving atoms differ"
        bonds = [(names[i], names[j]) for i, j in entry["bonds"].tolist()]
        assert bonds == (ref.get_ligand_ccd_bonds(code) or []), f"{code}: bonds differ"
        checked += 1
    return {"checked": checked, **absent}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("destination", type=Path, help="where to write the .npz store (e.g. weights/esmfold2/ccd.npz)")
    parser.add_argument(
        "--source", type=Path, default=None, help="local CCD pickle to rebuild (default: install the published NPZ)"
    )
    parser.add_argument("--verify", action="store_true", help="check converted atoms and bonds against the source CCD")
    args = parser.parse_args()

    if args.verify and args.source is None and not os.environ.get("ESMCFOLD_CCD_PATH"):
        parser.error("--verify requires a local --source or ESMCFOLD_CCD_PATH")
    store = convert_conformers(args.source, args.destination)
    print(f"wrote {args.destination}: {len(store)} components, {args.destination.stat().st_size / 1e6:.1f} MB")
    if args.verify:
        print("verified:", verify_store(store, args.source))


if __name__ == "__main__":
    main()
