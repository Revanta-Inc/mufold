"""Convert a trusted CCD pickle to a NumPy store for ligand featurization."""

import argparse
import functools
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mufold.models.nesso1.data import const

__all__ = [
    "CCDMol",
    "CCDStore",
    "ccd_store",
    "convert_ccd",
    "default_store_path",
    "verify",
]

FORMAT_VERSION = 1

_ARRAYS = (
    "codes",
    "atom_offsets",
    "bond_offsets",
    "coord_offsets",
    "conformer_counts",
    "atom_name",
    "element",
    "charge",
    "chirality",
    "hybridization",
    "bond_atoms",
    "bond_type",
    "conformers",
)


def chirality_id(atom: Any) -> int:
    """``const.chirality_type_ids[tag]``, as ``process_atom_features`` computes it."""
    unk = const.chirality_type_ids[const.unk_chirality_type]
    return const.chirality_type_ids.get(atom.GetChiralTag().name, unk)


def hybridization_id(atom: Any) -> int:
    unk = const.hybridization_type_ids.get(const.unk_hybridization_type, 0)
    return const.hybridization_type_ids.get(atom.GetHybridization().name, unk)


def bond_type_id(bond: Any) -> int:
    """``const.bond_type_ids[name]``, ``OTHER`` for anything absent (e.g. ``DATIVE``)."""
    unk = const.bond_type_ids[const.unk_bond_type]
    return const.bond_type_ids.get(bond.GetBondType().name, unk)


@dataclass(frozen=True)
class CCDMol:
    """One component's heavy atoms, bonds and conformers, in source order."""

    code: str
    atom_name: np.ndarray  # [n] str
    element: np.ndarray  # [n] atomic number
    charge: np.ndarray  # [n] formal charge
    chirality: np.ndarray  # [n] Nesso chirality id
    hybridization: np.ndarray  # [n] Nesso hybridization id
    bond_atoms: np.ndarray  # [b, 2] heavy-atom indices
    bond_type: np.ndarray  # [b] Nesso bond type id
    conformers: np.ndarray  # [n_conf, n, 3] float32

    @property
    def num_atoms(self) -> int:
        return len(self.atom_name)

    @property
    def num_conformers(self) -> int:
        return len(self.conformers)

    @functools.cached_property
    def name_to_index(self) -> dict[str, int]:
        """Atom name -> index."""
        return {str(name): i for i, name in enumerate(self.atom_name)}

    @classmethod
    def from_rdkit(cls, code: str, mol: Any) -> "CCDMol":
        keep = [a for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
        index = {a.GetIdx(): i for i, a in enumerate(keep)}
        conformers = list(mol.GetConformers())
        ids = [int(c.GetId()) for c in conformers]
        if ids != list(range(len(ids))):
            raise ValueError(f"{code}: conformer ids {ids} are not 0..n-1")
        xyz = np.zeros((len(conformers), len(keep), 3), np.float32)
        for c, conf in enumerate(conformers):
            positions = np.asarray(conf.GetPositions(), np.float64)
            if len(keep):
                xyz[c] = positions[[a.GetIdx() for a in keep]].astype(np.float32)
        bonds = [
            (index[b.GetBeginAtomIdx()], index[b.GetEndAtomIdx()], bond_type_id(b))
            for b in mol.GetBonds()
            if b.GetBeginAtomIdx() in index and b.GetEndAtomIdx() in index
        ]
        return cls(
            code=code,
            atom_name=np.asarray([_atom_name(a) for a in keep], dtype="<U4"),
            element=np.asarray([a.GetAtomicNum() for a in keep], np.int16),
            charge=np.asarray([a.GetFormalCharge() for a in keep], np.int8),
            chirality=np.asarray([chirality_id(a) for a in keep], np.int8),
            hybridization=np.asarray([hybridization_id(a) for a in keep], np.int8),
            bond_atoms=np.asarray([b[:2] for b in bonds], np.int32).reshape(-1, 2),
            bond_type=np.asarray([b[2] for b in bonds], np.int8),
            conformers=xyz,
        )


def _atom_name(atom: Any) -> str:
    return atom.GetProp("name") if atom.HasProp("name") else atom.GetSymbol().upper()


class CCDStore:
    """The converted ``.npz``, in memory; ``store[code]`` -> :class:`CCDMol`."""

    def __init__(self, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
        self._a = arrays
        self.meta = meta
        self._index = {str(c): i for i, c in enumerate(arrays["codes"])}

    @classmethod
    def open(cls, path: Path | str) -> "CCDStore":
        from tensorferry import load_arrays

        arrays = load_arrays(path).result()
        meta = json.loads(str(arrays.pop("meta")))
        if meta.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"{path}: store format {meta.get('format_version')}, expected {FORMAT_VERSION}")
        missing = sorted(set(_ARRAYS) - arrays.keys())
        if missing:
            raise ValueError(f"{path}: store lacks {missing}")
        return cls(arrays, meta)

    def __contains__(self, code: object) -> bool:
        return code in self._index

    def __len__(self) -> int:
        return len(self._index)

    @property
    def codes(self) -> list[str]:
        return list(self._index)

    def __getitem__(self, code: str) -> CCDMol:
        return self._get(code)

    @functools.lru_cache(maxsize=4096)  # noqa: B019  (the store lives for the process)
    def _get(self, code: str) -> CCDMol:
        if code not in self._index:
            raise KeyError(f"CCD component {code} not found!")
        a, i = self._a, self._index[code]
        s, e = int(a["atom_offsets"][i]), int(a["atom_offsets"][i + 1])
        bs, be = int(a["bond_offsets"][i]), int(a["bond_offsets"][i + 1])
        xs, xe = int(a["coord_offsets"][i]), int(a["coord_offsets"][i + 1])
        n, c = e - s, int(a["conformer_counts"][i])
        return CCDMol(
            code=code,
            atom_name=a["atom_name"][s:e].astype(str),
            element=np.array(a["element"][s:e]),
            charge=np.array(a["charge"][s:e]),
            chirality=np.array(a["chirality"][s:e]),
            hybridization=np.array(a["hybridization"][s:e]),
            bond_atoms=np.array(a["bond_atoms"][bs:be]),
            bond_type=np.array(a["bond_type"][bs:be]),
            conformers=np.array(a["conformers"][xs:xe]).reshape(c, n, 3),
        )


def default_store_path() -> Path | str:
    from mufold.weights import path

    return os.environ.get("NESSO_CCD") or path("nesso", "nesso_ccd.npz")


@functools.cache
def ccd_store(path: Path | str | None = None) -> CCDStore:
    """The converted store, opened once per process."""
    from tensorferry import exists

    path = path if path is not None else default_store_path()
    if not exists(path):
        raise FileNotFoundError(
            f"no Nesso CCD store at {path}. Convert the reference's pickle with:\n"
            f"    python -m mufold.models.nesso1.data.ccd ~/.cache/nesso/ccd.pkl {path}"
        )
    return CCDStore.open(path)


# Offline conversion ------------------------------------------------------------------------------


def _read_pickle(path: Path) -> Any:
    import pickle

    with path.open("rb") as handle:
        return pickle.load(handle)


def convert_ccd(source: Path | str, destination: Path | str) -> CCDStore:
    import rdkit

    source, destination = Path(source), Path(destination)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    molecules = _read_pickle(source)
    if not isinstance(molecules, dict):
        raise TypeError(f"expected dict[str, Mol] in {source}, got {type(molecules).__name__}")

    codes = sorted(molecules)
    parts: list[CCDMol] = [CCDMol.from_rdkit(code, molecules[code]) for code in codes]

    atom_counts = np.array([m.num_atoms for m in parts], np.int64)
    bond_counts = np.array([len(m.bond_type) for m in parts], np.int64)
    conformer_counts = np.array([m.num_conformers for m in parts], np.int32)
    coord_counts = conformer_counts.astype(np.int64) * atom_counts

    def offsets(counts: np.ndarray) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

    arrays = {
        "codes": np.asarray(codes, dtype="<U5"),
        "atom_offsets": offsets(atom_counts),
        "bond_offsets": offsets(bond_counts),
        "coord_offsets": offsets(coord_counts),
        "conformer_counts": conformer_counts,
        "atom_name": np.concatenate([m.atom_name for m in parts]).astype("<U4"),
        "element": np.concatenate([m.element for m in parts]),
        "charge": np.concatenate([m.charge for m in parts]),
        "chirality": np.concatenate([m.chirality for m in parts]),
        "hybridization": np.concatenate([m.hybridization for m in parts]),
        "bond_atoms": np.concatenate([m.bond_atoms for m in parts]).reshape(-1, 2),
        "bond_type": np.concatenate([m.bond_type for m in parts]),
        "conformers": np.concatenate([m.conformers.reshape(-1, 3) for m in parts]),
        "meta": np.asarray(
            json.dumps(
                {
                    "format_version": FORMAT_VERSION,
                    "source": source.name,
                    "source_bytes": source.stat().st_size,
                    "source_sha256": digest,
                    "molecules": len(codes),
                    "atoms": int(atom_counts.sum()),
                    "bonds": int(bond_counts.sum()),
                    "rdkit": rdkit.__version__,
                    "heavy_atoms_only": True,
                }
            )
        ),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        np.savez(handle, allow_pickle=False, **arrays)
    return CCDStore.open(destination)


def verify(store: CCDStore, source: Path | str, *, sample: int = 200, seed: int = 0) -> None:
    from rdkit import Chem  # noqa: F401  (imported for a clear error when RDKit is absent)

    molecules = _read_pickle(Path(source))
    rng = np.random.default_rng(seed)
    codes = sorted(molecules)
    picked = [codes[i] for i in rng.choice(len(codes), size=min(sample, len(codes)), replace=False)]
    for code in picked:
        want = CCDMol.from_rdkit(code, molecules[code])
        got = store[code]
        np.testing.assert_array_equal(got.atom_name, want.atom_name, err_msg=code)
        np.testing.assert_array_equal(got.element, want.element, err_msg=code)
        np.testing.assert_array_equal(got.charge, want.charge, err_msg=code)
        np.testing.assert_array_equal(got.chirality, want.chirality, err_msg=code)
        np.testing.assert_array_equal(got.hybridization, want.hybridization, err_msg=code)
        np.testing.assert_array_equal(got.bond_atoms, want.bond_atoms, err_msg=code)
        np.testing.assert_array_equal(got.bond_type, want.bond_type, err_msg=code)
        np.testing.assert_array_equal(got.conformers, want.conformers, err_msg=code)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="path to the trusted CCD pickle")
    parser.add_argument("destination", type=Path, nargs="?", default=Path("weights") / "nesso" / "nesso_ccd.npz")
    parser.add_argument("--verify", type=int, default=200, help="molecules to re-check (0 to skip)")
    args = parser.parse_args(argv)

    store = convert_ccd(args.source, args.destination)
    size = args.destination.stat().st_size
    print(f"{len(store)} molecules -> {args.destination} ({size / 1e6:.0f} MB)")
    if args.verify:
        verify(store, args.source, sample=args.verify)
        print(f"verified {args.verify} molecules against {args.source}")


if __name__ == "__main__":
    sys.exit(main())
