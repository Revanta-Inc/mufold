import argparse
import functools
import hashlib
import json
import os
import pickle
import zlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mufold.models.boltz2.data import const

__all__ = [
    "CCDMol",
    "MolStore",
    "convert_mols",
    "default_store_path",
    "mol_store",
    "verify",
]

# 2: one .npz file (1 was a directory of .npy files).
FORMAT_VERSION = 2

# Drop pickled, training-only molecule properties from the inference store.
_TRAINING_ONLY_PROPS = (
    "symmetries",
    "pb_edge_index",
    "pb_upper_bounds",
    "pb_lower_bounds",
    "pb_bond_mask",
    "pb_angle_mask",
    "chiral_atom_index",
    "chiral_check_mask",
    "chiral_atom_orientations",
    "stereo_bond_index",
    "stereo_check_mask",
    "stereo_bond_orientations",
    "aromatic_5_ring_index",
    "aromatic_6_ring_index",
    "planar_double_bond_index",
)

_ARRAYS = (
    "codes",
    "atom_offsets",
    "bond_offsets",
    "conformer_counts",
    "conformer_offsets",
    "coord_offsets",
    "rdkit_offsets",
    "atom_name",
    "alt_name",
    "element",
    "charge",
    "chirality",
    "leaving",
    "bond_atoms",
    "bond_type",
    "bond_stereo",
    "conformer_name",
    "conformers",
    "rdkit",
)


def _chirality_id(atom: Any) -> int:
    unk = const.chirality_type_ids[const.unk_chirality_type]
    return const.chirality_type_ids.get(str(atom.GetChiralTag()), unk)


def _bond_type_id(bond: Any) -> int:
    unk = const.bond_type_ids[const.unk_bond_type]
    return const.bond_type_ids.get(bond.GetBondType().name, unk)


@dataclass(frozen=True)
class CCDMol:
    code: str
    atom_name: np.ndarray  # [n] str
    alt_name: np.ndarray  # [n] str
    element: np.ndarray  # [n] atomic number
    charge: np.ndarray  # [n] formal charge
    chirality: np.ndarray  # [n] Boltz chirality id
    leaving: np.ndarray  # [n] bool
    bond_atoms: np.ndarray  # [b, 2]
    bond_type: np.ndarray  # [b] Boltz bond type id
    bond_stereo: np.ndarray  # [b] rdkit BondStereo value
    conformers: np.ndarray  # [c, n, 3] float32, conformer-id order
    conformer_name: np.ndarray  # [c] str
    binary: bytes | None = None

    @property
    def num_atoms(self) -> int:
        return len(self.atom_name)

    @functools.cached_property
    def name_to_index(self) -> dict[str, int]:
        return {str(name): i for i, name in enumerate(self.atom_name)}

    def rdkit(self, *, conformers: bool = False) -> Any:
        from rdkit import Chem
        from rdkit.Geometry import Point3D

        if self.binary is None:
            raise ValueError(f"{self.code}: no RDKit binary stored")
        mol = Chem.Mol(self.binary)  # ty: ignore[no-matching-overload]  (Mol(bytes) is valid)
        if conformers:
            for c, xyz in enumerate(self.conformers):
                conf = Chem.Conformer(self.num_atoms)
                conf.SetId(c)
                for i, (x, y, z) in enumerate(xyz.astype(np.float64)):
                    conf.SetAtomPosition(i, Point3D(x, y, z))
                if self.conformer_name[c]:
                    conf.SetProp("name", str(self.conformer_name[c]))
                mol.AddConformer(conf, assignId=False)
        return mol

    @classmethod
    def from_rdkit(cls, code: str, mol: Any, *, keep_binary: bool = True) -> "CCDMol":
        from rdkit import Chem

        atoms = list(mol.GetAtoms())
        bonds = list(mol.GetBonds())
        conformers = list(mol.GetConformers())
        conf_ids = [int(c.GetId()) for c in conformers]
        if conf_ids != list(range(len(conf_ids))):
            raise ValueError(f"{code}: conformer ids {conf_ids} are not 0..n-1")
        xyz = np.zeros((len(conformers), len(atoms), 3), np.float32)
        for c, conf in enumerate(conformers):
            if len(atoms):
                xyz[c] = np.asarray(conf.GetPositions(), np.float64).astype(np.float32)
        binary = None
        if keep_binary:
            bare = Chem.Mol(mol)
            bare.RemoveAllConformers()
            for prop in _TRAINING_ONLY_PROPS:
                if bare.HasProp(prop):
                    bare.ClearProp(prop)
            binary = bare.ToBinary(Chem.PropertyPickleOptions.AllProps)

        def prop(atom: Any, key: str, default: str = "") -> str:
            return atom.GetProp(key) if atom.HasProp(key) else default

        return cls(
            code=code,
            atom_name=np.asarray([prop(a, "name") for a in atoms], dtype=str),
            alt_name=np.asarray([prop(a, "alt_name") for a in atoms], dtype=str),
            element=np.asarray([a.GetAtomicNum() for a in atoms], np.int16),
            charge=np.asarray([a.GetFormalCharge() for a in atoms], np.int8),
            chirality=np.asarray([_chirality_id(a) for a in atoms], np.int8),
            leaving=np.asarray([int(prop(a, "leaving_atom", "0")) != 0 for a in atoms], bool),
            bond_atoms=np.asarray([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in bonds], np.int32).reshape(-1, 2),
            bond_type=np.asarray([_bond_type_id(b) for b in bonds], np.int8),
            bond_stereo=np.asarray([int(b.GetStereo()) for b in bonds], np.int8),
            conformers=xyz,
            conformer_name=np.asarray([c.GetProp("name") if c.HasProp("name") else "" for c in conformers], dtype=str),
            binary=binary,
        )


class MolStore:
    """The converted ``.npz``, in memory; ``store[code]`` -> :class:`CCDMol`."""

    def __init__(self, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
        self._a = arrays
        self.meta = meta
        self._index = {str(c): i for i, c in enumerate(arrays["codes"])}

    @classmethod
    def open(cls, path: Path | str) -> "MolStore":
        from tensorferry import is_url, load_arrays

        if not is_url(path) and Path(path).is_dir():
            raise ValueError(
                f"{path} is a directory: the store is now one .npz file (format "
                f"{FORMAT_VERSION}); reconvert with python -m mufold.models.boltz2.data.mols"
            )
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
        cs, ce = int(a["conformer_offsets"][i]), int(a["conformer_offsets"][i + 1])
        xs, xe = int(a["coord_offsets"][i]), int(a["coord_offsets"][i + 1])
        rs, re = int(a["rdkit_offsets"][i]), int(a["rdkit_offsets"][i + 1])
        n, c = e - s, int(a["conformer_counts"][i])
        return CCDMol(
            code=code,
            atom_name=a["atom_name"][s:e].astype(str),
            alt_name=a["alt_name"][s:e].astype(str),
            element=np.array(a["element"][s:e]),
            charge=np.array(a["charge"][s:e]),
            chirality=np.array(a["chirality"][s:e]),
            leaving=np.array(a["leaving"][s:e]),
            bond_atoms=np.array(a["bond_atoms"][bs:be]),
            bond_type=np.array(a["bond_type"][bs:be]),
            bond_stereo=np.array(a["bond_stereo"][bs:be]),
            conformers=np.array(a["conformers"][xs:xe]).reshape(c, n, 3),
            conformer_name=a["conformer_name"][cs:ce].astype(str),
            binary=zlib.decompress(a["rdkit"][rs:re].tobytes()),
        )


def default_store_path() -> Path | str:
    from mufold.weights import path

    return os.environ.get("BOLTZ2_MOLS") or path("boltz2", "boltz2_mols.npz")


@functools.cache
def mol_store(path: Path | str | None = None) -> MolStore:
    """The converted store, opened once per process."""
    path = path if path is not None else default_store_path()
    return MolStore.open(path)


# Offline conversion ------------------------------------------------------------------------------


def _read_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def convert_mols(source: Path | str, destination: Path | str) -> MolStore:
    """Convert a directory of ``<CCD>.pkl`` RDKit pickles into the ``.npz`` store `destination`."""
    import rdkit
    from rdkit import Chem, rdBase

    rdBase.DisableLog("rdApp.*")
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    source, destination = Path(source).expanduser(), Path(destination)
    files = sorted(source.glob("*.pkl"))
    if not files:
        raise FileNotFoundError(f"no .pkl files under {source}")

    digest = hashlib.sha256()
    total_bytes = 0
    cols: dict[str, list] = {name: [] for name in _ARRAYS}
    atom_n, bond_n, conf_n, coord_n, blob_n = [0], [0], [0], [0], [0]
    for path in files:
        raw = path.read_bytes()
        digest.update(path.name.encode())
        digest.update(raw)
        total_bytes += len(raw)
        mol = CCDMol.from_rdkit(path.stem, pickle.loads(raw))
        blob = zlib.compress(mol.binary or b"", 9)
        cols["codes"].append(path.stem)
        cols["atom_name"].append(np.char.encode(mol.atom_name.astype(str), "ascii"))
        cols["alt_name"].append(np.char.encode(mol.alt_name.astype(str), "ascii"))
        for name in ("element", "charge", "chirality", "leaving"):
            cols[name].append(getattr(mol, name))
        for name in ("bond_atoms", "bond_type", "bond_stereo", "conformer_name"):
            cols[name].append(getattr(mol, name))
        cols["conformers"].append(mol.conformers.reshape(-1, 3))
        cols["rdkit"].append(np.frombuffer(blob, np.uint8))
        cols["conformer_counts"].append(len(mol.conformers))
        atom_n.append(atom_n[-1] + mol.num_atoms)
        bond_n.append(bond_n[-1] + len(mol.bond_type))
        conf_n.append(conf_n[-1] + len(mol.conformers))
        coord_n.append(coord_n[-1] + len(mol.conformers) * mol.num_atoms)
        blob_n.append(blob_n[-1] + len(blob))

    names = {k: np.concatenate(cols[k]) for k in ("atom_name", "alt_name")}
    for key, value in names.items():  # S4 would silently truncate; CCD names are <= 4 chars
        if value.dtype.itemsize > 4:
            raise ValueError(f"an {key} is longer than 4 characters")
    arrays = {
        "codes": np.asarray(cols["codes"], dtype="U5"),
        "atom_offsets": np.asarray(atom_n, np.int64),
        "bond_offsets": np.asarray(bond_n, np.int64),
        "conformer_counts": np.asarray(cols["conformer_counts"], np.int32),
        "conformer_offsets": np.asarray(conf_n, np.int64),
        "coord_offsets": np.asarray(coord_n, np.int64),
        "rdkit_offsets": np.asarray(blob_n, np.int64),
        "atom_name": names["atom_name"].astype("S4"),
        "alt_name": names["alt_name"].astype("S4"),
        "element": np.concatenate(cols["element"]).astype(np.int16),
        "charge": np.concatenate(cols["charge"]).astype(np.int8),
        "chirality": np.concatenate(cols["chirality"]).astype(np.int8),
        "leaving": np.concatenate(cols["leaving"]).astype(bool),
        "bond_atoms": np.concatenate(cols["bond_atoms"]).astype(np.int32).reshape(-1, 2),
        "bond_type": np.concatenate(cols["bond_type"]).astype(np.int8),
        "bond_stereo": np.concatenate(cols["bond_stereo"]).astype(np.int8),
        "conformer_name": np.char.encode(np.concatenate(cols["conformer_name"]).astype(str), "ascii").astype("S8"),
        "conformers": np.concatenate(cols["conformers"]).astype(np.float32),
        "rdkit": np.concatenate(cols["rdkit"]).astype(np.uint8),
    }
    meta = {
        "format_version": FORMAT_VERSION,
        "source": str(source),
        "source_files": len(files),
        "source_bytes": total_bytes,
        "source_sha256": digest.hexdigest(),
        "rdkit_version": rdkit.__version__,
        "num_atoms": int(atom_n[-1]),
        "num_conformer_coords": int(coord_n[-1]),
    }
    arrays["meta"] = np.asarray(json.dumps(meta, indent=2))
    # Written next to the destination and renamed, so a reader never sees half a store.
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    with partial.open("wb") as handle:
        np.savez(handle, allow_pickle=False, **arrays)
    partial.replace(destination)
    return MolStore.open(destination)


def _constraint_signature(mol: Any) -> tuple:
    from mufold.models.boltz2.data.constraints import residue_constraints

    idx_map = {i: i for i in range(mol.GetNumAtoms())}
    return tuple((name, t.tobytes()) for name, t in residue_constraints(mol, idx_map).items())


def verify(source: Path | str, store: MolStore, codes: Iterable[str] | None = None, *, sample: int = 500) -> list[str]:
    from rdkit import rdBase

    blocker = rdBase.BlockLogs()  # noqa: F841  (UFF typing warnings from the bounds matrix)
    source = Path(source).expanduser()
    if codes is None:
        rng = np.random.default_rng(0)
        pool = store.codes
        codes = [pool[i] for i in rng.choice(len(pool), min(sample, len(pool)), replace=False)]
    bad = []
    for code in codes:
        ref = _read_pickle(source / f"{code}.pkl")
        mine = store[code]
        expected = CCDMol.from_rdkit(code, ref, keep_binary=False)
        same = all(
            np.array_equal(getattr(expected, f), getattr(mine, f))
            for f in (
                "atom_name",
                "alt_name",
                "element",
                "charge",
                "chirality",
                "leaving",
                "bond_atoms",
                "bond_type",
                "bond_stereo",
                "conformers",
                "conformer_name",
            )
        )
        same = same and _constraint_signature(ref) == _constraint_signature(mine.rdkit())
        if not same:
            bad.append(code)
    return bad


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert ~/.boltz/mols to a pickle-free store.")
    parser.add_argument("source", type=Path, help="directory of <CCD>.pkl files (~/.boltz/mols)")
    parser.add_argument("destination", type=Path, help="store file to write (.npz)")
    parser.add_argument("--verify", type=int, default=500, help="codes to cross-check against the pickles")
    args = parser.parse_args(argv)
    store = convert_mols(args.source, args.destination)
    size = args.destination.stat().st_size / 1e6
    print(f"wrote {args.destination}: {len(store)} molecules, {size:.0f} MB")
    if args.verify:
        bad = verify(args.source, store, sample=args.verify)
        print(f"verified {args.verify} codes against the pickles: {len(bad)} differ {bad[:10]}")
        if bad:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
