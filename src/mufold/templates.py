import gzip
import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np
from biotite.structure import AtomArray, filter_amino_acids, filter_polymer, get_residue_starts

__all__ = ["Template", "place_residues", "query_positions", "template_chain"]


def _read_structure(
    path: Path,
    *,
    altloc: Literal["first", "occupancy", "all"] = "occupancy",
    use_author_fields: bool = True,
) -> AtomArray:
    from biotite.structure.io import pdb as pdb_io
    from biotite.structure.io import pdbx

    suffixes = [s.lower() for s in path.suffixes]
    gzipped = bool(suffixes and suffixes[-1] == ".gz")
    ext = suffixes[-2] if gzipped and len(suffixes) >= 2 else (suffixes[-1] if suffixes else "")
    if ext == ".bcif":
        if gzipped:
            with gzip.open(path, "rb") as handle:
                bcif = pdbx.BinaryCIFFile.read(io.BytesIO(handle.read()))
        else:
            bcif = pdbx.BinaryCIFFile.read(path)
        atoms = pdbx.get_structure(bcif, model=1, altloc=altloc, use_author_fields=use_author_fields)
    elif ext in (".cif", ".mmcif"):
        if gzipped:
            with gzip.open(path, "rt") as handle:
                cif = pdbx.CIFFile.read(io.StringIO(handle.read()))
        else:
            cif = pdbx.CIFFile.read(path)
        atoms = pdbx.get_structure(cif, model=1, altloc=altloc, use_author_fields=use_author_fields)
    else:
        if gzipped:
            with gzip.open(path, "rt") as handle:
                pdb = pdb_io.PDBFile.read(io.StringIO(handle.read()))
        else:
            pdb = pdb_io.PDBFile.read(path)
        atoms = pdb.get_structure(model=1, altloc=altloc)
    assert isinstance(atoms, AtomArray)
    return atoms


@dataclass(frozen=True, slots=True, eq=False)
class Template:
    atoms: AtomArray
    chain_id: str
    residue_map: Mapping[int, int] | None = None
    force: bool = False
    threshold: float | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.atoms, AtomArray):
            raise TypeError(f"template atoms must be a biotite AtomArray, not {type(self.atoms).__name__}")
        if not isinstance(self.chain_id, str) or not self.chain_id:
            raise ValueError("template chain_id must be a non-empty string")
        if self.residue_map is not None:
            object.__setattr__(self, "residue_map", MappingProxyType(dict(self.residue_map)))
        if self.threshold is not None:
            if (
                isinstance(self.threshold, bool)
                or not isinstance(self.threshold, (int, float))
                or not math.isfinite(self.threshold)
                or self.threshold <= 0
            ):
                raise ValueError(f"template threshold must be a positive finite number, got {self.threshold!r}")
            object.__setattr__(self, "threshold", float(self.threshold))
        if self.force and self.threshold is None:
            raise ValueError("template with force=True must specify a threshold")

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        chain_id: str,
        *,
        residue_map: Mapping[int, int] | None = None,
        altloc: Literal["first", "occupancy", "all"] = "occupancy",
        use_author_fields: bool = True,
        force: bool = False,
        threshold: float | None = None,
        name: str | None = None,
    ) -> "Template":
        file_path = Path(path)
        atoms = _read_structure(file_path, altloc=altloc, use_author_fields=use_author_fields)
        name_lower = file_path.name.lower()
        gz_exts = (".cif.gz", ".mmcif.gz", ".pdb.gz", ".bcif.gz")
        stem = Path(file_path.stem).stem if name_lower.endswith(gz_exts) else file_path.stem
        return cls(
            atoms=atoms,
            chain_id=chain_id,
            residue_map=residue_map,
            force=force,
            threshold=threshold,
            name=stem if name is None else name,
        )


def template_chain(atoms: AtomArray, chain_id: str) -> AtomArray:
    chain = atoms[atoms.chain_id == chain_id]
    chain = chain[filter_amino_acids(chain) & filter_polymer(chain, min_size=2, pol_type="peptide")]
    if not len(chain):
        raise ValueError(f"the template has no amino-acid chain {chain_id!r}")
    if "ins_code" in chain.get_annotation_categories() and (chain.ins_code != "").any():
        raise ValueError(f"template chain {chain_id!r} has insertion codes: renumber it")
    starts = get_residue_starts(chain, add_exclusive_stop=True)
    residue = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    _, counts = np.unique(np.char.add(residue.astype(str), "|" + chain.atom_name.astype(str)), return_counts=True)
    if (counts > 1).any():
        raise ValueError(
            f"template chain {chain_id!r} has residues with two atoms of one name: read it with one alternate location"
        )
    return chain


def query_positions(
    numbers: Sequence[int] | np.ndarray, length: int, *, residue_map: Mapping[int, int] | None = None
) -> np.ndarray:
    numbers = np.asarray(numbers, np.int64)
    if len(np.unique(numbers)) != len(numbers):
        repeated = sorted({int(n) for n in numbers if (numbers == n).sum() > 1})
        raise ValueError(f"template residue numbers {repeated[:5]} repeat: renumber the chain")
    if residue_map is None:
        positions = numbers - 1
        outside = numbers[(positions < 0) | (positions >= length)]
        if len(outside):
            raise ValueError(
                f"template residues {outside[:5].tolist()} are outside the query's {length} residues when placed by "
                "number: give a residue_map"
            )
        return positions
    targets = np.array(list(residue_map.values()), np.int64)
    if ((targets < 0) | (targets >= length)).any():
        raise ValueError(f"the residue map places residues outside the query's {length} positions")
    if len(np.unique(targets)) != len(targets):
        raise ValueError("the residue map places two template residues at one query position")
    positions = np.array([residue_map.get(int(n), -1) for n in numbers], np.int64)
    if not (positions >= 0).any():
        raise ValueError("the residue map places no template residue: are its keys the structure's residue numbers?")
    return positions


def place_residues(
    atoms: AtomArray, chain_id: str, length: int, *, residue_map: Mapping[int, int] | None = None
) -> list[tuple[int, AtomArray]]:
    chain = template_chain(atoms, chain_id)
    starts = get_residue_starts(chain, add_exclusive_stop=True)
    positions = query_positions(chain.res_id[starts[:-1]], length, residue_map=residue_map)
    placed = [
        (int(position), chain[start:stop])
        for position, start, stop in zip(positions, starts[:-1], starts[1:], strict=True)
        if position >= 0
    ]
    return sorted(placed, key=lambda pair: pair[0])
