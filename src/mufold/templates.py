import gzip
import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np
from biotite.structure import AtomArray, filter_amino_acids, filter_polymer, get_residue_starts

__all__ = ["StructureFormat", "Template", "place_residues", "query_positions", "template_chain"]

type StructureFormat = Literal["pdb", "cif", "mmcif", "bcif", "pdb.gz", "cif.gz", "mmcif.gz", "bcif.gz"]

_GZIP_MAGIC = b"\x1f\x8b"


def _read_structure_bytes(
    data: bytes | bytearray | memoryview,
    format: str,
    *,
    altloc: Literal["first", "occupancy", "all"] = "occupancy",
    use_author_fields: bool = True,
) -> AtomArray:
    from biotite.structure.io import pdb as pdb_io
    from biotite.structure.io import pdbx

    raw = bytes(data)
    fmt = format.strip().lower().lstrip(".")
    if fmt.endswith(".gz"):
        raw = gzip.decompress(raw)
        fmt = fmt[:-3]
    elif raw[:2] == _GZIP_MAGIC:
        raw = gzip.decompress(raw)

    if fmt == "bcif":
        bcif = pdbx.BinaryCIFFile.read(io.BytesIO(raw))
        atoms = pdbx.get_structure(bcif, model=1, altloc=altloc, use_author_fields=use_author_fields)
    elif fmt in ("cif", "mmcif"):
        cif = pdbx.CIFFile.read(io.StringIO(raw.decode("utf-8")))
        atoms = pdbx.get_structure(cif, model=1, altloc=altloc, use_author_fields=use_author_fields)
    elif fmt == "pdb":
        pdb = pdb_io.PDBFile.read(io.StringIO(raw.decode("utf-8")))
        atoms = pdb.get_structure(model=1, altloc=altloc)
    else:
        raise ValueError(
            f"unsupported template format {format!r}; expected one of 'pdb', 'cif', 'mmcif', 'bcif' (optionally '.gz')"
        )
    assert isinstance(atoms, AtomArray)
    return atoms


@dataclass(frozen=True, slots=True, eq=False)
class Template:
    atoms: AtomArray
    chain_id: str = ""
    residue_map: Mapping[int, int] | None = None
    force: bool = False
    threshold: float | None = None
    name: str | None = None

    template_chain_id: str | None = field(default=None, kw_only=True)
    numbering: Literal["author", "label"] = field(default="author", kw_only=True)

    def __post_init__(self) -> None:
        if self.template_chain_id is not None:
            if self.chain_id and self.template_chain_id != self.chain_id:
                raise ValueError("conflicting chain_id and template_chain_id")
            object.__setattr__(self, "chain_id", self.template_chain_id)
        object.__setattr__(self, "template_chain_id", self.chain_id)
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
    def from_bytes(
        cls,
        data: bytes | bytearray | memoryview,
        chain_id: str,
        format: StructureFormat,
        *,
        residue_map: Mapping[int, int] | None = None,
        altloc: Literal["first", "occupancy", "all"] = "occupancy",
        use_author_fields: bool = True,
        force: bool = False,
        threshold: float | None = None,
        name: str | None = None,
    ) -> "Template":
        atoms = _read_structure_bytes(data, format, altloc=altloc, use_author_fields=use_author_fields)
        return cls(
            atoms=atoms,
            chain_id=chain_id,
            numbering="author" if use_author_fields else "label",
            residue_map=residue_map,
            force=force,
            threshold=threshold,
            name=name,
        )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        chain_id: str = "",
        *,
        template_chain_id: str | None = None,
        residue_map: Mapping[int, int] | None = None,
        altloc: Literal["first", "occupancy", "all"] = "occupancy",
        use_author_fields: bool = True,
        force: bool = False,
        threshold: float | None = None,
        name: str | None = None,
    ) -> "Template":
        if template_chain_id is not None:
            if chain_id and chain_id != template_chain_id:
                raise ValueError("conflicting chain_id and template_chain_id")
            chain_id = template_chain_id
        file_path = Path(path)
        suffixes = [s.lower() for s in file_path.suffixes]
        gzipped = bool(suffixes and suffixes[-1] == ".gz")
        ext = suffixes[-2] if gzipped and len(suffixes) >= 2 else (suffixes[-1] if suffixes else "")
        fmt: StructureFormat = "bcif" if ext == ".bcif" else "cif" if ext in (".cif", ".mmcif") else "pdb"
        name_lower = file_path.name.lower()
        gz_exts = (".cif.gz", ".mmcif.gz", ".pdb.gz", ".bcif.gz")
        stem = Path(file_path.stem).stem if name_lower.endswith(gz_exts) else file_path.stem
        return cls.from_bytes(
            file_path.read_bytes(),
            chain_id,
            fmt,
            residue_map=residue_map,
            altloc=altloc,
            use_author_fields=use_author_fields,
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
