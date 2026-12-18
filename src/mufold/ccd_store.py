"""One shared store of every Chemical Component Dictionary entry, built from wwPDB's ``components.cif.gz``.

Build::

    curl -O https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz
    python -m mufold.ccd_store components.cif.gz weights/ccd/ccd.npz --workers 10
"""

import argparse
import contextlib
import functools
import json
import os
import time
import zlib
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from mufold.ccd import (
    ATOMIC_NUMBERS,
    BOND_ORDER_AROMATIC,
    BOND_ORDER_DOUBLE,
    BOND_ORDER_QUADRUPLE,
    BOND_ORDER_SINGLE,
    BOND_ORDER_TRIPLE,
    Component,
    ComponentRecord,
    read_components,
)

__all__ = [
    "CCD_URL",
    "FORMAT_VERSION",
    "SharedStore",
    "build",
    "build_entry",
    "default_store_path",
    "shared_store",
]

CCD_URL = "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz"
FORMAT_VERSION = 1
DEFAULT_SEED = 42

# Maps (bond_order, aromatic) to Biotite-compatible BondType integer codes.
_BOND_TYPE_MAP: dict[tuple[int, bool], int] = {
    (BOND_ORDER_SINGLE, False): 1,
    (BOND_ORDER_DOUBLE, False): 2,
    (BOND_ORDER_TRIPLE, False): 3,
    (BOND_ORDER_QUADRUPLE, False): 4,
    (BOND_ORDER_SINGLE, True): 5,
    (BOND_ORDER_DOUBLE, True): 6,
    (BOND_ORDER_TRIPLE, True): 7,
    (BOND_ORDER_AROMATIC, False): 9,
    (BOND_ORDER_AROMATIC, True): 9,
}


@dataclass(frozen=True, slots=True)
class Entry:
    """One built component: CCD tables, metadata, and reference conformers."""

    component: Component  # coord/mask: the CCD's own coordinates
    conformers: np.ndarray  # [c, n, 3] float32
    mask: np.ndarray  # [n] bool: atoms the conformers place
    source: str
    bond_aromatic: np.ndarray  # [b] bool, aligned with component.bonds
    formula: str = "?"
    synonyms: str = "?"
    formula_weight: str = "?"
    release_status: str = "?"


def _embed(binary: bytes, *, num_conformers: int, seed: int, timeout: int, random_coords: bool) -> np.ndarray:
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdDistGeom, rdForceFieldHelpers

    blocker = rdBase.BlockLogs()  # noqa: F841
    mol = Chem.Mol(binary)  # ty: ignore[no-matching-overload]
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = int(seed)
    params.timeout = int(timeout)
    params.useRandomCoords = random_coords
    params.numThreads = 1
    ids = list(rdDistGeom.EmbedMultipleConfs(mol, numConfs=num_conformers, params=params))
    if not ids:
        return np.zeros((0, mol.GetNumAtoms(), 3), np.float32)
    with contextlib.suppress(RuntimeError, ValueError):
        rdForceFieldHelpers.UFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=1000)
    xyz = np.stack([np.asarray(mol.GetConformer(i).GetPositions(), np.float32) for i in ids])
    return xyz[np.isfinite(xyz).all(axis=(1, 2))]


def _align_bond_aromatic(comp: Component, record: ComponentRecord) -> np.ndarray:
    if not len(comp.bonds) or not record.bond_aromatic:
        return np.zeros(len(comp.bonds), dtype=bool)
    pos = {str(atom): i for i, atom in enumerate(comp.atom_name)}
    arom: dict[tuple[int, int], bool] = {}
    for (a, b), is_arom in zip(record.bonds, record.bond_aromatic, strict=True):
        if a in pos and b in pos and pos[a] != pos[b]:
            i, j = pos[a], pos[b]
            arom.setdefault((min(i, j), max(i, j)), bool(is_arom))
    return np.array([arom.get((int(i), int(j)), False) for i, j in comp.bonds], dtype=bool)


def build_entry(
    code: str,
    record: ComponentRecord,
    *,
    num_conformers: int = 1,
    seed: int = DEFAULT_SEED,
    timeout: int = 30,
) -> Entry:
    """Build one component's tables and conformers; raises if the CCD record cannot be read."""
    comp = Component.from_record(code, record, generate_conformer=False)
    assert comp.rdkit_binary is not None
    n = len(comp)
    heavy = comp.heavy_mask()
    ccd_complete = bool(comp.mask[heavy].all()) if heavy.any() else bool(comp.mask.all())
    if n == 1:
        conformers, source = np.zeros((1, 1, 3), np.float32), "computed"
    else:
        conformers = np.zeros((0, n, 3), np.float32)
        with contextlib.suppress(RuntimeError, ValueError):
            conformers = _embed(
                comp.rdkit_binary, num_conformers=num_conformers, seed=seed, timeout=timeout, random_coords=False
            )
        if len(conformers):
            source = "computed"
        elif ccd_complete:
            conformers, source = comp.coord[None].astype(np.float32), "ccd"
        else:
            with contextlib.suppress(RuntimeError, ValueError):
                conformers = _embed(
                    comp.rdkit_binary, num_conformers=num_conformers, seed=seed, timeout=timeout, random_coords=True
                )
            source = "computed_random" if len(conformers) else "none"
    mask = comp.mask.copy() if source == "ccd" else (np.zeros(n, bool) if source == "none" else np.ones(n, bool))
    return Entry(
        component=comp,
        conformers=conformers,
        mask=mask,
        source=source,
        bond_aromatic=_align_bond_aromatic(comp, record),
        formula=record.formula or "?",
        synonyms=record.synonyms or "?",
        formula_weight=record.formula_weight or "?",
        release_status=record.release_status or "?",
    )


def _build_one(args: tuple[str, ComponentRecord, int, int, int]) -> tuple[str, Entry | None, str | None, float]:
    code, record, num_conformers, seed, timeout = args
    start = time.perf_counter()
    try:
        return (
            code,
            build_entry(code, record, num_conformers=num_conformers, seed=seed, timeout=timeout),
            None,
            (time.perf_counter() - start),
        )
    except Exception as error:  # one unreadable record must not stop the build
        return code, None, f"{type(error).__name__}: {error}", time.perf_counter() - start


def _concat(parts: list[np.ndarray], *, dtype: Any, shape: tuple[int, ...] = (0,)) -> np.ndarray:
    return np.concatenate(parts).astype(dtype, copy=False) if parts else np.empty(shape, dtype=dtype)


def _offsets(lengths: Sequence[int]) -> np.ndarray:
    out = np.empty(len(lengths) + 1, dtype=np.int64)
    out[0] = 0
    if lengths:
        out[1:] = np.cumsum(lengths, dtype=np.int64)
    return out


def _ascii(values: Sequence[str]) -> np.ndarray:
    return np.asarray([s.encode("ascii") for s in values], dtype="S") if values else np.empty(0, dtype="S1")


def _pack_utf8(values: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    encoded = [s.encode("utf-8") for s in values]
    return np.frombuffer(b"".join(encoded), dtype=np.uint8), _offsets([len(b) for b in encoded])


def pack(entries: dict[str, Entry]) -> dict[str, np.ndarray]:
    """Pack `entries` into compact contiguous NumPy arrays, sorted by CCD code."""
    codes = sorted(entries)
    items = [entries[c] for c in codes]
    comps = [e.component for e in items]
    n_atoms = [len(c) for c in comps]
    n_conf = [len(e.conformers) for e in items]
    blobs = [zlib.compress(c.rdkit_binary or b"", 9) for c in comps]

    arrays: dict[str, np.ndarray] = {
        "codes": _ascii(codes),
        "atom_offsets": _offsets(n_atoms),
        "bond_offsets": _offsets([len(c.bonds) for c in comps]),
        "coord_offsets": _offsets([c * n for c, n in zip(n_conf, n_atoms, strict=True)]),
        "rdkit_offsets": _offsets([len(b) for b in blobs]),
        "conformer_counts": np.asarray(n_conf, dtype=np.int32),
        "atom_name": _ascii([s for c in comps for s in c.atom_name.tolist()]),
        "element": _ascii([s for c in comps for s in c.element.tolist()]),
        "charge": _concat([c.charge for c in comps], dtype=np.int8),
        "leaving": _concat([c.leaving for c in comps], dtype=bool),
        "mask": _concat([e.mask for e in items], dtype=bool),
        "ccd_coord": _concat([c.coord for c in comps], dtype=np.float32, shape=(0, 3)),
        "ccd_mask": _concat([c.mask for c in comps], dtype=bool),
        "conformers": _concat([e.conformers.reshape(-1, 3) for e in items], dtype=np.float32, shape=(0, 3)),
        "bonds": _concat([np.asarray(c.bonds, np.int32).reshape(-1, 2) for c in comps], dtype=np.int32, shape=(0, 2)),
        "bond_order": _concat(
            [
                c.bond_order if c.bond_order is not None else np.full(len(c.bonds), BOND_ORDER_SINGLE, np.int8)
                for c in comps
            ],
            dtype=np.int8,
        ),
        "bond_aromatic": _concat([e.bond_aromatic for e in items], dtype=bool),
        "rdkit": np.frombuffer(b"".join(blobs), dtype=np.uint8),
        "one_letter_code": _ascii([c.one_letter_code or "" for c in comps]),
        "release_status": _ascii([e.release_status for e in items]),
        "conformer_source": _ascii([e.source for e in items]),
    }
    for col, values in (
        ("comp_type", [c.comp_type for c in comps]),
        ("name", [c.name or "?" for c in comps]),
        ("synonyms", [e.synonyms for e in items]),
        ("formula", [e.formula for e in items]),
        ("formula_weight", [e.formula_weight for e in items]),
    ):
        arrays[col], arrays[f"{col}_offsets"] = _pack_utf8(values)
    return arrays


class SharedStore:
    """In-memory CCD store loaded from ``ccd.npz``."""

    def __init__(self, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
        self._a = arrays
        self.meta = meta
        self._index = {self._decode(c): i for i, c in enumerate(arrays["codes"])}
        self._component_cached = functools.lru_cache(maxsize=4096)(self._build_component)

    @staticmethod
    def _decode(value: Any) -> str:
        return value.decode("ascii") if isinstance(value, (bytes, np.bytes_)) else str(value)

    @classmethod
    def open(cls, path: Path | str) -> "SharedStore":
        from tensorferry import load_arrays

        arrays = dict(load_arrays(path).result())
        meta = json.loads(str(arrays.pop("meta")))
        if meta.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"{path}: store format {meta.get('format_version')}, expected {FORMAT_VERSION}")
        return cls(arrays, meta)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.partial")
        with tmp.open("wb") as fh:
            np.savez_compressed(fh, allow_pickle=False, meta=np.asarray(json.dumps(self.meta)), **self._a)
        tmp.replace(path)

    def __contains__(self, code: object) -> bool:
        return code in self._index

    def __len__(self) -> int:
        return len(self._index)

    @property
    def codes(self) -> list[str]:
        return list(self._index)

    def _span(self, name: str, code: str) -> slice:
        i = self._index[code]
        offsets = self._a[name]
        return slice(int(offsets[i]), int(offsets[i + 1]))

    def _text(self, col: str, code: str) -> str:
        return self._a[col][self._span(f"{col}_offsets", code)].tobytes().decode("utf-8")

    def comp_type(self, code: str) -> str:
        return self._text("comp_type", code) if code in self._index else ""

    def chem_comp_meta(self, code: str) -> dict[str, str]:
        """``_chem_comp`` metadata fields used by mmCIF/BinaryCIF writers ('?' for unknown codes)."""
        if code not in self._index:
            return dict.fromkeys(("type", "name", "pdbx_synonyms", "formula", "formula_weight"), "?")
        return {
            "type": self._text("comp_type", code),
            "name": self._text("name", code),
            "pdbx_synonyms": self._text("synonyms", code),
            "formula": self._text("formula", code),
            "formula_weight": self._text("formula_weight", code),
        }

    def conformer_source(self, code: str) -> str:
        return self._decode(self._a["conformer_source"][self._index[code]])

    def release_status(self, code: str) -> str:
        return self._decode(self._a["release_status"][self._index[code]])

    def atom_names(self, code: str) -> np.ndarray:
        return self._a["atom_name"][self._span("atom_offsets", code)].astype(str)

    def residue_chemistry(self, code: str) -> dict[str, tuple[int, int]]:
        """Atom names mapped to ``(atomic_number, formal_charge)``; empty dict for unknown codes."""
        if code not in self._index:
            return {}
        atoms = self._span("atom_offsets", code)
        return {
            str(atom): (1 if el in ("D", "T") else ATOMIC_NUMBERS.get(el, 0), int(charge))
            for atom, el, charge in zip(
                self._a["atom_name"][atoms].astype(str),
                self._a["element"][atoms].astype(str),
                self._a["charge"][atoms],
                strict=True,
            )
        }

    def residue_bonds(self, code: str) -> dict[tuple[str, str], int]:
        """Intra-residue bonds as ``{(atom_a, atom_b): bond_type_code}`` in CIF atom-table order."""
        if code not in self._index:
            return {}
        names = self.atom_names(code)
        span = self._span("bond_offsets", code)
        return {
            (str(names[i]), str(names[j])): _BOND_TYPE_MAP.get((int(order), bool(arom)), 0)
            for (i, j), order, arom in zip(
                self._a["bonds"][span], self._a["bond_order"][span], self._a["bond_aromatic"][span], strict=True
            )
        }

    def conformers(self, code: str) -> np.ndarray:
        """``[c, n, 3]`` float32 reference conformers; ``c`` is 0 when nothing could place the atoms."""
        atom_span = self._span("atom_offsets", code)
        n = atom_span.stop - atom_span.start
        c = int(self._a["conformer_counts"][self._index[code]])
        return np.array(self._a["conformers"][self._span("coord_offsets", code)]).reshape(c, n, 3)

    def conformer_mask(self, code: str) -> np.ndarray:
        """``[n]`` bool: the atoms every conformer places."""
        return np.array(self._a["mask"][self._span("atom_offsets", code)])

    def rdkit_binary(self, code: str) -> bytes:
        return zlib.decompress(self._a["rdkit"][self._span("rdkit_offsets", code)].tobytes())

    def component(self, code: str, conformer: int = 0) -> Component:
        """`code` with conformer `conformer` as its coordinates, else the CCD's own where there is none."""
        return self._component_cached(code, conformer)

    def _build_component(self, code: str, conformer: int) -> Component:
        atoms, bonds = self._span("atom_offsets", code), self._span("bond_offsets", code)
        conformers = self.conformers(code)
        if len(conformers):
            coord, mask = conformers[min(conformer, len(conformers) - 1)], self.conformer_mask(code)
        else:
            coord, mask = self._a["ccd_coord"][atoms], self._a["ccd_mask"][atoms]
        raw_name = self._text("name", code)
        raw_formula = self._text("formula", code)
        return Component(
            code=code,
            atom_name=self._a["atom_name"][atoms].astype(str),
            element=self._a["element"][atoms].astype(str),
            charge=self._a["charge"][atoms],
            coord=coord,
            mask=mask,
            leaving=self._a["leaving"][atoms],
            bonds=self._a["bonds"][bonds],
            bond_order=self._a["bond_order"][bonds],
            rdkit_binary=self.rdkit_binary(code) or None,
            comp_type=self._text("comp_type", code),
            name=None if raw_name == "?" else raw_name,
            formula=None if raw_formula == "?" else raw_formula,
            one_letter_code=self._decode(self._a["one_letter_code"][self._index[code]]) or None,
        )

    def ccd_coordinates(self, code: str) -> tuple[np.ndarray, np.ndarray]:
        """The CCD's ideal (else model) coordinates and the mask of atoms that have them."""
        atoms = self._span("atom_offsets", code)
        return np.array(self._a["ccd_coord"][atoms]), np.array(self._a["ccd_mask"][atoms])

    def rdkit(self, code: str, *, conformers: bool = True) -> Any:
        """The RDKit molecule, hydrogens included, with every conformer attached as ids ``0..c-1``."""
        from rdkit import Chem
        from rdkit.Geometry import Point3D

        mol = Chem.Mol(self.rdkit_binary(code))  # ty: ignore[no-matching-overload]
        if conformers:
            prop = "Computed" if self.conformer_source(code) != "ccd" else "Ideal"
            for c, xyz in enumerate(self.conformers(code)):
                conf = Chem.Conformer(mol.GetNumAtoms())
                conf.SetId(c)
                for i, (x, y, z) in enumerate(xyz.astype(np.float64).tolist()):
                    conf.SetAtomPosition(i, Point3D(x, y, z))
                conf.SetProp("name", prop)
                mol.AddConformer(conf, assignId=False)
        return mol


def default_store_path() -> Path | str:
    from mufold.weights import path

    return os.environ.get("MUFOLD_CCD") or path("ccd", "ccd.npz")


@functools.cache
def _open_cached(key: str) -> SharedStore:
    return SharedStore.open(key)


def shared_store(path: Path | str | None = None) -> SharedStore:
    """The shared store, cached by resolved path/URI (respects ``MUFOLD_CCD`` changes)."""
    resolved = default_store_path() if path is None else path
    key = resolved if isinstance(resolved, str) and "://" in resolved else str(Path(resolved).resolve())
    return _open_cached(key)


def build(
    source: Path | str,
    destination: Path | str,
    *,
    workers: int = 1,
    num_conformers: int = 1,
    seed: int = DEFAULT_SEED,
    timeout: int = 30,
    codes: Iterable[str] | None = None,
    progress: Any = print,
) -> SharedStore:
    """Build the store from ``components.cif[.gz]`` at `source` and write it to `destination`."""
    import rdkit

    source, destination = Path(source), Path(destination)
    start = time.perf_counter()
    records = read_components(source)
    if codes is not None:
        wanted = set(codes)
        records = {c: r for c, r in records.items() if c in wanted}
    jobs = [(c, records[c], num_conformers, seed, timeout) for c in sorted(records)]
    total = len(jobs)
    if progress:
        progress(f"read {total} components in {time.perf_counter() - start:.0f}s")
    del records

    entries: dict[str, Entry] = {}
    failures: dict[str, str] = {}
    slow: list[tuple[str, float]] = []

    with contextlib.ExitStack() as stack:
        if workers > 1:
            pool = stack.enter_context(get_context("spawn").Pool(workers))
            results: Iterable[tuple[str, Entry | None, str | None, float]] = pool.imap_unordered(
                _build_one, jobs, chunksize=16
            )
        else:
            results = map(_build_one, jobs)
        for i, (code, entry, error, seconds) in enumerate(results, start=1):
            if entry is None:
                failures[code] = error or "?"
            else:
                entries[code] = entry
            if seconds > 30:
                slow.append((code, round(seconds, 1)))
            if progress and i % 5000 == 0:
                progress(f"  {i}/{total} in {time.perf_counter() - start:.0f}s")
    del jobs

    meta = {
        "format_version": FORMAT_VERSION,
        "source": str(source),
        "source_url": CCD_URL,
        "built": time.strftime("%Y-%m-%d"),
        "rdkit_version": rdkit.__version__,
        "num_conformers": num_conformers,
        "seed": seed,
        "embed_timeout_s": timeout,
        "failures": dict(sorted(failures.items())),
        "slow": sorted(slow, key=lambda s: -s[1])[:50],
    }
    store = SharedStore(pack(entries), meta)
    del entries
    store.save(destination)
    if progress:
        sources = Counter(store._decode(v) for v in store._a["conformer_source"])
        progress(
            f"wrote {destination}: {len(store)} components, {destination.stat().st_size / 1e6:.0f} MB, "
            f"{time.perf_counter() - start:.0f}s; conformers {dict(sources)}; {len(failures)} unreadable"
        )
    return store


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help=f"components.cif or components.cif.gz ({CCD_URL})")
    parser.add_argument("destination", type=Path, help="store file to write (.npz)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--conformers", type=int, default=1, help="conformers per component")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RDKit seed, a positive integer")
    parser.add_argument("--timeout", type=int, default=30, help="seconds per RDKit embedding attempt")
    args = parser.parse_args(argv)
    build(
        args.source,
        args.destination,
        workers=args.workers,
        num_conformers=args.conformers,
        seed=args.seed,
        timeout=args.timeout,
        progress=functools.partial(print, flush=True),
    )


if __name__ == "__main__":
    main()
