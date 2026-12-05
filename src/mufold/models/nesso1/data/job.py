import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from mufold.requests import InputCapabilities, chain_ids, expand_chain_ids

__all__ = ["Entry", "Job", "Ligand", "Protein", "entity_key"]


def _esm_array(esm: Any) -> np.ndarray | None:
    """Validate and normalize an ESM-2 embedding to ``[n_res + 2, dim]`` float32."""
    if esm is None:
        return None
    array = np.asarray(esm, dtype=np.float32)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"esm must be [n_res + 2, dim] (or [1, n_res + 2, dim]), got {array.shape}")
    return array


@dataclass(frozen=True)
class Protein:
    """A protein entity; ``ids`` may name several identical copies."""

    ids: str | Sequence[str]
    sequence: str
    esm: Any = None  # [n_res + 2, dim] ESM-2 final layer, BOS/EOS included

    entity_type = "protein"

    def __post_init__(self) -> None:
        object.__setattr__(self, "ids", chain_ids(self.ids))
        if not self.sequence:
            raise ValueError(f"chain {self.ids}: empty sequence")
        esm = _esm_array(self.esm)
        if esm is not None and esm.shape[0] != len(self.sequence) + 2:
            raise ValueError(
                f"chain {self.ids}: esm has {esm.shape[0]} rows, expected "
                f"{len(self.sequence) + 2} (sequence + BOS + EOS)"
            )
        object.__setattr__(self, "esm", esm)

    @property
    def chain_ids(self) -> tuple[str, ...]:
        return chain_ids(self.ids)


@dataclass(frozen=True)
class Ligand:
    ids: str | Sequence[str]
    smiles: str | None = None
    ccd: str | None = None
    sdf: str | Path | None = None
    conformer: Any = None

    entity_type = "ligand"

    def __post_init__(self) -> None:
        object.__setattr__(self, "ids", chain_ids(self.ids))
        given = [k for k in ("smiles", "ccd", "sdf", "conformer") if getattr(self, k) is not None]
        if given != ["smiles"] and "conformer" in given:
            # Explicit conformers apply only to SMILES inputs.
            if given != ["smiles", "conformer"]:
                raise ValueError(f"chain {self.ids}: conformer only applies to a smiles ligand")
        elif len(given) != 1:
            raise ValueError(f"chain {self.ids}: ligand needs exactly one of 'smiles', 'ccd' or 'sdf', got {given}")

    @property
    def chain_ids(self) -> tuple[str, ...]:
        return chain_ids(self.ids)


type Entry = Protein | Ligand


@dataclass(frozen=True)
class Job:
    sequences: Sequence[Entry]
    name: str = "record"
    affinity_binder: str | None = None

    capabilities: ClassVar[InputCapabilities] = InputCapabilities(frozenset(("protein", "ligand")), smiles=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "sequences", tuple(self.sequences))
        self.capabilities.validate(self.sequences)
        assigned = expand_chain_ids((entry.chain_ids, len(entry.chain_ids)) for entry in self.sequences)
        seen = {name for ids in assigned for name in ids}
        if self.affinity_binder is not None:
            ligand_ids = {c for e in self.sequences if e.entity_type == "ligand" for c in e.chain_ids}
            if self.affinity_binder not in seen:
                raise ValueError(
                    f"affinity_binder {self.affinity_binder!r} does not match any chain id "
                    f"(available chains: {', '.join(sorted(seen)) or '<none>'})"
                )
            if self.affinity_binder not in ligand_ids:
                raise ValueError(
                    f"affinity_binder {self.affinity_binder!r} refers to a protein chain; "
                    "the binder must be a ligand chain"
                )


def _blob_key(value: Any) -> str:
    if isinstance(value, np.ndarray):
        return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
    return hashlib.sha256(value.ToBinary()).hexdigest()


def entity_key(entry: Entry) -> tuple:
    if entry.entity_type == "protein":
        esm = entry.esm  # ty: ignore[unresolved-attribute]
        return ("protein", entry.sequence, None if esm is None else _blob_key(esm))  # ty: ignore[unresolved-attribute]
    if entry.ccd is not None:  # ty: ignore[unresolved-attribute]
        return ("ligand", "ccd", entry.ccd)  # ty: ignore[unresolved-attribute]
    if entry.sdf is not None:  # ty: ignore[unresolved-attribute]
        return ("ligand", "sdf", str(entry.sdf))  # ty: ignore[unresolved-attribute]
    conformer = entry.conformer  # ty: ignore[unresolved-attribute]
    return (
        "ligand",
        "smiles",
        entry.smiles,  # ty: ignore[unresolved-attribute]
        None if conformer is None else _blob_key(conformer),
    )
