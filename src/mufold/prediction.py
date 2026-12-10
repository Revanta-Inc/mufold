"""Samples use token axes for pair scores, angstroms for distances and errors, and a [0, 1] pLDDT scale."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np
from biotite.structure import AtomArray

from mufold.ccd import Component
from mufold.distributions import DistanceDistribution

__all__ = [
    "MOL_TYPES",
    "ConfidenceOutputs",
    "MolType",
    "RankedPrediction",
    "Sample",
    "StructurePrediction",
    "make_sample",
]

MolType = Literal["protein", "dna", "rna", "ligand"]
MOL_TYPES: tuple[MolType, ...] = ("protein", "dna", "rna", "ligand")
"""Integer molecule types index this tuple."""


@dataclass(frozen=True, slots=True)
class ConfidenceOutputs:
    """Shared confidence outputs across samples (`[S, ...]`); pLDDT values use ``[0, 1]``."""

    plddt_token: Any
    plddt_atom: Any | None = None
    plddt_logits: Any | None = None
    pae: Any | None = None
    pae_logits: Any | None = None
    pde: Any | None = None
    pde_logits: Any | None = None
    resolved_logits: Any | None = None
    ptm: Any | None = None
    iptm: Any | None = None
    ranking_score: Any | None = None
    chain_ptm: Any | None = None
    chain_iptm: Any | None = None
    chain_pair_iptm: Any | None = None
    has_clash: Any | None = None
    disorder: Any | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, eq=False)
class Sample:
    """index is the original sampling position. pLDDT arrays use [0, 1]; atom B-factors hold 0–100."""

    index: int
    atoms: AtomArray
    atom_token: np.ndarray
    token_chain_id: np.ndarray
    token_res_id: np.ndarray
    token_mol_type: np.ndarray
    plddt_atom: np.ndarray | None
    plddt_token: np.ndarray | None
    pae: np.ndarray | None
    ptm: float | None
    iptm: float | None
    pde: np.ndarray | None = None
    ranking_score: float | None = None
    summary: Mapping[str, Any] | None = None
    components: Mapping[str, Component] = field(default_factory=dict)

    @property
    def n_atom(self) -> int:
        return len(self.atoms)

    @property
    def n_token(self) -> int:
        return len(self.token_chain_id)

    @property
    def chain_ids(self) -> tuple[str, ...]:
        """The chains in order of first appearance on the token axis."""
        _, first = np.unique(self.token_chain_id, return_index=True)
        return tuple(str(c) for c in self.token_chain_id[np.sort(first)])

    @property
    def chain_plddt(self) -> dict[str, float] | None:
        """Mean token pLDDT in [0, 1] per chain, in ``chain_ids`` order, or None without confidence."""
        if self.plddt_token is None:
            return None
        return {chain: float(self.plddt_token[self.token_chain_id == chain].mean()) for chain in self.chain_ids}

    @property
    def chain_pair_min_pae(self) -> dict[str, dict[str, float]] | None:
        """Minimum PAE (in Angstroms) between every pair of chains, or None without a PAE head."""
        if self.pae is None:
            return None
        chains = self.chain_ids
        masks = {chain: self.token_chain_id == chain for chain in chains}
        return {c1: {c2: float(self.pae[np.ix_(masks[c1], masks[c2])].min()) for c2 in chains} for c1 in chains}


class StructurePrediction(Protocol):
    """Sampling-order structures with native sample indices ranked best first; `best` indexes `samples()`."""

    @property
    def n_sample(self) -> int: ...

    @property
    def ranking(self) -> np.ndarray: ...

    @property
    def best(self) -> int: ...

    def samples(self) -> Sequence[Sample]: ...

    @property
    def metadata(self) -> Mapping[str, Any]: ...

    @property
    def distogram_distribution(self) -> DistanceDistribution | None: ...

    @property
    def confidence(self) -> ConfidenceOutputs | None: ...

    @property
    def job(self) -> Any: ...


class RankedPrediction:
    __slots__ = ()

    @property
    def n_sample(self: StructurePrediction) -> int:
        return len(self.ranking)

    @property
    def best(self: StructurePrediction) -> int:
        return int(self.ranking[0])

    @property
    def metadata(self) -> Mapping[str, Any]:
        return {}


def make_sample(
    *,
    index: int,
    atoms: AtomArray,
    coords: np.ndarray,
    atom_token: np.ndarray,
    token_mol_type: Sequence[str] | np.ndarray,
    plddt_token: Any = None,
    plddt_atom: Any = None,
    pae: np.ndarray | None = None,
    ptm: float | None = None,
    iptm: float | None = None,
    pde: np.ndarray | None = None,
    ranking_score: float | None = None,
    summary: Mapping[str, Any] | None = None,
    components: Mapping[str, Component] | None = None,
) -> Sample:
    coords = np.asarray(coords, np.float32)
    atom_token = np.asarray(atom_token, np.int64)
    token_mol_type = np.asarray(token_mol_type, dtype=object)
    n_atom, n_token = len(atoms), len(token_mol_type)
    if coords.shape != (n_atom, 3) or atom_token.shape != (n_atom,):
        raise ValueError(
            f"{n_atom} atoms, but coordinates of shape {coords.shape} and an atom-token map of {atom_token.shape}"
        )
    if n_atom and (atom_token.min() < 0 or atom_token.max() >= n_token):
        raise ValueError(f"the atom-token map points outside the {n_token} tokens")
    unknown = set(token_mol_type.tolist()) - set(MOL_TYPES)
    if unknown:
        raise ValueError(f"unknown molecule types {sorted(unknown)}; use {MOL_TYPES}")

    first = np.full(n_token, -1, np.int64)
    first[atom_token[::-1]] = np.arange(n_atom)[::-1]
    if (first < 0).any():
        raise ValueError(f"tokens {np.flatnonzero(first < 0)[:5].tolist()} have no atoms")

    if plddt_atom is None and plddt_token is not None:
        plddt_token = np.asarray(plddt_token, np.float32)
        plddt_atom = plddt_token[atom_token]
    if plddt_atom is not None:
        plddt_atom = np.asarray(plddt_atom, np.float32)
    if plddt_token is None and plddt_atom is not None:
        sums = np.zeros(n_token, np.float64)
        np.add.at(sums, atom_token, plddt_atom)
        plddt_token = (sums / np.bincount(atom_token, minlength=n_token)).astype(np.float32)
    if plddt_token is not None:
        plddt_token = np.asarray(plddt_token, np.float32)
    if (plddt_atom is not None and plddt_atom.shape != (n_atom,)) or (
        plddt_token is not None and plddt_token.shape != (n_token,)
    ):
        raise ValueError(
            f"pLDDT of shapes {getattr(plddt_atom, 'shape', None)} and {getattr(plddt_token, 'shape', None)} "
            f"for {n_atom} atoms, {n_token} tokens"
        )
    for values in (plddt_atom, plddt_token):
        if values is None:
            continue
        if not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0)):
            raise ValueError("pLDDT must be finite and in [0, 1]")
    if pae is not None:
        pae = np.asarray(pae, np.float32)
        if pae.shape != (n_token, n_token):
            raise ValueError(f"PAE of shape {pae.shape} for {n_token} tokens")
    if pde is not None:
        pde = np.asarray(pde, np.float32)
        if pde.shape != (n_token, n_token):
            raise ValueError(f"PDE of shape {pde.shape} for {n_token} tokens")

    structure = atoms.copy()
    structure.coord = coords.copy()
    if plddt_atom is not None:
        structure.set_annotation("b_factor", (100.0 * plddt_atom).astype(np.float64))
    elif "b_factor" in structure.get_annotation_categories():
        structure.del_annotation("b_factor")
    atom_mol_type = token_mol_type[atom_token].astype(str)
    structure.set_annotation("mol_type", atom_mol_type)
    structure.hetero = atom_mol_type == "ligand"
    token_chain_id = np.asarray(atoms.chain_id)[first]
    single_chain = len(np.unique(token_chain_id)) < 2
    return Sample(
        index=int(index),
        atoms=structure,
        atom_token=atom_token,
        token_chain_id=token_chain_id,
        token_res_id=np.asarray(atoms.res_id, np.int64)[first],
        token_mol_type=token_mol_type,
        plddt_atom=plddt_atom,
        plddt_token=plddt_token,
        pae=pae,
        ptm=None if ptm is None else float(ptm),
        iptm=None if iptm is None or single_chain else float(iptm),
        pde=pde,
        ranking_score=None if ranking_score is None else float(ranking_score),
        summary=summary,
        components=dict(components) if components else {},
    )
