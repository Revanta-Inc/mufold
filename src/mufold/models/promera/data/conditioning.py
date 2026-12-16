import itertools
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from biotite.structure import AtomArray, get_residue_starts

from mufold.models.promera.data.ccd import PROTEIN, STD_AA, rname_to_letter
from mufold.templates import place_residues

if TYPE_CHECKING:
    from mufold.job import Assembly

__all__ = ["DistanceConditioning", "align_residues"]


def align_residues(template: str, numbers: np.ndarray, sequence: str, gap_weight: float = 0.5) -> np.ndarray:
    """Where each resolved template residue sits in the full `sequence`: a position per residue."""
    n, m = len(template), len(sequence)
    if n > m:
        raise ValueError(f"the template has {n} residues, more than the sequence's {m}")
    t, q = np.array(list(template)), np.array(list(sequence))
    score = np.where(t[:, None] == q[None, :], 1.0, -1.0)
    score[(t[:, None] == "X") | (q[None, :] == "X")] = 0.0
    expected = np.maximum(np.diff(numbers) - 1, 0)
    positions = np.arange(m)
    skipped = positions[None, :] - positions[:, None] - 1  # [previous position, position]
    best, back = score[0], np.zeros((n, m), int)
    for k in range(1, n):
        candidate = np.where(skipped >= 0, best[:, None] - gap_weight * np.abs(skipped - expected[k - 1]), -np.inf)
        back[k], best = candidate.argmax(0), score[k] + candidate.max(0)
    placed = np.empty(n, int)
    placed[-1] = best.argmax()
    for k in range(n - 1, 0, -1):
        placed[k - 1] = back[k, placed[k]]
    return placed


@dataclass(frozen=True)
class DistanceConditioning:
    """CA coordinates and validity on the complete, unpadded token axis."""

    coordinates: np.ndarray
    mask: np.ndarray
    pair_mask: np.ndarray | None = None

    @classmethod
    def from_atoms(
        cls,
        job: "Assembly",
        atoms: AtomArray,
        *,
        chains: Mapping[str, str] | None = None,
        residue_maps: Mapping[str, Mapping[int, int]] | None = None,
        min_identity: float = 0.8,
    ) -> "DistanceConditioning":
        """Match chains by sequence. Unmatched chains and unresolved Cα atoms contribute no distance restraints."""
        from mufold.models.promera.data.structure import build_structure

        structure = build_structure(job)
        by_id = {chain.asym_id: chain for chain in structure.chains}
        for given in (chains, residue_maps):
            if given is not None and (unknown := set(given) - set(by_id)):
                raise ValueError(f"unknown job chains {sorted(unknown)}")
        present = set(np.unique(atoms.chain_id).tolist())
        n_tokens = sum(1 if c.is_std(r) else len(r.template) for c in structure.chains for r in c.residues)
        coordinates = np.zeros((n_tokens, 3), np.float32)
        mask = np.zeros(len(coordinates), bool)
        start = 0
        for chain in structure.chains:
            tokens = start + np.cumsum([0, *(1 if chain.is_std(r) else len(r.template) for r in chain.residues)])
            start = int(tokens[-1])
            if chains is None:
                source = chain.asym_id if chain.type == PROTEIN and chain.asym_id in present else None
            else:
                source = chains.get(chain.asym_id)
                if source is not None and chain.type != PROTEIN:
                    raise ValueError(f"chain {chain.asym_id!r} is not a protein")
                if source is not None and source not in present:
                    raise ValueError(f"template has no chain {source!r}")
            residue_map = None if residue_maps is None else residue_maps.get(chain.asym_id)
            if source is None:
                if residue_map is not None:
                    raise ValueError(f"chain {chain.asym_id!r} has a residue map but no template chain")
                continue
            if residue_map is None:
                letters, numbers, cas = _template_residues(atoms[atoms.chain_id == source])
                placed = align_residues(letters, numbers, chain.seq)
            else:
                letters, placed, cas = _mapped_residues(atoms, source, len(chain.residues), residue_map)
            sequence = np.array(list(chain.seq))[placed]
            known = (np.array(list(letters)) != "X") & (sequence != "X")
            identity = float((np.array(list(letters)) == sequence)[known].mean()) if known.any() else 1.0
            if identity < min_identity:
                raise ValueError(f"chain {chain.asym_id!r}: only {identity:.0%} of the template matches the sequence")
            for position, ca in zip(placed, cas, strict=True):
                if np.isfinite(ca).all() and chain.is_std(chain.residues[position]):
                    coordinates[tokens[position]], mask[tokens[position]] = ca, True
        return cls(coordinates, mask)

    def features(self, n_tokens: int) -> dict[str, np.ndarray]:
        coords, mask = np.asarray(self.coordinates), np.asarray(self.mask)
        if coords.shape != (n_tokens, 3) or mask.shape != (n_tokens,) or mask.dtype != np.bool_:
            raise ValueError("distance conditioning requires coordinates [N,3] and a boolean mask [N]")
        pair_mask = mask[:, None] & mask[None, :]
        if self.pair_mask is not None:
            selected = np.asarray(self.pair_mask)
            if selected.shape != (n_tokens, n_tokens) or selected.dtype != np.bool_:
                raise ValueError("pair_mask must be a boolean [N,N] array")
            if not np.array_equal(selected, selected.T):
                raise ValueError("pair_mask must be symmetric")
            pair_mask &= selected
        if not np.isfinite(coords[mask]).all():
            raise ValueError("conditioned coordinates must be finite")
        coords = np.where(mask[:, None], coords, 0)
        distances = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
        bins = (distances[..., None] > np.linspace(1, 50, 50)).sum(-1)
        return {"distogram_emb": np.where(pair_mask, bins, 0).astype(np.int32), "distogram_mask": pair_mask}


def _mapped_residues(
    atoms: AtomArray, chain_id: str, length: int, residue_map: Mapping[int, int]
) -> tuple[str, np.ndarray, np.ndarray]:
    placed = place_residues(atoms, chain_id, length, residue_map=residue_map)
    letters = "".join(rname_to_letter(str(residue.res_name[0]), PROTEIN) for _, residue in placed)
    cas = [residue.coord[residue.atom_name == "CA"] for _, residue in placed]
    cas = [ca[0] if len(ca) == 1 else np.full(3, np.nan) for ca in cas]
    return letters, np.array([position for position, _ in placed], int), np.array(cas, np.float32).reshape(-1, 3)


def _template_residues(atoms: AtomArray) -> tuple[str, np.ndarray, np.ndarray]:
    """One chain's amino-acid residues: letters, residue numbers and CA coordinates (NaN without one)."""
    letters, numbers, cas = [], [], []
    for first, last in itertools.pairwise(get_residue_starts(atoms, add_exclusive_stop=True)):
        residue = atoms[first:last]
        name, ca = str(residue.res_name[0]), residue[residue.atom_name == "CA"]
        if name not in STD_AA and not len(ca):  # water, ligands
            continue
        letters.append(rname_to_letter(name, PROTEIN))
        numbers.append(int(residue.res_id[0]))
        cas.append(ca.coord[0] if len(ca) == 1 else np.full(3, np.nan))
    return "".join(letters), np.array(numbers), np.array(cas, np.float32).reshape(-1, 3)
