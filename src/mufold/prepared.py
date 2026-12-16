from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from biotite.structure import AtomArray

from mufold.ccd import Component
from mufold.requests import AtomTuple

type TokenRef = tuple[str, int] | AtomTuple

__all__ = ["PreparedJob", "TokenRef", "compact_token_pair", "is_prefix_mask"]


def is_prefix_mask(mask: np.ndarray) -> bool:
    """True when all active entries occupy a contiguous leading prefix."""
    m = np.asarray(mask, dtype=bool)
    return bool(m[: int(m.sum())].all())


def compact_token_pair(arr: np.ndarray, token_mask: np.ndarray) -> np.ndarray:
    """Compact the leading two token axes of ``arr`` by ``token_mask``, preserving trailing axes."""
    m = np.asarray(token_mask, dtype=bool)
    n = int(m.sum())
    if arr.shape[:2] == (n, n):
        return arr
    if is_prefix_mask(m):
        return arr[:n, :n].copy()
    idx = np.flatnonzero(m)
    return arr[np.ix_(idx, idx)]


@dataclass(frozen=True, slots=True)
class PreparedJob:
    """Real atoms in feature order, with counts and mappings for the allocated feature axes."""

    name: str
    features: dict[str, np.ndarray]
    atom_array: AtomArray
    components: Mapping[str, Component] = field(default_factory=dict, kw_only=True)

    _atom_token_key = "atom_to_token"
    _atom_mask_key = "atom_pad_mask"
    _token_mask_key = "token_pad_mask"
    _mol_type_key = "mol_type"
    _asym_id_key = "asym_id"
    _residue_index_key = "residue_index"
    _entity_id_key = "entity_id"
    _token_index_key = "token_index"

    @property
    def lm_pad_length(self) -> int | None:
        """Bucketed language-model input length for ports with a sequence encoder, else None."""
        return None

    @property
    def n_allocated_atom(self) -> int:
        return len(self.features["ref_pos"])

    @property
    def n_allocated_token(self) -> int:
        for key in (self._token_index_key, self._token_mask_key, self._asym_id_key, self._residue_index_key):
            if key in self.features:
                return len(self.features[key])
        raise KeyError(self._token_index_key)

    @property
    def atom_mask(self) -> np.ndarray:
        return np.asarray(self.features.get(self._atom_mask_key, np.ones(self.n_allocated_atom)), bool)

    @property
    def token_mask(self) -> np.ndarray:
        return np.asarray(self.features.get(self._token_mask_key, np.ones(self.n_allocated_token)), bool)

    @property
    def n_atom(self) -> int:
        return int(self.atom_mask.sum())

    @property
    def n_token(self) -> int:
        return int(self.token_mask.sum())

    @property
    def atom_token(self) -> np.ndarray:
        owners = np.asarray(self.features[self._atom_token_key])
        if owners.ndim == 2:
            owners = owners.argmax(axis=-1)
        return np.where(self.atom_mask, owners, -1)

    @property
    def compact_atom_token(self) -> np.ndarray:
        """Real-atom token owners remapped to contiguous ``[0, n_token)`` indices."""
        owners = np.asarray(self.atom_token[self.atom_mask], dtype=np.int64)
        token_mask = self.token_mask
        if is_prefix_mask(token_mask):
            return owners
        remap = np.cumsum(token_mask, dtype=np.int64) - 1
        return remap[owners]

    @property
    def token_atom(self) -> np.ndarray:
        """The first real atom of each real token, indexing ``atom_array``."""
        first = np.zeros(self.n_allocated_token, np.int64)
        first[self.atom_token[self.atom_mask][::-1]] = np.arange(self.n_atom)[::-1]
        return first[self.token_mask]

    @property
    def token_chain_id(self) -> np.ndarray:
        return self.atom_array.chain_id[self.token_atom]

    @property
    def token_res_id(self) -> np.ndarray:
        return self.atom_array.res_id[self.token_atom]

    @property
    def token_ins_code(self) -> np.ndarray:
        return self.atom_array.ins_code[self.token_atom]

    @property
    def token_mol_type(self) -> np.ndarray:
        kinds = self.atom_array.get_annotation(self._mol_type_key)[self.token_atom]
        return np.where(np.isin(kinds, ("protein", "dna", "rna")), kinds, "ligand")

    @property
    def asym_id(self) -> np.ndarray:
        return np.asarray(self.features[self._asym_id_key], dtype=np.intp)[self.token_mask]

    @property
    def residue_index(self) -> np.ndarray:
        return np.asarray(self.features[self._residue_index_key], dtype=np.intp)[self.token_mask]

    @property
    def entity_id(self) -> np.ndarray:
        return np.asarray(self.features[self._entity_id_key], dtype=np.intp)[self.token_mask]

    @property
    def token_index(self) -> np.ndarray:
        if self._token_index_key not in self.features:
            return np.arange(self.n_token, dtype=np.intp)
        return np.asarray(self.features[self._token_index_key], dtype=np.intp)[self.token_mask]

    def resolve_pairs(self, pairs: Sequence[tuple[TokenRef, TokenRef]]) -> np.ndarray:
        """Resolve (chain ID, residue number[, atom name]) endpoints to allocated token rows."""
        atoms = self.atom_array
        owners = self.atom_token[self.atom_mask]

        def resolve(endpoint: TokenRef) -> int:
            if len(endpoint) not in (2, 3):
                raise ValueError(f"expected a chain, residue number and optional atom name, got {endpoint!r}")
            chain, residue = endpoint[:2]
            if isinstance(residue, (bool, np.bool_)) or not isinstance(residue, (int, np.integer)):
                raise ValueError(f"expected an integer residue number in {endpoint!r}")
            matches = (atoms.chain_id == chain) & (atoms.res_id == residue)
            if len(endpoint) == 3:
                matches &= atoms.atom_name == endpoint[2]
            rows = np.unique(owners[matches])
            if not rows.size:
                raise ValueError(f"no prepared token matches {endpoint!r}")
            if rows.size != 1:
                raise ValueError(f"ambiguous token {endpoint!r} matches rows {rows.tolist()}")
            return int(rows[0])

        return np.asarray([(resolve(left), resolve(right)) for left, right in pairs], dtype=np.int32).reshape(-1, 2)

    def residue_atom_names(self, *, ligands_and_modified_only: bool = False) -> dict[tuple[str, int], tuple[str, ...]]:
        """Ordered atom names for every prepared `(chain_id, res_id)` residue."""
        atoms = self.atom_array
        owners = self.compact_atom_token
        if self._mol_type_key in atoms.get_annotation_categories():
            mol_types = np.asarray(atoms.get_annotation(self._mol_type_key))
        else:
            mol_types = self.token_mol_type[owners]
        grouped: dict[tuple[str, int], list[str]] = {}
        token_sets: dict[tuple[str, int], set[int]] = {}
        mol_by_key: dict[tuple[str, int], str] = {}
        for chain, res, atom, tok, kind in zip(
            atoms.chain_id, atoms.res_id, atoms.atom_name, owners, mol_types, strict=True
        ):
            key = (str(chain), int(res))
            grouped.setdefault(key, []).append(str(atom))
            token_sets.setdefault(key, set()).add(int(tok))
            mol_by_key[key] = str(kind)
        if not ligands_and_modified_only:
            return {key: tuple(names) for key, names in grouped.items()}
        return {
            key: tuple(names)
            for key, names in grouped.items()
            if mol_by_key[key] not in ("protein", "dna", "rna") or len(token_sets[key]) > 1
        }

    @property
    def distogram_atom(self) -> np.ndarray:
        """Native distogram representative of each real token, indexing the real atoms (-1 if missing)."""
        atom_mask = self.atom_mask
        owners = self.atom_token
        if "distogram_rep_atom_mask" in self.features:
            atoms = np.flatnonzero(np.asarray(self.features["distogram_rep_atom_mask"], bool) & atom_mask)
            rows = owners[atoms]
        else:
            raw = next(
                (
                    self.features[key]
                    for key in ("token_to_rep_atom", "distogram_atom_idx", "distogram_index")
                    if key in self.features
                ),
                None,
            )
            if raw is None:
                raise KeyError(
                    "features must contain one of 'distogram_rep_atom_mask', 'token_to_rep_atom', "
                    "'distogram_atom_idx', or 'distogram_index'"
                )
            rep = np.asarray(raw)
            if rep.ndim == 2:  # Boltz one-hot token-to-atom map
                rows, atoms = np.nonzero(rep)
            else:
                atoms = rep
                rows = np.arange(len(atoms))
            valid = (atoms >= 0) & (atoms < len(owners))
            rows, atoms = rows[valid], atoms[valid]
            owned = owners[atoms] == rows
            rows, atoms = rows[owned], atoms[owned]
        indices = np.full(self.n_allocated_token, -1, dtype=np.intp)
        indices[rows] = (np.cumsum(atom_mask) - 1)[atoms]
        indices[np.bincount(rows, minlength=len(indices)) != 1] = -1
        return indices[self.token_mask]
