import numpy as np

__all__ = ["AFFINITY_MAX_ATOMS", "AFFINITY_MAX_TOKENS", "affinity_crop", "affinity_mw"]

AFFINITY_MAX_TOKENS = 256
AFFINITY_MAX_ATOMS = 2048
_NONPOLYMER = 3  # const.chain_type_ids["NONPOLYMER"]


def affinity_crop(
    token_asym_id: np.ndarray,
    token_res_idx: np.ndarray,
    token_mol_type: np.ndarray,
    token_atom_num: np.ndarray,
    token_center_coords: np.ndarray,
    token_resolved_mask: np.ndarray,
    token_affinity_mask: np.ndarray,
    *,
    max_tokens: int = AFFINITY_MAX_TOKENS,
    max_atoms: int | None = AFFINITY_MAX_ATOMS,
    neighborhood_size: int = 10,
    max_tokens_protein: int = 200,
) -> np.ndarray:
    """Indices of the tokens the affinity pass keeps, ascending."""
    asym = np.asarray(token_asym_id)
    res_idx = np.asarray(token_res_idx)
    atom_num = np.asarray(token_atom_num, dtype=np.int64)
    resolved = np.asarray(token_resolved_mask, dtype=bool)
    binder = np.asarray(token_affinity_mask, dtype=bool)
    coords = np.asarray(token_center_coords, dtype=np.float32)

    valid = np.flatnonzero(resolved)
    if not valid.size:
        raise ValueError("No valid tokens in structure")
    ligand = coords[valid[binder[valid]]]
    diff = coords[valid][:, None] - ligand[None]
    dists = np.min(np.sum(diff**2, axis=-1) ** 0.5, axis=1)
    order = valid[np.argsort(dists)]
    ligand_ids = set(valid[np.asarray(token_mol_type)[valid] == _NONPOLYMER].tolist())

    cropped: set[int] = set()
    cropped_protein: set[int] = set()
    total_atoms = 0
    for idx in order:
        chain = np.flatnonzero(asym == asym[idx])
        if len(chain) <= neighborhood_size:
            new = chain
        else:
            r = res_idx[idx]
            window = chain[np.abs(res_idx[chain] - r) <= neighborhood_size]
            lo = hi = r
            new = window[res_idx[window] == r]
            while new.size < neighborhood_size:
                if lo <= res_idx[window].min() and hi >= res_idx[window].max():
                    break
                lo, hi = lo - 1, hi + 1
                new = window[(res_idx[window] >= lo) & (res_idx[window] <= hi)]
        new_indices = set(new.tolist()) - cropped
        new_atoms = int(atom_num[list(new_indices)].sum()) if new_indices else 0
        if (
            len(new_indices) > max_tokens - len(cropped)
            or (max_atoms is not None and total_atoms + new_atoms > max_atoms)
            or len(cropped_protein | (new_indices - ligand_ids)) > max_tokens_protein
        ):
            break
        cropped |= new_indices
        total_atoms += new_atoms
        cropped_protein |= new_indices - ligand_ids
    return np.array(sorted(cropped), dtype=np.int64)


def affinity_mw(mol: object) -> float:
    from rdkit.Chem import Descriptors

    return float(Descriptors.MolWt(mol))  # ty: ignore[unresolved-attribute]
