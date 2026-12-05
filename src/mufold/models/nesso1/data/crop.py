from collections import defaultdict

import numpy as np

__all__ = ["select_pocket_token_indices"]


def select_pocket_token_indices(
    protein_token_indices: np.ndarray,
    protein_asym_ids: np.ndarray,
    protein_res_idxs: np.ndarray,
    dists_to_ligand: np.ndarray,
    ligand_token_indices: np.ndarray,
    max_tokens: int,
    threshold_distance: float,
) -> list[int]:
    """Token indices (pocket + ligand) to keep, sorted ascending."""
    if ligand_token_indices.size == 0:
        raise ValueError("select_pocket_token_indices requires at least one ligand token index")

    within_cutoff = dists_to_ligand <= threshold_distance
    sorted_indices = protein_token_indices[within_cutoff][np.argsort(dists_to_ligand[within_cutoff])]

    ligand_token_indices = np.atleast_1d(ligand_token_indices).astype(np.int64, copy=False)
    cropped: set[int] = {int(x) for x in ligand_token_indices.tolist()}

    max_protein_tokens = max_tokens - len(ligand_token_indices)
    if max_protein_tokens < 0:
        # Rare: the ligand alone exceeds the budget -- keep the ligand only.
        return sorted(cropped)
    cropped.update(int(x) for x in sorted_indices[:max_protein_tokens].tolist())

    if len(cropped) >= max_tokens:
        return sorted(cropped)

    # Contiguous sequence expansion (Terrabind algorithm 1, lines 18-25).
    table = np.empty(
        len(protein_token_indices),
        dtype=[("token_idx", np.int64), ("asym_id", np.int64), ("res_idx", np.int64)],
    )
    table["token_idx"] = protein_token_indices
    table["asym_id"] = protein_asym_ids
    table["res_idx"] = protein_res_idxs

    cropped_prot = table[np.isin(table["token_idx"], list(cropped))]
    res_to_tokens: dict[tuple[int, int], list[int]] = defaultdict(list)
    for row in table:
        res_to_tokens[(int(row["asym_id"]), int(row["res_idx"]))].append(int(row["token_idx"]))

    candidates: list[tuple[float, int, int]] = []
    for chain_id in np.unique(cropped_prot["asym_id"]):
        cropped_res = np.unique(cropped_prot[cropped_prot["asym_id"] == chain_id]["res_idx"])
        all_res = np.unique(table[table["asym_id"] == chain_id]["res_idx"])
        uncropped_res = np.setdiff1d(all_res, cropped_res)
        if len(uncropped_res) == 0:
            continue

        sorted_cropped = np.sort(cropped_res)
        break_after = np.where(np.diff(sorted_cropped) - 1 > 3)[0]
        starts = np.concatenate(([0], break_after + 1))
        ends = np.concatenate((break_after, [len(sorted_cropped) - 1]))
        boundary = np.unique(np.concatenate((sorted_cropped[starts], sorted_cropped[ends])))
        d_seq = np.min(np.abs(uncropped_res[:, None].astype(np.float64) - boundary[None]), axis=1)
        candidates.extend((float(d_seq[j]), int(chain_id), int(res_idx)) for j, res_idx in enumerate(uncropped_res))

    candidates.sort(key=lambda x: x[0])
    for _, asym_id, res_idx in candidates:
        if len(cropped) >= max_tokens:
            break
        cropped.update(res_to_tokens.get((asym_id, res_idx), ()))
    return sorted(cropped)
