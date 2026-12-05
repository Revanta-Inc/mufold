from typing import Any

import numpy as np
from biotite.structure import AtomArray

from mufold.models.alphafold2.common import residue_constants

__all__ = ["prediction_atoms"]


def _chain_name(index: int) -> str:
    """``protein._int_id_to_str_id(index + 1)``: 0 -> A, 25 -> Z, 26 -> AA, 27 -> BA."""
    num, out = index, []
    while num >= 0:
        out.append(chr(num % 26 + ord("A")))
        num = num // 26 - 1
    return "".join(out)


def prediction_atoms(
    features: dict[str, Any],
    result: dict[str, Any],
    *,
    b_factors: np.ndarray | None = None,
) -> AtomArray:
    fold = result["structure_module"]
    positions = np.asarray(fold["final_atom_positions"])
    mask = np.asarray(fold["final_atom_mask"]) >= 0.5
    aatype = np.asarray(features["aatype"])
    chain = np.asarray(features["asym_id"]).astype(int) - 1 if "asym_id" in features else np.zeros_like(aatype)
    if b_factors is None:
        b_factors = np.zeros(mask.shape)
    b_factors = np.broadcast_to(np.asarray(b_factors)[..., None] if np.ndim(b_factors) == 1 else b_factors, mask.shape)

    res, atom = np.nonzero(mask)
    atoms = AtomArray(len(res))
    atoms.coord = positions[res, atom].astype(np.float32)
    columns = {
        "chain_id": np.asarray([_chain_name(c) for c in chain[res]]),
        "res_id": np.asarray(features["residue_index"])[res] + 1,
        "res_name": np.asarray(residue_constants.resnames)[aatype[res]],
        "atom_name": np.asarray(residue_constants.atom_types)[atom],
        "element": np.asarray([residue_constants.atom_id_to_type(n) for n in residue_constants.atom_types])[atom],
        "hetero": np.zeros(len(res), bool),
        "entity_id": (chain[res] + 1).astype(str),
        "mol_type": np.full(len(res), "protein"),
        "b_factor": b_factors[res, atom].astype(float),
        "occupancy": np.ones(len(res)),
    }
    for name, values in columns.items():
        if name not in atoms.get_annotation_categories():
            atoms.add_annotation(name, dtype=values.dtype)
        atoms.set_annotation(name, values)
    return atoms
