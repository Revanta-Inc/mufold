from collections.abc import Sequence

import numpy as np

from mufold.atom_array import AtomArray, concatenate

__all__ = ["ca_atom_array"]


def ca_atom_array(chains: Sequence[np.ndarray], res_names: Sequence[Sequence[str] | None] | None = None) -> AtomArray:
    if res_names is not None and len(res_names) != len(chains):
        raise ValueError(f"{len(res_names)} residue-name lists for {len(chains)} chains")
    arrays = []
    for i, coords in enumerate(chains):
        coords = np.asarray(coords, np.float32)
        atoms = AtomArray(len(coords))
        atoms.coord = coords
        names = (res_names[i] if res_names is not None else None) or ["GLY"] * len(coords)
        if len(names) != len(coords):
            raise ValueError(f"chain {i} has {len(coords)} residues but {len(names)} names")
        atoms.chain_id[:] = chr(ord("A") + i)
        atoms.res_id[:] = np.arange(1, len(coords) + 1)
        atoms.res_name[:] = list(names)
        atoms.atom_name[:] = "CA"
        atoms.element[:] = "C"
        for key, value in (("entity_id", str(i + 1)), ("mol_type", "protein")):
            if key not in atoms.get_annotation_categories():
                atoms.add_annotation(key, dtype="U8")
            atoms.set_annotation(key, np.full(len(coords), value))
        atoms.set_annotation("b_factor", np.zeros(len(coords)))
        atoms.set_annotation("occupancy", np.ones(len(coords)))
        arrays.append(atoms)
    return concatenate(arrays) if len(arrays) > 1 else arrays[0]
