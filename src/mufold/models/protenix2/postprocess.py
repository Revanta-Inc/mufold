import numpy as np
from biotite.structure import AtomArray


def fix_cterminal_carboxyl_oxygens(coords: np.ndarray, atom_array: AtomArray) -> np.ndarray:
    """At each complete C terminus, keeps the oxygen nearest C and reflects it about the C–CA axis to place OXT."""
    coords = np.asarray(coords)
    n_atom = coords.shape[-2]
    if len(atom_array) != n_atom:
        return coords
    chain_ids = np.asarray(atom_array.chain_id)
    res_ids = np.asarray(atom_array.res_id)
    atom_names = np.asarray(atom_array.atom_name)

    is_chain_end = np.empty(n_atom, dtype=bool)
    is_chain_end[-1] = True
    is_chain_end[:-1] = chain_ids[1:] != chain_ids[:-1]

    found = []
    for end in np.flatnonzero(is_chain_end):
        terminal = np.flatnonzero((chain_ids == chain_ids[end]) & (res_ids == res_ids[end]))
        position = {atom_names[p]: p for p in terminal}  # a repeated name: the last one, as there
        if {"C", "CA", "O", "OXT"} <= position.keys():
            found.append([position[n] for n in ("C", "CA", "O", "OXT")])
    if not found:
        return coords
    c, ca, o, oxt = np.array(found, np.int64).T

    work = coords.astype(np.float32)
    a, alpha, oxygen, terminal_oxygen = (work[..., i, :] for i in (c, ca, o, oxt))
    nearest_is_o = np.linalg.norm(oxygen - a, axis=-1) <= np.linalg.norm(terminal_oxygen - a, axis=-1)
    kept = np.where(nearest_is_o[..., None], oxygen, terminal_oxygen)
    axis = alpha - a
    axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), np.float32(1e-8))
    v = kept - a
    projection = (v * axis).sum(axis=-1, keepdims=True)
    mirrored = a + np.float32(2.0) * projection * axis - v

    fixed = coords.copy()
    fixed[..., o, :] = kept.astype(coords.dtype)
    fixed[..., oxt, :] = mirrored.astype(coords.dtype)
    return fixed
