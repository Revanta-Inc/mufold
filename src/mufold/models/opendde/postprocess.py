import numpy as np
from biotite.structure import AtomArray

_C_OXT = (1.0, 1.7)
_C_CA = (1.3, 1.7)
_C_O = (1.0, 1.5)
_MIN_O_OXT = 1.8


def _frame(carbon: np.ndarray, alpha: np.ndarray, oxygen: np.ndarray) -> np.ndarray | None:
    """Orthonormal frame of a carbonyl group, or None if it is degenerate."""
    x = alpha - carbon
    if not np.isfinite(norm := np.linalg.norm(x)) or norm < 1e-6:
        return None
    x = x / norm
    y = oxygen - carbon
    y = y - np.dot(y, x) * x
    if not np.isfinite(norm := np.linalg.norm(y)) or norm < 1e-6:
        return None
    y = y / norm
    return np.column_stack((x, y, np.cross(x, y)))


def _within(value: float, bounds: tuple[float, float]) -> bool:
    return bool(np.isfinite(value)) and bounds[0] <= value <= bounds[1]


def repair_terminal_oxt(atoms: AtomArray) -> int:
    """Rebuild implausible OXT positions at free protein C termini, in place."""
    bonds = atoms.bonds.as_array() if atoms.bonds is not None else None
    repaired = 0
    protein = atoms.get_annotation("mol_type") == "protein"
    ref_pos, ref_mask = atoms.get_annotation("ref_pos"), atoms.get_annotation("ref_mask")
    for chain_id in np.unique(atoms.chain_id[protein]):
        in_chain = protein & (atoms.chain_id == chain_id)
        terminal = in_chain & (atoms.res_id == atoms.res_id[in_chain].max())
        names = ("C", "CA", "O", "OXT")
        found = {n: np.flatnonzero(terminal & (atoms.atom_name == n)) for n in names}
        if any(len(v) != 1 for v in found.values()):
            continue
        c, ca, o, oxt = (int(found[n][0]) for n in names)

        if bonds is not None:
            touching = bonds[np.isin(bonds[:, :2], [c, o, oxt]).any(axis=1), :2].ravel()
            if not terminal[touching].all():
                continue
        index = np.array([c, ca, o, oxt])
        if not ref_mask[index].all():
            continue
        pred, ref = atoms.coord[index].astype(np.float64), ref_pos[index].astype(np.float64)
        if not (np.isfinite(ref).all() and np.isfinite(pred[:3]).all()):
            continue

        # A plausible OXT is kept as predicted.
        if _within(np.linalg.norm(pred[3] - pred[0]), _C_OXT) and (np.linalg.norm(pred[3] - pred[2]) >= _MIN_O_OXT):
            continue
        if not (_within(np.linalg.norm(pred[1] - pred[0]), _C_CA) and _within(np.linalg.norm(pred[2] - pred[0]), _C_O)):
            continue
        pred_frame, ref_frame = _frame(*pred[:3]), _frame(*ref[:3])
        if pred_frame is None or ref_frame is None:
            continue
        ref_c_oxt = ref[3] - ref[0]
        if not (_within(np.linalg.norm(ref_c_oxt), _C_OXT) and np.linalg.norm(ref[3] - ref[2]) >= _MIN_O_OXT):
            continue
        atoms.coord[oxt] = pred[0] + pred_frame @ ref_frame.T @ ref_c_oxt
        repaired += 1
    return repaired
