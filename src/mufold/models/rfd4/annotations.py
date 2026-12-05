from enum import IntEnum

import numpy as np
from biotite.structure import AtomArray

from mufold.models.rfd4.constants import C_HB, C_HOT, C_HPHOB, C_MCOORD, C_PICATION, C_PISTACK, C_RAS, C_SALT


class RasaEnum(IntEnum):
    UNSPECIFIED = 0
    BURIED = 1
    INTERMEDIATE = 2
    EXPOSED = 3


class HBondEnum(IntEnum):
    NONE = 0
    DONOR = 1
    ACCEPTOR = 2
    BOTH = 3


class PiCationEnum(IntEnum):
    NONE = 0
    AROMATIC = 1
    CATION = 2
    BOTH = 3


class SaltBridgeEnum(IntEnum):
    NONE = 0
    POSITIVE = 1
    NEGATIVE = 2


class MetalCoordEnum(IntEnum):
    NONE = 0
    METAL = 1
    COORDINATING = 2


_CONDITIONS = {
    "hotspot": (C_HOT, 1),
    "rasa": (C_RAS, 3),
    "hbond": (C_HB, 3),
    "pistack": (C_PISTACK, 1),
    "pication": (C_PICATION, 3),
    "saltbridge": (C_SALT, 2),
    "hydrophobic": (C_HPHOB, 1),
    "metal_coord": (C_MCOORD, 2),
}
ATOM_CONDITION_LIMITS = dict(_CONDITIONS.values())
ATOM_CONDITION_KEYS = tuple(ATOM_CONDITION_LIMITS)


def atom_condition_values(name: str, values: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Validate before conversion, including string columns read from mmCIF."""
    values = np.asarray(values)
    maximum = ATOM_CONDITION_LIMITS[name]
    message = f"{name} must have shape {shape} and contain integer codes in [0, {maximum}]"
    if values.shape != shape:
        raise ValueError(message)
    if values.dtype.kind in "US":
        # Biotite reads extra CIF columns as strings, including boolean fields.
        text = np.char.lower(np.char.strip(values.astype(str)))
        text = np.where(np.isin(text, (".", "?")), "0", text)
        if maximum == 1:
            text = np.where(text == "true", "1", np.where(text == "false", "0", text))
        try:
            values = text.astype(np.float64)
        except ValueError as error:
            raise ValueError(message) from error
    if values.dtype.kind not in "biuf" or np.any(
        ~np.isfinite(values) | (values < 0) | (values > maximum) | (values != np.floor(values))
    ):
        raise ValueError(message)
    return values.astype(bool if name == C_HOT else np.int32)


def annotate_atoms(atoms: AtomArray, selection: np.ndarray, **conditions: bool | int) -> AtomArray:
    """Return a copy with conditions set on a boolean selection of input atoms."""
    if not isinstance(atoms, AtomArray):
        raise TypeError("atoms must be an AtomArray")
    selection = np.asarray(selection)
    if selection.dtype != np.bool_ or selection.shape != (len(atoms),):
        raise ValueError("selection must be a bool vector with one entry per input atom")
    unknown = conditions.keys() - _CONDITIONS.keys()
    if unknown:
        raise ValueError(f"unknown atom conditions: {sorted(unknown)}")
    result = atoms.copy()
    for keyword, value in conditions.items():
        name, _ = _CONDITIONS[keyword]
        code = atom_condition_values(name, np.asarray(value), ())
        values = (
            atom_condition_values(name, atoms.get_annotation(name), (len(atoms),))
            if name in atoms.get_annotation_categories()
            else np.zeros(len(atoms), dtype=code.dtype)
        )
        values[selection] = code
        result.set_annotation(name, values)
    return result


def import_atom_conditions(
    features: dict[str, np.ndarray], atoms: AtomArray, rows: np.ndarray, slots: np.ndarray
) -> None:
    categories = atoms.get_annotation_categories()
    for name in ATOM_CONDITION_KEYS:
        if name in categories:
            values = atom_condition_values(name, atoms.get_annotation(name), (len(atoms),))
            if name == C_HOT:
                values |= features[name][rows, slots]
            features[name][rows, slots] = values
