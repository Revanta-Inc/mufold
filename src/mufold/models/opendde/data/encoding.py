import numpy as np

from mufold.models.opendde.data.constants import (
    ELEMENT_INDEX,
    N_ELEMENTS,
    N_RESTYPES,
    RESTYPE_INDEX,
    UNKNOWN_RESTYPE,
)

__all__ = [
    "ATOM_NAME_ALPHABET",
    "ATOM_NAME_LENGTH",
    "encode_atom_names",
    "encode_elements",
    "encode_restypes",
]

# Atom names are padded to four characters, each encoded as `ord(c) - 32`,
# which covers printable ASCII from space to `_`.
ATOM_NAME_LENGTH = 4
ATOM_NAME_ALPHABET = 64
_ASCII_OFFSET = 32


def encode_restypes(res_names: np.ndarray) -> np.ndarray:
    """One-hot `[n_token, 32]` over the standard residues."""
    indices = np.fromiter(
        (RESTYPE_INDEX.get(str(name), UNKNOWN_RESTYPE) for name in res_names),
        dtype=np.int64,
        count=len(res_names),
    )
    return np.eye(N_RESTYPES, dtype=np.int64)[indices]


def encode_elements(elements: np.ndarray) -> np.ndarray:
    """One-hot `[n_atom, 128]` over element symbols."""
    indices = np.fromiter(
        (ELEMENT_INDEX.get(str(e).upper(), 0) for e in elements),
        dtype=np.int64,
        count=len(elements),
    )
    return np.eye(N_ELEMENTS, dtype=np.int64)[indices]


def encode_atom_names(atom_names: np.ndarray) -> np.ndarray:
    """One-hot `[n_atom, 4, 64]` over the characters of each atom name."""
    padded = "".join(str(name).ljust(ATOM_NAME_LENGTH)[:ATOM_NAME_LENGTH] for name in atom_names)
    codes = np.frombuffer(padded.encode("ascii", errors="replace"), dtype=np.uint8)
    indices = codes.astype(np.int64) - _ASCII_OFFSET
    indices = np.where((indices >= 0) & (indices < ATOM_NAME_ALPHABET), indices, 0)
    one_hot = np.eye(ATOM_NAME_ALPHABET, dtype=np.int64)[indices]
    return one_hot.reshape(len(atom_names), ATOM_NAME_LENGTH, ATOM_NAME_ALPHABET)
