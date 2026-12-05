import numpy as np

from mufold.models.protenix2.data.constants import ELEMENT_INDEX, N_RESTYPES, STD_RESIDUES_WITH_GAP

__all__ = ["ATOM_NAME_ALPHABET", "ATOM_NAME_LENGTH", "encode_atom_names", "encode_elements", "encode_restypes"]

# Atom names padded or cut to four characters, each one-hot over ``ord(c) - 32``.
ATOM_NAME_LENGTH = 4
ATOM_NAME_ALPHABET = 64
_ASCII_OFFSET = 32


def encode_restypes(res_names: np.ndarray) -> np.ndarray:
    """Float32 one-hot `[n, 32]` over the standard residues and the gap."""
    indices = np.array([STD_RESIDUES_WITH_GAP[str(name)] for name in res_names], np.int64)
    return np.eye(N_RESTYPES, dtype=np.float32)[indices]


def encode_elements(elements: np.ndarray) -> np.ndarray:
    """Int64 one-hot `[n, 128]` over element symbols; an unknown element raises."""
    try:
        indices = np.array([ELEMENT_INDEX[str(e)] for e in elements], np.int64)
    except KeyError as error:
        raise ValueError(f"unknown element {error.args[0]!r}") from None
    return np.eye(len(ELEMENT_INDEX), dtype=np.int64)[indices]


def encode_atom_names(atom_names: np.ndarray) -> np.ndarray:
    """Int64 one-hot `[n, 4, 64]` over each name's characters."""
    padded = "".join(str(name).ljust(ATOM_NAME_LENGTH)[:ATOM_NAME_LENGTH] for name in atom_names)
    codes = np.frombuffer(padded.encode("ascii"), dtype=np.uint8).astype(np.int64)
    indices = np.clip(codes - _ASCII_OFFSET, 0, ATOM_NAME_ALPHABET - 1)
    return np.eye(ATOM_NAME_ALPHABET, dtype=np.int64)[indices].reshape(len(atom_names), ATOM_NAME_LENGTH, -1)
