import math
from collections.abc import Mapping, Sequence

import numpy as np

from mufold.models.esmfold2.data.constants import ELEMENT_TO_ATOMIC_NUM
from mufold.models.esmfold2.data.tokens import Atom, Token, Tokenization, representative_atoms

__all__ = [
    "ATOM_PAD_MULTIPLE",
    "atom_features",
    "build_features",
    "encode_atom_name",
    "pad_features",
    "padded_atom_count",
    "token_features",
]

ATOM_PAD_MULTIPLE = 32


def encode_atom_name(name: str) -> list[int]:
    if len(name) > 4:
        raise ValueError(f"atom name {name!r} is longer than 4 characters")
    return [ord(c) - 32 if c != " " else 0 for c in name.ljust(4)]


def element_atomic_number(element: str) -> int:
    return ELEMENT_TO_ATOMIC_NUM.get(element, 0)


def padded_atom_count(n_real: int) -> int:
    """Real atoms rounded up to a multiple of 32; an empty structure still gets 32."""
    return math.ceil(n_real / ATOM_PAD_MULTIPLE) * ATOM_PAD_MULTIPLE if n_real > 0 else ATOM_PAD_MULTIPLE


def token_features(tokens: Sequence[Token]) -> dict[str, np.ndarray]:
    columns = {
        "token_index": "token_index",
        "residue_index": "residue_index",
        "asym_id": "asym_id",
        "entity_id": "entity_id",
        "sym_id": "sym_id",
        "mol_type": "mol_type",
        "res_type": "res_type",
        "input_ids": "input_id",
    }
    return {
        name: np.array([getattr(t, attribute) for t in tokens], dtype=np.int64) for name, attribute in columns.items()
    }


def atom_features(atoms: Sequence[Atom], n_atoms: int) -> dict[str, np.ndarray]:
    """The per-atom features of the real atoms, zero-padded to `n_atoms`."""
    ref_pos = np.zeros((n_atoms, 3), np.float32)
    ref_element = np.zeros(n_atoms, np.int64)
    ref_charge = np.zeros(n_atoms, np.int8)
    name_chars = np.zeros((n_atoms, 4), np.int64)
    space_uid = np.zeros(n_atoms, np.int64)
    mask = np.zeros(n_atoms, bool)
    atom_to_token = np.zeros(n_atoms, np.int64)
    for i, atom in enumerate(atoms):
        ref_pos[i] = atom.ref_pos
        ref_charge[i] = atom.charge
        space_uid[i] = atom.space_uid
        mask[i] = True
        ref_element[i] = element_atomic_number(atom.element)
        name_chars[i] = encode_atom_name(atom.name)
        atom_to_token[i] = atom.token_index
    return {
        "ref_pos": ref_pos,
        "ref_element": ref_element,
        "ref_charge": ref_charge,
        "ref_atom_name_chars": name_chars,
        "ref_space_uid": space_uid,
        "atom_attention_mask": mask,
        "atom_to_token": atom_to_token,
    }


def build_features(tokenization: Tokenization, token_bonds: np.ndarray) -> dict[str, np.ndarray]:
    """Every feature of the table above for one tokenized job (`token_bonds` is ``[L, L, 1]``)."""
    n_atoms = padded_atom_count(len(tokenization.atoms))
    return {
        **token_features(tokenization.tokens),
        "token_bonds": token_bonds.astype(np.float32),
        "token_attention_mask": np.ones(len(tokenization.tokens), bool),
        **atom_features(tokenization.atoms, n_atoms),
        "distogram_atom_idx": representative_atoms(tokenization),
    }


# How each feature grows when a job is padded to a larger shape (see `pad_features`).
_TOKEN_FEATURES = frozenset(
    {
        "token_index",
        "residue_index",
        "asym_id",
        "entity_id",
        "sym_id",
        "mol_type",
        "res_type",
        "input_ids",
        "token_attention_mask",
        "distogram_atom_idx",
        "deletion_mean",
    }
)
_ATOM_FEATURES = frozenset(
    {
        "ref_pos",
        "ref_element",
        "ref_charge",
        "ref_atom_name_chars",
        "ref_space_uid",
        "atom_attention_mask",
        "atom_to_token",
    }
)
_MSA_FEATURES = frozenset({"msa", "has_deletion", "deletion_value", "msa_attention_mask"})  # [rows, tokens]


def pad_features(
    features: Mapping[str, np.ndarray], *, tokens: int, atoms: int, msa_rows: int | None = None
) -> dict[str, np.ndarray]:
    """Padded tokens, atoms, and MSA rows are masked. A requested size smaller than the input raises ValueError."""
    n_tokens, n_atoms = len(features["token_index"]), len(features["ref_pos"])
    rows = features["msa"].shape[0] if "msa" in features else 0
    if atoms % ATOM_PAD_MULTIPLE:
        raise ValueError(f"atoms must be a multiple of {ATOM_PAD_MULTIPLE}, got {atoms}")
    if tokens < n_tokens or atoms < n_atoms or (msa_rows is not None and msa_rows < rows):
        raise ValueError(
            f"cannot pad {n_tokens} tokens, {n_atoms} atoms and {rows} alignment rows down to "
            f"{tokens}, {atoms} and {msa_rows}"
        )
    rows_to = rows if msa_rows is None else msa_rows
    out = {}
    for name, value in features.items():
        value = np.asarray(value)
        if name in _TOKEN_FEATURES:
            shape = (tokens, *value.shape[1:])
        elif name in _ATOM_FEATURES:
            shape = (atoms, *value.shape[1:])
        elif name in _MSA_FEATURES:
            shape = (rows_to, tokens)
        elif name == "token_bonds":
            shape = (tokens, tokens, *value.shape[2:])
        else:
            raise ValueError(f"cannot pad the feature {name!r}: classify it in mufold.models.esmfold2.data.features")
        padded = np.zeros(shape, value.dtype)
        padded[tuple(slice(0, n) for n in value.shape)] = value
        out[name] = padded
    return out
