import numpy as np

from mufold.models.nesso1.data import const
from mufold.models.nesso1.data.structure import Structure

__all__ = ["Token", "TokenBond", "Tokenized", "tokenize_structure"]

Token = [
    ("token_idx", np.dtype("i4")),
    ("atom_idx", np.dtype("i4")),
    ("atom_num", np.dtype("i4")),
    ("res_idx", np.dtype("i4")),
    ("res_type", np.dtype("i4")),
    ("res_name", np.dtype("<U8")),
    ("sym_id", np.dtype("i4")),
    ("asym_id", np.dtype("i4")),
    ("entity_id", np.dtype("i4")),
    ("mol_type", np.dtype("i4")),
    ("center_idx", np.dtype("i4")),
    ("disto_idx", np.dtype("i4")),
    ("center_coords", np.dtype("3f4")),
    ("disto_coords", np.dtype("3f4")),
    ("resolved_mask", np.dtype("?")),
    ("disto_mask", np.dtype("?")),
    ("modified", np.dtype("?")),
]

TokenBond = [
    ("token_1", np.dtype("i4")),
    ("token_2", np.dtype("i4")),
    ("type", np.dtype("i1")),
]


class Tokenized:
    __slots__ = ("bonds", "record", "structure", "tokens")

    def __init__(self, tokens, bonds, structure, record=None) -> None:  # noqa: ANN001
        self.tokens = tokens
        self.bonds = bonds
        self.structure = structure
        self.record = record


def _unk_token_id(chain: np.ndarray) -> int:
    mol_type = int(chain["mol_type"])
    if mol_type == const.chain_type_ids["DNA"]:
        return const.token_ids[const.unk_token["DNA"]]
    if mol_type == const.chain_type_ids["RNA"]:
        return const.token_ids[const.unk_token["RNA"]]
    return const.token_ids[const.unk_token["PROTEIN"]]


def tokenize_structure(struct: Structure) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(tokens, token_bonds)`` for a structure's unmasked chains."""
    token_data: list[tuple] = []
    token_idx = 0
    atom_to_token: dict[int, int] = {}
    offset = int(struct.ensemble[0]["atom_coord_idx"])

    for chain in struct.chains[struct.mask]:
        res_start = int(chain["res_idx"])
        res_end = res_start + int(chain["res_num"])
        for res in struct.residues[res_start:res_end]:
            atom_start = int(res["atom_idx"])
            atom_end = atom_start + int(res["atom_num"])

            if res["is_standard"] or chain["mol_type"] != const.chain_type_ids["NONPOLYMER"]:
                # One token per residue; `res_type` is the residue's own token
                # for a standard residue, the chain's unknown token otherwise.
                standard = bool(res["is_standard"])
                # Center and distogram atom IDs before the residue’s first atom are residue-relative.
                if atom_start > res["atom_center"]:
                    center_idx = int(res["atom_center"]) + atom_start
                    disto_idx = int(res["atom_disto"]) + atom_start
                else:
                    center_idx = int(res["atom_center"])
                    disto_idx = int(res["atom_disto"])
                center = struct.atoms[center_idx]
                disto = struct.atoms[disto_idx]
                token_data.append(
                    (
                        token_idx,
                        int(res["atom_idx"]),
                        int(res["atom_num"]),
                        int(res["res_idx"]),
                        int(res["res_type"]) if standard else _unk_token_id(chain),
                        res["name"],
                        int(chain["sym_id"]),
                        int(chain["asym_id"]),
                        int(chain["entity_id"]),
                        int(chain["mol_type"]),
                        center_idx,
                        disto_idx,
                        struct.coords[offset + center_idx]["coords"],
                        struct.coords[offset + disto_idx]["coords"],
                        bool(res["is_present"] & center["is_present"]),
                        bool(res["is_present"] & disto["is_present"]),
                        not standard,
                    )
                )
                atom_to_token.update(dict.fromkeys(range(atom_start, atom_end), token_idx))
                token_idx += 1
                continue

            # A ligand residue: one token per heavy atom.
            unk_id = const.token_ids[const.unk_token["PROTEIN"]]
            atom_data = struct.atoms[atom_start:atom_end]
            atom_coords = struct.coords[offset + atom_start : offset + atom_end]["coords"]
            for i, atom in enumerate(atom_data):
                if atom["element"] == 1:
                    continue
                index = atom_start + i
                token_data.append(
                    (
                        token_idx,
                        index,
                        1,
                        int(res["res_idx"]),
                        unk_id,
                        res["name"],
                        int(chain["sym_id"]),
                        int(chain["asym_id"]),
                        int(chain["entity_id"]),
                        int(chain["mol_type"]),
                        index,
                        index,
                        atom_coords[i],
                        atom_coords[i],
                        bool(res["is_present"] & atom["is_present"]),
                        bool(res["is_present"] & atom["is_present"]),
                        False,
                    )
                )
                atom_to_token[index] = token_idx
                token_idx += 1

    token_bonds = [
        (atom_to_token[int(b["atom_1"])], atom_to_token[int(b["atom_2"])], int(b["type"]) + 1)
        for b in struct.bonds
        if int(b["atom_1"]) in atom_to_token and int(b["atom_2"]) in atom_to_token
    ]
    return np.array(token_data, dtype=Token), np.array(token_bonds, dtype=TokenBond)
