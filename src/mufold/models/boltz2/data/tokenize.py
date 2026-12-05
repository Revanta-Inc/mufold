import numpy as np

from mufold.models.boltz2.data import const
from mufold.models.boltz2.data.structure import AffinityInfo, Structure

__all__ = ["TOKEN", "TOKEN_BOND", "compute_frame", "tokenize_structure"]

TOKEN = np.dtype(
    [
        ("token_idx", "i4"),
        ("atom_idx", "i4"),
        ("atom_num", "i4"),
        ("res_idx", "i4"),
        ("res_type", "i4"),
        ("res_name", "<U8"),
        ("sym_id", "i4"),
        ("asym_id", "i4"),
        ("entity_id", "i4"),
        ("mol_type", "i4"),
        ("center_idx", "i4"),
        ("disto_idx", "i4"),
        ("center_coords", "3f4"),
        ("disto_coords", "3f4"),
        ("resolved_mask", "?"),
        ("disto_mask", "?"),
        ("modified", "?"),
        ("frame_rot", "9f4"),
        ("frame_t", "3f4"),
        ("frame_mask", "i4"),
        ("cyclic_period", "i4"),
        ("affinity_mask", "?"),
    ]
)
TOKEN_BOND = np.dtype([("token_1", "i4"), ("token_2", "i4"), ("type", "i1")])

_IDENTITY = np.eye(3).flatten()


def compute_frame(n: np.ndarray, ca: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Backbone frame from N, CA, C (only used for templates)."""
    v1 = c - ca
    v2 = n - ca
    e1 = v1 / (np.linalg.norm(v1) + 1e-10)
    u2 = v2 - e1 * np.dot(e1.T, v2)
    e2 = u2 / (np.linalg.norm(u2) + 1e-10)
    e3 = np.cross(e1, e2)
    return np.column_stack([e1, e2, e3]), ca


def _unk_token(mol_type: int) -> int:
    if mol_type == const.chain_type_ids["DNA"]:
        return const.token_ids[const.unk_token["DNA"]]
    if mol_type == const.chain_type_ids["RNA"]:
        return const.token_ids[const.unk_token["RNA"]]
    return const.token_ids[const.unk_token["PROTEIN"]]


def tokenize_structure(struct: Structure, affinity: AffinityInfo | None = None) -> tuple[np.ndarray, np.ndarray]:
    tokens: list[tuple] = []
    atom_to_token: dict[int, int] = {}
    atoms, coords = struct.atoms, struct.atoms["coords"]
    nonpolymer = const.chain_type_ids["NONPOLYMER"]

    for chain in struct.chains:
        is_protein = chain["mol_type"] == const.chain_type_ids["PROTEIN"]
        affinity_mask = affinity is not None and int(chain["asym_id"]) == int(affinity.chain_id)
        per_chain = (
            chain["sym_id"],
            chain["asym_id"],
            chain["entity_id"],
            chain["mol_type"],
        )
        res_start = chain["res_idx"]
        for res in struct.residues[res_start : res_start + chain["res_num"]]:
            atom_start, atom_end = res["atom_idx"], res["atom_idx"] + res["atom_num"]

            if res["is_standard"] or chain["mol_type"] != nonpolymer:
                # A standard residue, or (Boltz-2) a modified residue: one token.
                center, disto = atoms[res["atom_center"]], atoms[res["atom_disto"]]
                frame_rot, frame_t, frame_mask = _IDENTITY, np.zeros(3), False
                if res["is_standard"] and is_protein:
                    n, ca, c = atoms[atom_start], atoms[atom_start + 1], atoms[atom_start + 2]
                    frame_mask = bool(ca["is_present"] & c["is_present"] & n["is_present"])
                    if frame_mask:
                        rot, frame_t = compute_frame(n["coords"], ca["coords"], c["coords"])
                        frame_rot = rot.flatten()
                token_idx = len(tokens)
                tokens.append(
                    (
                        token_idx,
                        res["atom_idx"],
                        res["atom_num"],
                        res["res_idx"],
                        res["res_type"] if res["is_standard"] else _unk_token(chain["mol_type"]),
                        res["name"],
                        *per_chain,
                        res["atom_center"],
                        res["atom_disto"],
                        coords[res["atom_center"]],
                        coords[res["atom_disto"]],
                        res["is_present"] & center["is_present"],
                        res["is_present"] & disto["is_present"],
                        not res["is_standard"],
                        frame_rot,
                        frame_t,
                        frame_mask,
                        chain["cyclic_period"],
                        affinity_mask,
                    )
                )
                atom_to_token.update(dict.fromkeys(range(atom_start, atom_end), token_idx))
            else:
                # A ligand residue: one token per atom, typed as the protein UNK token.
                unk_id = const.token_ids[const.unk_token["PROTEIN"]]
                for index in range(atom_start, atom_end):
                    is_present = res["is_present"] & atoms[index]["is_present"]
                    token_idx = len(tokens)
                    tokens.append(
                        (
                            token_idx,
                            index,
                            1,
                            res["res_idx"],
                            unk_id,
                            res["name"],
                            *per_chain,
                            index,
                            index,
                            coords[index],
                            coords[index],
                            is_present,
                            is_present,
                            False,  # chain["mol_type"] != NONPOLYMER, always False here
                            _IDENTITY,
                            np.zeros(3),
                            False,
                            chain["cyclic_period"],
                            affinity_mask,
                        )
                    )
                    atom_to_token[index] = token_idx

    bonds = [
        (atom_to_token[b["atom_1"]], atom_to_token[b["atom_2"]], b["type"] + 1)
        for b in struct.bonds
        if b["atom_1"] in atom_to_token and b["atom_2"] in atom_to_token
    ]
    return np.array(tokens, dtype=TOKEN), np.array(bonds, dtype=TOKEN_BOND)
