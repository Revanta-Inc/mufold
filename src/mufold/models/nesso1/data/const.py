from mufold.models.boltz2.data.const import (
    bond_type_ids,
    bond_types,
    canonical_tokens,
    chain_type_ids,
    chain_types,
    chirality_type_ids,
    chirality_types,
    num_elements,
    num_tokens,
    prot_letter_to_token,
    ref_atoms,
    token_ids,
    tokens,
    unk_bond_type,
    unk_chirality_type,
    unk_token,
    unk_token_ids,
)
from mufold.models.boltz2.data.const import res_to_center_atom as _center
from mufold.models.boltz2.data.const import res_to_disto_atom as _disto

__all__ = [
    "bond_type_ids",
    "bond_types",
    "canonical_tokens",
    "chain_type_ids",
    "chain_types",
    "chirality_type_ids",
    "chirality_types",
    "hybridization_map",
    "hybridization_type_ids",
    "num_elements",
    "num_tokens",
    "pocket_contact_info",
    "prot_letter_to_token",
    "ref_atoms",
    "res_to_center_atom",
    "res_to_center_atom_id",
    "res_to_disto_atom",
    "res_to_disto_atom_id",
    "token_ids",
    "tokens",
    "unk_bond_type",
    "unk_chirality_type",
    "unk_hybridization_type",
    "unk_token",
    "unk_token_ids",
]

hybridization_map = ["S", "SP", "SP2", "SP2D", "SP3", "SP3D", "SP3D2", "OTHER", "UNSPECIFIED"]

hybridization_type_ids = {hybrid: i for i, hybrid in enumerate(hybridization_map)}

unk_hybridization_type = "UNSPECIFIED"

# Nesso iterates UNK before the canonical residues.
res_to_center_atom = {"UNK": _center["UNK"], **_center}

# Nesso iterates UNK before the canonical residues.
res_to_disto_atom = {"UNK": _disto["UNK"], **_disto}

res_to_center_atom_id = {res: ref_atoms[res].index(atom) for res, atom in res_to_center_atom.items()}

res_to_disto_atom_id = {res: ref_atoms[res].index(atom) for res, atom in res_to_disto_atom.items()}

pocket_contact_info = {"UNSPECIFIED": 0, "UNSELECTED": 1, "POCKET": 2, "BINDER": 3}
