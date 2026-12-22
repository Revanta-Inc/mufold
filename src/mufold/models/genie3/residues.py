import numpy as np

from mufold import AtomArray
from mufold.models.genie3.features import ATOM_SYMBOLS, ATOM_TYPES, N_RESTYPE

__all__ = ["AA_ATOM_NAMES", "PROTEIN_RESTYPES", "ResidueFeatures", "residue_features"]

# generation/np/protein_constants.py
PROTEIN_RESTYPES = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
)
MODIFIED_RESTYPES = {"MSE": "MET", "SEC": "CYS", "PYL": "LYS"}

# Backbone first (N, CA, C, O), then sidechain heavy atoms.
_BACKBONE = ("N", "CA", "C", "O")
_SIDECHAIN = {
    "ALA": ("CB",),
    "ARG": ("CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"),
    "ASN": ("CB", "CG", "OD1", "ND2"),
    "ASP": ("CB", "CG", "OD1", "OD2"),
    "CYS": ("CB", "SG"),
    "GLN": ("CB", "CG", "CD", "OE1", "NE2"),
    "GLU": ("CB", "CG", "CD", "OE1", "OE2"),
    "GLY": (),
    "HIS": ("CB", "CG", "ND1", "CD2", "CE1", "NE2"),
    "ILE": ("CB", "CG1", "CG2", "CD1"),
    "LEU": ("CB", "CG", "CD1", "CD2"),
    "LYS": ("CB", "CG", "CD", "CE", "NZ"),
    "MET": ("CB", "CG", "SD", "CE"),
    "PHE": ("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "PRO": ("CB", "CG", "CD"),
    "SER": ("CB", "OG"),
    "THR": ("CB", "OG1", "CG2"),
    "TRP": ("CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
    "TYR": ("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"),
    "VAL": ("CB", "CG1", "CG2"),
    "UNK": (),
}
AA_ATOM_NAMES = {name: _BACKBONE + atoms for name, atoms in _SIDECHAIN.items()}


class ResidueFeatures:
    __slots__ = ("atom_mask", "atom_positions", "atom_symbol", "atom_type", "name", "restype")

    def __init__(self, name: str, atom_names: list[str], coords: np.ndarray, elements: list[str]) -> None:
        self.name = name
        order = AA_ATOM_NAMES[name]
        present = {n: (c, e) for n, c, e in zip(atom_names, coords, elements, strict=True)}

        self.restype = np.zeros(N_RESTYPE)
        if name in PROTEIN_RESTYPES:
            self.restype[PROTEIN_RESTYPES.index(name)] = 1.0

        self.atom_type = np.eye(len(ATOM_TYPES))[[ATOM_TYPES.index(n) for n in order]]
        self.atom_mask = np.array([n in present for n in order])
        self.atom_positions = np.array([present[n][0] if n in present else np.zeros(3) for n in order])
        symbol = np.eye(len(ATOM_SYMBOLS))
        self.atom_symbol = np.array(
            [symbol[ATOM_SYMBOLS.index(present[n][1])] if n in present else np.zeros(4) for n in order]
        )

    @property
    def is_unknown(self) -> bool:
        return bool(self.restype.sum() == 0)


def residue_features(structure: AtomArray, chain: str, res_id: int) -> ResidueFeatures:
    selection = (structure.chain_id == chain) & (structure.res_id == res_id)
    if not selection.any():
        raise ValueError(f"the structure has no protein residue {chain}{res_id}")
    atoms = structure[selection]
    if len(np.unique(atoms.ins_code)) > 1:
        raise ValueError(f"residues {chain}{res_id} differ only by insertion code: renumber the structure")
    name = str(atoms.res_name[0])
    name = MODIFIED_RESTYPES.get(name, name)
    if name not in AA_ATOM_NAMES:
        name = "UNK"
    return ResidueFeatures(
        name,
        [str(n) for n in atoms.atom_name],
        np.asarray(atoms.coord, dtype=np.float64),
        [str(e).capitalize() for e in atoms.element],
    )
