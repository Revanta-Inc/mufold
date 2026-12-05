from mufold.nn.alphafold3.constants import (
    ELEMENT_INDEX,
    ELEMENTS,
    MSA_DNA_TO_ID,
    MSA_PROTEIN_TO_ID,
    MSA_RNA_TO_ID,
    PROTEIN_STD_ONE_TO_THREE,
    RES_ATOMS,
    RESTYPE_BACKBONE_INDEX,
    RESTYPE_PSEUDOBETA_INDEX,
    STD_RESIDUES_WITH_GAP,
)

__all__ = [
    "ATOM37",
    "ATOM37_ORDER",
    "DENSE_ATOM_TO_ATOM37",
    "DNA_ONE_TO_CCD",
    "DNA_STD_RESIDUES",
    "ELEMENTS",
    "ELEMENT_INDEX",
    "ELEMENT_TOKENS",
    "GAP",
    "MSA_DNA_TO_ID",
    "MSA_PROTEIN_TO_ID",
    "MSA_RNA_TO_ID",
    "N_RESTYPES",
    "PROTEIN_ONE_TO_CCD",
    "PROTEIN_STD_ONE_TO_THREE",
    "RESTYPE_BACKBONE_INDEX",
    "RESTYPE_PSEUDOBETA_INDEX",
    "RES_ATOMS",
    "RNA_ONE_TO_CCD",
    "RNA_STD_RESIDUES",
    "STD_RESIDUES",
    "STD_RESIDUES_WITH_GAP",
    "UNKNOWN_PROTEIN",
]

PROTEIN_ONE_TO_CCD: dict[str, str] = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
    "X": "UNK",
}

DNA_ONE_TO_CCD: dict[str, str] = {
    "A": "DA",
    "G": "DG",
    "C": "DC",
    "T": "DT",
    "X": "DN",
    "I": "DI",
    "N": "DN",
    "U": "DU",
}

RNA_ONE_TO_CCD: dict[str, str] = {"A": "A", "G": "G", "C": "C", "U": "U", "X": "N", "I": "I", "N": "N"}

DNA_STD_RESIDUES: tuple[str, ...] = ("DA", "DG", "DC", "DT", "DN")

RNA_STD_RESIDUES: tuple[str, ...] = ("A", "G", "C", "U", "N")

ATOM37: tuple[str, ...] = (
    "N",
    "CA",
    "C",
    "CB",
    "O",
    "CG",
    "CG1",
    "CG2",
    "OG",
    "OG1",
    "SG",
    "CD",
    "CD1",
    "CD2",
    "ND1",
    "ND2",
    "OD1",
    "OD2",
    "SD",
    "CE",
    "CE1",
    "CE2",
    "CE3",
    "NE",
    "NE1",
    "NE2",
    "OE1",
    "OE2",
    "CH2",
    "NH1",
    "NH2",
    "OH",
    "CZ",
    "CZ2",
    "CZ3",
    "NZ",
    "OXT",
)

DENSE_ATOM_TO_ATOM37: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 4, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 5, 11, 23, 32, 29, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 5, 16, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 5, 16, 17, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 5, 11, 26, 25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 5, 11, 26, 27, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 5, 14, 13, 20, 25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 6, 7, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 5, 12, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 5, 11, 19, 35, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 5, 18, 19, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 5, 12, 13, 20, 21, 32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 5, 11, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 9, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 5, 12, 13, 24, 21, 22, 33, 34, 28, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 5, 12, 13, 20, 21, 32, 31, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 4, 3, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
)

STD_RESIDUES: dict[str, int] = {name: i for name, i in STD_RESIDUES_WITH_GAP.items() if name != "-"}

N_RESTYPES = len(STD_RESIDUES_WITH_GAP)

GAP = STD_RESIDUES_WITH_GAP["-"]

UNKNOWN_PROTEIN = STD_RESIDUES_WITH_GAP["UNK"]

ELEMENT_TOKENS: dict[str, int] = {symbol: len(STD_RESIDUES) + i for i, symbol in enumerate(ELEMENTS)}

ATOM37_ORDER: dict[str, int] = {name: i for i, name in enumerate(ATOM37)}
