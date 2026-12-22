from mufold.nn.alphafold3.constants import (
    ELEMENT_INDEX,
    ELEMENTS,
    MSA_DNA_TO_ID,
    MSA_PROTEIN_TO_ID,
    MSA_RNA_TO_ID,
    RESTYPE_BACKBONE_INDEX,
    RESTYPE_PSEUDOBETA_INDEX,
)
from mufold.nn.alphafold3.constants import PROTEIN_STD_ONE_TO_THREE as PROTEIN_ONE_TO_CCD
from mufold.nn.alphafold3.constants import RES_ATOMS as RES_ATOM_ORDER
from mufold.nn.alphafold3.constants import STD_RESIDUES_WITH_GAP as STD_RESIDUES

__all__ = [
    "CCD_TO_ONE_LETTER",
    "DNA_ONE_TO_CCD",
    "ELEMENTS",
    "ELEMENT_INDEX",
    "GAP_RESTYPE",
    "MSA_DNA_TO_ID",
    "MSA_PROTEIN_TO_ID",
    "MSA_RNA_TO_ID",
    "NUCLEIC_BACKBONE_ATOMS",
    "N_ELEMENTS",
    "N_RESTYPES",
    "PROTEIN_BACKBONE_ATOMS",
    "PROTEIN_ONE_TO_CCD",
    "PURINE_RESIDUES",
    "PYRIMIDINE_RESIDUES",
    "RESTYPE_BACKBONE_INDEX",
    "RESTYPE_INDEX",
    "RESTYPE_PSEUDOBETA_INDEX",
    "RES_ATOM_ORDER",
    "RNA_ONE_TO_CCD",
    "STD_RESIDUES",
    "UNKNOWN_RESTYPE",
]

N_RESTYPES = len(STD_RESIDUES)

UNKNOWN_RESTYPE = STD_RESIDUES["UNK"]

RESTYPE_INDEX = STD_RESIDUES

N_ELEMENTS = len(ELEMENTS)

PROTEIN_BACKBONE_ATOMS: frozenset[str] = frozenset({"C", "CA", "N", "O", "OXT"})

NUCLEIC_BACKBONE_ATOMS: frozenset[str] = frozenset(
    {
        "C1'",
        "C1*",
        "C2'",
        "C2*",
        "C3'",
        "C3*",
        "C4'",
        "C4*",
        "C5'",
        "C5*",
        "O1P",
        "O2'",
        "O2*",
        "O2P",
        "O3'",
        "O3*",
        "O3P",
        "O3T",
        "O4'",
        "O4*",
        "O5'",
        "O5*",
        "O5T",
        "OP1",
        "OP2",
        "OP3",
        "P",
    }
)

PURINE_RESIDUES: frozenset[str] = frozenset({"A", "DA", "DG", "G"})

PYRIMIDINE_RESIDUES: frozenset[str] = frozenset({"C", "DC", "DT", "U"})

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

RNA_ONE_TO_CCD: dict[str, str] = {
    "A": "A",
    "G": "G",
    "C": "C",
    "U": "U",
    "X": "N",
    "I": "I",
    "N": "N",
}

CCD_TO_ONE_LETTER: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "ASX": "B",
    "GLX": "Z",
}

GAP_RESTYPE = MSA_PROTEIN_TO_ID["-"]
