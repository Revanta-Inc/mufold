from mufold.alphabet import AMINO_ACIDS
from mufold.ccd import ATOMIC_NUMBERS

# Molecule types, as the ``mol_type`` feature.
MOL_TYPE_PROTEIN = 0
MOL_TYPE_DNA = 1
MOL_TYPE_RNA = 2
MOL_TYPE_NONPOLYMER = 3

# ``res_type`` ids that are not table entries.
PROTEIN_UNK_RES_TYPE = 22
RNA_UNK_RES_TYPE = 27
DNA_UNK_RES_TYPE = 32

# ``input_ids`` (ESM-2 vocabulary) given to DNA, RNA, ligand and modified-residue tokens.
DNA_RNA_LIGAND_INPUT_ID = 24

# MSA vocabulary id of a gap.
MSA_GAP_TOKEN_ID = 1

_AMINO_ACID_CCD = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()  # noqa: SIM905
_RNA_CCD = ["A", "G", "C", "U"]
_DNA_CCD = ["DA", "DG", "DC", "DT"]

# CCD code of each ``res_type`` (the unknown of each class is its generic component: UNK, N, DN).
RES_TYPE_TO_CCD: dict[int, str] = dict(enumerate([*_AMINO_ACID_CCD, "UNK", *_RNA_CCD, "N", *_DNA_CCD, "DN"], start=2))
PROTEIN_RESIDUE_TO_RES_TYPE: dict[str, int] = {code: i for i, code in enumerate(_AMINO_ACID_CCD, start=2)} | {"MSE": 14}
RNA_RESIDUE_TO_RES_TYPE: dict[str, int] = {code: i for i, code in enumerate(_RNA_CCD, start=23)}
DNA_RESIDUE_TO_RES_TYPE: dict[str, int] = {code: i for i, code in enumerate(_DNA_CCD, start=28)}

PROTEIN_3TO1: dict[str, str] = dict(zip(_AMINO_ACID_CCD, AMINO_ACIDS, strict=True)) | {"MSE": "M"}
PROTEIN_1TO3: dict[str, str] = dict(zip(AMINO_ACIDS, _AMINO_ACID_CCD, strict=True)) | {"X": "UNK"}
DNA_1TO3: dict[str, str] = {"A": "DA", "T": "DT", "C": "DC", "G": "DG"}
RNA_1TO3: dict[str, str] = {"A": "A", "U": "U", "C": "C", "G": "G"}

# Amino acid vocabulary IDs are 4–23. X uses unknown ID 3.
ESM_PROTEIN_VOCAB: dict[str, int] = {letter: i for i, letter in enumerate("LAGVSERTIDPKQNFYMHWC", start=4)} | {"X": 3}

# These atom-specific formal charges override the CCD values.
CHARGED_ATOMS: dict[tuple[str, str], int] = {
    ("LYS", "NZ"): 1,
    ("ARG", "NH2"): 1,
    ("HIS", "ND1"): 1,
    ("PO4", "O2"): -1,
    ("PO4", "O3"): -1,
    ("PO4", "O4"): -1,
    ("SO4", "O3"): -1,
    ("SO4", "O4"): -1,
    ("MG", "MG"): 2,
    ("ZN", "ZN"): 2,
    ("CA", "CA"): 2,
    ("FE2", "FE"): 2,
    ("MN", "MN"): 2,
    ("CO", "CO"): 2,
    ("NCO", "CO"): 3,
    ("CU", "CU"): 2,
    ("NI", "NI"): 2,
    ("K", "K"): 1,
    ("NA", "NA"): 1,
    ("CD", "CD"): 2,
    ("CL", "CL"): -1,
    ("ACT", "OXT"): -1,
    ("NAD", "O2N"): -1,
    ("NAD", "N1N"): 1,
    ("NAP", "O2N"): -1,
    ("NAP", "N1N"): 1,
    ("IMD", "N3"): 1,
    ("SAM", "SD"): 1,
    ("FE", "FE"): 3,
    ("A1BH3", "N3"): 1,
}

# Unknown elements and helium have atomic number zero in this encoding.
ELEMENT_TO_ATOMIC_NUM: dict[str, int] = {s: z for s, z in ATOMIC_NUMBERS.items() if z <= 92 and s != "HE"}

# Heavy atoms of each standard residue, in order: the backbone, then the side chain. MSE has MET's atoms, UNK none.
_SIDE_CHAINS = {
    "ALA": "CB",
    "ARG": "CB CG CD NE CZ NH1 NH2",
    "ASN": "CB CG OD1 ND2",
    "ASP": "CB CG OD1 OD2",
    "CYS": "CB SG",
    "GLN": "CB CG CD OE1 NE2",
    "GLU": "CB CG CD OE1 OE2",
    "GLY": "",
    "HIS": "CB CG ND1 CD2 CE1 NE2",
    "ILE": "CB CG1 CG2 CD1",
    "LEU": "CB CG CD1 CD2",
    "LYS": "CB CG CD CE NZ",
    "MET": "CB CG SD CE",
    "PHE": "CB CG CD1 CD2 CE1 CE2 CZ",
    "PRO": "CB CG CD",
    "SER": "CB OG",
    "THR": "CB OG1 CG2",
    "TRP": "CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2",
    "TYR": "CB CG CD1 CD2 CE1 CE2 CZ OH",
    "VAL": "CB CG1 CG2",
    "MSE": "CB CG SD CE",
    "UNK": "",
}
PROTEIN_HEAVY_ATOMS: dict[str, list[str]] = {
    code: ["N", "CA", "C", "O", *side_chain.split()] for code, side_chain in _SIDE_CHAINS.items()
}

# Nucleotides: the sugar-phosphate backbone, then the base. DNA has no 2'-hydroxyl; thymine's methyl C7 comes before C6.
DNA_BACKBONE_ATOMS: list[str] = ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'"]
RNA_BACKBONE_ATOMS: list[str] = ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"]
_BASES = {
    "A": "N9 C8 N7 C5 C6 N6 N1 C2 N3 C4",
    "G": "N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4",
    "C": "N1 C2 O2 N3 C4 N4 C5 C6",
    "U": "N1 C2 O2 N3 C4 O4 C5 C6",
    "T": "N1 C2 O2 N3 C4 O4 C5 C7 C6",
}
DNA_HEAVY_ATOMS: dict[str, list[str]] = {f"D{base}": [*DNA_BACKBONE_ATOMS, *_BASES[base].split()] for base in "AGCT"}
RNA_HEAVY_ATOMS: dict[str, list[str]] = {base: [*RNA_BACKBONE_ATOMS, *_BASES[base].split()] for base in "AGCU"}
