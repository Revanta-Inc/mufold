# Space-separated tables make the native ordering visible without repeating indices.
# ruff: noqa: SIM905

STD_RESIDUES_WITH_GAP: dict[str, int] = {
    name: i
    for i, name in enumerate(
        (
            "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL UNK "
            "A G C U N DA DG DC DT DN -"
        ).split()
    )
}

ELEMENTS: tuple[str, ...] = tuple(
    (
        "H HE LI BE B C N O F NE NA MG AL SI P S CL AR K CA SC TI V CR MN FE CO NI CU ZN GA GE AS SE BR "
        "KR RB SR Y ZR NB MO TC RU RH PD AG CD IN SN SB TE I XE CS BA LA CE PR ND PM SM EU GD TB DY HO "
        "ER TM YB LU HF TA W RE OS IR PT AU HG TL PB BI PO AT RN FR RA AC TH PA U NP PU AM CM BK CF ES "
        "FM MD NO LR RF DB SG BH HS MT DS RG CN NH FL MC LV TS OG"
    ).split()
) + tuple(f"UNK_ELEM_{i}" for i in range(119, 129))

ELEMENT_INDEX: dict[str, int] = {symbol: i for i, symbol in enumerate(ELEMENTS)}

PROTEIN_STD_ONE_TO_THREE: dict[str, str] = {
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
    "-": "-",
}

RES_ATOMS: dict[str, dict[str, int]] = {
    residue: {atom: i for i, atom in enumerate(names.split())}
    for residue, names in {
        "ALA": "N CA C O CB OXT",
        "ARG": "N CA C O CB CG CD NE CZ NH1 NH2 OXT",
        "ASN": "N CA C O CB CG OD1 ND2 OXT",
        "ASP": "N CA C O CB CG OD1 OD2 OXT",
        "CYS": "N CA C O CB SG OXT",
        "GLN": "N CA C O CB CG CD OE1 NE2 OXT",
        "GLU": "N CA C O CB CG CD OE1 OE2 OXT",
        "GLY": "N CA C O OXT",
        "HIS": "N CA C O CB CG ND1 CD2 CE1 NE2 OXT",
        "ILE": "N CA C O CB CG1 CG2 CD1 OXT",
        "LEU": "N CA C O CB CG CD1 CD2 OXT",
        "LYS": "N CA C O CB CG CD CE NZ OXT",
        "MET": "N CA C O CB CG SD CE OXT",
        "PHE": "N CA C O CB CG CD1 CD2 CE1 CE2 CZ OXT",
        "PRO": "N CA C O CB CG CD OXT",
        "SER": "N CA C O CB OG OXT",
        "THR": "N CA C O CB OG1 CG2 OXT",
        "TRP": "N CA C O CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2 OXT",
        "TYR": "N CA C O CB CG CD1 CD2 CE1 CE2 CZ OH OXT",
        "VAL": "N CA C O CB CG1 CG2 OXT",
        "UNK": "N CA C O CB CG OXT",
        "DA": "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' C1' N9 C8 N7 C5 C6 N6 N1 C2 N3 C4",
        "DC": "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' C1' N1 C2 O2 N3 C4 N4 C5 C6",
        "DG": "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' C1' N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4",
        "DT": "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' C1' N1 C2 O2 N3 C4 O4 C5 C7 C6",
        "DN": "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' C1'",
        "A": "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' O2' C1' N9 C8 N7 C5 C6 N6 N1 C2 N3 C4",
        "C": "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' O2' C1' N1 C2 O2 N3 C4 N4 C5 C6",
        "G": "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' O2' C1' N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4",
        "U": "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' O2' C1' N1 C2 O2 N3 C4 O4 C5 C6",
        "N": "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' O2' C1'",
    }.items()
}

MSA_PROTEIN_TO_ID: dict[str, int] = {
    letter: STD_RESIDUES_WITH_GAP[residue]
    for letter, residue in zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ-",
        (
            "ALA ASP CYS ASP GLU PHE GLY HIS ILE UNK LYS LEU MET ASN UNK PRO GLN ARG SER THR CYS VAL TRP UNK TYR GLU -"
        ).split(),
        strict=True,
    )
}

MSA_RNA_TO_ID: dict[str, int] = {
    letter: STD_RESIDUES_WITH_GAP[residue]
    for letter, residue in zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ-",
        "A N C N N N G N N N N N N N N N N N N N U N N N N N -".split(),
        strict=True,
    )
}

MSA_DNA_TO_ID: dict[str, int] = {
    letter: STD_RESIDUES_WITH_GAP[residue]
    for letter, residue in zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ-",
        "DA DN DC DN DN DN DG DN DN DN DN DN DN DN DN DN DN DN DN DT DN DN DN DN DN DN -".split(),
        strict=True,
    )
}

RESTYPE_PSEUDOBETA_INDEX: tuple[int, ...] = (
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    1,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    0,
    22,
    23,
    14,
    14,
    0,
    21,
    22,
    13,
    13,
    0,
    0,
)

RESTYPE_BACKBONE_INDEX: tuple[tuple[int, int, int], ...] = (
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (2, 1, 0),
    (0, 0, 0),
    (12, 8, 6),
    (12, 8, 6),
    (12, 8, 6),
    (12, 8, 6),
    (0, 0, 0),
    (12, 8, 6),
    (12, 8, 6),
    (12, 8, 6),
    (12, 8, 6),
    (0, 0, 0),
    (0, 0, 0),
)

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
