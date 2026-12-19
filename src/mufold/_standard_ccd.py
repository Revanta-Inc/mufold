# ruff: noqa: E501
"""Built-in CCD data for the 32 standard polymer residues and water (avoids network loads for standard structures)."""

from typing import Any

_TYPES = {
    "LP": "L-PEPTIDE LINKING",
    "P": "PEPTIDE LINKING",
    "RNA": "RNA LINKING",
    "DNA": "DNA LINKING",
    "NP": "NON-POLYMER",
}

_ROWS: tuple[tuple[str, str, str, str, str, str | None, str, str], ...] = (
    (
        "ALA",
        "LP",
        "ALANINE",
        "C3 H7 N O2",
        "89.093",
        "A",
        "N CA C O CB OXT H H2 HA HB1 HB2 HB3 HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-HB1 CB-HB2 CB-HB3 N-CA N-H N-H2 OXT-HXT",
    ),
    (
        "ARG",
        "LP",
        "ARGININE",
        "C6 H15 N4 O2",
        "175.209",
        "R",
        "N CA C O CB CG CD NE CZ NH1 NH2+1 OXT H H2 HA HB2 HB3 HG2 HG3 HD2 HD3 HE HH11 HH12 HH21 HH22 HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG CB-HB2 CB-HB3 CD-HD2 CD-HD3 CD-NE CG-CD CG-HG2 CG-HG3 CZ-NH1 CZ-NH2:2 N-CA N-H N-H2 NE-CZ NE-HE NH1-HH11 NH1-HH12 NH2-HH21 NH2-HH22 OXT-HXT",
    ),
    (
        "ASN",
        "LP",
        "ASPARAGINE",
        "C4 H8 N2 O3",
        "132.118",
        "N",
        "N CA C O CB CG OD1 ND2 OXT H H2 HA HB2 HB3 HD21 HD22 HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG CB-HB2 CB-HB3 CG-ND2 CG-OD1:2 N-CA N-H N-H2 ND2-HD21 ND2-HD22 OXT-HXT",
    ),
    (
        "ASP",
        "LP",
        "ASPARTIC ACID",
        "C4 H7 N O4",
        "133.103",
        "D",
        "N CA C O CB CG OD1 OD2 OXT H H2 HA HB2 HB3 HD2 HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG CB-HB2 CB-HB3 CG-OD1:2 CG-OD2 N-CA N-H N-H2 OD2-HD2 OXT-HXT",
    ),
    (
        "CYS",
        "LP",
        "CYSTEINE",
        "C3 H7 N O2 S",
        "121.158",
        "C",
        "N CA C O CB SG OXT H H2 HA HB2 HB3 HG HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-HB2 CB-HB3 CB-SG N-CA N-H N-H2 OXT-HXT SG-HG",
    ),
    (
        "GLN",
        "LP",
        "GLUTAMINE",
        "C5 H10 N2 O3",
        "146.144",
        "Q",
        "N CA C O CB CG CD OE1 NE2 OXT H H2 HA HB2 HB3 HG2 HG3 HE21 HE22 HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG CB-HB2 CB-HB3 CD-NE2 CD-OE1:2 CG-CD CG-HG2 CG-HG3 N-CA N-H N-H2 NE2-HE21 NE2-HE22 OXT-HXT",
    ),
    (
        "GLU",
        "LP",
        "GLUTAMIC ACID",
        "C5 H9 N O4",
        "147.129",
        "E",
        "N CA C O CB CG CD OE1 OE2 OXT H H2 HA HB2 HB3 HG2 HG3 HE2 HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG CB-HB2 CB-HB3 CD-OE1:2 CD-OE2 CG-CD CG-HG2 CG-HG3 N-CA N-H N-H2 OE2-HE2 OXT-HXT",
    ),
    (
        "GLY",
        "P",
        "GLYCINE",
        "C2 H5 N O2",
        "75.067",
        "G",
        "N CA C O OXT H H2 HA2 HA3 HXT",
        "C-O:2 C-OXT CA-C CA-HA2 CA-HA3 N-CA N-H N-H2 OXT-HXT",
    ),
    (
        "HIS",
        "LP",
        "HISTIDINE",
        "C6 H10 N3 O2",
        "156.162",
        "H",
        "N CA C O CB CG ND1+1 CD2 CE1 NE2 OXT H H2 HA HB2 HB3 HD1 HD2 HE1 HE2 HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG CB-HB2 CB-HB3 CD2-HD2 CD2-NE2:5 CE1-HE1 CE1-NE2:5 CG-CD2:6 CG-ND1:5 N-CA N-H N-H2 ND1-CE1:6 ND1-HD1 NE2-HE2 OXT-HXT",
    ),
    (
        "ILE",
        "LP",
        "ISOLEUCINE",
        "C6 H13 N O2",
        "131.173",
        "I",
        "N CA C O CB CG1 CG2 CD1 OXT H H2 HA HB HG12 HG13 HG21 HG22 HG23 HD11 HD12 HD13 HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG1 CB-CG2 CB-HB CD1-HD11 CD1-HD12 CD1-HD13 CG1-CD1 CG1-HG12 CG1-HG13 CG2-HG21 CG2-HG22 CG2-HG23 N-CA N-H N-H2 OXT-HXT",
    ),
    (
        "LEU",
        "LP",
        "LEUCINE",
        "C6 H13 N O2",
        "131.173",
        "L",
        "N CA C O CB CG CD1 CD2 OXT H H2 HA HB2 HB3 HG HD11 HD12 HD13 HD21 HD22 HD23 HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG CB-HB2 CB-HB3 CD1-HD11 CD1-HD12 CD1-HD13 CD2-HD21 CD2-HD22 CD2-HD23 CG-CD1 CG-CD2 CG-HG N-CA N-H N-H2 OXT-HXT",
    ),
    (
        "LYS",
        "LP",
        "LYSINE",
        "C6 H15 N2 O2",
        "147.195",
        "K",
        "N CA C O CB CG CD CE NZ+1 OXT H H2 HA HB2 HB3 HG2 HG3 HD2 HD3 HE2 HE3 HZ1 HZ2 HZ3 HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG CB-HB2 CB-HB3 CD-CE CD-HD2 CD-HD3 CE-HE2 CE-HE3 CE-NZ CG-CD CG-HG2 CG-HG3 N-CA N-H N-H2 NZ-HZ1 NZ-HZ2 NZ-HZ3 OXT-HXT",
    ),
    (
        "MET",
        "LP",
        "METHIONINE",
        "C5 H11 N O2 S",
        "149.211",
        "M",
        "N CA C O CB CG SD CE OXT H H2 HA HB2 HB3 HG2 HG3 HE1 HE2 HE3 HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG CB-HB2 CB-HB3 CE-HE1 CE-HE2 CE-HE3 CG-HG2 CG-HG3 CG-SD N-CA N-H N-H2 OXT-HXT SD-CE",
    ),
    (
        "PHE",
        "LP",
        "PHENYLALANINE",
        "C9 H11 N O2",
        "165.189",
        "F",
        "N CA C O CB CG CD1 CD2 CE1 CE2 CZ OXT H H2 HA HB2 HB3 HD1 HD2 HE1 HE2 HZ HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG CB-HB2 CB-HB3 CD1-CE1:5 CD1-HD1 CD2-CE2:6 CD2-HD2 CE1-CZ:6 CE1-HE1 CE2-CZ:5 CE2-HE2 CG-CD1:6 CG-CD2:5 CZ-HZ N-CA N-H N-H2 OXT-HXT",
    ),
    (
        "PRO",
        "LP",
        "PROLINE",
        "C5 H9 N O2",
        "115.130",
        "P",
        "N CA C O CB CG CD OXT H HA HB2 HB3 HG2 HG3 HD2 HD3 HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG CB-HB2 CB-HB3 CD-HD2 CD-HD3 CG-CD CG-HG2 CG-HG3 N-CA N-CD N-H OXT-HXT",
    ),
    (
        "SER",
        "LP",
        "SERINE",
        "C3 H7 N O3",
        "105.093",
        "S",
        "N CA C O CB OG OXT H H2 HA HB2 HB3 HG HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-HB2 CB-HB3 CB-OG N-CA N-H N-H2 OG-HG OXT-HXT",
    ),
    (
        "THR",
        "LP",
        "THREONINE",
        "C4 H9 N O3",
        "119.119",
        "T",
        "N CA C O CB OG1 CG2 OXT H H2 HA HB HG1 HG21 HG22 HG23 HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG2 CB-HB CB-OG1 CG2-HG21 CG2-HG22 CG2-HG23 N-CA N-H N-H2 OG1-HG1 OXT-HXT",
    ),
    (
        "TRP",
        "LP",
        "TRYPTOPHAN",
        "C11 H12 N2 O2",
        "204.225",
        "W",
        "N CA C O CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2 OXT H H2 HA HB2 HB3 HD1 HE1 HE3 HZ2 HZ3 HH2 HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG CB-HB2 CB-HB3 CD1-HD1 CD1-NE1:5 CD2-CE2:6 CD2-CE3:5 CE2-CZ2:5 CE3-CZ3:6 CE3-HE3 CG-CD1:6 CG-CD2:5 CH2-HH2 CZ2-CH2:6 CZ2-HZ2 CZ3-CH2:5 CZ3-HZ3 N-CA N-H N-H2 NE1-CE2:5 NE1-HE1 OXT-HXT",
    ),
    (
        "TYR",
        "LP",
        "TYROSINE",
        "C9 H11 N O3",
        "181.189",
        "Y",
        "N CA C O CB CG CD1 CD2 CE1 CE2 CZ OH OXT H H2 HA HB2 HB3 HD1 HD2 HE1 HE2 HH HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG CB-HB2 CB-HB3 CD1-CE1:5 CD1-HD1 CD2-CE2:6 CD2-HD2 CE1-CZ:6 CE1-HE1 CE2-CZ:5 CE2-HE2 CG-CD1:6 CG-CD2:5 CZ-OH N-CA N-H N-H2 OH-HH OXT-HXT",
    ),
    (
        "VAL",
        "LP",
        "VALINE",
        "C5 H11 N O2",
        "117.146",
        "V",
        "N CA C O CB CG1 CG2 OXT H H2 HA HB HG11 HG12 HG13 HG21 HG22 HG23 HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG1 CB-CG2 CB-HB CG1-HG11 CG1-HG12 CG1-HG13 CG2-HG21 CG2-HG22 CG2-HG23 N-CA N-H N-H2 OXT-HXT",
    ),
    (
        "SEC",
        "LP",
        "SELENOCYSTEINE",
        "C3 H7 N O2 Se",
        "168.053",
        "U",
        "N CA CB SE:SE C O OXT H H2 HA HB2 HB3 HE HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-HB2 CB-HB3 CB-SE N-CA N-H N-H2 OXT-HXT SE-HE",
    ),
    (
        "PYL",
        "LP",
        "PYRROLYSINE",
        "C12 H21 N3 O3",
        "255.313",
        "O",
        "CB2 CG2 CD2 CE2 N2 CA2 C2 O2 NZ CE CD CG CB CA C OXT O N HXT HA H H2 HB3 HB2 HG3 HG2 HD3 HD2 HE3 HE2 HZ HA2 HE22 HD32 HD22 HG22 HB12 HB22 HB32",
        "C-O:2 C-OXT C2-NZ C2-O2:2 CA-C CA-HA CA-N CA2-C2 CA2-HA2 CB-CA CB-HB2 CB-HB3 CB2-CG2 CB2-HB12 CB2-HB22 CB2-HB32 CD-CG CD-HD2 CD-HD3 CD2-CE2 CD2-HD22 CD2-HD32 CE-CD CE-HE2 CE-HE3 CE2-HE22 CE2-N2:2 CG-CB CG-HG2 CG-HG3 CG2-CA2 CG2-CD2 CG2-HG22 N-H N-H2 N2-CA2 NZ-CE NZ-HZ OXT-HXT",
    ),
    (
        "UNK",
        "LP",
        "UNKNOWN",
        "C4 H9 N O2",
        "103.120",
        "X",
        "N CA C O CB CG OXT H H2 HA HB1 HB2 HG1 HG2 HG3 HXT",
        "C-O:2 C-OXT CA-C CA-CB CA-HA CB-CG CB-HB1 CB-HB2 CG-HG1 CG-HG2 CG-HG3 N-CA N-H N-H2 OXT-HXT",
    ),
    (
        "A",
        "RNA",
        "ADENOSINE-5'-MONOPHOSPHATE",
        "C10 H14 N5 O7 P",
        "347.221",
        "A",
        "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' O2' C1' N9 C8 N7 C5 C6 N6 N1 C2 N3 C4 HOP3 HOP2 H5' H5'' H4' H3' HO3' H2' HO2' H1' H8 H61 H62 H2",
        "C1'-H1' C1'-N9 C2-H2 C2-N3:6 C2'-C1' C2'-H2' C2'-O2' C3'-C2' C3'-H3' C3'-O3' C4'-C3' C4'-H4' C4'-O4' C5-C4:6 C5-C6:5 C5'-C4' C5'-H5' C5'-H5'' C6-N1:6 C6-N6 C8-H8 C8-N7:6 N1-C2:5 N3-C4:5 N6-H61 N6-H62 N7-C5:5 N9-C4:5 N9-C8:5 O2'-HO2' O3'-HO3' O4'-C1' O5'-C5' OP2-HOP2 OP3-HOP3 OP3-P P-O5' P-OP1:2 P-OP2",
    ),
    (
        "C",
        "RNA",
        "CYTIDINE-5'-MONOPHOSPHATE",
        "C9 H14 N3 O8 P",
        "323.197",
        "C",
        "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' O2' C1' N1 C2 O2 N3 C4 N4 C5 C6 HOP3 HOP2 H5' H5'' H4' H3' HO3' H2' HO2' H1' H41 H42 H5 H6",
        "C1'-H1' C1'-N1 C2-N3 C2-O2:2 C2'-C1' C2'-H2' C2'-O2' C3'-C2' C3'-H3' C3'-O3' C4-C5 C4-N4 C4'-C3' C4'-H4' C4'-O4' C5-C6:2 C5-H5 C5'-C4' C5'-H5' C5'-H5'' C6-H6 N1-C2 N1-C6 N3-C4:2 N4-H41 N4-H42 O2'-HO2' O3'-HO3' O4'-C1' O5'-C5' OP2-HOP2 OP3-HOP3 OP3-P P-O5' P-OP1:2 P-OP2",
    ),
    (
        "G",
        "RNA",
        "GUANOSINE-5'-MONOPHOSPHATE",
        "C10 H14 N5 O8 P",
        "363.221",
        "G",
        "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' O2' C1' N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4 HOP3 HOP2 H5' H5'' H4' H3' HO3' H2' HO2' H1' H8 H1 H21 H22",
        "C1'-H1' C1'-N9 C2-N2 C2-N3:2 C2'-C1' C2'-H2' C2'-O2' C3'-C2' C3'-H3' C3'-O3' C4'-C3' C4'-H4' C4'-O4' C5-C4:6 C5-C6 C5'-C4' C5'-H5' C5'-H5'' C6-N1 C6-O6:2 C8-H8 C8-N7:6 N1-C2 N1-H1 N2-H21 N2-H22 N3-C4 N7-C5:5 N9-C4:5 N9-C8:5 O2'-HO2' O3'-HO3' O4'-C1' O5'-C5' OP2-HOP2 OP3-HOP3 OP3-P P-O5' P-OP1:2 P-OP2",
    ),
    (
        "U",
        "RNA",
        "URIDINE-5'-MONOPHOSPHATE",
        "C9 H13 N2 O9 P",
        "324.181",
        "U",
        "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' O2' C1' N1 C2 O2 N3 C4 O4 C5 C6 HOP3 HOP2 H5' H5'' H4' H3' HO3' H2' HO2' H1' H3 H5 H6",
        "C1'-H1' C1'-N1 C2-N3 C2-O2:2 C2'-C1' C2'-H2' C2'-O2' C3'-C2' C3'-H3' C3'-O3' C4-C5 C4-O4:2 C4'-C3' C4'-H4' C4'-O4' C5-C6:2 C5-H5 C5'-C4' C5'-H5' C5'-H5'' C6-H6 N1-C2 N1-C6 N3-C4 N3-H3 O2'-HO2' O3'-HO3' O4'-C1' O5'-C5' OP2-HOP2 OP3-HOP3 OP3-P P-O5' P-OP1:2 P-OP2",
    ),
    (
        "DA",
        "DNA",
        "2'-DEOXYADENOSINE-5'-MONOPHOSPHATE",
        "C10 H14 N5 O6 P",
        "331.222",
        "A",
        "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' C1' N9 C8 N7 C5 C6 N6 N1 C2 N3 C4 HOP3 HOP2 H5' H5'' H4' H3' HO3' H2' H2'' H1' H8 H61 H62 H2",
        "C1'-H1' C1'-N9 C2-H2 C2-N3:6 C2'-C1' C2'-H2' C2'-H2'' C3'-C2' C3'-H3' C3'-O3' C4'-C3' C4'-H4' C4'-O4' C5-C4:6 C5-C6:5 C5'-C4' C5'-H5' C5'-H5'' C6-N1:6 C6-N6 C8-H8 C8-N7:6 N1-C2:5 N3-C4:5 N6-H61 N6-H62 N7-C5:5 N9-C4:5 N9-C8:5 O3'-HO3' O4'-C1' O5'-C5' OP2-HOP2 OP3-HOP3 OP3-P P-O5' P-OP1:2 P-OP2",
    ),
    (
        "DC",
        "DNA",
        "2'-DEOXYCYTIDINE-5'-MONOPHOSPHATE",
        "C9 H14 N3 O7 P",
        "307.197",
        "C",
        "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' C1' N1 C2 O2 N3 C4 N4 C5 C6 HOP3 HOP2 H5' H5'' H4' H3' HO3' H2' H2'' H1' H41 H42 H5 H6",
        "C1'-H1' C1'-N1 C2-N3 C2-O2:2 C2'-C1' C2'-H2' C2'-H2'' C3'-C2' C3'-H3' C3'-O3' C4-C5 C4-N4 C4'-C3' C4'-H4' C4'-O4' C5-C6:2 C5-H5 C5'-C4' C5'-H5' C5'-H5'' C6-H6 N1-C2 N1-C6 N3-C4:2 N4-H41 N4-H42 O3'-HO3' O4'-C1' O5'-C5' OP2-HOP2 OP3-HOP3 OP3-P P-O5' P-OP1:2 P-OP2",
    ),
    (
        "DG",
        "DNA",
        "2'-DEOXYGUANOSINE-5'-MONOPHOSPHATE",
        "C10 H14 N5 O7 P",
        "347.221",
        "G",
        "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' C1' N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4 HOP3 HOP2 H5' H5'' H4' H3' HO3' H2' H2'' H1' H8 H1 H21 H22",
        "C1'-H1' C1'-N9 C2-N2 C2-N3:2 C2'-C1' C2'-H2' C2'-H2'' C3'-C2' C3'-H3' C3'-O3' C4'-C3' C4'-H4' C4'-O4' C5-C4:6 C5-C6 C5'-C4' C5'-H5' C5'-H5'' C6-N1 C6-O6:2 C8-H8 C8-N7:6 N1-C2 N1-H1 N2-H21 N2-H22 N3-C4 N7-C5:5 N9-C4:5 N9-C8:5 O3'-HO3' O4'-C1' O5'-C5' OP2-HOP2 OP3-HOP3 OP3-P P-O5' P-OP1:2 P-OP2",
    ),
    (
        "DT",
        "DNA",
        "THYMIDINE-5'-MONOPHOSPHATE",
        "C10 H15 N2 O8 P",
        "322.208",
        "T",
        "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' C1' N1 C2 O2 N3 C4 O4 C5 C7 C6 HOP3 HOP2 H5' H5'' H4' H3' HO3' H2' H2'' H1' H3 H71 H72 H73 H6",
        "C1'-H1' C1'-N1 C2-N3 C2-O2:2 C2'-C1' C2'-H2' C2'-H2'' C3'-C2' C3'-H3' C3'-O3' C4-C5 C4-O4:2 C4'-C3' C4'-H4' C4'-O4' C5-C6:2 C5-C7 C5'-C4' C5'-H5' C5'-H5'' C6-H6 C7-H71 C7-H72 C7-H73 N1-C2 N1-C6 N3-C4 N3-H3 O3'-HO3' O4'-C1' O5'-C5' OP2-HOP2 OP3-HOP3 OP3-P P-O5' P-OP1:2 P-OP2",
    ),
    ("HOH", "NP", "WATER", "H2 O", "18.015", None, "O H1 H2", "O-H1 O-H2"),
)


def _parse_atom(tok: str) -> tuple[str, str, int]:
    charge = 0
    if len(tok) >= 2 and tok[-2] in "+-" and tok[-1].isdigit():
        charge = int(tok[-2:])
        tok = tok[:-2]
    if ":" in tok:
        name, elem = tok.split(":", 1)
    else:
        name, elem = tok, tok[0]
    return name, elem, charge


def _parse_bond(tok: str) -> tuple[str, str, int]:
    if ":" in tok:
        pair, kind = tok.rsplit(":", 1)
        order = int(kind)
    else:
        pair, order = tok, 1
    a, b = pair.split("-", 1)
    return a, b, order


STANDARD_AMINO_ACIDS: frozenset[str] = frozenset(
    code for code, ttag, *_ in _ROWS if ttag in ("LP", "P") and code not in ("SEC", "PYL", "UNK")
)

STANDARD_CCD: dict[str, dict[str, Any]] = {
    code: {
        "meta": {
            "type": _TYPES[ttag],
            "name": name,
            "pdbx_synonyms": "?",
            "formula": formula,
            "formula_weight": fw,
        },
        "one_letter_code": ol,
        "atoms": tuple(_parse_atom(t) for t in atoms.split()),
        "bonds": tuple(_parse_bond(t) for t in bonds.split()),
    }
    for code, ttag, name, formula, fw, ol, atoms, bonds in _ROWS
}
