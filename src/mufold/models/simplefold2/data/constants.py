from mufold.ccd import ATOMIC_NUMBERS

__all__ = [
    "AF3_EXCLUDED_LIGANDS",
    "AF3_TOKENS",
    "AF3_TOKEN_TO_IDX",
    "ATOMIC_NUMBERS",
    "DNA_1TO3",
    "DNA_PURINES",
    "DNA_PYRIMIDINES",
    "DNA_STANDARD",
    "PROTEIN_1TO3",
    "PROTEIN_3TO1",
    "PROTEIN_STANDARD",
    "RNA_1TO3",
    "RNA_PURINES",
    "RNA_PYRIMIDINES",
    "RNA_STANDARD",
    "STANDARD_POLYMER_RESIDUES",
    "UNK_TOKEN_IDX",
]

# Exact 32-token order of atomworks.ml.encoding_definitions.AF3SequenceEncoding.
_AF3_TOKEN_LIST = (  # noqa: SIM905
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL UNK A C G U N DA DC DG DT DN <G>"
).split()
AF3_TOKENS: tuple[str, ...] = tuple(_AF3_TOKEN_LIST)
AF3_TOKEN_TO_IDX: dict[str, int] = {tok: i for i, tok in enumerate(AF3_TOKENS)}
UNK_TOKEN_IDX = AF3_TOKEN_TO_IDX["UNK"]

PROTEIN_STANDARD: frozenset[str] = frozenset(AF3_TOKENS[:20])
RNA_STANDARD: frozenset[str] = frozenset(("A", "C", "G", "U"))
DNA_STANDARD: frozenset[str] = frozenset(("DA", "DC", "DG", "DT"))
STANDARD_POLYMER_RESIDUES: frozenset[str] = PROTEIN_STANDARD | RNA_STANDARD | DNA_STANDARD

RNA_PURINES: frozenset[str] = frozenset(("A", "G"))
RNA_PYRIMIDINES: frozenset[str] = frozenset(("C", "U"))
DNA_PURINES: frozenset[str] = frozenset(("DA", "DG"))
DNA_PYRIMIDINES: frozenset[str] = frozenset(("DC", "DT"))

PROTEIN_3TO1: dict[str, str] = {
    **dict(zip(AF3_TOKENS[:21], "ARNDCQEGHILKMFPSTWYVX", strict=True)),
    ":": ":",
}
PROTEIN_1TO3: dict[str, str] = {v: k for k, v in PROTEIN_3TO1.items() if k != ":"}
DNA_1TO3: dict[str, str] = {"A": "DA", "C": "DC", "G": "DG", "T": "DT", "N": "DN", "X": "DN"}
RNA_1TO3: dict[str, str] = {"A": "A", "C": "C", "G": "G", "U": "U", "N": "N", "X": "N"}

_EXCLUDED_LIST = (  # noqa: SIM905
    "144 15P 1PE 2F2 2JC 3HR 3SY 7N5 7PE 9JE AAE ABA ACE ACN ACT ACY AZI BAM BCN BCT BDN BEN BME BO3 "
    "BTB BTC BU1 C8E CAD CAQ CBM CCN CIT CL CLR CM CMO CO3 CPT CXS D10 DEP DIO DMS DN DOD DOX EDO EEE "
    "EGL EOH EOX EPE ETF FCY FJO FLC FMT FW5 GOL GSH GTT GYF HED IHP IHS IMD IOD IPA IPH LDA MB3 MEG "
    "MES MLA MLI MOH MPD MRD MSE MYR N NA NH2 NH4 NHE NO3 O4B OHE OLA OLC OMB OME OXA P6G PE3 PE4 PEG "
    "PEO PEP PG0 PG4 PGE PGR PLM PO4 POL POP PVO SAR SCN SEO SIN SO4 SPD SPM SR STE STO STU TAR TBU "
    "TME TRS UNK UNL UNX UPL URE"
).split()
AF3_EXCLUDED_LIGANDS: frozenset[str] = frozenset(_EXCLUDED_LIST)
