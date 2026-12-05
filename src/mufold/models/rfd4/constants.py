import json
from importlib.resources import files

import numpy as np
from biotite.sequence import ProteinSequence

from mufold.alphabet import AMINO_ACIDS

_VOCABULARY = json.loads(files("mufold.models.rfd4").joinpath("vocabulary.json").read_text())
RESIDUES = tuple(row["name"] for row in _VOCABULARY)
RESIDUE_INDEX = {name: i for i, name in enumerate(RESIDUES)}
ATOM_NAMES = np.asarray([row["atoms"] for row in _VOCABULARY])
ATOM_MASK = ATOM_NAMES != ""
TOKEN_TYPE_IDS = {"aa": 0, "rna": 1, "dna": 2, "atomized": 3, "unknown": 4, "glycan": 5, "ncaa": 6, "mask": 4}
RESIDUE_TOKEN_TYPE = np.asarray([TOKEN_TYPE_IDS[row["kind"]] for row in _VOCABULARY], np.int32)
ALLOWED_RESIDUES = np.zeros((7, len(RESIDUES)), bool)
for _i, _row in enumerate(_VOCABULARY):
    if _row["kind"] not in ("mask", "unknown"):
        ALLOWED_RESIDUES[TOKEN_TYPE_IDS[_row["kind"]], _i] = True
ALLOWED_RESIDUES[4] = ALLOWED_RESIDUES.any(axis=0)
PROBABILITY_RESIDUES = tuple(
    row["name"] for row in _VOCABULARY if row["kind"] in ("aa", "rna", "dna") and row["name"] not in ("UNK", "N", "DN")
)
PROBABILITY_KEYS = tuple(f"condition_sequence-probability-{name}_1_residue" for name in PROBABILITY_RESIDUES)
# Decoder IDs 1-20 follow three-letter residue names, not one-letter alphabetical order.
PROTEIN_ALPHABET = "".join(ProteinSequence.convert_letter_3to1(name) for name in RESIDUES[1:21])
PROTEIN_TO_SHARED = np.asarray([AMINO_ACIDS.index(aa) for aa in PROTEIN_ALPHABET])

# AtomWorks' canonical annotation names; raw feature dictionaries retain them.
C_SEQ = "condition_sequence_1_residue"
C_CRD = "condition_coordinate_1_atom"
C_INTCRD = "condition_InternalCoordinate_1_atom"
C_CRDGRP = "condition_CoordinateGroup_1_atom"
C_IDXGRP = "condition_index-group_1_token"
C_CATH = "condition_cath-label_1_residue"
C_SEC = "condition_secondary-structure_1_residue"
C_CENTROID = "condition_ChainCentroid_1_atom"
C_RAS = "condition_rasa-binned_1_atom"
C_HOT = "condition_hotspot_1_atom"
C_HB = "condition_hbond_1_atom"
C_PISTACK = "condition_pistack_1_atom"
C_PICATION = "condition_pication_1_atom"
C_SALT = "condition_saltbridge_1_atom"
C_HPHOB = "condition_hydrophobic_1_atom"
C_MCOORD = "condition_metal-coord_1_atom"
