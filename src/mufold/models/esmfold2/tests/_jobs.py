import re

import numpy as np
import pytest

from mufold import DNA, RNA, Assembly, Bond, Entry, Ligand, Modification, Protein
from mufold.ccd import ConformerStore
from mufold.models.esmfold2.data.ccd import Ccd
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.requests import chain_ids

_UNKNOWN = {"protein": "[^ACDEFGHIKLMNPQRSTVWY:|]", "dna": "[^ACGT]", "rna": "[^ACGU]"}


def job_from_spec(spec: dict) -> Assembly:
    """The reference reads letters it does not know as unknown residues; jobs have to spell those X or N."""
    entries: list[Entry] = []
    for entry in spec["sequences"]:
        kind = entry["type"]
        if kind == "ligand":
            entries.append(Ligand(ccd=entry["ccd"], ids=entry["ids"]))
            continue
        mods = [Modification(p, c) for p, c in entry.get("modifications", [])]
        sequence = re.sub(_UNKNOWN[kind], "X" if kind == "protein" else "N", entry["sequence"])
        if kind == "protein":
            entries.append(
                Protein(
                    sequence,
                    ids=entry["ids"],
                    modifications=mods,
                    unpaired_msa=entry.get("unpaired_msa"),
                    paired_msa=entry.get("paired_msa"),
                )
            )
        elif kind == "rna":
            entries.append(
                RNA(
                    sequence,
                    ids=entry["ids"],
                    modifications=mods,
                    unpaired_msa=entry.get("unpaired_msa"),
                )
            )
        else:
            entries.append(DNA(sequence, ids=entry["ids"], modifications=mods))
    return Assembly(entries, [Bond(tuple(a), tuple(b)) for a, b in spec.get("bonds", [])])


def comparable_tokens(spec: dict, asym_id: np.ndarray) -> np.ndarray:
    """Tokens outside chains with lowercase letters, which the reference reads as insertions in the query row."""
    chains = [entry.get("sequence", "") for entry in spec["sequences"] for _ in chain_ids(entry["ids"])]
    return ~np.isin(asym_id, [i for i, sequence in enumerate(chains) if sequence != sequence.upper()])


@pytest.fixture(name="ccd", scope="module")
def ccd_fixture() -> Ccd:
    if not fx_.CCD_STORE.exists():
        pytest.skip(fx_.missing("pipeline"))
    return Ccd(ConformerStore.load(fx_.CCD_STORE))
