import pytest

from mufold import DNA, RNA, Assembly, Bond, Entry, Ligand, Modification, Protein
from mufold.ccd import ConformerStore
from mufold.models.esmfold2.data.ccd import Ccd
from mufold.models.esmfold2.tests import _fixtures as fx_


def job_from_spec(spec: dict) -> Assembly:
    entries: list[Entry] = []
    for entry in spec["sequences"]:
        kind = entry["type"]
        if kind == "ligand":
            entries.append(Ligand(ccd=entry["ccd"], ids=entry["ids"]))
            continue
        mods = [Modification(p, c) for p, c in entry.get("modifications", [])]
        if kind == "protein":
            entries.append(
                Protein(
                    entry["sequence"],
                    ids=entry["ids"],
                    modifications=mods,
                    unpaired_msa=entry.get("unpaired_msa"),
                    paired_msa=entry.get("paired_msa"),
                )
            )
        elif kind == "rna":
            entries.append(
                RNA(
                    entry["sequence"],
                    ids=entry["ids"],
                    modifications=mods,
                    unpaired_msa=entry.get("unpaired_msa"),
                )
            )
        else:
            entries.append(DNA(entry["sequence"], ids=entry["ids"], modifications=mods))
    return Assembly(entries, [Bond(tuple(a), tuple(b)) for a, b in spec.get("bonds", [])], name=spec["name"])


@pytest.fixture(name="ccd", scope="module")
def ccd_fixture() -> Ccd:
    if not fx_.CCD_STORE.exists():
        pytest.skip(fx_.missing("pipeline"))
    return Ccd(ConformerStore.load(fx_.CCD_STORE))
