import functools

import pytest

from mufold import DNA, RNA, Assembly, Bond, Ligand, Modification, Protein

__all__ = ["COMPLEX", "PEPTIDE", "needs_store", "store_available"]


@functools.cache
def store_available() -> bool:
    try:
        from mufold.models.protenix2.data import ccd

        ccd.conformer_store()
    except Exception:
        return False
    return True


needs_store = pytest.mark.skipif(
    not store_available(),
    reason="build $MUFOLD_WEIGHTS/protenix2/conformers.npz with python -m mufold.models.protenix2.convert.conformers",
)

PEPTIDE = Assembly([Protein(sequence="GSWTEHKSPDGRTYY")], name="peptide")

COMPLEX = Assembly(
    [
        Protein(
            sequence="MKTAYIAKQRQISFVKSHFSRQ",
            copies=2,
            modifications=[Modification(4, "CCD_SEP")],
            unpaired_msa=">q\nMKTAYIAKQRQISFVKSHFSRQ\n>UniRef100_A_9606/1-22\nMKTAYIAKQRQIgSFVKSHF-RQ\n",
        ),
        DNA(sequence="GATTACA"),
        RNA(sequence="GGAUCC"),
        Ligand(ccd="MG"),
        Ligand(ccd=("NAG", "BMA")),
        Ligand(smiles="CCO"),
    ],
    name="complex",
    bonds=[Bond(("F", 1, "O4"), ("F", 2, "C1"))],
)
