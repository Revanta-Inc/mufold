import io
import json
from typing import Any

import numpy as np
from biotite.structure import get_residue_starts
from biotite.structure.io import pdbx

from mufold import DNA, RNA, Assembly, Bond, Ligand, Modification, Protein, Template
from mufold.models.protenix2.data.template import EncodedTemplate
from mufold.models.protenix2.tests._fixtures import ROOT

__all__ = ["INPUTS", "JOBS", "SMILES_SEED", "TEMPLATE_QUERY", "nanobody_templates", "nanobody_templates_from_atoms"]

INPUTS = ROOT / "scripts" / "protenix2" / "pipeline_inputs"
SMILES_SEED = 0

DIMER_A = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEK"
DIMER_B = "GSHMSLFDLFRGTEDQLVAEFRRLAGLPDSALLVEEALRGL"
RNA_SEQUENCE = "GGCGCUUAGCGGAUCGCAAGCUCC"
TEMPLATE_QUERY = "GSTGGRPNLGDSVKDRFTISRDKSNGTVYLQMNSLKGSGSG"


def _a3m(name: str) -> str:
    return (INPUTS / name).read_text()


def _protein_a(**extra: Any) -> Protein:
    return Protein(
        sequence=DIMER_A, unpaired_msa=_a3m("dimer_a_unpaired.a3m"), paired_msa=_a3m("dimer_a_paired.a3m"), **extra
    )


def _protein_b(**extra: Any) -> Protein:
    return Protein(
        sequence=DIMER_B, unpaired_msa=_a3m("dimer_b_unpaired.a3m"), paired_msa=_a3m("dimer_b_paired.a3m"), **extra
    )


def nanobody_templates() -> tuple[EncodedTemplate, ...]:
    arrays = np.load(INPUTS / "template_nanobody.npz")
    return tuple(
        EncodedTemplate(aatype=a, atom_positions=p, atom_mask=m)
        for a, p, m in zip(arrays["aatype"], arrays["atom_positions"], arrays["atom_mask"], strict=True)
    )


def nanobody_templates_from_atoms() -> tuple[Template, ...]:
    templates = []
    for entry in json.loads((INPUTS / "template_nanobody.json").read_text()):
        atoms = pdbx.get_structure(pdbx.CIFFile.read(io.StringIO(entry["mmcif"])), model=1, altloc="occupancy")
        numbers = atoms.res_id[get_residue_starts(atoms)]
        pairs = zip(entry["queryIndices"], entry["templateIndices"], strict=True)
        residue_map = {int(numbers[t]): q for q, t in pairs if 0 <= t < len(numbers)}
        templates.append(Template(atoms, "H", residue_map=residue_map))
    return tuple(templates)


def _jobs() -> dict[str, Assembly]:
    dimer = (_protein_a(), _protein_b(copies=2))
    return {
        "peptide": Assembly((Protein(sequence="GSWTEHKSPDGRTYYYNTETKQSTWEKP"),), name="peptide"),
        "heterodimer": Assembly(dimer, name="heterodimer"),
        "heterodimer_unpaired_only": Assembly(dimer, name="heterodimer"),
        "protein_dna_ligand": Assembly(
            (
                Protein(sequence=DIMER_B, unpaired_msa=_a3m("dimer_b_unpaired.a3m")),
                Protein(sequence="GSW", unpaired_msa=">q\nGSW\n>UniRef100_X_9606/1-3\nGAW\n"),
                DNA(sequence="GATTACAN"),
                DNA(sequence="NTGTAATC"),
                Ligand(ccd="CCD_ATP", copies=2),
            ),
            name="protein_dna_ligand",
        ),
        "rna_msa": Assembly(
            (
                RNA(sequence=RNA_SEQUENCE, unpaired_msa=_a3m("rna_unpaired.a3m")),
                Protein(sequence=DIMER_B, unpaired_msa=_a3m("dimer_b_unpaired.a3m")),
                RNA(sequence="GGAUCC"),
            ),
            name="rna_msa",
        ),
        "smiles": Assembly(
            (
                Protein(sequence=DIMER_B),
                Ligand(smiles="CC(=O)Nc1ccc(O)cc1", seed=SMILES_SEED),
                Ligand(smiles="C[N+](C)(C)CCO", seed=SMILES_SEED, copies=2),
            ),
            name="smiles",
        ),
        "glycan": Assembly((Protein(sequence=DIMER_B), Ligand(ccd="CCD_NAG_BMA", copies=2)), name="glycan"),
        "ion": Assembly(
            (Ligand(ccd="ZN"), _protein_a(), _protein_b(), Ligand(ccd="MG", copies=2), Ligand(ccd="CCD_ATP")),
            name="ion",
        ),
        "modified": Assembly(
            (
                Protein(
                    sequence="AMKSAYIAKMQRG",
                    modifications=(Modification(1, "CCD_ACE"), Modification(4, "CCD_SEP"), Modification(10, "CCD_MSE")),
                ),
                Protein(sequence="GSKAPLEQG", modifications=(Modification(5, "CCD_ACE"),)),
                RNA(sequence="GCAUCG", modifications=(Modification(1, "CCD_2MG"), Modification(4, "CCD_PSU"))),
                DNA(sequence="GATTACA", modifications=(Modification(1, "CCD_6OG"),)),
            ),
            name="modified",
        ),
        "covalent": Assembly(
            (
                Protein(sequence="GSCNGTKCSDEW"),
                Ligand(ccd="CCD_NAG_BMA"),
                Ligand(smiles="CC(=O)C=C", seed=SMILES_SEED),
            ),
            name="covalent",
            bonds=(
                Bond(("A", 4, "ND2"), ("B", 1, "C1")),
                Bond(("B", 1, "O4"), ("B", 2, "C1")),
                Bond(("A", 3, "SG"), ("A", 8, "SG")),
                Bond(("A", 7, "NZ"), ("C", 1, "C4")),
            ),
        ),
        "json_template": Assembly(
            (
                Protein(sequence=TEMPLATE_QUERY, copies=2, templates=nanobody_templates_from_atoms()),
                Protein(sequence=DIMER_B),
                Ligand(ccd="CCD_ATP"),
            ),
            name="json_template",
        ),
        "many_entities": Assembly(
            (
                Protein(sequence=DIMER_B, ids=["B"]),
                DNA(sequence="GATTACA"),
                *(Ligand(ccd=f"CCD_{code}") for code in ("ZN", "MG", "NA", "CL", "K", "CA", "FE", "MN", "EDO")),
            ),
            name="many_entities",
        ),
        "augment": Assembly((Protein(sequence=DIMER_B), Ligand(ccd="CCD_ATP")), name="augment"),
    }


JOBS = _jobs()
