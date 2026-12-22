import json
from collections.abc import Mapping
from typing import Any

import numpy as np

from mufold import DNA, RNA, Assembly, AtomArray, Bond, Ligand, Modification, Protein, Template
from mufold.job import resolved_chain_ids
from mufold.models.protenix2.data.constants import ATOM37, DENSE_ATOM_TO_ATOM37, GAP, STD_RESIDUES

__all__ = ["COMPLEX", "reference_job"]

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
    bonds=[Bond(("F", 1, "O4"), ("F", 2, "C1"))],
)
_RESIDUE_NAMES = {index: name for name, index in STD_RESIDUES.items()}


def _templates(fx: Mapping[str, np.ndarray], length: int) -> list[Template]:
    templates = []
    for aatype, positions, mask in zip(
        *(fx[f"f.template_{key}"][:, :length] for key in ("aatype", "atom_positions", "atom_mask")), strict=True
    ):
        if not mask.any():
            continue
        rows, residue_map = [], {}
        for number, i in enumerate(np.flatnonzero(aatype != GAP), 1):
            residue_map[number] = int(i) + 1
            slots = np.asarray(DENSE_ATOM_TO_ATOM37[aatype[i]])
            names, first = np.unique(slots, return_index=True)
            name = _RESIDUE_NAMES[int(aatype[i])]
            rows += [
                (number, name, ATOM37[n], positions[i, k]) for n, k in zip(names, first, strict=True) if mask[i, k]
            ]
            if name == "UNK":  # The reference keeps an unknown residue that has no backbone.
                rows.append((number, name, "O", np.zeros(3)))
        atoms = AtomArray(len(rows))
        atoms.res_id, atoms.res_name, atoms.atom_name, atoms.coord = (np.array(c) for c in zip(*rows, strict=True))
        atoms.chain_id = np.full(len(rows), "A")
        templates.append(Template(atoms, "A", residue_map))
    return templates


def reference_job(fx: Mapping[str, np.ndarray]) -> Assembly:
    """The request a pipeline fixture was captured from."""
    raw = json.loads(str(fx["json"]))
    components: list[Any] = []
    for entry in raw["sequences"]:
        ((kind, fields),) = entry.items()
        common = {"ids": fields.get("id"), "copies": fields["count"]}
        if kind == "ligand":
            value = fields["ligand"]
            ligand = {"ccd": value} if value.startswith("CCD_") else {"smiles": value}
            components.append(Ligand(**ligand, **common))
            continue
        common["modifications"] = [
            Modification(*(mod[key] for key in sorted(mod, key=lambda key: key.endswith("Type"))))
            for mod in fields.get("modifications", ())
        ]
        sequence, msa = fields["sequence"], fields.get("unpairedMsa")
        if kind == "proteinChain":
            templates = _templates(fx, len(sequence)) if "templatesPath" in fields else ()
            paired = fields.get("pairedMsa")
            components.append(Protein(sequence, unpaired_msa=msa, paired_msa=paired, templates=templates, **common))
        elif kind == "rnaSequence":
            components.append(RNA(sequence, unpaired_msa=msa, **common))
        else:
            components.append(DNA(sequence, **common))
    chains = resolved_chain_ids(Assembly(components))
    bonds = [
        Bond(
            *(
                (chains[int(b[f"entity{k}"]) - 1][b.get(f"copy{k}", 1) - 1], int(b[f"position{k}"]), b[f"atom{k}"])
                for k in (1, 2)
            )
        )
        for b in raw.get("covalent_bonds", ())
    ]
    return Assembly(components, bonds=bonds)
