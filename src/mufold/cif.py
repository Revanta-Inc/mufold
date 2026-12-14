from collections.abc import Container, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import IO, Any

import numpy as np
from biotite.structure import AtomArray, get_chain_starts, get_residue_starts
from biotite.structure.info import get_from_ccd
from biotite.structure.io import pdbx

from mufold.ccd import Component

__all__ = ["POLY_TYPE", "chem_comp_category", "cif_file", "entity_categories", "write_bcif", "write_cif"]

_STANDARD = frozenset(
    [
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
        "A",
        "C",
        "G",
        "U",
        "DA",
        "DC",
        "DG",
        "DT",
    ]
)

POLY_TYPE = {
    "protein": "polypeptide(L)",
    "dna": "polydeoxyribonucleotide",
    "rna": "polyribonucleotide",
}


def chem_comp_category(
    codes: Sequence[str],
    standard: Container[str],
    *,
    components: Mapping[str, Component] | None = None,
) -> pdbx.CIFCategory:
    fields = ("type", "name", "pdbx_synonyms", "formula", "formula_weight")
    rows: dict[str, list] = {k: [] for k in ("id", "mon_nstd_flag", *fields)}
    for code in codes:
        custom = components.get(code) if components is not None else None
        rows["id"].append(code)
        rows["mon_nstd_flag"].append("y" if code in standard else "n")
        if custom is not None:
            weight = custom.formula_weight()
            meta = {
                "type": custom.comp_type or "non-polymer",
                "name": custom.name or custom.code,
                "pdbx_synonyms": "?",
                "formula": custom.formula or "?",
                "formula_weight": f"{weight:.3f}" if weight is not None else "?",
            }
            for field in fields:
                rows[field].append(meta[field])
        else:
            for field in fields:
                column = get_from_ccd("chem_comp", code, field)
                rows[field].append("?" if column is None else str(column.as_array()[0]))
    ordered = {k: rows[k] for k in ("id", "type", "mon_nstd_flag", *fields[1:])}
    return pdbx.CIFCategory(ordered)


def _component_type(code: str, components: Mapping[str, Component] | None) -> str:
    if components is not None and code in components:
        comp_type = components[code].comp_type or ""
    else:
        column = get_from_ccd("chem_comp", code, "type")
        comp_type = "" if column is None else str(column.as_array()[0])
    return comp_type.upper()


def entity_categories(
    atoms: AtomArray, *, components: Mapping[str, Component] | None = None
) -> dict[str, pdbx.CIFCategory]:
    entity_id, mol_type = atoms.get_annotation("entity_id"), atoms.get_annotation("mol_type")
    entities = sorted(set(entity_id), key=int)
    kind = {e: str(mol_type[entity_id == e][0]) for e in entities}
    polymers = [e for e in entities if kind[e] in POLY_TYPE]
    entity_types = {e: "polymer" if e in polymers else "non-polymer" for e in entities}
    # Count monomers within one label-asym instance. Several copies of a free
    # monosaccharide can share an entity ID and even an author chain ID.
    categories = atoms.get_annotation_categories()
    asym = atoms.get_annotation("label_asym_id") if "label_asym_id" in categories else atoms.chain_id
    extra = [key for key in ("entity_id", "label_asym_id", "label_seq_id") if key in categories]
    starts = get_residue_starts(atoms, extra_categories=extra)
    chemical_types = {code: _component_type(code, components) for code in np.unique(atoms.res_name[starts])}
    polymer_types = {e: POLY_TYPE[kind[e]] for e in polymers}
    branches = {}
    for e in entities:
        residues = starts[entity_id[starts] == e]
        codes = np.unique(atoms.res_name[residues])
        if entity_types[e] == "polymer":
            types = {chemical_types[code] for code in codes}
            if kind[e] in ("rna", "dna") and any("DNA" in t for t in types) and any("RNA" in t for t in types):
                polymer_types[e] = "polydeoxyribonucleotide/polyribonucleotide hybrid"
            elif (
                kind[e] == "protein"
                and any(code != "GLY" for code in codes)
                and all(chemical_types[code].startswith("D-PEPTIDE") for code in codes if code != "GLY")
            ):
                polymer_types[e] = "polypeptide(D)"
            continue
        chains, counts = np.unique(asym[residues], return_counts=True)
        if counts.max() < 2 or not all("SACCHARIDE" in chemical_types[code] for code in codes):
            continue
        representative = chains[counts.argmax()]
        branches[e] = atoms.res_name[residues[asym[residues] == representative]]
        entity_types[e] = "branched"
    blocks = {
        "entity": pdbx.CIFCategory(
            {
                "id": entities,
                "pdbx_description": ["."] * len(entities),
                "type": [entity_types[e] for e in entities],
            }
        )
    }
    if branches:
        blocks["pdbx_entity_branch"] = pdbx.CIFCategory(
            {"entity_id": list(branches), "type": ["oligosaccharide"] * len(branches)}
        )
        blocks["pdbx_entity_branch_list"] = pdbx.CIFCategory(
            {
                "entity_id": [e for e, codes in branches.items() for _ in codes],
                "num": [i for codes in branches.values() for i in range(1, len(codes) + 1)],
                "comp_id": np.concatenate(list(branches.values())),
                "hetero": ["n"] * sum(map(len, branches.values())),
            }
        )
    if not polymers:
        return blocks

    strands = {e: np.unique(atoms.chain_id[entity_id == e]) for e in polymers}
    blocks["entity_poly"] = pdbx.CIFCategory(
        {
            "entity_id": polymers,
            "pdbx_strand_id": [",".join(strands[e]) for e in polymers],
            "type": [polymer_types[e] for e in polymers],
        }
    )
    seq: dict[str, list] = {"entity_id": [], "hetero": [], "mon_id": [], "num": []}
    for e in polymers:
        chain = atoms[(entity_id == e) & (atoms.chain_id == strands[e][0])]
        chain = chain[: get_chain_starts(chain, add_exclusive_stop=True)[1]]
        starts = get_residue_starts(chain)
        seq["entity_id"] += [e] * len(starts)
        seq["hetero"] += ["n"] * len(starts)
        seq["mon_id"] += chain.res_name[starts].tolist()
        residue_number = (
            chain.get_annotation("label_seq_id")
            if "label_seq_id" in chain.get_annotation_categories()
            else chain.res_id
        )
        seq["num"] += residue_number[starts].tolist()
    blocks["entity_poly_seq"] = pdbx.CIFCategory(seq)
    return blocks


def cif_file(
    atoms: AtomArray,
    *,
    name: str,
    standard: Container[str] = _STANDARD,
    block_name: str | None = None,
    components: Mapping[str, Component] | None = None,
) -> pdbx.CIFFile:
    block = pdbx.CIFBlock()
    _populate_block(block, atoms, name=name, standard=standard, components=components)
    return pdbx.CIFFile({block_name or name: block})


def _populate_block(
    block: pdbx.CIFBlock | pdbx.BinaryCIFBlock,
    atoms: AtomArray,
    *,
    name: str,
    standard: Container[str] = _STANDARD,
    components: Mapping[str, Component] | None = None,
) -> None:
    atoms = atoms.copy()
    annotations = atoms.get_annotation_categories()
    if "entity_id" not in annotations:
        if "label_entity_id" in annotations:
            entity = atoms.get_annotation("label_entity_id")
        elif "entity_id_int" in annotations:
            entity = atoms.get_annotation("entity_id_int") + 1
        else:
            chains = atoms.get_annotation("label_asym_id") if "label_asym_id" in annotations else atoms.chain_id
            entity = np.unique(chains, return_inverse=True)[1] + 1
        atoms.set_annotation("entity_id", np.asarray(entity).astype(str))
    if "occupancy" not in annotations:
        atoms.set_annotation("occupancy", np.ones(len(atoms)))
    categories = {
        "entry": pdbx.CIFCategory({"id": name}),
        "chem_comp": chem_comp_category(np.unique(atoms.res_name).tolist(), standard, components=components),
        **entity_categories(atoms, components=components),
    }
    if isinstance(block, pdbx.BinaryCIFBlock):
        for key, category in categories.items():
            block[key] = pdbx.BinaryCIFCategory(
                {
                    field: pdbx.BinaryCIFColumn(column.data.array, None if column.mask is None else column.mask.array)
                    for field, column in category.items()
                }
            )
    else:
        block.update(categories)
    pdbx.set_structure(block, atoms)
    _set_structure_labels(block, atoms)


def _set_structure_labels(block: pdbx.CIFBlock | pdbx.BinaryCIFBlock, atoms: AtomArray) -> None:
    annotations = atoms.get_annotation_categories()
    if "label_seq_id" not in annotations and "label_asym_id" not in annotations:
        return
    site = block["atom_site"]
    # Both atom and bond categories use the component types of their enclosing block.
    category_type: Any = type(site)
    column_type = category_type.subcomponent_class()
    polymer = np.isin(atoms.get_annotation("mol_type"), tuple(POLY_TYPE))
    labels = atoms.get_annotation("label_seq_id") if "label_seq_id" in annotations else atoms.res_id
    asym = atoms.get_annotation("label_asym_id") if "label_asym_id" in annotations else atoms.chain_id
    seq_mask = np.where(polymer, pdbx.MaskValue.PRESENT, pdbx.MaskValue.INAPPLICABLE).astype(np.uint8)
    if "struct_conn" in block:
        fields = ("label_asym_id", "label_seq_id", "label_comp_id", "label_atom_id", "pdbx_PDB_ins_code")
        # In BinaryCIF, Biotite stores masked insertion codes as literal dots in bond records.
        values = [site[field].as_array(str) for field in fields]
        lookup = {key: i for i, key in enumerate(zip(*values, strict=True))}
        conn = block["struct_conn"]
        for partner in (1, 2):
            columns = [
                f"ptnr{partner}_{field}" if field != "pdbx_PDB_ins_code" else f"pdbx_ptnr{partner}_PDB_ins_code"
                for field in fields
            ]
            keys = zip(*(conn[field].as_array(str) for field in columns), strict=True)
            indices = np.array([lookup[key] for key in keys], np.int32)
            conn[f"ptnr{partner}_label_asym_id"] = asym[indices]
            conn[f"ptnr{partner}_label_seq_id"] = column_type(labels[indices], seq_mask[indices])
            # Nonpolymer labels have no seq_id; author IDs disambiguate them.
            conn[f"ptnr{partner}_auth_asym_id"] = atoms.chain_id[indices]
            conn[f"ptnr{partner}_auth_seq_id"] = atoms.res_id[indices]
    site["label_seq_id"] = column_type(labels, seq_mask)
    site["label_asym_id"] = asym
    if "label_asym_id" in annotations:
        starts = np.unique(asym, return_index=True)[1]
        block["struct_asym"] = category_type(
            {"id": asym[starts], "entity_id": atoms.get_annotation("entity_id")[starts]}
        )


def write_cif(
    atoms: AtomArray,
    path: PathLike[str] | str | IO[str],
    *,
    name: str | None = None,
    components: Mapping[str, Component] | None = None,
) -> None:
    cif_file(atoms, name=name or _default_entry_name(path), components=components).write(path)


def write_bcif(
    atoms: AtomArray,
    path: PathLike[str] | str | IO[bytes],
    *,
    name: str | None = None,
    components: Mapping[str, Component] | None = None,
) -> None:
    name = name or _default_entry_name(path)
    block = pdbx.BinaryCIFBlock()
    _populate_block(block, atoms, name=name, components=components)
    _compress_lossless(pdbx.BinaryCIFFile({name: block})).write(path)


def _compress_lossless(file: pdbx.BinaryCIFFile) -> pdbx.BinaryCIFFile:
    """Compress ``file``, keeping float columns as raw bytes unless fixed-point decodes them exactly."""
    file = pdbx.compress(file)
    for block in file.values():
        for category in block.values():
            for field, column in list(category.items()):
                data = column.data
                if not np.issubdtype(data.array.dtype, np.floating):
                    continue
                decoded = pdbx.BinaryCIFData.deserialize(data.serialize()).array.astype(data.array.dtype)
                if not np.array_equal(decoded, data.array):
                    raw = pdbx.BinaryCIFData(data.array, [pdbx.ByteArrayEncoding()])
                    category[field] = pdbx.BinaryCIFColumn(raw, column.mask)
    return file


def _default_entry_name(path: PathLike[str] | str | IO[str] | IO[bytes]) -> str:
    return Path(path).stem if isinstance(path, (str, PathLike)) else "structure"
