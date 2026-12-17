from collections.abc import Container, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import IO, Any

import numpy as np
from biotite.structure import AtomArray, BondType, get_chain_starts, get_residue_starts
from biotite.structure.info import get_from_ccd
from biotite.structure.io import pdbx

from mufold import bcif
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


_CANONICAL_LINKS = _STANDARD | frozenset(("PYL", "SEC"))
_BOND_CONN_TYPE: dict[int, str] = {
    int(BondType.COORDINATION): "metalc",
}
_BOND_ORDER: dict[int, str] = {
    int(BondType.SINGLE): "sing",
    int(BondType.DOUBLE): "doub",
    int(BondType.TRIPLE): "trip",
    int(BondType.QUADRUPLE): "quad",
    int(BondType.AROMATIC_SINGLE): "sing",
    int(BondType.AROMATIC_DOUBLE): "doub",
    int(BondType.AROMATIC_TRIPLE): "trip",
}
_CHEM_COMP_BOND_ORDER: dict[int, tuple[str, str]] = {
    int(BondType.SINGLE): ("SING", "N"),
    int(BondType.DOUBLE): ("DOUB", "N"),
    int(BondType.TRIPLE): ("TRIP", "N"),
    int(BondType.QUADRUPLE): ("QUAD", "N"),
    int(BondType.AROMATIC_SINGLE): ("SING", "Y"),
    int(BondType.AROMATIC_DOUBLE): ("DOUB", "Y"),
    int(BondType.AROMATIC_TRIPLE): ("TRIP", "Y"),
    int(BondType.AROMATIC): ("SING", "Y"),
}


def _chem_comp_columns(
    codes: Sequence[str],
    standard: Container[str],
    *,
    components: Mapping[str, Component] | None = None,
) -> dict[str, list[str]]:
    fields = ("type", "name", "pdbx_synonyms", "formula", "formula_weight")
    rows: dict[str, list[str]] = {k: [] for k in ("id", "mon_nstd_flag", *fields)}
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
    return {k: rows[k] for k in ("id", "type", "mon_nstd_flag", *fields[1:])}


def chem_comp_category(
    codes: Sequence[str],
    standard: Container[str],
    *,
    components: Mapping[str, Component] | None = None,
) -> pdbx.CIFCategory:
    return pdbx.CIFCategory(_chem_comp_columns(codes, standard, components=components))


def _component_type(code: str, components: Mapping[str, Component] | None) -> str:
    if components is not None and code in components:
        comp_type = components[code].comp_type or ""
    else:
        column = get_from_ccd("chem_comp", code, "type")
        comp_type = "" if column is None else str(column.as_array()[0])
    return comp_type.upper()


def _entity_columns(
    atoms: AtomArray, *, components: Mapping[str, Component] | None = None
) -> dict[str, dict[str, Any]]:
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
    blocks: dict[str, dict[str, Any]] = {
        "entity": {
            "id": entities,
            "pdbx_description": ["."] * len(entities),
            "type": [entity_types[e] for e in entities],
        }
    }
    if branches:
        blocks["pdbx_entity_branch"] = {
            "entity_id": list(branches),
            "type": ["oligosaccharide"] * len(branches),
        }
        blocks["pdbx_entity_branch_list"] = {
            "entity_id": [e for e, codes in branches.items() for _ in codes],
            "num": [i for codes in branches.values() for i in range(1, len(codes) + 1)],
            "comp_id": np.concatenate(list(branches.values())),
            "hetero": ["n"] * sum(map(len, branches.values())),
        }
    if not polymers:
        return blocks

    strands = {e: np.unique(atoms.chain_id[entity_id == e]) for e in polymers}
    blocks["entity_poly"] = {
        "entity_id": polymers,
        "pdbx_strand_id": [",".join(strands[e]) for e in polymers],
        "type": [polymer_types[e] for e in polymers],
    }
    seq: dict[str, list[Any]] = {"entity_id": [], "hetero": [], "mon_id": [], "num": []}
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
    blocks["entity_poly_seq"] = seq
    return blocks


def entity_categories(
    atoms: AtomArray, *, components: Mapping[str, Component] | None = None
) -> dict[str, pdbx.CIFCategory]:
    return {name: pdbx.CIFCategory(cols) for name, cols in _entity_columns(atoms, components=components).items()}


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


def _prepare_atoms(atoms: AtomArray) -> AtomArray:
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
    return atoms


def _populate_block(
    block: pdbx.CIFBlock,
    atoms: AtomArray,
    *,
    name: str,
    standard: Container[str] = _STANDARD,
    components: Mapping[str, Component] | None = None,
) -> None:
    atoms = _prepare_atoms(atoms)
    block.update(
        {
            "entry": pdbx.CIFCategory({"id": name}),
            "chem_comp": chem_comp_category(np.unique(atoms.res_name).tolist(), standard, components=components),
            **entity_categories(atoms, components=components),
        }
    )
    pdbx.set_structure(block, atoms)
    _set_structure_labels(block, atoms)


def _set_structure_labels(block: pdbx.CIFBlock, atoms: AtomArray) -> None:
    annotations = atoms.get_annotation_categories()
    if "label_seq_id" not in annotations and "label_asym_id" not in annotations:
        return
    site = block["atom_site"]
    polymer = np.isin(atoms.get_annotation("mol_type"), tuple(POLY_TYPE))
    labels = atoms.get_annotation("label_seq_id") if "label_seq_id" in annotations else atoms.res_id
    asym = atoms.get_annotation("label_asym_id") if "label_asym_id" in annotations else atoms.chain_id
    seq_mask = np.where(polymer, pdbx.MaskValue.PRESENT, pdbx.MaskValue.INAPPLICABLE).astype(np.uint8)
    if "struct_conn" in block:
        fields = ("label_asym_id", "label_seq_id", "label_comp_id", "label_atom_id", "pdbx_PDB_ins_code")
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
            conn[f"ptnr{partner}_label_seq_id"] = pdbx.CIFColumn(labels[indices], seq_mask[indices])
            # Nonpolymer labels have no seq_id; author IDs disambiguate them.
            conn[f"ptnr{partner}_auth_asym_id"] = atoms.chain_id[indices]
            conn[f"ptnr{partner}_auth_seq_id"] = atoms.res_id[indices]
    site["label_seq_id"] = pdbx.CIFColumn(labels, seq_mask)
    site["label_asym_id"] = asym
    if "label_asym_id" in annotations:
        starts = np.unique(asym, return_index=True)[1]
        block["struct_asym"] = pdbx.CIFCategory(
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


def _bond_categories(
    atoms: AtomArray,
    asym: np.ndarray,
    labels: np.ndarray,
    seq_mask: np.ndarray | None,
    ins_code: np.ndarray,
    ins_mask: np.ndarray,
    include_auth: bool,
) -> dict[str, dict[str, Any]]:
    if atoms.bonds is None or len(atoms) == 0:
        return {}
    bond_array = atoms.bonds.as_array()
    if len(bond_array) == 0:
        return {}
    categories = atoms.get_annotation_categories()
    extra = [key for key in ("entity_id", "label_asym_id", "label_seq_id") if key in categories]
    starts = get_residue_starts(atoms, extra_categories=extra)
    res_idx = np.searchsorted(starts, np.arange(len(atoms)), side="right") - 1
    r0, r1 = res_idx[bond_array[:, 0]], res_idx[bond_array[:, 1]]
    inter_mask = r0 != r1

    out: dict[str, dict[str, Any]] = {}
    inter = bond_array[inter_mask]
    if len(inter) > 0:
        ir0, ir1 = r0[inter_mask], r1[inter_mask]
        i1, i2 = inter[:, 0], inter[:, 1]
        same_chain = (atoms.chain_id[i1] == atoms.chain_id[i2]) & (asym[i1] == asym[i2])
        canonical = np.isin(atoms.res_name[i1], tuple(_CANONICAL_LINKS)) & np.isin(
            atoms.res_name[i2], tuple(_CANONICAL_LINKS)
        )
        a1, a2 = atoms.atom_name[i1], atoms.atom_name[i2]
        backbone_link = ((a1 == "C") & (a2 == "N")) | ((a1 == "O3'") & (a2 == "P"))
        keep = ~(same_chain & canonical & backbone_link & ((ir1 - ir0) == 1))
        inter = inter[keep]
        if len(inter) > 0:
            i1, i2 = inter[:, 0], inter[:, 1]
            btypes = inter[:, 2]
            conn_type = np.array([_BOND_CONN_TYPE.get(int(t), "covale") for t in btypes])
            order_vals = np.array([_BOND_ORDER.get(int(t), "") for t in btypes])
            order_mask = np.where(order_vals == "", bcif.MaskValue.MISSING, bcif.MaskValue.PRESENT).astype(np.uint8)
            cols: dict[str, Any] = {
                "id": np.arange(1, len(inter) + 1, dtype=np.int32),
                "conn_type_id": conn_type,
                "pdbx_value_order": bcif.Column(order_vals, order_mask),
                "ptnr1_label_asym_id": asym[i1],
                "ptnr2_label_asym_id": asym[i2],
                "ptnr1_label_comp_id": atoms.res_name[i1],
                "ptnr2_label_comp_id": atoms.res_name[i2],
                "ptnr1_label_seq_id": bcif.Column(labels[i1], None if seq_mask is None else seq_mask[i1]),
                "ptnr2_label_seq_id": bcif.Column(labels[i2], None if seq_mask is None else seq_mask[i2]),
                "ptnr1_label_atom_id": atoms.atom_name[i1],
                "ptnr2_label_atom_id": atoms.atom_name[i2],
                "pdbx_ptnr1_PDB_ins_code": bcif.Column(ins_code[i1], ins_mask[i1]),
                "pdbx_ptnr2_PDB_ins_code": bcif.Column(ins_code[i2], ins_mask[i2]),
            }
            if include_auth:
                cols["ptnr1_auth_asym_id"] = atoms.chain_id[i1]
                cols["ptnr1_auth_seq_id"] = atoms.res_id[i1]
                cols["ptnr2_auth_asym_id"] = atoms.chain_id[i2]
                cols["ptnr2_auth_seq_id"] = atoms.res_id[i2]
            out["struct_conn"] = cols

    intra = bond_array[~inter_mask]
    if len(intra) > 0:
        comp_id = atoms.res_name[intra[:, 0]]
        atom_id_1 = atoms.atom_name[intra[:, 0]]
        atom_id_2 = atoms.atom_name[intra[:, 1]]
        _, unique_idx = np.unique(np.stack([comp_id, atom_id_1, atom_id_2], axis=-1), axis=0, return_index=True)
        unique_idx.sort()
        intra = intra[unique_idx]
        comp_id = comp_id[unique_idx]
        atom_id_1 = atom_id_1[unique_idx]
        atom_id_2 = atom_id_2[unique_idx]
        btypes = intra[:, 2]
        n_intra = len(intra)
        order_arr = np.empty(n_intra, dtype="<U4")
        arom_arr = np.empty(n_intra, dtype="<U1")
        missing = np.zeros(n_intra, dtype=np.uint8)
        for idx, t in enumerate(btypes):
            mapped = _CHEM_COMP_BOND_ORDER.get(int(t))
            if mapped is None:
                order_arr[idx] = ""
                arom_arr[idx] = ""
                missing[idx] = bcif.MaskValue.MISSING
            else:
                order_arr[idx], arom_arr[idx] = mapped
        out["chem_comp_bond"] = {
            "pdbx_ordinal": np.arange(1, n_intra + 1, dtype=np.int32),
            "comp_id": comp_id,
            "atom_id_1": atom_id_1,
            "atom_id_2": atom_id_2,
            "value_order": bcif.Column(order_arr, missing),
            "pdbx_aromatic_flag": bcif.Column(arom_arr, missing),
            "pdbx_stereo_config": bcif.Column(
                np.empty(n_intra, dtype="<U1"),
                np.full(n_intra, bcif.MaskValue.MISSING, dtype=np.uint8),
            ),
        }
    return out


def _unit_cell_columns(box: np.ndarray) -> dict[str, Any]:
    vecs = np.asarray(box[0] if box.ndim == 3 else box, dtype=np.float64)
    a, b, c = vecs[0], vecs[1], vecs[2]
    la, lb, lc = float(np.linalg.norm(a)), float(np.linalg.norm(b)), float(np.linalg.norm(c))
    alpha = float(np.degrees(np.arccos(np.clip(np.dot(b, c) / (lb * lc), -1.0, 1.0))))
    beta = float(np.degrees(np.arccos(np.clip(np.dot(a, c) / (la * lc), -1.0, 1.0))))
    gamma = float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (la * lb), -1.0, 1.0))))
    return {
        "length_a": la,
        "length_b": lb,
        "length_c": lc,
        "angle_alpha": alpha,
        "angle_beta": beta,
        "angle_gamma": gamma,
    }


def _bcif_categories(
    atoms: AtomArray,
    *,
    name: str,
    standard: Container[str] = _STANDARD,
    components: Mapping[str, Component] | None = None,
) -> dict[str, dict[str, Any]]:
    if len(atoms) == 0:
        raise ValueError("Cannot write an empty AtomArray to BinaryCIF")
    atoms = _prepare_atoms(atoms)
    n = len(atoms)
    annotations = atoms.get_annotation_categories()
    has_labels = "label_seq_id" in annotations or "label_asym_id" in annotations
    asym = atoms.get_annotation("label_asym_id") if "label_asym_id" in annotations else atoms.chain_id
    labels = atoms.get_annotation("label_seq_id") if "label_seq_id" in annotations else atoms.res_id
    if has_labels:
        polymer = np.isin(atoms.get_annotation("mol_type"), tuple(POLY_TYPE))
        seq_mask: np.ndarray | None = np.where(polymer, bcif.MaskValue.PRESENT, bcif.MaskValue.INAPPLICABLE).astype(
            np.uint8
        )
    else:
        seq_mask = None
    ins_code = atoms.ins_code.astype(str)
    ins_mask = np.where(ins_code == "", bcif.MaskValue.INAPPLICABLE, bcif.MaskValue.PRESENT).astype(np.uint8)

    categories: dict[str, dict[str, Any]] = {
        "entry": {"id": name},
        "chem_comp": _chem_comp_columns(np.unique(atoms.res_name).tolist(), standard, components=components),
        **_entity_columns(atoms, components=components),
        **_bond_categories(atoms, asym, labels, seq_mask, ins_code, ins_mask, has_labels),
    }

    atom_site: dict[str, Any] = {
        "group_PDB": np.where(atoms.hetero, "HETATM", "ATOM"),
        "type_symbol": atoms.element,
        "label_atom_id": atoms.atom_name,
        "label_alt_id": bcif.Column(
            np.empty(n, dtype="<U1"),
            np.full(n, bcif.MaskValue.INAPPLICABLE, dtype=np.uint8),
        ),
        "label_comp_id": atoms.res_name,
        "label_asym_id": asym,
        "label_seq_id": bcif.Column(labels, seq_mask),
        "pdbx_PDB_ins_code": bcif.Column(ins_code, ins_mask),
        "auth_seq_id": atoms.res_id,
        "auth_comp_id": atoms.res_name,
        "auth_asym_id": atoms.chain_id,
        "auth_atom_id": atoms.atom_name,
    }
    if "b_factor" in annotations:
        atom_site["B_iso_or_equiv"] = atoms.get_annotation("b_factor")
    atom_site["occupancy"] = atoms.get_annotation("occupancy")
    if "charge" in annotations:
        charges = np.asarray(atoms.get_annotation("charge"), dtype=np.int32)
        charge_vals = np.array([f"{c:+d}" if c != 0 else "" for c in charges])
        charge_mask = np.where(charges == 0, bcif.MaskValue.MISSING, bcif.MaskValue.PRESENT).astype(np.uint8)
        atom_site["pdbx_formal_charge"] = bcif.Column(charge_vals, charge_mask)
    atom_site["label_entity_id"] = atoms.get_annotation("entity_id")
    atom_site["Cartn_x"] = atoms.coord[:, 0]
    atom_site["Cartn_y"] = atoms.coord[:, 1]
    atom_site["Cartn_z"] = atoms.coord[:, 2]
    atom_site["pdbx_PDB_model_num"] = np.ones(n, dtype=np.uint8)
    atom_site["id"] = np.arange(1, n + 1, dtype=np.int32)
    categories["atom_site"] = atom_site

    if atoms.box is not None:
        categories["cell"] = _unit_cell_columns(atoms.box)
    if "label_asym_id" in annotations:
        starts = np.unique(asym, return_index=True)[1]
        categories["struct_asym"] = {
            "id": asym[starts],
            "entity_id": atoms.get_annotation("entity_id")[starts],
        }
    return categories


def write_bcif(
    atoms: AtomArray,
    path: PathLike[str] | str | IO[bytes],
    *,
    name: str | None = None,
    components: Mapping[str, Component] | None = None,
) -> None:
    name = name or _default_entry_name(path)
    bcif.write({name: _bcif_categories(atoms, name=name, components=components)}, path)


def _default_entry_name(path: PathLike[str] | str | IO[str] | IO[bytes]) -> str:
    return Path(path).stem if isinstance(path, (str, PathLike)) else "structure"
