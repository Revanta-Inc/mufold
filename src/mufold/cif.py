"""mmCIF and BinaryCIF structure serialization and deserialization (pure Python + NumPy)."""

from collections.abc import Container, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import IO, Any, Literal

import numpy as np

from mufold import bcif
from mufold._cif_io import BlockFile, CIFBlock, CIFCategory, CIFColumn, CIFFile, MaskValue
from mufold.atom_array import (
    AtomArray,
    AtomArrayStack,
    BondList,
    BondType,
    ccd_meta,
    ccd_type,
    connect_via_residue_names,
    get_chain_starts,
    get_residue_starts,
)
from mufold.ccd import Component

__all__ = [
    "POLY_TYPE",
    "BinaryCIFFile",
    "CIFBlock",
    "CIFCategory",
    "CIFColumn",
    "CIFFile",
    "MaskValue",
    "chem_comp_category",
    "cif_file",
    "entity_categories",
    "get_structure",
    "read_bcif",
    "read_cif",
    "set_structure",
    "write_bcif",
    "write_cif",
]

_STANDARD = frozenset(
    (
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
    )
)
_CANONICAL_LINKS = _STANDARD | frozenset(("PYL", "SEC"))
POLY_TYPE = {"protein": "polypeptide(L)", "dna": "polydeoxyribonucleotide", "rna": "polyribonucleotide"}
_BOND_ORDER = {
    BondType.SINGLE: "sing",
    BondType.DOUBLE: "doub",
    BondType.TRIPLE: "trip",
    BondType.QUADRUPLE: "quad",
    BondType.AROMATIC_SINGLE: "sing",
    BondType.AROMATIC_DOUBLE: "doub",
    BondType.AROMATIC_TRIPLE: "trip",
}
_STR_TO_ORDER = {"sing": BondType.SINGLE, "doub": BondType.DOUBLE, "trip": BondType.TRIPLE, "quad": BondType.QUADRUPLE}
_CHEM_COMP_BOND_ORDER: dict[int, tuple[str, str]] = {
    BondType.SINGLE: ("SING", "N"),
    BondType.DOUBLE: ("DOUB", "N"),
    BondType.TRIPLE: ("TRIP", "N"),
    BondType.QUADRUPLE: ("QUAD", "N"),
    BondType.AROMATIC_SINGLE: ("SING", "Y"),
    BondType.AROMATIC_DOUBLE: ("DOUB", "Y"),
    BondType.AROMATIC_TRIPLE: ("TRIP", "Y"),
    BondType.AROMATIC: ("SING", "Y"),
}
_STRUCT_CONN_COVALENT = frozenset({"covale", "disulf", "metalc", "modres"})
_EXTRA_FIELD_MAP: dict[str, tuple[str, Any, Any]] = {
    "occupancy": ("occupancy", np.float64, 1.0),
    "b_factor": ("B_iso_or_equiv", np.float64, 0.0),
    "charge": ("pdbx_formal_charge", np.int64, 0),
    "atom_id": ("id", np.int64, 0),
    "altloc_id": ("label_alt_id", str, ""),
}


def _parse_bond_order(order: str, aromatic: bool) -> int:
    key = order.strip().upper()[:4]
    if key == "AROM":
        return int(BondType.AROMATIC)
    base = _STR_TO_ORDER.get(key.lower())
    if base is None:
        return int(BondType.ANY)
    if aromatic and base in (BondType.SINGLE, BondType.DOUBLE, BondType.TRIPLE):
        return int(base) + 4
    return int(base)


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
        else:
            meta = ccd_meta(code)
        for field in fields:
            rows[field].append(meta[field])
    return {k: rows[k] for k in ("id", "type", "mon_nstd_flag", *fields[1:])}


def chem_comp_category(
    codes: Sequence[str],
    standard: Container[str],
    *,
    components: Mapping[str, Component] | None = None,
) -> CIFCategory:
    return CIFCategory(_chem_comp_columns(codes, standard, components=components))


def _component_type(code: str, components: Mapping[str, Component] | None) -> str:
    if components is not None and code in components:
        return (components[code].comp_type or "").upper()
    return ccd_type(code).upper()


def _entity_columns(
    atoms: AtomArray, *, components: Mapping[str, Component] | None = None
) -> dict[str, dict[str, Any]]:
    entity_id, mol_type = atoms.get_annotation("entity_id"), atoms.get_annotation("mol_type")
    entities = sorted(set(entity_id), key=int)
    kind = {e: str(mol_type[entity_id == e][0]) for e in entities}
    polymers = [e for e in entities if kind[e] in POLY_TYPE]
    entity_types = {e: "polymer" if e in polymers else "non-polymer" for e in entities}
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
        branches[e] = atoms.res_name[residues[asym[residues] == chains[counts.argmax()]]]
        entity_types[e] = "branched"

    blocks: dict[str, dict[str, Any]] = {
        "entity": {
            "id": entities,
            "pdbx_description": ["."] * len(entities),
            "type": [entity_types[e] for e in entities],
        }
    }
    if branches:
        blocks["pdbx_entity_branch"] = {"entity_id": list(branches), "type": ["oligosaccharide"] * len(branches)}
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
        res_num = (
            chain.get_annotation("label_seq_id")
            if "label_seq_id" in chain.get_annotation_categories()
            else chain.res_id
        )
        seq["num"] += res_num[starts].tolist()
    blocks["entity_poly_seq"] = seq
    return blocks


def entity_categories(atoms: AtomArray, *, components: Mapping[str, Component] | None = None) -> dict[str, CIFCategory]:
    return {name: CIFCategory(cols) for name, cols in _entity_columns(atoms, components=components).items()}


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
        delta = atoms.res_id[i2] - atoms.res_id[i1]
        inter = inter[~(same_chain & canonical & backbone_link & ((ir1 - ir0) == 1) & (delta >= 0) & (delta <= 1))]
        if len(inter) > 0:
            i1, i2, btypes = inter[:, 0], inter[:, 1], inter[:, 2]
            order_vals = np.array([_BOND_ORDER.get(BondType(int(t)), "") for t in btypes])
            cols: dict[str, Any] = {
                "id": np.arange(1, len(inter) + 1, dtype=np.int32),
                "conn_type_id": np.where(btypes == BondType.COORDINATION, "metalc", "covale"),
                "pdbx_value_order": bcif.Column(
                    order_vals, np.where(order_vals == "", MaskValue.MISSING, MaskValue.PRESENT).astype(np.uint8)
                ),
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
                cols["ptnr1_auth_asym_id"], cols["ptnr1_auth_seq_id"] = atoms.chain_id[i1], atoms.res_id[i1]
                cols["ptnr2_auth_asym_id"], cols["ptnr2_auth_seq_id"] = atoms.chain_id[i2], atoms.res_id[i2]
            out["struct_conn"] = cols

    intra = bond_array[~inter_mask]
    if len(intra) > 0:
        comp_id, atom_id_1, atom_id_2 = (
            atoms.res_name[intra[:, 0]],
            atoms.atom_name[intra[:, 0]],
            atoms.atom_name[intra[:, 1]],
        )
        _, uniq = np.unique(np.stack([comp_id, atom_id_1, atom_id_2], axis=-1), axis=0, return_index=True)
        uniq.sort()
        mapped = [_CHEM_COMP_BOND_ORDER.get(int(t)) for t in intra[uniq, 2]]
        missing = np.array([MaskValue.MISSING if m is None else MaskValue.PRESENT for m in mapped], dtype=np.uint8)
        n_intra = len(uniq)
        out["chem_comp_bond"] = {
            "pdbx_ordinal": np.arange(1, n_intra + 1, dtype=np.int32),
            "comp_id": comp_id[uniq],
            "atom_id_1": atom_id_1[uniq],
            "atom_id_2": atom_id_2[uniq],
            "value_order": bcif.Column(np.array(["" if m is None else m[0] for m in mapped], dtype="<U4"), missing),
            "pdbx_aromatic_flag": bcif.Column(
                np.array(["" if m is None else m[1] for m in mapped], dtype="<U1"), missing
            ),
            "pdbx_stereo_config": bcif.Column(
                np.empty(n_intra, dtype="<U1"), np.full(n_intra, MaskValue.MISSING, dtype=np.uint8)
            ),
        }
    return out


def _unit_cell_columns(box: np.ndarray) -> dict[str, float]:
    a, b, c = np.asarray(box[0] if box.ndim == 3 else box, dtype=np.float64)
    la, lb, lc = float(np.linalg.norm(a)), float(np.linalg.norm(b)), float(np.linalg.norm(c))
    return {
        "length_a": la,
        "length_b": lb,
        "length_c": lc,
        "angle_alpha": float(np.degrees(np.arccos(np.clip(np.dot(b, c) / (lb * lc), -1.0, 1.0)))),
        "angle_beta": float(np.degrees(np.arccos(np.clip(np.dot(a, c) / (la * lc), -1.0, 1.0)))),
        "angle_gamma": float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (la * lb), -1.0, 1.0)))),
    }


def _vectors_from_unitcell(a: float, b: float, c: float, alpha: float, beta: float, gamma: float) -> np.ndarray:
    ca, cb, cg, sg = (
        float(np.cos(np.radians(alpha))),
        float(np.cos(np.radians(beta))),
        float(np.cos(np.radians(gamma))),
        float(np.sin(np.radians(gamma))),
    )
    cx, cy = c * cb, c * (ca - cb * cg) / sg
    return np.array(
        [[a, 0.0, 0.0], [b * cg, b * sg, 0.0], [cx, cy, float(np.sqrt(max(0.0, c * c - cx * cx - cy * cy)))]],
        dtype=np.float32,
    )


def _atom_site_and_extras(
    atoms: AtomArray,
    *,
    include_metadata: bool,
    name: str = "structure",
    standard: Container[str] = _STANDARD,
    components: Mapping[str, Component] | None = None,
    extra_fields: Sequence[str] = (),
) -> dict[str, dict[str, Any]]:
    if len(atoms) == 0:
        raise ValueError("Cannot write an empty AtomArray to mmCIF/BinaryCIF")
    atoms = _prepare_atoms(atoms)
    n = len(atoms)
    annotations = atoms.get_annotation_categories()
    has_labels = "label_seq_id" in annotations or "label_asym_id" in annotations
    asym = atoms.get_annotation("label_asym_id") if "label_asym_id" in annotations else atoms.chain_id
    labels = atoms.get_annotation("label_seq_id") if "label_seq_id" in annotations else atoms.res_id
    seq_mask = (
        np.where(
            np.isin(atoms.get_annotation("mol_type"), tuple(POLY_TYPE)), MaskValue.PRESENT, MaskValue.INAPPLICABLE
        ).astype(np.uint8)
        if has_labels and "mol_type" in annotations
        else None
    )
    ins_code = atoms.ins_code.astype(str)
    ins_mask = np.where(ins_code == "", MaskValue.INAPPLICABLE, MaskValue.PRESENT).astype(np.uint8)

    categories: dict[str, dict[str, Any]] = {}
    if include_metadata:
        categories["entry"] = {"id": name}
        categories["chem_comp"] = _chem_comp_columns(
            np.unique(atoms.res_name).tolist(), standard, components=components
        )
        categories.update(_entity_columns(atoms, components=components))
    categories.update(_bond_categories(atoms, asym, labels, seq_mask, ins_code, ins_mask, has_labels))

    atom_site: dict[str, Any] = {
        "group_PDB": np.where(atoms.hetero, "HETATM", "ATOM"),
        "type_symbol": atoms.element,
        "label_atom_id": atoms.atom_name,
        "label_alt_id": bcif.Column(np.empty(n, dtype="<U1"), np.full(n, MaskValue.INAPPLICABLE, dtype=np.uint8)),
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
        atom_site["pdbx_formal_charge"] = bcif.Column(
            np.array([f"{c:+d}" if c != 0 else "" for c in charges]),
            np.where(charges == 0, MaskValue.MISSING, MaskValue.PRESENT).astype(np.uint8),
        )
    atom_site["label_entity_id"] = atoms.get_annotation("entity_id")
    atom_site["Cartn_x"], atom_site["Cartn_y"], atom_site["Cartn_z"] = (
        atoms.coord[:, 0],
        atoms.coord[:, 1],
        atoms.coord[:, 2],
    )
    atom_site["pdbx_PDB_model_num"] = np.ones(n, dtype=np.uint8)
    atom_site["id"] = np.arange(1, n + 1, dtype=np.int32)
    for field in extra_fields:
        cif_name = _EXTRA_FIELD_MAP[field][0] if field in _EXTRA_FIELD_MAP else field
        if field in annotations and cif_name not in atom_site:
            atom_site[cif_name] = atoms.get_annotation(field)
    categories["atom_site"] = atom_site

    if atoms.box is not None:
        categories["cell"] = _unit_cell_columns(atoms.box)
    if "label_asym_id" in annotations:
        starts = np.unique(asym, return_index=True)[1]
        categories["struct_asym"] = {"id": asym[starts], "entity_id": atoms.get_annotation("entity_id")[starts]}
    return categories


class BinaryCIFFile(BlockFile):
    """BinaryCIF container matching ``CIFFile`` mapping/block API."""

    @classmethod
    def read(cls, source: PathLike[str] | str | IO[bytes] | bytes | bytearray | memoryview) -> "BinaryCIFFile":
        return cls(
            {
                blk: CIFBlock({c: CIFCategory(cols) for c, cols in cats.items()})
                for blk, cats in bcif.read(source).items()
            }
        )

    def write(self, target: PathLike[str] | str | IO[bytes]) -> None:
        bcif.write(self, target)


def cif_file(
    atoms: AtomArray,
    *,
    name: str,
    standard: Container[str] = _STANDARD,
    block_name: str | None = None,
    components: Mapping[str, Component] | None = None,
) -> CIFFile:
    cats = _atom_site_and_extras(atoms, include_metadata=True, name=name, standard=standard, components=components)
    return CIFFile({block_name or name: CIFBlock(cats)})


def set_structure(
    target: BlockFile | CIFBlock,
    atoms: AtomArray,
    *,
    data_block: str | None = None,
    extra_fields: Sequence[str] = (),
) -> None:
    cats = _atom_site_and_extras(atoms, include_metadata=False, extra_fields=extra_fields)
    if isinstance(target, CIFBlock):
        for k, v in cats.items():
            target[k] = CIFCategory(v)
        return
    block_key = data_block or (next(iter(target)) if len(target) else "structure")
    block = target[block_key] if block_key in target else CIFBlock()
    for k, v in cats.items():
        block[k] = CIFCategory(v)
    target[block_key] = block


def _default_entry_name(path: PathLike[str] | str | IO[str] | IO[bytes]) -> str:
    return Path(path).stem if isinstance(path, (str, PathLike)) else "structure"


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
    bcif.write({name: _atom_site_and_extras(atoms, include_metadata=True, name=name, components=components)}, path)


# ---------------------------------------------------------------------------
# Structure reading (CIFFile / CIFBlock / BinaryCIF dict -> AtomArray)
# ---------------------------------------------------------------------------


def _resolve_block(source: Any, data_block: str | None = None) -> Mapping[str, Mapping[str, Any]]:
    if isinstance(source, BlockFile):
        return source[data_block] if data_block is not None else source.block
    if isinstance(source, CIFBlock):
        return source
    if isinstance(source, Mapping):
        if "atom_site" in source:
            return source
        if not source:
            raise ValueError("Empty BinaryCIF/CIF container")
        return source[data_block if data_block is not None else next(iter(source))]
    raise TypeError(f"Unsupported CIF/BinaryCIF container: {type(source).__name__}")


def _col_strings(cat: Mapping[str, Any], name: str, n: int, default: str = "") -> np.ndarray:
    if name not in cat:
        return np.full(n, default, dtype=f"U{max(len(default), 1)}")
    return cat[name].as_array(str)


def _col_numeric(cat: Mapping[str, Any], name: str, n: int, dtype: Any, default: Any) -> np.ndarray:
    if name not in cat:
        return np.full(n, default, dtype=dtype)
    col = cat[name]
    arr_dtype = np.asarray(col.array).dtype
    if np.issubdtype(arr_dtype, np.integer) or (
        np.issubdtype(dtype, np.floating) and np.issubdtype(arr_dtype, np.floating)
    ):
        return col.as_array(dtype, masked_value=default)
    out = np.full(n, default, dtype=dtype)
    cast = float if np.issubdtype(dtype, np.floating) else int
    for i, v in enumerate(col.as_array(str).tolist()):
        try:
            out[i] = cast(v)
        except ValueError:
            continue
    return out


def _clean_missing(values: np.ndarray) -> np.ndarray:
    arr = values.astype(str)
    bad = (arr == ".") | (arr == "?")
    if not bad.any():
        return arr
    out = arr.copy()
    out[bad] = ""
    return out


def _select_altloc_mask(
    altlocs: np.ndarray,
    group_keys: Sequence[tuple[object, ...]],
    occupancies: np.ndarray | None,
    altloc: Literal["first", "occupancy", "all"],
) -> np.ndarray:
    n = len(altlocs)
    if altloc == "all" or not (_clean_missing(altlocs) != "").any():
        return np.ones(n, dtype=bool)
    chosen: dict[tuple[object, ...], tuple[int, float]] = {}
    for i, key in enumerate(group_keys):
        occ = float(occupancies[i]) if occupancies is not None and np.isfinite(occupancies[i]) else 1.0
        prev = chosen.get(key)
        if prev is None or (altloc == "occupancy" and occ > prev[1]):
            chosen[key] = (i, occ)
    keep = np.zeros(n, dtype=bool)
    for idx, _ in chosen.values():
        keep[idx] = True
    return keep


def _parse_seq_ids(
    raw_seq: np.ndarray, auth_seq: np.ndarray, *, chain_id: np.ndarray, ins_code: np.ndarray
) -> np.ndarray:
    out = np.empty(len(raw_seq), dtype=np.int64)
    missing: list[int] = []
    for i, s in enumerate(raw_seq.tolist()):
        try:
            out[i] = int(s)
        except ValueError:
            missing.append(i)
    if missing:
        counter: dict[str, int] = {}
        last_key: dict[str, tuple[str, str]] = {}
        for i in missing:
            ch = str(chain_id[i])
            key = (str(auth_seq[i]), str(ins_code[i]))
            if last_key.get(ch) != key:
                counter[ch] = counter.get(ch, 0) + 1
                last_key[ch] = key
            out[i] = counter[ch]
    return out


def _read_bonds(
    block: Mapping[str, Mapping[str, Any]], atoms: AtomArray, site: Mapping[str, Any], kept: np.ndarray
) -> BondList:
    custom_intra: dict[str, dict[tuple[str, str], int]] = {}
    if "chem_comp_bond" in block:
        ccb = block["chem_comp_bond"]
        if {"comp_id", "atom_id_1", "atom_id_2"} <= set(ccb):
            m = len(ccb["comp_id"])
            for comp, a1, a2, order, arom in zip(
                _col_strings(ccb, "comp_id", m).tolist(),
                _col_strings(ccb, "atom_id_1", m).tolist(),
                _col_strings(ccb, "atom_id_2", m).tolist(),
                _col_strings(ccb, "value_order", m, "SING").tolist(),
                _col_strings(ccb, "pdbx_aromatic_flag", m, "N").tolist(),
                strict=True,
            ):
                custom_intra.setdefault(comp, {})[(a1, a2)] = _parse_bond_order(order, arom.strip().upper() == "Y")

    bonds = connect_via_residue_names(atoms, custom_bond_dict=custom_intra or None)
    if "struct_conn" not in block or not len(block["struct_conn"]):
        return bonds

    conn = block["struct_conn"]
    m = len(conn[next(iter(conn))])
    if m == 0:
        return bonds

    total = len(site["Cartn_x"])
    l_asym = _col_strings(site, "label_asym_id", total)[kept]
    l_seq = _clean_missing(_col_strings(site, "label_seq_id", total))[kept]
    l_comp = _col_strings(site, "label_comp_id", total)[kept]
    l_atom = _col_strings(site, "label_atom_id", total)[kept]
    ins = _clean_missing(_col_strings(site, "pdbx_PDB_ins_code", total))[kept]
    a_asym = _col_strings(site, "auth_asym_id", total)[kept] if "auth_asym_id" in site else l_asym
    a_seq = _clean_missing(_col_strings(site, "auth_seq_id", total))[kept] if "auth_seq_id" in site else l_seq
    by_label = {
        (str(l_asym[i]), str(l_seq[i]), str(l_comp[i]), str(l_atom[i]), str(ins[i])): i for i in range(len(atoms))
    }
    by_auth = {
        (str(a_asym[i]), str(a_seq[i]), str(l_comp[i]), str(l_atom[i]), str(ins[i])): i for i in range(len(atoms))
    }

    def partner_indices(p: str) -> list[int | None]:
        la = _col_strings(conn, f"{p}_label_asym_id", m)
        ls = _clean_missing(_col_strings(conn, f"{p}_label_seq_id", m))
        lc = _col_strings(conn, f"{p}_label_comp_id", m)
        lat = _col_strings(conn, f"{p}_label_atom_id", m)
        pins = _clean_missing(_col_strings(conn, f"pdbx_{p}_PDB_ins_code", m))
        has_auth = f"{p}_auth_asym_id" in conn and f"{p}_auth_seq_id" in conn
        if not has_auth:
            return [by_label.get((str(la[r]), str(ls[r]), str(lc[r]), str(lat[r]), str(pins[r]))) for r in range(m)]
        aa = _col_strings(conn, f"{p}_auth_asym_id", m)
        aseq = _clean_missing(_col_strings(conn, f"{p}_auth_seq_id", m))
        out: list[int | None] = []
        for r in range(m):
            idx = by_auth.get((str(aa[r]), str(aseq[r]), str(lc[r]), str(lat[r]), str(pins[r])))
            if idx is None:
                idx = by_label.get((str(la[r]), str(ls[r]), str(lc[r]), str(lat[r]), str(pins[r])))
            out.append(idx)
        return out

    p1_idx, p2_idx = partner_indices("ptnr1"), partner_indices("ptnr2")
    conn_types = _col_strings(conn, "conn_type_id", m, "covale")
    orders = _col_strings(conn, "pdbx_value_order", m, "")
    sym1 = _clean_missing(_col_strings(conn, "ptnr1_symmetry", m, "1_555"))
    sym2 = _clean_missing(_col_strings(conn, "ptnr2_symmetry", m, "1_555"))

    extra_rows: list[tuple[int, int, int]] = []
    for r in range(m):
        ct = str(conn_types[r]).strip().lower()
        if ct not in _STRUCT_CONN_COVALENT:
            continue
        if (str(sym1[r]).strip() not in ("", "1_555")) or (str(sym2[r]).strip() not in ("", "1_555")):
            continue
        i1, i2 = p1_idx[r], p2_idx[r]
        if i1 is None or i2 is None or i1 == i2:
            continue
        if ct == "metalc":
            btype = int(BondType.COORDINATION)
        else:
            default_order = BondType.SINGLE if ct == "disulf" else BondType.ANY
            btype = int(_STR_TO_ORDER.get(str(orders[r]).strip().lower(), default_order))
        extra_rows.append((i1, i2, btype))
    return bonds.merge(BondList(len(atoms), np.asarray(extra_rows, dtype=np.int64))) if extra_rows else bonds


def get_structure(
    source: Any,
    *,
    model: int | None = 1,
    altloc: Literal["first", "occupancy", "all"] = "occupancy",
    use_author_fields: bool = True,
    extra_fields: Sequence[str] = (),
    include_bonds: bool = False,
    data_block: str | None = None,
) -> AtomArray | AtomArrayStack:
    """Read an ``AtomArray`` (or ``AtomArrayStack`` if ``model=None``) from a CIF or BinaryCIF container."""
    block = _resolve_block(source, data_block=data_block)
    if "atom_site" not in block:
        raise ValueError("CIF/BinaryCIF block lacks 'atom_site' category")
    site = block["atom_site"]
    total = len(site["Cartn_x"])
    if total == 0:
        empty: AtomArray | AtomArrayStack = AtomArray(0) if model is not None else AtomArrayStack(0, 0)
        for field in extra_fields:
            if field in _EXTRA_FIELD_MAP:
                _, dtype, _ = _EXTRA_FIELD_MAP[field]
                empty.set_annotation(field, np.empty(0, dtype="U1" if dtype is str else dtype))
            elif field in site:
                empty.set_annotation(field, np.empty(0, dtype="U1"))
            else:
                raise KeyError(f"Requested extra_field {field!r} not found in atom_site")
        if include_bonds:
            empty.bonds = BondList(0)
        return empty

    model_nums = _col_numeric(site, "pdbx_PDB_model_num", total, np.int64, 1)
    _, first_idx = np.unique(model_nums, return_index=True)
    unique_models = model_nums[np.sort(first_idx)]
    if model is not None:
        if model == 0:
            raise ValueError("Model index is 1-based; model=0 is invalid")
        pos = model - 1 if model > 0 else len(unique_models) + model
        if not (0 <= pos < len(unique_models)):
            raise ValueError(f"Model {model} out of range for {len(unique_models)} model(s)")
        selected_models = [np.flatnonzero(model_nums == unique_models[pos])]
    else:
        selected_models = [np.flatnonzero(model_nums == m) for m in unique_models]

    def pick(auth: str, label: str) -> str:
        first, second = (auth, label) if use_author_fields else (label, auth)
        return first if first in site else second

    asym_col, comp_col, atom_col, seq_col = (
        pick("auth_asym_id", "label_asym_id"),
        pick("auth_comp_id", "label_comp_id"),
        pick("auth_atom_id", "label_atom_id"),
        pick("auth_seq_id", "label_seq_id"),
    )
    all_asym = _col_strings(site, asym_col, total)
    all_comp = _col_strings(site, comp_col, total)
    all_atom = _col_strings(site, atom_col, total)
    all_ins = _clean_missing(_col_strings(site, "pdbx_PDB_ins_code", total))
    all_group = _col_strings(site, "group_PDB", total, "ATOM")
    all_elem = np.char.upper(np.char.strip(_col_strings(site, "type_symbol", total, "")))
    all_seq = _col_strings(site, seq_col, total, ".") if seq_col in site else np.full(total, "0", dtype="U1")
    all_auth_seq = (
        _col_strings(site, "auth_seq_id", total, "") if "auth_seq_id" in site else np.full(total, "", dtype="U1")
    )
    all_alt = _col_strings(site, "label_alt_id", total, "") if "label_alt_id" in site else None
    all_occ = _col_numeric(site, "occupancy", total, np.float64, 1.0) if "occupancy" in site else None
    all_xyz = np.column_stack([_col_numeric(site, f"Cartn_{ax}", total, np.float64, np.nan) for ax in "xyz"]).astype(
        np.float32
    )

    extra_arrays: dict[str, np.ndarray] = {}
    for field in extra_fields:
        if field in _EXTRA_FIELD_MAP:
            cif_col, dtype, default = _EXTRA_FIELD_MAP[field]
            extra_arrays[field] = (
                _clean_missing(_col_strings(site, cif_col, total, default))
                if dtype is str
                else _col_numeric(site, cif_col, total, dtype, default)
            )
        elif field in site:
            extra_arrays[field] = _col_strings(site, field, total)
        else:
            raise KeyError(f"Requested extra_field {field!r} not found in atom_site")

    cell_box: np.ndarray | None = None
    if "cell" in block:
        cell = block["cell"]
        req = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
        if all(k in cell and len(cell[k]) >= 1 for k in req):
            vals = [float(_col_numeric(cell, k, len(cell[k]), np.float64, np.nan)[0]) for k in req]
            if (
                all(np.isfinite(v) for v in vals)
                and all(v > 0 for v in vals[:3])
                and all(0 < v < 180 for v in vals[3:])
            ):
                cell_box = _vectors_from_unitcell(*vals)

    def build_model(indices: np.ndarray) -> tuple[AtomArray, np.ndarray]:
        chain_m, ins_m = all_asym[indices], all_ins[indices]
        res_id_m = _parse_seq_ids(all_seq[indices], all_auth_seq[indices], chain_id=chain_m, ins_code=ins_m)
        if all_alt is not None and altloc != "all":
            keys = list(
                zip(
                    all_group[indices].tolist(),
                    chain_m.tolist(),
                    res_id_m.tolist(),
                    ins_m.tolist(),
                    all_comp[indices].tolist(),
                    all_atom[indices].tolist(),
                    strict=True,
                )
            )
            keep_mask = _select_altloc_mask(
                all_alt[indices], keys, None if all_occ is None else all_occ[indices], altloc
            )
            kept, res_id_kept = indices[keep_mask], res_id_m[keep_mask]
        else:
            kept, res_id_kept = indices, res_id_m

        atoms = AtomArray(len(kept))
        atoms.coord = all_xyz[kept]
        atoms.chain_id, atoms.res_id, atoms.ins_code = all_asym[kept], res_id_kept, all_ins[kept]
        atoms.res_name, atoms.hetero = all_comp[kept], all_group[kept] == "HETATM"
        atoms.atom_name, atoms.element = all_atom[kept], all_elem[kept]
        for field, arr in extra_arrays.items():
            atoms.set_annotation(field, arr[kept])
        if cell_box is not None:
            atoms.box = cell_box.copy()
        return atoms, kept

    built = [build_model(idx) for idx in selected_models]
    if model is not None:
        atoms, kept = built[0]
        if include_bonds:
            atoms.bonds = _read_bonds(block, atoms, site, kept)
        return atoms
    stack = AtomArrayStack.from_arrays([a for a, _ in built])
    if include_bonds:
        stack.bonds = _read_bonds(block, built[0][0], site, built[0][1])
    return stack


def read_cif(source: PathLike[str] | str | IO[str], **kwargs: Any) -> AtomArray | AtomArrayStack:
    return get_structure(CIFFile.read(source), **kwargs)


def read_bcif(
    source: PathLike[str] | str | bytes | bytearray | memoryview | IO[bytes], **kwargs: Any
) -> AtomArray | AtomArrayStack:
    return get_structure(bcif.read(source), **kwargs)
