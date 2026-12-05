from collections.abc import Sequence
from functools import lru_cache
from itertools import pairwise

import numpy as np
from biotite.structure import AtomArray, connect_via_residue_names, get_residue_starts
from biotite.structure.info import get_from_ccd, link_type
from rdkit import Chem
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.transform import Rotation

from mufold.models.rfd4.annotations import import_atom_conditions
from mufold.models.rfd4.constants import (
    ATOM_NAMES,
    C_CRD,
    C_CRDGRP,
    C_HOT,
    C_IDXGRP,
    C_INTCRD,
    C_SEQ,
    RESIDUE_INDEX,
    RESIDUE_TOKEN_TYPE,
)

SOURCE_KEYS = (
    "source_res_name",
    "source_atom_name",
    "source_chain_id",
    "source_residue_iid",
    "source_mol_type",
    "source_hetero",
    "source_bonds",
)


def encode_name(value: str, width: int) -> np.ndarray:
    raw = value.encode("utf-8")
    if len(raw) > width or b"\0" in raw:
        raise ValueError(f"source identifier must fit in {width} UTF-8 bytes: {value!r}")
    result = np.zeros(width, np.uint8)
    result[: len(raw)] = np.frombuffer(raw, np.uint8)
    return result


def decode_names(values: np.ndarray) -> np.ndarray:
    return np.asarray([bytes(row).rstrip(b"\0").decode("utf-8") for row in values])


@lru_cache(maxsize=1)
def _element_numbers() -> dict[str, int]:
    table = Chem.GetPeriodicTable()
    return {**{table.GetElementSymbol(i).upper(): i for i in range(1, 119)}, "D": 1, "T": 1}


@lru_cache(maxsize=512)
def residue_chemistry(name: str) -> dict[str, tuple[int, int]]:
    """CCD atom names to (atomic number, formal charge); no network access."""
    category = get_from_ccd("chem_comp_atom", name)
    if category is None:
        return {}
    numbers = _element_numbers()
    return {
        str(atom): (numbers.get(str(element).upper(), 0), int(charge))
        for atom, element, charge in zip(
            category["atom_id"].as_array(),
            category["type_symbol"].as_array(),
            category["charge"].as_array(int),
            strict=True,
        )
    }


def molecule_type(name: str) -> int:
    kind = (link_type(name) or "").upper()
    if "PEPTIDE" in kind:
        return 1
    if "RNA" in kind:
        return 2
    if "DNA" in kind:
        return 3
    if "SACCHARIDE" in kind:
        return 4
    return 0


def _per_atom(value: bool | int | np.ndarray, n: int, name: str, *, boolean: bool = False) -> np.ndarray:
    result = np.asarray(value)
    if result.ndim == 0:
        result = np.full(n, result)
    if result.shape != (n,) or (result.dtype != np.bool_ if boolean else not np.issubdtype(result.dtype, np.integer)):
        raise ValueError(f"{name} must be {'bool' if boolean else 'integer'}, scalar or one value per input atom")
    return result


def _bond_features(
    f: dict[str, np.ndarray], atoms: AtomArray, rows: np.ndarray, slots: np.ndarray, *, infer_index_groups: bool
) -> None:
    """Aggregate native slot edges, canonical polymer direction, and graph paths."""
    n = len(f["padding_mask"])
    assert atoms.bonds is not None
    bonds = atoms.bonds.as_array().astype(np.int32)
    flat = rows * 37 + slots
    f["source_bonds"] = np.column_stack((flat[bonds[:, 0]], flat[bonds[:, 1]], bonds[:, 2]))
    adjacency = np.zeros((n, n), np.int32)
    covalent = np.zeros((n, n), np.int32)
    ordering = f["canonical_polymer_ordering"]
    suppress = np.zeros((n, n), bool)
    order_lookup = (1, 1, 2, 3, 1, 1, 2, 3, 4, 1)
    for a, b, kind in bonds:
        ra, rb = rows[a], rows[b]
        f["incident_bond_type_counts"][ra, slots[a], kind] += 1
        f["incident_bond_type_counts"][rb, slots[b], kind] += 1
        if ra == rb:
            continue
        adjacency[ra, rb] = adjacency[rb, ra] = 1
        if kind != 8:
            covalent[ra, rb] = covalent[rb, ra] = 1
        previous = f["bond_order"][ra, rb]
        order = order_lookup[kind]
        f["bond_order"][ra, rb] = f["bond_order"][rb, ra] = min(previous, order) if previous else order
        f["bond_mask"][ra, rb] = f["bond_mask"][rb, ra] = 1
        if kind in (5, 6, 7, 9):
            f["is_aromatic"][ra, rb] = f["is_aromatic"][rb, ra] = 1
        ta, tb = f["token_type"][[ra, rb]]
        ta, tb = (0 if t == 6 else t for t in (ta, tb))
        if ta == tb and ta in (0, 1, 2):
            outgoing, incoming = ("C", "N") if ta == 0 else ("O3'", "P")
            na, nb = str(atoms.atom_name[a]), str(atoms.atom_name[b])
            if (na, nb) == (outgoing, incoming):
                ordering[rb, ra], ordering[ra, rb] = 1, -1
            elif (na, nb) == (incoming, outgoing):
                ordering[ra, rb], ordering[rb, ra] = 1, -1
            suppress[ra, rb] = suppress[rb, ra] = ordering[ra, rb] != 0
    # Cropped polymer gaps count as missing hops, never as physical atom bonds.
    starts = get_residue_starts(atoms)
    for chain in dict.fromkeys(atoms.chain_id[starts].tolist()):
        members = [i for i in starts if atoms.chain_id[i] == chain and f["source_mol_type"][rows[i]] in (1, 2, 3)]
        for a, b in pairwise(members):
            ra, rb = rows[a], rows[b]
            gap = int(atoms.res_id[b]) - int(atoms.res_id[a])
            if gap > 1 and not adjacency[ra, rb] and f["token_type"][ra] != 3 and f["token_type"][rb] != 3:
                adjacency[ra, rb] = adjacency[rb, ra] = min(gap, 65)
                covalent[ra, rb] = covalent[rb, ra] = min(gap, 65)
    graph = csr_matrix(adjacency)
    f["molecule_iid"] = connected_components(csr_matrix(covalent), directed=False)[1].astype(np.int32)
    if infer_index_groups:
        f[C_IDXGRP] = f["molecule_iid"].copy()
    same_group = f[C_IDXGRP][:, None] == f[C_IDXGRP][None, :]
    ordering[~same_group] = 0
    suppress |= ~same_group
    for name in ("bond_mask", "bond_order", "is_aromatic"):
        f[name][suppress] = 0
    distances = shortest_path(graph, directed=False, method="D")
    f["token_bond_path_length"] = np.where(same_group & np.isfinite(distances), np.minimum(distances, 65), 0).astype(
        np.int32
    )


def features_from_structure(
    atoms: AtomArray,
    *,
    sequence_mask: bool | np.ndarray = True,
    coordinate_groups: int | np.ndarray = 1,
    index_groups: int | np.ndarray | None = None,
    context_mask: bool | np.ndarray = False,
    design_rows: Sequence[int] | np.ndarray | None = None,
    pad_to: int | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Masks and groups index input atoms before filtering. Sequence and context masks must be uniform within a token.
    """
    from mufold.models.rfd4.data import _empty, prepare_features
    from mufold.models.rfd4.stereochemistry import add_chirality

    if not isinstance(atoms, AtomArray) or not len(atoms):
        raise ValueError("structure must be a nonempty AtomArray")
    seq = _per_atom(sequence_mask, len(atoms), "sequence_mask", boolean=True)
    groups = _per_atom(coordinate_groups, len(atoms), "coordinate_groups")
    context = _per_atom(context_mask, len(atoms), "context_mask", boolean=True)
    index = None if index_groups is None else _per_atom(index_groups, len(atoms), "index_groups")
    if np.any((groups < -1) | (groups > 32767)):
        raise ValueError("coordinate_groups must be in [-1, 32767]")
    if index is not None and np.any((index < 0) | (index > 32767)):
        raise ValueError("index_groups must be in [0, 32767]")
    atoms = atoms.copy()
    original_starts = get_residue_starts(atoms)
    residue_ids = np.cumsum(np.isin(np.arange(len(atoms)), original_starts)) - 1
    atomized = (
        atoms.get_annotation("atomize").astype(bool)
        if "atomize" in atoms.get_annotation_categories()
        else np.zeros(len(atoms), bool)
    )
    atomized |= ~np.isin(atoms.res_name, tuple(RESIDUE_INDEX))
    chains, counts = np.unique(atoms.chain_id[original_starts], return_counts=True)
    multiple = np.isin(atoms.chain_id, chains[counts > 1])
    kinds = np.array([molecule_type(str(name)) for name in atoms.res_name])
    terminal = ((atoms.atom_name == "OXT") & (kinds == 1)) | ((atoms.atom_name == "OP3") & np.isin(kinds, (2, 3)))
    keep = ~np.isin(np.char.upper(atoms.element), ("H", "D", "T")) & ~(terminal & multiple & ~atomized)
    seq, groups, context, residue_ids, atomized, kinds = (
        v[keep] for v in (seq, groups, context, residue_ids, atomized, kinds)
    )
    atoms = atoms[keep]
    if index is not None:
        index = index[keep]
    if not len(atoms) or not np.isfinite(atoms.coord).all():
        raise ValueError("multimolecular inputs require finite coordinates for every retained heavy atom")
    if "occupancy" in atoms.get_annotation_categories() and np.any(atoms.occupancy <= 0):
        raise ValueError("select resolved atoms with positive occupancy before preparing a structure")
    # CCD intra-residue bonds plus standard peptide/phosphodiester linkages.
    inferred = connect_via_residue_names(atoms)
    atoms.bonds = inferred if atoms.bonds is None else inferred.merge(atoms.bonds)
    for start, stop in pairwise(get_residue_starts(atoms, add_exclusive_stop=True)):
        if (
            stop - start > 1
            and not residue_chemistry(str(atoms.res_name[start]))
            and not len(atoms.bonds[start:stop].as_array())
        ):
            raise ValueError(f"unknown component {atoms.res_name[start]!r} requires explicit bonds")
    atoms.set_annotation("atomize", atomized)
    rows, slots, starts = [], [], []
    for start, stop in pairwise(get_residue_starts(atoms, add_exclusive_stop=True)):
        names = atoms.atom_name[start:stop].tolist()
        if len(set(names)) != len(names):
            raise ValueError("duplicate atom names; select one alternate location first")
        if atomized[start:stop].any() and not atomized[start:stop].all():
            raise ValueError("atomize must be uniform within each residue")
        if atomized[start]:
            for i in range(start, stop):
                rows.append(len(starts))
                slots.append(1)
                starts.append(i)
        else:
            layout = ATOM_NAMES[RESIDUE_INDEX[str(atoms.res_name[start])]].tolist()
            if layout[1] not in names:
                raise ValueError(f"{atoms.res_name[start]} lacks its required reference atom {layout[1]!r}")
            for name in names:
                if name not in layout:
                    raise ValueError(f"atom {name!r} has no native slot; explicitly atomize this residue")
                rows.append(len(starts))
                slots.append(layout.index(name))
            starts.append(start)
    rows, slots, starts = (np.asarray(v, np.int32) for v in (rows, slots, starts))
    n = len(starts)
    f = _empty(n)
    codes = np.array(
        [
            RESIDUE_INDEX[str(name)] if not atom else RESIDUE_INDEX["<A>"]
            for name, atom in zip(atoms.res_name[starts], atomized[starts], strict=True)
        ],
        np.int32,
    )
    f["residue_type"] = codes
    f["token_type"] = RESIDUE_TOKEN_TYPE[codes]
    f["supports_local_latent"] = ~atomized[starts] & ~context[starts]
    f["is_in_context_conditioning"] = context[starts].copy()
    chain_names = list(dict.fromkeys(atoms.chain_id.tolist()))
    f["chain_iid"] = np.array([chain_names.index(str(c)) for c in atoms.chain_id[starts]], np.int32)
    f[C_IDXGRP] = f["chain_iid"].copy()
    if index is not None:
        f[C_IDXGRP] = index[starts].astype(np.int32)
    f["residue_index"] = atoms.res_id[starts].astype(np.int32)
    f["insertion_code"] = np.array([ord(str(c)) if c else 0 for c in atoms.ins_code[starts]], np.int32)
    f["source_residue_iid"] = residue_ids[starts].astype(np.int32)
    f["source_mol_type"] = kinds[starts].astype(np.int32)
    f["source_hetero"] = atoms.hetero[starts].copy()
    for row, i in enumerate(starts):
        f["source_res_name"][row] = encode_name(str(atoms.res_name[i]), 32)
        f["source_atom_name"][row] = encode_name(str(atoms.atom_name[i]) if atomized[i] else "", 32)
        f["source_chain_id"][row] = encode_name(str(atoms.chain_id[i]), 64)
        selected = rows == row
        if np.any(seq[selected] != seq[i]) or np.any(context[selected] != context[i]):
            raise ValueError("sequence_mask and context_mask must be uniform within each token")
        if index is not None and np.any(index[selected] != index[i]):
            raise ValueError("index_groups must be uniform within each token")
        backbone = (
            ("N", "CA", "C", "O", "OXT")
            if codes[row] <= 21
            else ("P", "OP1", "OP2", "OP3", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'")
        )
        fixed = seq[i] or context[i] or f["token_type"][row] not in (0, 1)
        fixed |= bool(np.any((groups[selected] >= 0) & ~np.isin(atoms.atom_name[selected], backbone)))
        f[C_SEQ][row] = codes[row] if fixed else 0
    f["coords"][rows, slots] = atoms.coord
    f["atom37_mask"][rows, slots] = True
    elements = _element_numbers()
    numbers = np.array([elements.get(str(e).strip().upper(), 0) for e in atoms.element], np.int32)
    if np.any((numbers < 1) | (numbers > 118)):
        raise ValueError("every heavy atom needs a valid element symbol")
    f["ground_truth_element"][rows, slots] = numbers
    f["element"][rows, slots] = np.where(f[C_SEQ][rows] != 0, numbers, -1)
    charges = (
        atoms.get_annotation("charge")
        if "charge" in atoms.get_annotation_categories()
        else np.array(
            [
                residue_chemistry(str(r)).get(str(a), (0, 0))[1]
                for r, a in zip(atoms.res_name, atoms.atom_name, strict=True)
            ]
        )
    )
    f["charge"][rows, slots] = charges
    f[C_CRDGRP][rows, slots] = groups
    f[C_CRD][rows[groups == 0], slots[groups == 0]] = atoms.coord[groups == 0]
    f[C_INTCRD][rows[groups > 0], slots[groups > 0]] = atoms.coord[groups > 0]
    import_atom_conditions(f, atoms, rows, slots)
    _bond_features(f, atoms, rows, slots, infer_index_groups=index is None)
    # Fully fixed copies can share entities. A masked chain gets a private
    # entity even when covalently connected to a fixed chain/component.
    entities: dict[tuple, int] = {}
    for molecule in np.unique(f["molecule_iid"]):
        selected = np.flatnonzero(f["molecule_iid"] == molecule)
        signature = tuple(
            (int(codes[r]), bytes(f["source_res_name"][r]), bytes(f["source_atom_name"][r])) for r in selected
        )
        entities.setdefault(signature, len(entities))
        f["molecule_entity_id"][selected] = entities[signature]
    next_entity = len(entities)
    for chain in np.unique(f["chain_iid"][f[C_SEQ] == 0]):
        f["molecule_entity_id"][f["chain_iid"] == chain] = next_entity
        next_entity += 1
    f["reference_coordinates"] = f["coords"].copy()
    origin = atoms.coord[groups == 0].mean(0) if np.any(groups == 0) else atoms.coord.mean(0)
    f["coords"][rows, slots] -= origin
    f[C_CRD] -= origin
    generator = np.random.default_rng() if rng is None else rng
    for group in np.unique(groups[groups > 0]):
        selected = f[C_CRDGRP] == group
        coords = f[C_INTCRD][selected]
        f[C_INTCRD][selected] = (coords - coords.mean(0)) @ Rotation.random(random_state=generator).as_matrix().T
    add_chirality(f, atoms, rows, slots)
    result = prepare_features(f, pad_to=pad_to)
    protein = np.flatnonzero((f["token_type"] == 0) & ~f["is_in_context_conditioning"])
    default = protein[f["chain_iid"][protein] == f["chain_iid"][protein[0]]] if len(protein) else np.empty(0, np.int32)
    selected_rows = default if design_rows is None else np.asarray(design_rows)
    if (
        selected_rows.ndim != 1
        or (len(selected_rows) and not np.issubdtype(selected_rows.dtype, np.integer))
        or np.any((selected_rows < 0) | (selected_rows >= n))
        or len(np.unique(selected_rows)) != len(selected_rows)
        or np.any(f["token_type"][selected_rows.astype(np.int32)] != 0)
    ):
        raise ValueError("design_rows must select distinct real protein tokens")
    result["design_rows"] = selected_rows.astype(np.int32)
    return result


def features_for_molecular_binder(
    atoms: AtomArray,
    length: int,
    contacts: frozenset[tuple[str, int]],
    *,
    rng: np.random.Generator,
    pad_to: int | None,
) -> dict[str, np.ndarray]:
    from mufold.models.rfd4.bonds import add_protein_bonds
    from mufold.models.rfd4.data import _empty, prepare_features

    selected = set(zip(atoms.chain_id.tolist(), atoms.res_id.tolist(), strict=True))
    if not contacts <= selected:
        raise ValueError("interface references residues absent from the selected target")
    types = np.array([molecule_type(str(r)) for r in atoms.res_name])
    groups = np.where((types != 1) | np.isin(atoms.atom_name, ("N", "CA", "C", "O")), 1, -1)
    target = features_from_structure(atoms, coordinate_groups=groups, rng=rng)
    generated = _empty(length)
    add_protein_bonds(generated, [])
    count = len(target["padding_mask"])
    f = _empty(length + count)
    for name in f:
        if (
            f[name].shape == (length + count, length + count)
            and target[name].shape == (count, count)
            and name
            in (
                "bond_mask",
                "bond_order",
                "is_aromatic",
                "na_ss_pair",
                "na_ss_pair_mask",
                "token_bond_path_length",
                "canonical_polymer_ordering",
            )
        ):
            f[name][:length, :length] = generated[name]
            f[name][length:, length:] = target[name]
        else:
            f[name][:length] = generated[name]
            f[name][length:] = target[name]
    for name in ("chain_iid", C_IDXGRP, "molecule_iid", "molecule_entity_id"):
        f[name][length:] += 1
    f["source_residue_iid"][length:] += length
    # Binder layouts use A, B, ... consistently, including protein-only inputs.
    f["source_chain_id"][:] = 0
    f["source_bonds"] = target["source_bonds"].copy()
    f["source_bonds"][:, :2] += length * 37
    # Chirality frames and owners refer to token rows in the combined layout.
    frames = f["chiral_frame_atoms"][length:]
    frames[frames >= 0] += length
    owners = f["chiral_slot_owner"][length:]
    owners[owners >= 0] += length * 6
    original_chains = decode_names(target["source_chain_id"])
    for row in range(count):
        if (str(original_chains[row]), int(target["residue_index"][row])) in contacts:
            f[C_HOT][length + row] = target["atom37_mask"][row]
    f["coords"] = np.zeros_like(f["coords"])
    f["coords"][length:] = target["reference_coordinates"]
    f["reference_coordinates"] = f["coords"].copy()
    resolved = f["atom37_mask"]
    origin = f["coords"][resolved].sum(0) / (int(resolved.sum()) + length)
    f["coords"][resolved] -= origin
    result = prepare_features(f, pad_to=pad_to)
    result["design_rows"] = np.arange(length, dtype=np.int32)
    return result
