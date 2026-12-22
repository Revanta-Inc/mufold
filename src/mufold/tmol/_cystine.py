"""Tmol's disulfide-bonded ``CYD`` templates, derived from the ``CYS`` templates of each table."""

from collections.abc import Callable
from typing import Any

Record = dict[str, Any]

# tmol/database/default/scoring/elec.yaml
_CHARGES = {"CB": -0.13506, "SG": -0.10804}


def add_cystines(
    residues: dict[str, Record], protein: dict[str, Record], derive: Callable[[Record, Record, int], Record]
) -> None:
    """Add ``derive(record, protein_record, hg)`` as ``CYD`` for every ``CYS`` template, ``hg`` being its HG index."""
    for name in [name for name in residues if name.split(":")[0] == "CYS"]:
        hg = protein[name]["atom_names"].index("HG")
        residues[name.replace("CYS", "CYD")] = derive(residues[name], protein[name], hg)


def _drop(values: list[Any], index: int) -> list[Any]:
    return values[:index] + values[index + 1 :]


def _shift(indices: list[int], removed: int) -> list[int]:
    return [i - (i > removed) for i in indices]


def _shift_uaids(torsions: list[list[list[int]]], hg: int) -> list[list[list[int]]]:
    return [[[*_shift(uaid[:1], hg), *uaid[1:]] for uaid in torsion] for torsion in torsions]


def nonbonded_record(record: Record, _: Record, hg: int) -> Record:
    names = _drop(record["atom_names"], hg)
    return {
        "name3": record["name3"],
        "atom_names": names,
        "atom_types": _drop(record["atom_types"], hg),
        "charges": [_CHARGES.get(n, q) for n, q in zip(names, _drop(record["charges"], hg), strict=True)],
        "elec_representatives": _shift(_drop(record["elec_representatives"], hg), hg),
        "bonds": [_shift(bond, hg) for bond in record["bonds"] if hg not in bond],
        "connections": {
            **{port: i - (i > hg) for port, i in record["connections"].items()},
            "dslf": names.index("SG"),
        },
    }


def hbond_record(record: Record, _: Record, hg: int) -> Record:
    return {
        "donors": [[*_shift(row[:2], hg), *row[2:]] for row in record["donors"]],
        "acceptors": [[*_shift(row[:3], hg), *row[3:]] for row in record["acceptors"]],
    }


def cartbonded_record(record: Record, _: Record, hg: int) -> Record:
    return {
        "intra": [[*_shift(row[:4], hg), row[4]] for row in record["intra"] if hg not in row[:4]],
        **{key: _drop(record[key], hg) for key in ("unique", "wildcard", "cross", "rosetta")},
        "connections": {
            port: [_shift(path, hg) for path in paths if hg not in path]
            for port, paths in record["connections"].items()
        },
    }


def statistical_record(record: Record, _: Record, hg: int) -> Record:
    backbone, dunbrack = record["backbone"], record["dunbrack"]
    return {
        # Upstream's rama and omega lookups have no CYD row, so it scores neither term.
        "backbone": {
            **backbone,
            "rama": [-1, -1],
            "omega": [-1, -1],
            "torsions": _shift_uaids(backbone["torsions"], hg),
        },
        "dunbrack": {**dunbrack, "dih_uaids": _shift_uaids(dunbrack["dih_uaids"][:3], hg)},
        "ref": record["ref"],
    }


def completion_record(record: Record, protein: Record, hg: int) -> Record:
    return {
        **{key: _drop(record[key], hg) for key in ("elements", "is_leaf", "geometry", "backup_geometry")},
        **{key: _shift_uaids(_drop(record[key], hg), hg) for key in ("ancestors", "backup_ancestors")},
        "connections": record["connections"],
        "downstream": [_shift(_drop(row, hg), hg) for row in record["downstream"]],
        "bond_types": [
            kind for kind, bond in zip(record["bond_types"], protein["bonds"], strict=True) if hg not in bond
        ],
    }


def packing_record(record: Record, _: Record, hg: int) -> Record:
    kinematics, sampling = record["kinematics"], record["sampling"]
    node = kinematics["kinforest_idx"][hg]
    return {
        "kinematics": {
            "id": _shift(_drop(kinematics["id"], node), hg),
            "dofs_ideal": _drop(kinematics["dofs_ideal"], node),
            "kinforest_idx": _shift(_drop(kinematics["kinforest_idx"], hg), node),
            **{key: _shift(_drop(kinematics[key], node), node) for key in ("parent", "frame_x", "frame_y", "frame_z")},
        },
        "copied_atoms": _shift(record["copied_atoms"], hg),
        "chis": [{**chi, "atoms": _shift(chi["atoms"], hg)} for chi in record["chis"][:1]],
        "sampling": {
            **sampling,
            "bbdihe_uaids": _shift_uaids(sampling["bbdihe_uaids"], hg),
            **{
                key: sampling[key][:1]
                for key in ("chi_defining_atom", "non_dunbrack_sample_counts", "non_dunbrack_samples")
            },
        },
    }
