import itertools
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from biotite import structure as struc
from biotite.structure.io import pdb as pdb_io
from biotite.structure.io import pdbx

from mufold.models.alphafold2.common import residue_constants
from mufold.templates import query_positions, template_chain

__all__ = [
    "TemplateError",
    "alignment_residue_map",
    "chain_residues",
    "empty_template_features",
    "stack_templates",
    "template_features",
]

type FeatureDict = dict[str, np.ndarray]

MAX_CA_CA_DISTANCE = 150.0
_THREE_TO_ONE = {**residue_constants.restype_3to1, "MSE": "M"}


class TemplateError(ValueError):
    pass


def _read(structure: struc.AtomArray | Path | str) -> struc.AtomArray:
    if isinstance(structure, struc.AtomArray):
        return structure
    path = Path(structure)
    if path.suffix.lower() in (".cif", ".mmcif", ".bcif"):
        return pdbx.get_structure(pdbx.CIFFile.read(path), model=1)
    return pdb_io.PDBFile.read(path).get_structure(model=1)


def chain_residues(
    structure: struc.AtomArray | Path | str, chain_id: str
) -> tuple[np.ndarray, str, np.ndarray, np.ndarray]:
    """One chain's resolved residues: numbers, one-letter sequence, atom37 positions and mask."""
    atoms = template_chain(_read(structure), chain_id)
    starts = struc.get_residue_starts(atoms)
    n = len(starts)
    positions = np.zeros((n, residue_constants.atom_type_num, 3), np.float32)
    mask = np.zeros((n, residue_constants.atom_type_num), np.float32)
    sequence = []
    bounds = [*starts, atoms.array_length()]
    order = residue_constants.atom_order
    for i, (start, stop) in enumerate(itertools.pairwise(bounds)):
        residue = atoms[start:stop]
        res_name = str(residue.res_name[0])
        sequence.append(_THREE_TO_ONE.get(res_name, "X"))
        for name, coord in zip(residue.atom_name, residue.coord, strict=True):
            if name in order:
                positions[i, order[name]] = coord
                mask[i, order[name]] = 1.0
            elif name.upper() == "SE" and res_name == "MSE":
                positions[i, order["SD"]] = coord
                mask[i, order["SD"]] = 1.0
        cd, nh1, nh2 = order["CD"], order["NH1"], order["NH2"]
        if (
            res_name == "ARG"
            and mask[i, [cd, nh1, nh2]].all()
            and np.linalg.norm(positions[i, nh1] - positions[i, cd])
            > np.linalg.norm(positions[i, nh2] - positions[i, cd])
        ):
            positions[i, [nh1, nh2]] = positions[i, [nh2, nh1]]
    numbers = atoms.res_id[starts].astype(np.int64)
    _check_residue_distances(numbers, positions, mask)
    return numbers, "".join(sequence), positions, mask


def _check_residue_distances(numbers: np.ndarray, positions: np.ndarray, mask: np.ndarray) -> None:
    ca = residue_constants.atom_order["CA"]
    observed = np.flatnonzero(mask[:, ca])
    if len(observed) < 2:
        return
    gaps = np.linalg.norm(np.diff(positions[observed, ca], axis=0), axis=-1)
    if (gaps > MAX_CA_CA_DISTANCE).any():
        i = int(np.argmax(gaps > MAX_CA_CA_DISTANCE))
        raise TemplateError(
            f"C-alpha distance {gaps[i]:.1f} A between residues {numbers[observed[i]]} and "
            f"{numbers[observed[i + 1]]} exceeds {MAX_CA_CA_DISTANCE} A"
        )


def alignment_residue_map(
    query_sequence: str, structure: struc.AtomArray | Path | str, chain_id: str
) -> dict[int, int]:
    numbers, template_sequence, _, _ = chain_residues(structure, chain_id)
    if query_sequence == template_sequence:
        return {int(t): q for q, t in enumerate(numbers)}
    from biotite.sequence import ProteinSequence
    from biotite.sequence.align import SubstitutionMatrix, align_optimal

    def seq(s: str) -> ProteinSequence:
        return ProteinSequence(s.replace("U", "C").replace("O", "K"))

    matrix = SubstitutionMatrix.std_protein_matrix()
    alignment = align_optimal(
        seq(query_sequence), seq(template_sequence), matrix, gap_penalty=(-10, -1), terminal_penalty=False
    )[0]
    return {int(numbers[t]): int(q) for q, t in alignment.trace if q >= 0 and t >= 0}


def template_features(
    query_sequence: str,
    structure: struc.AtomArray | Path | str,
    chain_id: str,
    *,
    residue_map: Mapping[int, int] | None = None,
    name: str = "template",
    sum_probs: float = 1.0,
) -> FeatureDict:
    """Features for one template chain, with a leading template axis of 1."""
    numbers, template_sequence, positions, mask = chain_residues(structure, chain_id)
    n = len(query_sequence)
    placed = query_positions(numbers, n, residue_map=residue_map)
    out_positions = np.zeros((n, residue_constants.atom_type_num, 3), np.float32)
    out_mask = np.zeros((n, residue_constants.atom_type_num), np.float32)
    out_sequence = ["-"] * n
    for t in np.flatnonzero(placed >= 0):
        q = placed[t]
        out_positions[q] = positions[t]
        out_mask[q] = mask[t]
        out_sequence[q] = template_sequence[t]
    if out_mask.sum() < 5:
        raise TemplateError(f"template {name!r} has fewer than 5 aligned atoms")
    sequence = "".join(out_sequence)
    aatype = residue_constants.sequence_to_onehot(sequence, residue_constants.HHBLITS_AA_TO_ID)
    return {
        "template_aatype": aatype[None].astype(np.float32),
        "template_all_atom_masks": out_mask[None],
        "template_all_atom_positions": out_positions[None],
        "template_domain_names": np.array([name.encode()], dtype=object),
        "template_sequence": np.array([sequence.encode()], dtype=object),
        "template_sum_probs": np.array([[sum_probs]], np.float32),
    }


def empty_template_features(num_res: int) -> FeatureDict:
    return {
        "template_aatype": np.zeros((0, num_res, 22), np.float32),
        "template_all_atom_masks": np.zeros((0, num_res, residue_constants.atom_type_num), np.float32),
        "template_all_atom_positions": np.zeros((0, num_res, residue_constants.atom_type_num, 3), np.float32),
        "template_domain_names": np.array([], dtype=object),
        "template_sequence": np.array([], dtype=object),
        "template_sum_probs": np.zeros((0, 1), np.float32),
    }


def stack_templates(templates: Sequence[FeatureDict], num_res: int) -> FeatureDict:
    """Concatenate single-template feature dicts along the template axis."""
    if not templates:
        return empty_template_features(num_res)
    return {k: np.concatenate([t[k] for t in templates], axis=0) for k in templates[0]}
