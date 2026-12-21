import itertools
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from mufold import atom_array as struc
from mufold.cif import read_bcif, read_cif
from mufold.models.alphafold2.common import residue_constants
from mufold.pdb import read_pdb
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
    suffix = path.suffix.lower()
    if suffix == ".bcif":
        atoms = read_bcif(path, model=1)
    elif suffix in (".cif", ".mmcif"):
        atoms = read_cif(path, model=1)
    else:
        atoms = read_pdb(path, model=1)
    assert isinstance(atoms, struc.AtomArray)
    return atoms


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
    bounds = [*starts, len(atoms)]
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


_BLOSUM62_ALPHABET = "ACDEFGHIKLMNPQRSTVWYBZJX*"
_BLOSUM62_INDEX = {c: i for i, c in enumerate(_BLOSUM62_ALPHABET)}
_BLOSUM62 = np.array(
    [
        [4, 0, -2, -1, -2, 0, -2, -1, -1, -1, -1, -2, -1, -1, -1, 1, 0, 0, -3, -2, -2, -1, -1, 0, -4],
        [0, 9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2, -3, -3, -1, -2, -4],
        [-2, -3, 6, 2, -3, -1, -1, -3, -1, -4, -3, 1, -1, 0, -2, 0, -1, -3, -4, -3, 4, 1, -3, -1, -4],
        [-1, -4, 2, 5, -3, -2, 0, -3, 1, -3, -2, 0, -1, 2, 0, 0, -1, -2, -3, -2, 1, 4, -3, -1, -4],
        [-2, -2, -3, -3, 6, -3, -1, 0, -3, 0, 0, -3, -4, -3, -3, -2, -2, -1, 1, 3, -3, -3, 0, -1, -4],
        [0, -3, -1, -2, -3, 6, -2, -4, -2, -4, -3, 0, -2, -2, -2, 0, -2, -3, -2, -3, -1, -2, -4, -1, -4],
        [-2, -3, -1, 0, -1, -2, 8, -3, -1, -3, -2, 1, -2, 0, 0, -1, -2, -3, -2, 2, 0, 0, -3, -1, -4],
        [-1, -1, -3, -3, 0, -4, -3, 4, -3, 2, 1, -3, -3, -3, -3, -2, -1, 3, -3, -1, -3, -3, 3, -1, -4],
        [-1, -3, -1, 1, -3, -2, -1, -3, 5, -2, -1, 0, -1, 1, 2, 0, -1, -2, -3, -2, 0, 1, -2, -1, -4],
        [-1, -1, -4, -3, 0, -4, -3, 2, -2, 4, 2, -3, -3, -2, -2, -2, -1, 1, -2, -1, -4, -3, 3, -1, -4],
        [-1, -1, -3, -2, 0, -3, -2, 1, -1, 2, 5, -2, -2, 0, -1, -1, -1, 1, -1, -1, -3, -1, 2, -1, -4],
        [-2, -3, 1, 0, -3, 0, 1, -3, 0, -3, -2, 6, -2, 0, 0, 1, 0, -3, -4, -2, 3, 0, -3, -1, -4],
        [-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2, 7, -1, -2, -1, -1, -2, -4, -3, -2, -1, -3, -2, -4],
        [-1, -3, 0, 2, -3, -2, 0, -3, 1, -2, 0, 0, -1, 5, 1, 0, -1, -2, -2, -1, 0, 3, -2, -1, -4],
        [-1, -3, -2, 0, -3, -2, 0, -3, 2, -2, -1, 0, -2, 1, 5, -1, -1, -3, -3, -2, -1, 0, -2, -1, -4],
        [1, -1, 0, 0, -2, 0, -1, -2, 0, -2, -1, 1, -1, 0, -1, 4, 1, -2, -3, -2, 0, 0, -2, 0, -4],
        [0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1, 0, -1, -1, -1, 1, 5, 0, -2, -2, -1, -1, -1, 0, -4],
        [0, -1, -3, -2, -1, -3, -3, 3, -2, 1, 1, -3, -2, -2, -3, -2, 0, 4, -3, -1, -3, -2, 2, -1, -4],
        [-3, -2, -4, -3, 1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11, 2, -4, -3, -2, -2, -4],
        [-2, -2, -3, -2, 3, -3, 2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1, 2, 7, -3, -2, -1, -1, -4],
        [-2, -3, 4, 1, -3, -1, 0, -3, 0, -4, -3, 3, -2, 0, -1, 0, -1, -3, -4, -3, 4, 1, -3, -1, -4],
        [-1, -3, 1, 4, -3, -2, 0, -3, 1, -3, -1, 0, -1, 3, 0, 0, -1, -2, -3, -2, 1, 4, -3, -1, -4],
        [-1, -1, -3, -3, 0, -4, -3, 3, -2, 3, 2, -3, -3, -2, -2, -2, -1, 2, -2, -1, -3, -3, 3, -1, -4],
        [0, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -2, -1, -1, 0, 0, -1, -2, -1, -1, -1, -1, -1, -4],
        [-4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, 1],
    ],
    dtype=np.int32,
)


def _align_semiglobal(query: str, template: str, gap_open: int = -10, gap_extend: int = -1) -> list[tuple[int, int]]:
    """Gotoh affine-gap semi-global alignment (free terminal gaps), returning matched ``(q, t)`` index pairs."""
    q_idx = np.array(
        [_BLOSUM62_INDEX.get(c, _BLOSUM62_INDEX["X"]) for c in query.upper().replace("U", "C").replace("O", "K")]
    )
    t_idx = np.array(
        [_BLOSUM62_INDEX.get(c, _BLOSUM62_INDEX["X"]) for c in template.upper().replace("U", "C").replace("O", "K")]
    )
    n, m = len(q_idx), len(t_idx)
    if n == 0 or m == 0:
        return []
    neg_inf = -(1 << 29)
    # States 0=M, 1=Ix (gap in template), 2=Iy (gap in query).
    scores = np.full((3, n + 1, m + 1), neg_inf, dtype=np.int32)
    trace = np.zeros((3, n + 1, m + 1), dtype=np.int8)
    scores[0, 0, :] = 0
    scores[0, :, 0] = 0
    sub = _BLOSUM62[np.ix_(q_idx, t_idx)]

    for i in range(1, n + 1):
        # Vectorized Ix and M across the entire row i.
        ix_cand = np.stack(
            (scores[0, i - 1, 1:] + gap_open, scores[1, i - 1, 1:] + gap_extend, scores[2, i - 1, 1:] + gap_open)
        )
        trace[1, i, 1:] = np.argmax(ix_cand, axis=0)
        scores[1, i, 1:] = ix_cand[trace[1, i, 1:], np.arange(m)]

        m_cand = scores[:, i - 1, :-1]
        trace[0, i, 1:] = np.argmax(m_cand, axis=0)
        scores[0, i, 1:] = m_cand[trace[0, i, 1:], np.arange(m)] + sub[i - 1]

        # Iy depends on j-1 within row i.
        s0, s1, s2, t2 = scores[0, i], scores[1, i], scores[2, i], trace[2, i]
        for j in range(1, m + 1):
            c0, c1, c2 = int(s0[j - 1]) + gap_open, int(s1[j - 1]) + gap_open, int(s2[j - 1]) + gap_extend
            if c0 >= c2 and c0 >= c1:
                s2[j], t2[j] = c0, 0
            elif c2 >= c1:
                s2[j], t2[j] = c2, 2
            else:
                s2[j], t2[j] = c1, 1

    # Free trailing gaps: include score-0 empty alignment at (0, 0).
    row_best = int(scores[:, n, 1:].max())
    col_best = int(scores[:, 1:, m].max())
    if max(row_best, col_best) <= 0:
        return []
    if row_best >= col_best:
        st, j = divmod(int(np.argmax(scores[:, n, 1:])), m)
        i, j, state = n, j + 1, st
    else:
        st, i = divmod(int(np.argmax(scores[:, 1:, m])), n)
        i, j, state = i + 1, m, st

    pairs: list[tuple[int, int]] = []
    while i > 0 and j > 0:
        prev = int(trace[state, i, j])
        if state == 0:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif state == 1:
            i -= 1
        else:
            j -= 1
        state = prev
    pairs.reverse()
    return pairs


def alignment_residue_map(
    query_sequence: str, structure: struc.AtomArray | Path | str, chain_id: str
) -> dict[int, int]:
    numbers, template_sequence, _, _ = chain_residues(structure, chain_id)
    if query_sequence == template_sequence:
        return {int(t): q + 1 for q, t in enumerate(numbers)}
    return {int(numbers[t]): q + 1 for q, t in _align_semiglobal(query_sequence, template_sequence)}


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
