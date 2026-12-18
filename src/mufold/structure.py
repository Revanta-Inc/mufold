import numpy as np

from mufold.atom_array import (
    AtomArray,
    BondList,
    BondType,
    filter_amino_acids,
    get_chain_starts,
    get_residue_starts,
)

__all__ = ["add_terminal_oxygens", "strip_terminal_oxygens"]


def _protein_atoms(atoms: AtomArray) -> np.ndarray:
    """Protein entity atoms, or non-hetero CCD amino acids without entity annotations."""
    if "mol_type" in atoms.get_annotation_categories():
        return atoms.get_annotation("mol_type") == "protein"
    return filter_amino_acids(atoms) & ~atoms.hetero


def strip_terminal_oxygens(atoms: AtomArray) -> AtomArray:
    """Remove protein OXT atoms for model inputs, returning an independent copy."""
    terminal = atoms.atom_name == "OXT"
    if not terminal.any():
        return atoms.copy()
    return atoms[~(terminal & _protein_atoms(atoms))].copy()


def add_terminal_oxygens(atoms: AtomArray) -> AtomArray:
    """Adds OXT at free protein C termini by reflecting O about the C–CA axis. Returns a copy and preserves existing
    atom coordinates.
    """
    if len(atoms) == 0:
        return atoms.copy()

    categories = atoms.get_annotation_categories()
    protein = _protein_atoms(atoms)
    bonds = atoms.bonds.as_array() if atoms.bonds is not None else np.empty((0, 3), dtype=np.int64)
    pairs = bonds[:, :2]
    chain_categories = ("label_asym_id",) if "label_asym_id" in categories else ()
    chains = get_chain_starts(atoms, add_exclusive_stop=True, extra_categories=chain_categories)
    residues = get_residue_starts(atoms, extra_categories=("res_name", *chain_categories))

    ends, carbons, oxygens, coordinates = [], [], [], []
    for chain_stop in chains[1:]:
        start = residues[np.searchsorted(residues, chain_stop) - 1]
        names = atoms.atom_name[start:chain_stop]
        if not protein[start:chain_stop].all() or "OXT" in names:
            continue
        found = [np.flatnonzero(names == name) + start for name in ("N", "CA", "C", "O")]
        if any(len(indices) != 1 for indices in found):
            continue
        _, ca, c, o = (int(indices[0]) for indices in found)
        blocked = False
        for center, allowed in ((c, (ca, o)), (o, (c,))):
            neighbors = np.concatenate((pairs[pairs[:, 0] == center, 1], pairs[pairs[:, 1] == center, 0]))
            if not np.isin(neighbors, allowed).all():
                blocked = True
                break
        if blocked:
            continue

        carbon, alpha, oxygen = atoms.coord[[c, ca, o]].astype(np.float64)
        if not np.isfinite([carbon, alpha, oxygen]).all():
            continue
        axis = alpha - carbon
        length = np.linalg.norm(axis)
        if length < 1e-6:
            continue
        axis /= length
        offset = oxygen - carbon
        perpendicular = offset - np.dot(offset, axis) * axis
        if np.linalg.norm(perpendicular) < 1e-6:
            continue
        ends.append(int(chain_stop))
        carbons.append(c)
        oxygens.append(o)
        coordinates.append(oxygen - 2 * perpendicular)

    if not ends:
        return atoms.copy()

    original = np.arange(len(atoms))
    old_positions = original + np.searchsorted(ends, original, side="right")
    new_positions = np.asarray(ends) + np.arange(len(ends))
    source = np.empty(len(atoms) + len(ends), dtype=np.int64)
    source[old_positions], source[new_positions] = original, oxygens
    completed = AtomArray(len(source))
    for category in categories:
        values = atoms.get_annotation(category)[source].copy()
        if category == "atom_name":
            values = values.astype(np.result_type(values.dtype, "U3"))
            values[new_positions] = "OXT"
        elif category == "element":
            values[new_positions] = "O"
        elif category == "b_factor":
            values[new_positions] = 0
        elif category == "atom_id":
            values[new_positions] = np.arange(len(ends)) + np.max(atoms.get_annotation(category)) + 1
        completed.set_annotation(category, values)
    completed.coord = atoms.coord[source].copy()
    completed.coord[new_positions] = coordinates
    completed.box = None if atoms.box is None else atoms.box.copy()
    remapped = bonds.copy()
    remapped[:, :2] = old_positions[pairs]
    added = np.column_stack((old_positions[carbons], new_positions, np.full(len(ends), BondType.SINGLE)))
    completed.bonds = BondList(len(completed), np.concatenate((remapped, added)))
    return completed
