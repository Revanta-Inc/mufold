import numpy as np
from biotite.structure import AtomArray


def atoms():
    array = AtomArray(24)
    array.coord = np.random.default_rng(37).normal(size=(24, 3)).astype(np.float32) * 5
    array.chain_id = np.repeat(["A", "A", "A", "B", "B", "B"], 4)
    array.res_id = np.repeat([10, 10, 12, 5, 6, 7], 4)
    array.ins_code = np.repeat(["", "A", "", "", "", ""], 4)
    array.res_name = np.repeat(["HIS", "ASP", "GLU", "ALA", "HIS", "GLY"], 4)
    array.atom_name = np.tile(["N", "CA", "C", "O"], 6)
    array.element = np.tile(["N", "C", "C", "O"], 6)
    array.set_annotation("occupancy", np.ones(24, np.float32))
    array.occupancy[7] = 0
    array.occupancy[15] = 0.3
    array.set_annotation("atomize", np.zeros(24, bool))
    array.set_annotation("chain_iid", array.chain_id)
    array.set_annotation("within_chain_res_idx", np.repeat([0, 1, 2, 0, 1, 2], 4))
    array.set_annotation("protonation_label", np.repeat(["HIS-S", "ASP-D", "GLU-P", "ALA", "HIS-P", "GLY"], 4))
    return array
