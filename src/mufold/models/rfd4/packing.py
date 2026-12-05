from dataclasses import dataclass, replace
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
from biotite.structure import AtomArray, BondList, concatenate, connect_via_residue_names, get_residue_starts
from jaxtyping import PRNGKeyArray
from rdkit import Chem
from tensorferry import Pending

from mufold.models.rfd4.config import SamplerConfig
from mufold.models.rfd4.constants import ATOM_NAMES, RESIDUE_INDEX, RESIDUES
from mufold.models.rfd4.generate import generate, to_atom_array
from mufold.models.rfd4.model import RFD4
from mufold.models.rfd4.molecules import features_from_structure, residue_chemistry
from mufold.models.rfd4.packing_geometry import GeometryFinding, atom_label, packing_geometry_findings, residue_label
from mufold.nn.precision import Precision

__all__ = ["GeometryFinding", "PackingError", "PackingResult", "pack_side_chains"]
_BACKBONE = ("N", "CA", "C", "O")


@dataclass(frozen=True)
class PackingResult:
    """A packed structure, displacement of the decoded N/CA/C/O in angstroms, and its geometry findings."""

    atoms: AtomArray
    backbone_rmsd: float
    backbone_max_displacement: float
    findings: tuple[GeometryFinding, ...] = ()


class PackingError(ValueError):
    """Raised after every sample ran if any could not be assembled."""

    def __init__(self, samples: list[PackingResult | ValueError]) -> None:
        failed = [i for i, sample in enumerate(samples) if isinstance(sample, ValueError)]
        super().__init__(
            f"{len(failed)} of {len(samples)} samples could not be assembled; sample {failed[0]}: {samples[failed[0]]}"
        )
        self.samples = samples


def _keys(atoms: AtomArray) -> list[tuple]:
    keys = list(
        zip(
            atoms.chain_id.tolist(),
            atoms.res_id.tolist(),
            atoms.ins_code.tolist(),
            atoms.res_name.tolist(),
            atoms.atom_name.tolist(),
            strict=True,
        )
    )
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate atom identities: select one alternate location and unique residue identifiers")
    return keys


def _assemble(atoms: AtomArray, decoded: AtomArray, selected: np.ndarray, mode: str) -> PackingResult:
    original_keys = _keys(atoms)
    decoded_keys = _keys(decoded)
    out_index = {key: i for i, key in enumerate(decoded_keys)}
    source_index = {key: i for i, key in enumerate(original_keys)}
    starts = get_residue_starts(atoms, add_exclusive_stop=True)
    periodic = Chem.GetPeriodicTable()
    # Bonds are rebuilt below; without them, atoms absent from the input can copy annotations by repeated index.
    unbonded = atoms.copy()
    unbonded.bonds = None
    pieces = []
    movements = []
    changed = []
    for start, stop in pairwise(starts):
        if not selected[start]:
            pieces.append(unbonded[start:stop])
            changed.extend([False] * (stop - start))
            continue
        name = str(atoms.res_name[start])
        expected = [str(n) for n in ATOM_NAMES[RESIDUE_INDEX[name]] if n and n != "OXT"]
        prefix = original_keys[start][:4]
        missing = [n for n in expected if (*prefix, n) not in out_index]
        if missing:
            raise ValueError(f"decoded residue {prefix} lacks expected heavy atoms: {missing}")
        chemistry = residue_chemistry(name)
        for atom_name in expected:
            decoded_i = out_index[(*prefix, atom_name)]
            expected_z = chemistry.get(atom_name, (0, 0))[0]
            if not expected_z or periodic.GetAtomicNumber(str(decoded.element[decoded_i]).title()) != expected_z:
                raise ValueError(f"incorrect element for decoded atom {(*prefix, atom_name)}")
        original_names = {str(n) for n in atoms.atom_name[start:stop]}
        extra = original_names - set(expected) - {"OXT"}
        if extra:
            raise ValueError(f"unsupported atoms in repacked residue {prefix}: {sorted(extra)}")
        names = expected + (["OXT"] if "OXT" in original_names else [])
        # Copy all input annotations, including author identifiers, to new atoms.
        source = np.array([source_index.get((*prefix, n), start) for n in names])
        part = unbonded[source]
        part.atom_name = np.asarray(names)
        for j, atom_name in enumerate(names):
            if atom_name == "OXT":
                continue
            decoded_i = out_index[(*prefix, atom_name)]
            if atom_name in _BACKBONE:
                old_i = source_index[(*prefix, atom_name)]
                movements.append(float(np.linalg.norm(decoded.coord[decoded_i] - atoms.coord[old_i])))
                if mode == "exact":
                    continue
            part.coord[j] = decoded.coord[decoded_i]
            part.element[j] = decoded.element[decoded_i]
            if "charge" in part.get_annotation_categories() and "charge" in decoded.get_annotation_categories():
                part.charge[j] = decoded.charge[decoded_i]
        pieces.append(part)
        changed.extend(
            [(n not in _BACKBONE and n != "OXT") or (mode == "conditioned" and n in _BACKBONE) for n in names]
        )
    output = concatenate(pieces)
    output_keys = _keys(output)
    lookup = {key: i for i, key in enumerate(output_keys)}
    inferred = connect_via_residue_names(output)
    edges = []
    assert atoms.bonds is not None
    for a, b, kind in atoms.bonds.as_array():
        if original_keys[a] not in lookup or original_keys[b] not in lookup:
            raise ValueError("input bond endpoint missing from packed output")
        edges.append((lookup[original_keys[a]], lookup[original_keys[b]], int(kind)))
    output.bonds = inferred.merge(BondList(len(output), np.asarray(edges, dtype=np.int32).reshape(-1, 3)))
    findings = packing_geometry_findings(output, np.asarray(changed, dtype=bool))
    displacement = np.asarray(movements)
    return PackingResult(output, float(np.sqrt(np.mean(displacement**2))), float(displacement.max()), tuple(findings))


def pack_side_chains(
    model: RFD4 | Pending[RFD4],
    atoms: AtomArray,
    *,
    repack_mask: np.ndarray,
    key: PRNGKeyArray,
    num_samples: int = 1,
    backbone_mode: str = "exact",
    cfg: SamplerConfig | None = None,
    pad_to: int | None = None,
    precision: Precision | None = None,
    staged: bool = True,
) -> list[PackingResult]:
    """Repacking masks index input atoms and must be uniform within each residue. Supply all covalent bonds, including
    disulfides.
    """
    if not isinstance(atoms, AtomArray) or not len(atoms):
        raise ValueError("atoms must be a nonempty AtomArray")
    if atoms.bonds is None:
        raise ValueError("atoms must carry a BondList with every covalent bond, including disulfides")
    selected = np.asarray(repack_mask)
    if selected.shape != (len(atoms),) or selected.dtype != np.bool_ or not selected.any():
        raise ValueError("repack_mask must select atoms using one boolean per atom")
    if backbone_mode not in ("exact", "conditioned"):
        raise ValueError("backbone_mode must be 'exact' or 'conditioned'")
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
        raise ValueError("num_samples must be a positive integer")
    _keys(atoms)
    residue_starts = get_residue_starts(atoms, add_exclusive_stop=True)
    residue_ids = [
        (str(atoms.chain_id[i]), int(atoms.res_id[i]), str(atoms.ins_code[i]), str(atoms.res_name[i]))
        for i in residue_starts[:-1]
    ]
    if len(set(residue_ids)) != len(residue_ids):
        raise ValueError("residue identities must be unique within each chain")
    for start, stop in pairwise(residue_starts):
        if np.any(selected[start:stop] != selected[start]):
            raise ValueError("repack_mask must be uniform within each residue")
        if selected[start]:
            residue = residue_label(atoms, int(start))
            if atoms.res_name[start] not in RESIDUES[1:21]:
                raise ValueError(f"repacking supports standard amino acids only, not {residue}")
            if not set(_BACKBONE) <= set(atoms.atom_name[start:stop]):
                raise ValueError(f"repacked residue {residue} requires N, CA, C and O")
            if np.any(np.isin(np.char.upper(atoms.element[start:stop]), ("H", "D", "T"))):
                raise ValueError(f"remove hydrogens from repacked residue {residue} before packing")
    for a, b, _ in atoms.bonds.as_array():
        # Fixed external attachments to a resampled side chain cannot be maintained.
        if selected[a] != selected[b]:
            i, j = (a, b) if selected[a] else (b, a)
            if atoms.atom_name[i] not in (*_BACKBONE, "OXT"):
                raise ValueError(
                    f"cannot repack a side chain covalently attached to fixed context: "
                    f"{atom_label(atoms, i)}-{atom_label(atoms, j)}"
                )
    groups = np.where(~selected | np.isin(atoms.atom_name, _BACKBONE), 0, -1).astype(np.int32)
    seed = int(np.asarray(jax.random.bits(key, (), dtype=jnp.uint32)))
    features = features_from_structure(
        atoms,
        sequence_mask=True,
        coordinate_groups=groups,
        context_mask=~selected,
        pad_to=pad_to,
        rng=np.random.default_rng(seed),
    )
    valid = features["atom37_mask"]
    translation = (features["reference_coordinates"][valid] - features["coords"][valid]).mean(axis=0)
    config = replace(SamplerConfig() if cfg is None else cfg, inverse_folding=True)
    samples: list[PackingResult | ValueError] = []
    for sample_key in jax.random.split(key, num_samples):
        sample = generate(model, features, key=sample_key, cfg=config, precision=precision, staged=staged)
        decoded = to_atom_array(sample)
        decoded.coord += translation
        try:
            samples.append(_assemble(atoms, decoded, selected, backbone_mode))
        except ValueError as error:
            samples.append(error)
    results = [sample for sample in samples if isinstance(sample, PackingResult)]
    if len(results) < len(samples):
        raise PackingError(samples)
    return results
