from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from biotite.structure import AtomArray

from mufold.models.protenix2.data.constants import (
    ATOM37_ORDER,
    DENSE_ATOM_TO_ATOM37,
    GAP,
    MSA_PROTEIN_TO_ID,
    PROTEIN_ONE_TO_CCD,
    RESTYPE_BACKBONE_INDEX,
    RESTYPE_PSEUDOBETA_INDEX,
    UNKNOWN_PROTEIN,
)
from mufold.templates import Template, place_residues

__all__ = [
    "DISTOGRAM_BINS",
    "MAX_TEMPLATES",
    "ChainTemplates",
    "EncodedTemplate",
    "assemble_templates",
    "encode_template",
    "template_pair_features",
]

MAX_TEMPLATES = 4
DISTOGRAM_BINS = 39
_DISTOGRAM_RANGE = (3.25, 50.75)
_ATOM37 = 37
_DENSE_ATOMS = 24
_MIN_TEMPLATE_LENGTH = 4  # chains of at most this many tokens take no templates
_EPSILON = 1e-6
_TEMPLATE_RESTYPE: dict[str, int] = {
    **{three: MSA_PROTEIN_TO_ID[one] for one, three in PROTEIN_ONE_TO_CCD.items()},
    "MSE": MSA_PROTEIN_TO_ID["M"],
}
_SD, _CD, _NH1, _NH2 = (ATOM37_ORDER[name] for name in ("SD", "CD", "NH1", "NH2"))


@dataclass(frozen=True, slots=True)
class EncodedTemplate:
    """One structural template encoded in AlphaFold's 37-atom layout for a protein chain."""

    aatype: np.ndarray  # [n_res] int
    atom_positions: np.ndarray  # [n_res, 37, 3]
    atom_mask: np.ndarray  # [n_res, 37]

    def __post_init__(self) -> None:
        aatype = np.asarray(self.aatype, np.int32)
        positions = np.asarray(self.atom_positions, np.float32)
        mask = np.asarray(self.atom_mask, np.float32)
        n = len(aatype)
        if aatype.ndim != 1 or positions.shape != (n, _ATOM37, 3) or mask.shape != (n, _ATOM37):
            raise ValueError(
                f"a template needs aatype [n], atom_positions [n, 37, 3] and atom_mask [n, 37]; "
                f"got {aatype.shape}, {positions.shape} and {mask.shape}"
            )
        object.__setattr__(self, "aatype", aatype)
        object.__setattr__(self, "atom_positions", positions)
        object.__setattr__(self, "atom_mask", mask)

    @property
    def n_res(self) -> int:
        return len(self.aatype)

    @classmethod
    def from_atoms(
        cls, atoms: AtomArray, chain_id: str, sequence: str, *, residue_map: Mapping[int, int] | None = None
    ) -> "EncodedTemplate":
        """Encode chain `chain_id` of `atoms` placed on `sequence` in AlphaFold's atom37 layout."""
        n_res = len(sequence)
        aatype = np.full(n_res, GAP, np.int32)
        positions = np.zeros((n_res, _ATOM37, 3), np.float32)
        mask = np.zeros((n_res, _ATOM37), np.float32)
        for i, residue in place_residues(atoms, chain_id, n_res, residue_map=residue_map):
            name = str(residue.res_name[0])
            aatype[i] = _TEMPLATE_RESTYPE.get(name, UNKNOWN_PROTEIN)
            for atom, coord in zip(residue.atom_name.tolist(), residue.coord, strict=True):
                slot = _SD if name == "MSE" and atom == "SE" else ATOM37_ORDER.get(atom)
                if slot is not None:
                    positions[i, slot], mask[i, slot] = coord, 1.0
            if name == "ARG" and mask[i, [_CD, _NH1, _NH2]].all():
                cd, nh1, nh2 = positions[i, [_CD, _NH1, _NH2]]
                if np.linalg.norm(nh1 - cd) > np.linalg.norm(nh2 - cd):
                    positions[i, [_NH1, _NH2]] = nh2, nh1
        return cls(aatype, positions, mask)


def encode_template(template: Template, sequence: str) -> EncodedTemplate:
    """Encode a shared :class:`mufold.Template` onto `sequence` in Protenix's atom37 layout."""
    return EncodedTemplate.from_atoms(template.atoms, template.chain_id, sequence, residue_map=template.residue_map)


@dataclass(frozen=True, slots=True)
class ChainTemplates:
    entity_id: int
    sequence: str
    protein: bool
    templates: Sequence[Template | EncodedTemplate] = ()


def _dense(templates: Sequence[Template | EncodedTemplate], sequence: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_res = len(sequence)
    if not templates:
        return (
            np.full((1, n_res), GAP, np.int32),
            np.zeros((1, n_res, _DENSE_ATOMS, 3), np.float32),
            np.zeros((1, n_res, _DENSE_ATOMS), np.int32),
        )
    encoded = [
        t if isinstance(t, EncodedTemplate) else encode_template(t, sequence) for t in templates[:MAX_TEMPLATES]
    ]
    aatype = np.stack([t.aatype for t in encoded])
    dense = np.take(np.asarray(DENSE_ATOM_TO_ATOM37), aatype, axis=0)
    mask = np.take_along_axis(np.stack([t.atom_mask for t in encoded]), dense, axis=2)
    positions = np.take_along_axis(np.stack([t.atom_positions for t in encoded]), dense[..., None], axis=2)
    positions = positions * mask[..., None]
    return aatype, positions.astype(np.float32), mask.astype(np.int32)


def _pad(array: np.ndarray) -> np.ndarray:
    return np.pad(array, [(0, MAX_TEMPLATES - array.shape[0])] + [(0, 0)] * (array.ndim - 1))


def template_pair_features(aatype: np.ndarray, positions: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """The pair features of templates `[t, n]` in the dense layout."""
    n_templates, n_res = aatype.shape
    out = {
        "template_aatype": aatype.astype(np.int64),
        "template_distogram": np.zeros((n_templates, n_res, n_res, DISTOGRAM_BINS), np.float32),
        "template_pseudo_beta_mask": np.zeros((n_templates, n_res, n_res), np.float32),
        "template_unit_vector": np.zeros((n_templates, n_res, n_res, 3), np.float32),
        "template_backbone_frame_mask": np.zeros((n_templates, n_res, n_res), np.float32),
    }
    lower = np.square(np.linspace(*_DISTOGRAM_RANGE, DISTOGRAM_BINS, dtype=np.float32))
    upper = np.append(lower[1:], np.float32(1e8))
    rows = np.arange(n_res)
    for i in range(n_templates):
        resolved = mask[i].astype(bool)
        if not resolved.any():  # every pair feature is masked to zero: the empty and padding slots
            continue
        pos = positions[i] * resolved[..., None]

        beta = np.asarray(RESTYPE_PSEUDOBETA_INDEX, np.int32)[aatype[i]]
        beta_pos = pos[rows, beta].astype(np.float32)
        beta_mask = resolved[rows, beta].astype(np.float32)
        beta_mask_2d = beta_mask[:, None] * beta_mask[None, :]
        diff = beta_pos[:, None, :] - beta_pos[None, :, :]
        dist2 = np.einsum("ijk,ijk->ij", diff, diff)[..., None]
        dgram = ((dist2 > lower) & (dist2 < upper)).astype(np.float32)
        out["template_distogram"][i] = dgram * beta_mask_2d[..., None]
        out["template_pseudo_beta_mask"][i] = beta_mask_2d

        backbone = np.asarray(RESTYPE_BACKBONE_INDEX)[aatype[i]]
        c, ca, n = (pos[rows, backbone[:, k]].astype(np.float32) for k in range(3))
        frame_mask = resolved[rows, backbone[:, 0]] * resolved[rows, backbone[:, 1]] * resolved[rows, backbone[:, 2]]
        frame_mask = frame_mask.astype(np.float32)
        v1, v2 = c - ca, n - ca
        e1 = v1 / (np.sqrt(np.einsum("ij,ij->i", v1, v1))[:, None] + _EPSILON)
        e2 = v2 - np.einsum("ij,ij->i", v2, e1)[:, None] * e1
        e2 = e2 / (np.sqrt(np.einsum("ij,ij->i", e2, e2))[:, None] + _EPSILON)
        rotation = np.stack([e1, e2, np.cross(e1, e2)], axis=-1)
        unit = np.einsum("ilk,ijl->ijk", rotation, ca[None, :, :] - ca[:, None, :])
        unit = unit / (np.sqrt(np.einsum("ijk,ijk->ij", unit, unit))[..., None] + _EPSILON)
        frame_mask_2d = frame_mask[:, None] * frame_mask[None, :]
        out["template_unit_vector"][i] = unit * frame_mask_2d[..., None]
        out["template_backbone_frame_mask"][i] = frame_mask_2d
    return out


def assemble_templates(chains: Sequence[ChainTemplates], columns: np.ndarray) -> dict[str, np.ndarray]:
    """Four slots on the token axis."""
    per_entity: dict[tuple[bool, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    parts = []
    for chain in chains:
        skip = not chain.protein or len(chain.sequence) <= _MIN_TEMPLATE_LENGTH
        key = (skip, chain.entity_id)
        if key not in per_entity:
            per_entity[key] = _dense((), chain.sequence) if skip else _dense(chain.templates, chain.sequence)
        parts.append(tuple(_pad(a) for a in per_entity[key]))
    aatype, positions, mask = (np.concatenate([p[k] for p in parts], axis=1)[:MAX_TEMPLATES, columns] for k in range(3))
    return template_pair_features(aatype, positions, mask)
