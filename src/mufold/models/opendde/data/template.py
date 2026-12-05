from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from biotite.structure import AtomArray

from mufold.models.opendde.data.constants import (
    GAP_RESTYPE,
    RES_ATOM_ORDER,
    RESTYPE_BACKBONE_INDEX,
    RESTYPE_INDEX,
    RESTYPE_PSEUDOBETA_INDEX,
    UNKNOWN_RESTYPE,
)
from mufold.templates import Template, place_residues

__all__ = [
    "DISTOGRAM_BINS",
    "MAX_TEMPLATES",
    "ChainTemplates",
    "EncodedTemplate",
    "encode_template",
    "template_features",
    "template_pair_features",
    "template_slots",
]

# The template distogram's 39 bins, in angstrom. The last is open-ended.
DISTOGRAM_MIN = 3.25
DISTOGRAM_MAX = 50.75
DISTOGRAM_BINS = 39
_EPSILON = 1e-6
# Fixed template slot count and width of the dense per-residue atom layout.
MAX_TEMPLATES = 4
_DENSE_ATOMS = 24
# Chains of at most this many residues take no templates.
_MIN_TEMPLATE_LENGTH = 4

# Dense residue slots exclude OXT. Slots beyond the residue’s atoms are unused.
_DENSE_SLOTS: dict[str, dict[str, int]] = {
    name: {atom: slot for atom, slot in RES_ATOM_ORDER[name].items() if atom != "OXT"}
    for name, restype in RESTYPE_INDEX.items()
    if restype < UNKNOWN_RESTYPE
}
# Unknown residues map every dense slot to N.
_UNKNOWN_SLOTS = {"N": 0}
# Assign the two arginine nitrogen names by distance from CD.
_ARG_NAMED = [_DENSE_SLOTS["ARG"][atom] for atom in ("CD", "NH1", "NH2")]


@dataclass(frozen=True, slots=True, eq=False)
class EncodedTemplate:
    """One template, encoded in OpenDDE's dense 24-atom layout for a protein chain's sequence."""

    aatype: np.ndarray  # [n_res]
    atom_positions: np.ndarray  # [n_res, 24, 3]
    atom_mask: np.ndarray  # [n_res, 24]

    def __post_init__(self) -> None:
        aatype = np.asarray(self.aatype, np.int32)
        positions = np.asarray(self.atom_positions, np.float32)
        mask = np.asarray(self.atom_mask, np.float32)
        if positions.shape[:2] != mask.shape or positions.shape[2:] != (3,):
            raise ValueError(f"{positions.shape=} does not match {mask.shape=}")
        if aatype.ndim != 1 or len(aatype) != len(mask):
            raise ValueError(f"{aatype.shape} residue types for {len(mask)} residues")
        if mask.shape[1] != _DENSE_ATOMS:
            raise ValueError(f"the dense atom layout has {_DENSE_ATOMS} atoms per residue, not {mask.shape[1]}")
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
        n_res = len(sequence)
        aatype = np.full(n_res, GAP_RESTYPE, np.int32)
        positions = np.zeros((n_res, _DENSE_ATOMS, 3), np.float32)
        mask = np.zeros((n_res, _DENSE_ATOMS), np.float32)
        for i, residue in place_residues(atoms, chain_id, n_res, residue_map=residue_map):
            name, names = str(residue.res_name[0]), residue.atom_name.tolist()
            if name == "MSE":  # selenomethionine as methionine, its selenium in SD
                name, names = "MET", ["SD" if atom == "SE" else atom for atom in names]
            slots = _DENSE_SLOTS.get(name, _UNKNOWN_SLOTS)
            aatype[i] = RESTYPE_INDEX[name] if name in _DENSE_SLOTS else UNKNOWN_RESTYPE
            for atom, coord in zip(names, residue.coord, strict=True):
                slot = slots.get(atom)
                if slot is not None:
                    positions[i, slot], mask[i, slot] = coord, 1.0
            if name == "ARG" and mask[i, _ARG_NAMED].all():
                cd, nh1, nh2 = positions[i, _ARG_NAMED]
                if np.linalg.norm(nh1 - cd) > np.linalg.norm(nh2 - cd):
                    positions[i, _ARG_NAMED[1:]] = nh2, nh1
        return cls(aatype, positions, mask)


def encode_template(template: Template, sequence: str) -> EncodedTemplate:
    """Encode a shared :class:`mufold.Template` onto `sequence` in OpenDDE's dense 24-atom layout."""
    return EncodedTemplate.from_atoms(template.atoms, template.chain_id, sequence, residue_map=template.residue_map)


@dataclass(frozen=True, slots=True)
class ChainTemplates:
    length: int
    templates: Sequence[EncodedTemplate] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "templates", tuple(self.templates))
        for template in self.templates:
            if template.n_res != self.length:
                raise ValueError(f"template covers {template.n_res} residues, the chain {self.length}")


def _pseudo_beta(template: EncodedTemplate) -> tuple[np.ndarray, np.ndarray]:
    index = np.asarray(RESTYPE_PSEUDOBETA_INDEX)[template.aatype]
    rows = np.arange(template.n_res)
    return template.atom_positions[rows, index], template.atom_mask[rows, index].astype(np.float32)


def _distogram(positions: np.ndarray) -> np.ndarray:
    lower = np.square(np.linspace(DISTOGRAM_MIN, DISTOGRAM_MAX, DISTOGRAM_BINS, dtype=np.float32))
    upper = np.empty_like(lower)
    upper[:-1], upper[-1] = lower[1:], 1e8

    diff = positions[:, None, :] - positions[None, :, :]
    squared = np.einsum("ijk,ijk->ij", diff, diff)[..., None]
    return ((squared > lower) & (squared < upper)).astype(np.float32)


def _unit_vectors(template: EncodedTemplate) -> tuple[np.ndarray, np.ndarray]:
    backbone = np.asarray(RESTYPE_BACKBONE_INDEX)[template.aatype]
    rows = np.arange(template.n_res)
    c, ca, n = (template.atom_positions[rows, backbone[:, i]] for i in range(3))
    mask = np.prod([template.atom_mask[rows, backbone[:, i]] for i in range(3)], axis=0)

    e1 = (c - ca) / (np.linalg.norm(c - ca, axis=-1, keepdims=True) + _EPSILON)
    v2 = n - ca
    e2 = v2 - np.einsum("ij,ij->i", v2, e1)[:, None] * e1
    e2 = e2 / (np.linalg.norm(e2, axis=-1, keepdims=True) + _EPSILON)
    frame = np.stack([e1, e2, np.cross(e1, e2)], axis=-1)

    displacement = ca[None, :, :] - ca[:, None, :]
    rotated = np.einsum("ilk,ijl->ijk", frame, displacement)
    norm = np.linalg.norm(rotated, axis=-1, keepdims=True)
    return rotated / (norm + _EPSILON), (mask[:, None] * mask[None, :]).astype(np.float32)


def template_pair_features(template: EncodedTemplate) -> dict[str, np.ndarray]:
    positions = template.atom_positions * template.atom_mask[..., None]
    working = EncodedTemplate(template.aatype, positions, template.atom_mask)

    pb_positions, pb_mask = _pseudo_beta(working)
    pb_mask_2d = pb_mask[:, None] * pb_mask[None, :]
    unit_vector, bb_mask_2d = _unit_vectors(working)

    return {
        "template_aatype": template.aatype.astype(np.int64),
        "template_distogram": _distogram(pb_positions) * pb_mask_2d[..., None],
        "template_pseudo_beta_mask": pb_mask_2d.astype(np.float32),
        "template_unit_vector": (unit_vector * bb_mask_2d[..., None]).astype(np.float32),
        "template_backbone_frame_mask": bb_mask_2d.astype(np.float32),
    }


def template_features(templates: list[EncodedTemplate]) -> dict[str, np.ndarray]:
    """Stack per-template features along a leading template axis."""
    if not templates:
        raise ValueError("no templates to featurize")
    per_template = [template_pair_features(t) for t in templates]
    return {key: np.stack([features[key] for features in per_template]) for key in per_template[0]}


def template_slots(chains: Sequence[ChainTemplates], columns: np.ndarray) -> dict[str, np.ndarray]:
    per_chain = [_chain_slots(chain) for chain in chains]
    slots = []
    for t in range(MAX_TEMPLATES):
        laid = [chain[t] for chain in per_chain]
        slots.append(
            EncodedTemplate(
                aatype=np.concatenate([x.aatype for x in laid])[columns],
                atom_positions=np.concatenate([x.atom_positions for x in laid])[columns],
                atom_mask=np.concatenate([x.atom_mask for x in laid])[columns],
            )
        )
    return template_features(slots)


def _chain_slots(chain: ChainTemplates) -> list[EncodedTemplate]:
    """One chain's `MAX_TEMPLATES` slots, before the chains are laid side by side."""
    templates = chain.templates if chain.length > _MIN_TEMPLATE_LENGTH else ()
    chosen = list(templates[:MAX_TEMPLATES]) or [_blank(chain.length, GAP_RESTYPE)]
    return chosen + [_blank(chain.length, 0)] * (MAX_TEMPLATES - len(chosen))


def _blank(n_res: int, aatype: int) -> EncodedTemplate:
    return EncodedTemplate(
        aatype=np.full(n_res, aatype, np.int32),
        atom_positions=np.zeros((n_res, _DENSE_ATOMS, 3), np.float32),
        atom_mask=np.zeros((n_res, _DENSE_ATOMS), np.float32),
    )
