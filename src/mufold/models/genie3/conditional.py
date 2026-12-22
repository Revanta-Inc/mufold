from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from mufold.atom_array import filter_amino_acids
from mufold.design.conditions import BinderDesign, Condition, MotifScaffolding, sample_layout
from mufold.models.genie3.features import (
    ATOM_SYMBOLS,
    ATOM_TYPES,
    N_RESTYPE,
    _add_frame_indices,
    _add_struct_frame_mask,
)
from mufold.models.genie3.residues import ResidueFeatures, residue_features

__all__ = ["Representation", "features_from_condition", "sample_layout"]

type Representation = Literal["calpha", "atom14"]
_REPRESENTATIONS = ("calpha", "atom14")

_CA = ATOM_TYPES.index("CA")
_CA_TYPE = np.eye(len(ATOM_TYPES))[_CA]
_CA_SYMBOL = np.eye(len(ATOM_SYMBOLS))[ATOM_SYMBOLS.index("C")]


@dataclass
class _Accumulator:
    """Per-token columns, concatenated once at the end."""

    restype: list = field(default_factory=list)
    residue_index: list = field(default_factory=list)
    is_atomized: list = field(default_factory=list)
    cond_group: list = field(default_factory=list)
    cond_seq_mask: list = field(default_factory=list)
    cond_struct_mask: list = field(default_factory=list)
    cond_interface_mask: list = field(default_factory=list)
    atom_type: list = field(default_factory=list)
    atom_symbol: list = field(default_factory=list)
    atom_mask: list = field(default_factory=list)
    atom_positions: list = field(default_factory=list)
    asym_id: list = field(default_factory=list)
    sym_id: list = field(default_factory=list)
    entity_id: list = field(default_factory=list)
    n_residue: int = 0

    def add_scaffold(self, n: int, *, chain: tuple[int, int, int] = (0, 0, 0)) -> None:
        """`n` generated residues: no conditioning, C-alpha only, no coordinates."""
        self.restype.append(np.zeros((n, N_RESTYPE)))
        self.residue_index.append(np.arange(self.n_residue + 1, self.n_residue + n + 1))
        for column in (
            self.is_atomized,
            self.cond_group,
            self.cond_seq_mask,
            self.cond_struct_mask,
            self.cond_interface_mask,
        ):
            column.append(np.zeros(n))
        self.atom_type.append(np.tile(_CA_TYPE, (n, 1)))
        self.atom_symbol.append(np.tile(_CA_SYMBOL, (n, 1)))
        self.atom_mask.append(np.ones(n))
        self.atom_positions.append(np.zeros((n, 3)))
        self._add_chain(n, chain)
        self.n_residue += n

    def _add_chain(self, n: int, chain: tuple[int, int, int]) -> None:
        for column, value in zip((self.asym_id, self.sym_id, self.entity_id), chain, strict=True):
            column.append(np.full(n, value))

    def add_residue(
        self,
        residue: ResidueFeatures,
        *,
        group: int,
        atomize: bool,
        interface: bool = False,
        chain: tuple[int, int, int] = (0, 0, 0),
        residue_index: int | None = None,
    ) -> None:
        atomized = atomize and not residue.is_unknown
        n_token = 1 + (len(residue.atom_mask) - 4 if atomized else 0)

        self.restype.append(np.tile(residue.restype, (n_token, 1)))
        index = self.n_residue + 1 if residue_index is None else residue_index
        self.residue_index.append(np.full(n_token, index))
        self._add_chain(n_token, chain)
        self.is_atomized.append(np.full(n_token, float(atomized)))
        self.cond_group.append(np.full(n_token, group))
        self.cond_seq_mask.append(np.full(n_token, float(not residue.is_unknown)))
        self.cond_interface_mask.append(np.full(n_token, float(interface)))

        for part in (slice(1, 2), slice(4, None)) if atomized else (slice(1, 2),):
            mask = residue.atom_mask[part].astype(float)
            self.cond_struct_mask.append(mask)
            self.atom_type.append(residue.atom_type[part])
            self.atom_symbol.append(residue.atom_symbol[part])
            self.atom_mask.append(mask)
            self.atom_positions.append(residue.atom_positions[part])
        self.n_residue += 1

    def build(self) -> dict[str, np.ndarray]:
        n_token = sum(len(a) for a in self.residue_index)
        features = {
            "token_mask": np.ones(n_token),
            "token_index": np.arange(n_token),
            "residue_index": np.concatenate(self.residue_index),
            "asym_id": np.concatenate(self.asym_id),
            "sym_id": np.concatenate(self.sym_id),
            "entity_id": np.concatenate(self.entity_id),
            "is_atomized": np.concatenate(self.is_atomized),
            "atom_type": np.concatenate(self.atom_type),
            "atom_symbol": np.concatenate(self.atom_symbol),
            "gt_restype": np.concatenate(self.restype),
            "gt_atom_mask": np.concatenate(self.atom_mask),
            "gt_atom_positions": np.concatenate(self.atom_positions),
            "cond_group": np.concatenate(self.cond_group),
            "cond_seq_mask": np.concatenate(self.cond_seq_mask),
            "cond_struct_mask": np.concatenate(self.cond_struct_mask),
            "cond_interface_mask": np.concatenate(self.cond_interface_mask),
        }
        _add_frame_indices(features)
        _add_struct_frame_mask(features)
        _add_cond_struct_frame_mask(features)
        return features


def _add_cond_struct_frame_mask(features: dict) -> None:
    present = features["cond_struct_mask"].astype(bool)
    left = features["token_frame_lindex"]
    right = features["token_frame_rindex"]
    valid = (left != -1) & (right != -1)
    valid &= present
    valid &= present[np.clip(left, 0, None)] & (left != -1)
    valid &= present[np.clip(right, 0, None)] & (right != -1)
    features["cond_struct_frame_mask"] = valid.astype(float)


def features_from_condition(
    condition: Condition,
    *,
    representation: Representation = "calpha",
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    if representation not in _REPRESENTATIONS:
        # A bare `!= "calpha"` elsewhere would read a typo as atom14 and
        # silently atomize every conditioned residue.
        raise ValueError(f"representation must be one of {_REPRESENTATIONS}, not {representation!r}")
    rng = rng if rng is not None else np.random.default_rng()
    if isinstance(condition, MotifScaffolding):
        return _motif_features(condition, representation, rng)
    if isinstance(condition, BinderDesign):
        return _binder_features(condition, representation, rng)
    raise TypeError(f"unsupported condition {type(condition).__name__}")


def _motif_features(
    condition: MotifScaffolding, representation: Representation, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    accumulator = _Accumulator()
    structures = [motif.structure[filter_amino_acids(motif.structure)] for motif in condition.motifs]
    for item in sample_layout(condition, rng):
        if isinstance(item, int):
            if item:
                accumulator.add_scaffold(item)
            continue
        span = condition.motifs[item.motif].spans[item.span]
        for res_id in range(span.start, span.end + 1):
            accumulator.add_residue(
                residue_features(structures[item.motif], span.chain, res_id),
                group=item.motif + 1,
                atomize=representation != "calpha",
            )
    return accumulator.build()


def _center_on(features: dict[str, np.ndarray], *, non_first: bool) -> None:
    is_ca = np.argmax(features["atom_type"], axis=-1) == ATOM_TYPES.index("CA")
    chosen = features["asym_id"] > 0 if non_first else features["asym_id"] == 0
    selected = (chosen * is_ca * features["gt_atom_mask"])[:, None]
    count = selected.sum(0, keepdims=True)
    if not count.all():
        # Dividing by zero here would make every coordinate NaN and propagate
        # silently all the way to the sampled structure.
        where = "target chains" if non_first else "the first chain"
        raise ValueError(f"no resolved C-alpha to center on in {where}")
    center = (features["gt_atom_positions"] * selected).sum(0, keepdims=True) / count
    features["gt_atom_positions"] = (features["gt_atom_positions"] - center) * features["gt_atom_mask"][:, None]


def _binder_features(
    condition: BinderDesign, representation: Representation, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    if representation == "calpha":
        raise ValueError("binder design needs representation='atom14'")
    accumulator = _Accumulator()
    length = int(rng.integers(condition.binder_length.minimum, condition.binder_length.maximum + 1))
    accumulator.add_scaffold(length, chain=(0, 0, 0))

    target = condition.target[filter_amino_acids(condition.target)]
    if condition.target_chain is not None:
        target = target[target.chain_id == condition.target_chain]
        if not len(target):
            raise ValueError(f"the target has no protein chain {condition.target_chain!r}")
    residues = dict.fromkeys(zip(target.chain_id.tolist(), target.res_id.tolist(), strict=True))
    interface = condition.contacts()
    if absent := interface.difference(residues):
        names = ", ".join(f"{chain}{res_id}" for chain, res_id in sorted(absent))
        raise ValueError(f"interface residues are absent from the target: {names}")
    for index, chain in enumerate(dict.fromkeys(chain for chain, _ in residues), start=1):
        res_ids = [res_id for c, res_id in residues if c == chain]
        for res_id in res_ids:
            hotspot = (chain, res_id) in interface
            accumulator.add_residue(
                residue_features(target, chain, res_id),
                group=1,
                atomize=hotspot,
                interface=hotspot,
                chain=(index, 0, index),
                residue_index=res_id - res_ids[0] + 1,
            )
    features = accumulator.build()
    _center_on(features, non_first=True)
    return features
