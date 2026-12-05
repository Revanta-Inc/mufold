import math
from collections.abc import Mapping
from typing import Any, ClassVar, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int

from mufold.geometry import weighted_rigid_align
from mufold.models.boltz2.potentials import geometry
from mufold.models.boltz2.potentials.schedules import (
    ExponentialInterpolation,
    ParameterSchedule,
    PiecewiseStepFunction,
    table,
)

__all__ = [
    "VDW_RADII",
    "ChiralAtomPotential",
    "ConnectionsPotential",
    "ContactPotential",
    "PlanarBondPotential",
    "PoseBustersPotential",
    "Potential",
    "StereoBondPotential",
    "SymmetricChainCOMPotential",
    "TemplateReferencePotential",
    "VDWOverlapPotential",
    "get_potentials",
]

type Features = Mapping[str, Any]
type Parameters = Mapping[str, ParameterSchedule | float | int]

# Van der Waals radii are indexed by atomic number minus one. Unused one-hot slots have zero radius.
VDW_RADII = (
    1.2, 1.4, 2.2, 1.9, 1.8, 1.7, 1.6, 1.55, 1.5, 1.54,
    2.4, 2.2, 2.1, 2.1, 1.95, 1.8, 1.8, 1.88, 2.8, 2.4,
    2.3, 2.15, 2.05, 2.05, 2.05, 2.05, 2.0, 2.0, 2.0, 2.1,
    2.1, 2.1, 2.05, 1.9, 1.9, 2.02, 2.9, 2.55, 2.4, 2.3,
    2.15, 2.1, 2.05, 2.05, 2.0, 2.05, 2.1, 2.2, 2.2, 2.25,
    2.2, 2.1, 2.1, 2.16, 3.0, 2.7, 2.5, 2.48, 2.47, 2.45,
    2.43, 2.42, 2.4, 2.38, 2.37, 2.35, 2.33, 2.32, 2.3, 2.28,
    2.27, 2.25, 2.2, 2.1, 2.05, 2.0, 2.0, 2.05, 2.1, 2.05,
    2.2, 2.3, 2.3, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.4,
    2.0, 2.3, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
)  # fmt: skip

_INF = math.inf


# --------------------------------------------------------------------------- host helpers


def _np(feats: Features, key: str, dtype: Any = None) -> np.ndarray:
    return np.asarray(feats[key], dtype=dtype)


def _padded_size(n: int, multiple: int) -> int:
    return max(1, -(-n // multiple) * multiple)


def _pad(x: np.ndarray, size: int, fill: float = 0) -> np.ndarray:
    """Pad the last axis of `x` to `size` with `fill`."""
    pad = [(0, 0)] * (x.ndim - 1) + [(0, size - x.shape[-1])]
    return np.pad(x, pad, constant_values=fill)


def _mask(n: int, size: int) -> np.ndarray:
    return np.arange(size) < n


def _atom_chain_id(feats: Features) -> np.ndarray:
    a2t = _np(feats, "atom_to_token")
    asym = _np(feats, "asym_id", np.int64)
    if a2t.ndim == 2:
        return np.where(a2t.any(axis=-1), asym[a2t.argmax(axis=-1)], 0).astype(np.int64)
    pad = _np(feats, "atom_pad_mask") > 0 if "atom_pad_mask" in feats else np.ones(len(a2t), bool)
    return np.where(pad, asym[a2t.astype(np.int64)], 0).astype(np.int64)


def _atom_vdw_radii(feats: Features) -> np.ndarray:
    radii = np.zeros(128, np.float32)
    radii[1:119] = np.asarray(VDW_RADII, np.float32)
    return _np(feats, "ref_element", np.float32) @ radii


def _f32(x: float) -> np.float32:
    """A Python-float parameter as the float32 scalar torch multiplies with."""
    return np.float32(x)


def _const(parameters: Parameters, key: str) -> float:
    value = parameters[key]
    if isinstance(value, ParameterSchedule):
        raise TypeError(f"{key} must be a constant, got a schedule")
    return float(value)


# --------------------------------------------------------------------------- base


class Potential(eqx.Module):
    guidance_weight: Float[Array, " n_step"]
    resampling_weight: Float[Array, " n_step"]
    guidance_interval: int = eqx.field(static=True)

    name: ClassVar[str]

    def reduce(self, coords: Float[Array, "n_atom 3"]) -> Float[Array, "n_var 3"]:
        return coords

    def expand(self, grad: Float[Array, "n_var 3"]) -> Float[Array, "n_atom 3"]:
        return grad

    def variable_energy(self, x: Float[Array, "n_var 3"], step: Int[Array, ""]) -> Float[Array, ""]:
        raise NotImplementedError

    def energy(self, coords: Float[Array, "n_atom 3"], step: Int[Array, ""]) -> Float[Array, ""]:
        return self.variable_energy(self.reduce(coords), step)

    def gradient(self, coords: Float[Array, "n_atom 3"], step: Int[Array, ""]) -> Float[Array, "n_atom 3"]:
        x = self.reduce(coords)
        return self.expand(jax.grad(self.variable_energy)(x, step))

    @classmethod
    def build(
        cls,
        feats: Features,
        parameters: Parameters,
        num_sampling_steps: int,
        *,
        pad_multiple: int = 1,
        reference_gradients: bool = False,
    ) -> Self | None:
        """Host-side ``compute_args``; ``None`` when the job gives the term nothing to do."""
        raise NotImplementedError

    @staticmethod
    def _schedule(parameters: Parameters, num_sampling_steps: int) -> dict[str, Any]:
        return {
            "guidance_weight": jnp.asarray(table(parameters["guidance_weight"], num_sampling_steps)),
            "resampling_weight": jnp.asarray(table(parameters["resampling_weight"], num_sampling_steps)),
            "guidance_interval": int(_const(parameters, "guidance_interval")),
        }


class _PairFlatBottom(Potential):
    pair_index: Int[Array, "2 p"]
    lower_bounds: Float[Array, " p"]
    upper_bounds: Float[Array, " p"]
    mask: Bool[Array, " p"]

    def variable_energy(self, x: Float[Array, "n 3"], step: Int[Array, ""]) -> Float[Array, ""]:
        del step
        value = geometry.distance(x, self.pair_index, self.mask)
        return jnp.sum(geometry.flat_bottom(value, self.lower_bounds, self.upper_bounds, self.mask))

    @classmethod
    def _from_pairs(
        cls,
        pairs: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        parameters: Parameters,
        num_sampling_steps: int,
        pad_multiple: int,
    ) -> Self | None:
        n = pairs.shape[1]
        if n == 0:
            return None
        size = _padded_size(n, pad_multiple)
        return cls(
            pair_index=jnp.asarray(_pad(pairs, size), jnp.int32),
            lower_bounds=jnp.asarray(_pad(lower.astype(np.float32), size, -_INF)),
            upper_bounds=jnp.asarray(_pad(upper.astype(np.float32), size, _INF)),
            mask=jnp.asarray(_mask(n, size)),
            **cls._schedule(parameters, num_sampling_steps),
        )


class _DihedralFlatBottom(Potential):
    dihedral_index: Int[Array, "4 p"]
    lower_bounds: Float[Array, " p"]
    upper_bounds: Float[Array, " p"]
    mask: Bool[Array, " p"]
    absolute: ClassVar[bool] = False

    def variable_energy(self, x: Float[Array, "n 3"], step: Int[Array, ""]) -> Float[Array, ""]:
        del step
        value = geometry.gather_dihedral(x, self.dihedral_index, self.mask)
        if self.absolute:
            value = geometry.abs_dihedral(value)
        return jnp.sum(geometry.flat_bottom(value, self.lower_bounds, self.upper_bounds, self.mask))

    @classmethod
    def _from_quads(
        cls,
        quads: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        parameters: Parameters,
        num_sampling_steps: int,
        pad_multiple: int,
    ) -> Self | None:
        n = quads.shape[1]
        if n == 0:
            return None
        size = _padded_size(n, pad_multiple)
        return cls(
            dihedral_index=jnp.asarray(_pad(quads, size), jnp.int32),
            lower_bounds=jnp.asarray(_pad(lower.astype(np.float32), size, -_INF)),
            upper_bounds=jnp.asarray(_pad(upper.astype(np.float32), size, _INF)),
            mask=jnp.asarray(_mask(n, size)),
            **cls._schedule(parameters, num_sampling_steps),
        )


# --------------------------------------------------------------------------- physical


class SymmetricChainCOMPotential(Potential):
    pair_index: Int[Array, "2 p"]
    mask: Bool[Array, " p"]
    com_index: Int[Array, " n_atom"]
    atom_weight: Float[Array, " n_atom"]
    buffer: Float[Array, " n_step"]
    n_com: int = eqx.field(static=True)
    name: ClassVar[str] = "SymmetricChainCOMPotential"

    def reduce(self, coords: Float[Array, "n_atom 3"]) -> Float[Array, "n_com 3"]:
        w = self.atom_weight
        total = jax.ops.segment_sum(coords * w[:, None], self.com_index, self.n_com)
        count = jax.ops.segment_sum(w, self.com_index, self.n_com)
        return total / (count + 1)[:, None]

    def expand(self, grad: Float[Array, "n_com 3"]) -> Float[Array, "n_atom 3"]:
        return grad[self.com_index]

    def variable_energy(self, x: Float[Array, "n_com 3"], step: Int[Array, ""]) -> Float[Array, ""]:
        value = geometry.distance(x, self.pair_index, self.mask)
        return jnp.sum(geometry.flat_bottom(value, self.buffer[step], _INF, self.mask))

    @classmethod
    def build(
        cls,
        feats: Features,
        parameters: Parameters,
        num_sampling_steps: int,
        *,
        pad_multiple: int = 1,
        reference_gradients: bool = False,
    ) -> Self | None:
        chain = _atom_chain_id(feats)
        pad = _np(feats, "atom_pad_mask").astype(bool)
        multi_atom = np.bincount(chain[pad]) > 1
        pairs = _np(feats, "symmetric_chain_index", np.int64).reshape(2, -1)
        pairs = pairs[:, multi_atom[pairs[0]] & multi_atom[pairs[1]]]
        n = pairs.shape[1]
        if n == 0:
            return None
        size = _padded_size(n, pad_multiple)
        return cls(
            pair_index=jnp.asarray(_pad(pairs, size), jnp.int32),
            mask=jnp.asarray(_mask(n, size)),
            com_index=jnp.asarray(chain, jnp.int32),
            atom_weight=jnp.asarray(pad, jnp.float32),
            buffer=jnp.asarray(table(parameters["buffer"], num_sampling_steps)),
            n_com=int(chain[pad].max()) + 1,
            **cls._schedule(parameters, num_sampling_steps),
        )


class VDWOverlapPotential(_PairFlatBottom):
    name: ClassVar[str] = "VDWOverlapPotential"

    @classmethod
    def build(
        cls,
        feats: Features,
        parameters: Parameters,
        num_sampling_steps: int,
        *,
        pad_multiple: int = 1,
        reference_gradients: bool = False,
    ) -> Self | None:
        chain = _atom_chain_id(feats)
        pad = _np(feats, "atom_pad_mask").astype(bool)
        valid = pad & (np.bincount(chain[pad]) > 1)[chain]
        num_chains = int(chain.max()) + 1
        connected = np.eye(num_chains, dtype=bool)
        cc = _np(feats, "connected_chain_index", np.int64).reshape(2, -1)
        connected[cc[0], cc[1]] = True
        connected[cc[1], cc[0]] = True

        n_atom = chain.shape[0]
        cols = np.arange(n_atom)
        rows_out, cols_out = [], []
        for start in range(0, n_atom, 256):
            rows = np.arange(start, min(start + 256, n_atom))
            keep = (
                (cols[None, :] > rows[:, None])
                & valid[rows][:, None]
                & valid[None, :]
                & ~connected[chain[rows][:, None], chain[None, :]]
            )
            r, c = np.nonzero(keep)
            rows_out.append(rows[r])
            cols_out.append(c)
        pairs = np.stack([np.concatenate(rows_out), np.concatenate(cols_out)])

        radii = _atom_vdw_radii(feats)
        lower = (radii[pairs[0]] + radii[pairs[1]]) * _f32(1.0 - _const(parameters, "buffer"))
        upper = np.full(pairs.shape[1], _INF)
        return cls._from_pairs(pairs, lower, upper, parameters, num_sampling_steps, pad_multiple)


class ConnectionsPotential(_PairFlatBottom):
    name: ClassVar[str] = "ConnectionsPotential"

    @classmethod
    def build(
        cls,
        feats: Features,
        parameters: Parameters,
        num_sampling_steps: int,
        *,
        pad_multiple: int = 1,
        reference_gradients: bool = False,
    ) -> Self | None:
        pairs = _np(feats, "connected_atom_index", np.int64).reshape(2, -1)
        n = pairs.shape[1]
        lower = np.full(n, -_INF)
        upper = np.full(n, _f32(_const(parameters, "buffer")))
        return cls._from_pairs(pairs, lower, upper, parameters, num_sampling_steps, pad_multiple)


class PoseBustersPotential(_PairFlatBottom):
    name: ClassVar[str] = "PoseBustersPotential"

    @classmethod
    def build(
        cls,
        feats: Features,
        parameters: Parameters,
        num_sampling_steps: int,
        *,
        pad_multiple: int = 1,
        reference_gradients: bool = False,
    ) -> Self | None:
        pairs = _np(feats, "rdkit_bounds_index", np.int64).reshape(2, -1)
        lower = _np(feats, "rdkit_lower_bounds", np.float32).copy()
        upper = _np(feats, "rdkit_upper_bounds", np.float32).copy()
        bond = _np(feats, "rdkit_bounds_bond_mask").astype(bool)
        angle = _np(feats, "rdkit_bounds_angle_mask").astype(bool)
        bond_buffer = _const(parameters, "bond_buffer")
        angle_buffer = _const(parameters, "angle_buffer")
        both_buffer = min(bond_buffer, angle_buffer)

        for sel, buf in (
            (bond & ~angle, bond_buffer),
            (~bond & angle, angle_buffer),
            (bond & angle, both_buffer),
        ):
            lower[sel] *= _f32(1.0 - buf)
            upper[sel] *= _f32(1.0 + buf)
        neither = ~bond & ~angle
        lower[neither] *= _f32(1.0 - _const(parameters, "clash_buffer"))
        upper[neither] = _INF

        radii = _atom_vdw_radii(feats)
        cutoffs = _f32(0.35) + (radii[pairs[0]] + radii[pairs[1]]) / np.float32(2)
        lower[~bond] = np.maximum(lower[~bond], cutoffs[~bond])
        upper[bond] = np.minimum(upper[bond], cutoffs[bond])
        return cls._from_pairs(pairs, lower, upper, parameters, num_sampling_steps, pad_multiple)


class ChiralAtomPotential(_DihedralFlatBottom):
    """Signed improper torsion ``>= buffer`` for R centers, ``<= -buffer`` for S."""

    name: ClassVar[str] = "ChiralAtomPotential"

    @classmethod
    def build(
        cls,
        feats: Features,
        parameters: Parameters,
        num_sampling_steps: int,
        *,
        pad_multiple: int = 1,
        reference_gradients: bool = False,
    ) -> Self | None:
        quads = _np(feats, "chiral_atom_index", np.int64).reshape(4, -1)
        is_r = _np(feats, "chiral_atom_orientations").astype(bool)
        buffer = _f32(_const(parameters, "buffer"))
        lower = np.where(is_r, buffer, -_INF)
        upper = np.where(is_r, _INF, -buffer)
        return cls._from_quads(quads, lower, upper, parameters, num_sampling_steps, pad_multiple)


class StereoBondPotential(_DihedralFlatBottom):
    """``|torsion| >= pi - buffer`` for E double bonds, ``<= buffer`` for Z."""

    absolute: ClassVar[bool] = True
    name: ClassVar[str] = "StereoBondPotential"

    @classmethod
    def build(
        cls,
        feats: Features,
        parameters: Parameters,
        num_sampling_steps: int,
        *,
        pad_multiple: int = 1,
        reference_gradients: bool = False,
    ) -> Self | None:
        quads = _np(feats, "stereo_bond_index", np.int64).reshape(4, -1)
        is_e = _np(feats, "stereo_bond_orientations").astype(bool)
        lower = np.where(is_e, _f32(math.pi - _const(parameters, "buffer")), -_INF)
        upper = np.where(is_e, _INF, _f32(_const(parameters, "buffer")))
        return cls._from_quads(quads, lower, upper, parameters, num_sampling_steps, pad_multiple)


class PlanarBondPotential(_DihedralFlatBottom):
    """Two impropers per planar double bond, each `|torsion| <= buffer`."""

    absolute: ClassVar[bool] = True
    name: ClassVar[str] = "PlanarBondPotential"

    @classmethod
    def build(
        cls,
        feats: Features,
        parameters: Parameters,
        num_sampling_steps: int,
        *,
        pad_multiple: int = 1,
        reference_gradients: bool = False,
    ) -> Self | None:
        bonds = _np(feats, "planar_bond_index", np.int64).reshape(6, -1).T
        improper = np.asarray([[1, 2, 3, 0], [4, 5, 0, 3]], dtype=np.intp).T
        quads = bonds[:, improper].swapaxes(0, 1).reshape(4, -1)
        n = quads.shape[1]
        lower = np.full(n, -_INF)
        upper = np.full(n, _f32(_const(parameters, "buffer")))
        return cls._from_quads(quads, lower, upper, parameters, num_sampling_steps, pad_multiple)


# --------------------------------------------------------------------------- contact guidance


class ContactPotential(Potential):
    pair_index: Int[Array, "2 p"]
    lower_bounds: Float[Array, " p"]
    upper_bounds: Float[Array, " p"]
    union_index: Int[Array, " p"]
    mask: Bool[Array, " p"]
    union_lambda: Float[Array, " n_step"]
    n_union: int = eqx.field(static=True)
    reference_gradient: bool = eqx.field(static=True, default=False)
    name: ClassVar[str] = "ContactPotential"

    def variable_energy(self, x: Float[Array, "n 3"], step: Int[Array, ""]) -> Float[Array, ""]:
        value = geometry.distance(x, self.pair_index, self.mask)
        energy = geometry.flat_bottom(value, self.lower_bounds, self.upper_bounds, self.mask)
        union = geometry.union_energy_reference if self.reference_gradient else geometry.union_energy
        return union(energy, self.union_lambda[step], self.union_index, self.mask, self.n_union)

    @classmethod
    def build(
        cls,
        feats: Features,
        parameters: Parameters,
        num_sampling_steps: int,
        *,
        pad_multiple: int = 1,
        reference_gradients: bool = False,
    ) -> Self | None:
        pairs = _np(feats, "contact_pair_index", np.int64).reshape(2, -1)
        n = pairs.shape[1]
        if n == 0:
            return None
        union_index = _np(feats, "contact_union_index", np.int64).reshape(-1)
        negation = _np(feats, "contact_negation_mask").astype(bool).reshape(-1)
        upper = _np(feats, "contact_thresholds", np.float32).reshape(-1).copy()
        lower = np.full(n, -_INF, np.float32)

        # FlatBottomPotential.compute_function's negation: a pair whose mask is
        # False has its finite bound moved to the other side (">= threshold").
        # The v2.2.1 featurizer only emits True; kept for completeness.
        open_below, open_above = np.isneginf(lower), np.isposinf(upper)
        if not np.all(open_below | open_above | negation):
            raise ValueError("a negated contact must be bounded on one side only")
        flip = ~open_above & ~negation
        lower[flip], upper[flip] = upper[flip], _INF
        flip = ~open_below & ~negation
        upper[flip], lower[flip] = lower[flip], -_INF

        size = _padded_size(n, pad_multiple)
        return cls(
            pair_index=jnp.asarray(_pad(pairs, size), jnp.int32),
            lower_bounds=jnp.asarray(_pad(lower, size, -_INF)),
            upper_bounds=jnp.asarray(_pad(upper, size, _INF)),
            union_index=jnp.asarray(_pad(union_index, size), jnp.int32),
            mask=jnp.asarray(_mask(n, size)),
            union_lambda=jnp.asarray(table(parameters["union_lambda"], num_sampling_steps)),
            n_union=int(union_index.max()) + 1,
            reference_gradient=reference_gradients,
            **cls._schedule(parameters, num_sampling_steps),
        )


class TemplateReferencePotential(Potential):
    """Forced templates: each token's representative atom within `threshold` of the template's CB after rigidly aligning
    the template onto the prediction.
    """

    ref_coords: Float[Array, "f t 3"]
    ref_mask: Float[Array, "f t"]
    upper_bounds: Float[Array, "f t"]
    ref_atom_index: Int[Array, " t"]
    ref_token_index: Int[Array, " n_atom"]
    reference_gradient: bool = eqx.field(static=True, default=False)
    name: ClassVar[str] = "TemplateReferencePotential"

    def reduce(self, coords: Float[Array, "n_atom 3"]) -> Float[Array, "t 3"]:
        return coords[self.ref_atom_index]

    def expand(self, grad: Float[Array, "t 3"]) -> Float[Array, "n_atom 3"]:
        return grad[self.ref_token_index]

    def variable_energy(self, x: Float[Array, "t 3"], step: Int[Array, ""]) -> Float[Array, ""]:
        del step
        # Detach the template alignment before differentiation.
        pred = jnp.broadcast_to(x, self.ref_coords.shape)
        aligned = weighted_rigid_align(self.ref_coords, pred, self.ref_mask, self.ref_mask)
        r = x - aligned
        norm = geometry.reference_norm(r, self.ref_mask) if self.reference_gradient else jnp.linalg.norm(r, axis=-1)
        return jnp.sum(geometry.flat_bottom(norm, -_INF, self.upper_bounds, True))

    @classmethod
    def build(
        cls,
        feats: Features,
        parameters: Parameters,
        num_sampling_steps: int,
        *,
        pad_multiple: int = 1,
        reference_gradients: bool = False,
    ) -> Self | None:
        if "template_mask_cb" not in feats or "template_force" not in feats:
            return None
        force = _np(feats, "template_force").astype(bool).reshape(-1)
        ref_mask = _np(feats, "template_mask_cb", np.float32)[force]
        # Skip alignment when no forced template has a resolved Cβ.
        if ref_mask.shape[0] == 0 or not ref_mask.any():
            return None
        ref_coords = _np(feats, "template_cb", np.float32)[force]
        threshold = _np(feats, "template_force_threshold", np.float32).reshape(-1)[force]
        upper = np.where(ref_mask != 0, threshold[:, None], _INF).astype(np.float32)

        rep_raw = _np(feats, "token_to_rep_atom")
        if rep_raw.ndim == 2:
            rep = np.where(rep_raw.any(axis=-1), rep_raw.argmax(axis=-1), 0)
        else:
            tok_pad = _np(feats, "token_pad_mask") > 0 if "token_pad_mask" in feats else np.ones(len(rep_raw), bool)
            rep = np.where(tok_pad, rep_raw, 0)
        a2t_raw = _np(feats, "atom_to_token")
        tok_idx = _np(feats, "token_index", np.int64)
        if a2t_raw.ndim == 2:
            tok = np.where(a2t_raw.any(axis=-1), tok_idx[a2t_raw.argmax(axis=-1)], 0)
        else:
            pad = _np(feats, "atom_pad_mask") > 0
            tok = np.where(pad, tok_idx[a2t_raw.astype(np.int64)], 0)
        return cls(
            ref_coords=jnp.asarray(ref_coords),
            ref_mask=jnp.asarray(ref_mask),
            upper_bounds=jnp.asarray(upper),
            ref_atom_index=jnp.asarray(rep.astype(np.int64), jnp.int32),
            ref_token_index=jnp.asarray(tok.astype(np.int64), jnp.int32),
            reference_gradient=reference_gradients,
            **cls._schedule(parameters, num_sampling_steps),
        )


# --------------------------------------------------------------------------- registry


def get_potentials(
    *,
    fk_steering: bool,
    physical_guidance_update: bool,
    contact_guidance_update: bool,
) -> list[tuple[type[Potential], dict[str, ParameterSchedule | float | int]]]:
    potentials: list[tuple[type[Potential], dict[str, Any]]] = []
    physical = physical_guidance_update
    if fk_steering or physical:
        potentials += [
            (
                SymmetricChainCOMPotential,
                {
                    "guidance_interval": 4,
                    "guidance_weight": 0.5 if physical else 0.0,
                    "resampling_weight": 0.5,
                    "buffer": ExponentialInterpolation(start=1.0, end=5.0, alpha=-2.0),
                },
            ),
            (
                VDWOverlapPotential,
                {
                    "guidance_interval": 5,
                    "guidance_weight": (
                        PiecewiseStepFunction(thresholds=[0.4], values=[0.125, 0.0]) if physical else 0.0
                    ),
                    "resampling_weight": PiecewiseStepFunction(thresholds=[0.6], values=[0.01, 0.0]),
                    "buffer": 0.225,
                },
            ),
            (
                ConnectionsPotential,
                {
                    "guidance_interval": 1,
                    "guidance_weight": 0.15 if physical else 0.0,
                    "resampling_weight": 1.0,
                    "buffer": 2.0,
                },
            ),
            (
                PoseBustersPotential,
                {
                    "guidance_interval": 1,
                    "guidance_weight": 0.01 if physical else 0.0,
                    "resampling_weight": 0.1,
                    "bond_buffer": 0.125,
                    "angle_buffer": 0.125,
                    "clash_buffer": 0.10,
                },
            ),
            (
                ChiralAtomPotential,
                {
                    "guidance_interval": 1,
                    "guidance_weight": 0.1 if physical else 0.0,
                    "resampling_weight": 1.0,
                    "buffer": 0.52360,
                },
            ),
            (
                StereoBondPotential,
                {
                    "guidance_interval": 1,
                    "guidance_weight": 0.05 if physical else 0.0,
                    "resampling_weight": 1.0,
                    "buffer": 0.52360,
                },
            ),
            (
                PlanarBondPotential,
                {
                    "guidance_interval": 1,
                    "guidance_weight": 0.05 if physical else 0.0,
                    "resampling_weight": 1.0,
                    "buffer": 0.26180,
                },
            ),
        ]
    if fk_steering or contact_guidance_update:
        potentials += [
            (
                ContactPotential,
                {
                    "guidance_interval": 4,
                    "guidance_weight": (
                        PiecewiseStepFunction(thresholds=[0.25, 0.75], values=[0.0, 0.5, 1.0])
                        if contact_guidance_update
                        else 0.0
                    ),
                    "resampling_weight": 1.0,
                    "union_lambda": ExponentialInterpolation(start=8.0, end=0.0, alpha=-2.0),
                },
            ),
            (
                TemplateReferencePotential,
                {
                    "guidance_interval": 2,
                    "guidance_weight": 0.1 if contact_guidance_update else 0.0,
                    "resampling_weight": 1.0,
                },
            ),
        ]
    return potentials
