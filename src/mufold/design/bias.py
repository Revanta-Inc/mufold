import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.alphabet import AMINO_ACIDS

from .outputs import OutputRequirements
from .structure import StructureOutput

__all__ = ["ResidueProximityBias", "SidechainProximityBias"]


class ResidueProximityBias(eqx.Module):
    target_row: int = eqx.field(static=True)
    beta: float
    midpoint: float = 8.0
    width: float = 2.0
    amino_acids: str = eqx.field(static=True, default="DE")

    def __post_init__(self) -> None:
        if (
            not isinstance(self.target_row, (int, np.integer))
            or isinstance(self.target_row, bool)
            or self.target_row < 0
        ):
            raise ValueError("target_row must be a nonnegative integer token row")
        if not np.isfinite((self.beta, self.midpoint, self.width)).all():
            raise ValueError("beta, midpoint and width must be finite")
        if self.midpoint < 0 or self.width <= 0:
            raise ValueError("require midpoint >= 0 and width > 0")
        if (
            not isinstance(self.amino_acids, str)
            or not self.amino_acids
            or len(set(self.amino_acids)) != len(self.amino_acids)
            or any(a not in AMINO_ACIDS for a in self.amino_acids)
        ):
            raise ValueError("amino_acids must be a nonempty string of unique canonical one-letter amino acids")

    def __call__(self, output: StructureOutput) -> jax.Array:
        if output.backbone_coordinates is None or output.backbone_mask is None:
            raise ValueError("ResidueProximityBias requires backbone coordinates and masks")
        if self.target_row >= output.full_sequence.shape[0]:
            raise ValueError("target_row is outside the prepared token rows")
        ca = jax.lax.stop_gradient(output.backbone_coordinates[:, 1])
        rows = output.binder_rows
        valid = output.token_mask.astype(bool) & output.backbone_mask[:, 1].astype(bool)
        valid = valid & jnp.isfinite(ca).all(-1)
        anchor_valid = valid[self.target_row] & jnp.any(output.target_rows == self.target_row)
        distance = jnp.linalg.norm(ca[rows] - ca[self.target_row], axis=-1)
        strength = jnp.where(
            valid[rows] & anchor_valid, self.beta * jax.nn.sigmoid((self.midpoint - distance) / self.width), 0.0
        )
        columns = jnp.asarray([AMINO_ACIDS.index(a) for a in self.amino_acids])
        return jnp.zeros((rows.size, 20), ca.dtype).at[:, columns].set(strength[:, None])


class SidechainProximityBias(eqx.Module):
    target_row: int = eqx.field(static=True)
    beta: float
    midpoint: float = 8.0
    width: float = 2.0
    amino_acids: str = eqx.field(static=True, default="DE")
    atomic_numbers: tuple[int, ...] = eqx.field(static=True, default=(7,))

    def __post_init__(self) -> None:
        # Reuse validation of generic residue proximity parameters/alphabet.
        ResidueProximityBias(self.target_row, self.beta, self.midpoint, self.width, self.amino_acids)
        if not self.atomic_numbers or any(not isinstance(a, int) or a < 1 or a > 118 for a in self.atomic_numbers):
            raise ValueError("atomic_numbers must contain valid integer elements")

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(backbone=True, sidechain_context=True)

    def __call__(self, output: StructureOutput) -> jax.Array:
        if output.backbone_coordinates is None or output.backbone_mask is None or output.sidechain_context is None:
            raise ValueError("SidechainProximityBias requires backbones and sampled sidechain_context")
        if self.target_row >= output.full_sequence.shape[0]:
            raise ValueError("target_row is outside the prepared token rows")
        context = output.sidechain_context
        context.validate()
        xyz = jax.lax.stop_gradient(output.backbone_coordinates)
        n, ca, c = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        b1, b2 = n - ca, c - ca
        cb = ca + 0.58273431 * jnp.cross(b1, b2) - 0.56802827 * b1 - 0.54067466 * b2
        valid = output.token_mask.astype(bool) & output.backbone_mask[:, :3].all(-1) & jnp.isfinite(cb).all(-1)
        anchors = context.mask.astype(bool) & (context.residue_rows == self.target_row)
        anchors &= jnp.isin(context.atomic_numbers, jnp.asarray(self.atomic_numbers))
        anchors &= jnp.isfinite(context.coordinates).all(-1)
        anchors &= jnp.any(output.target_rows == self.target_row) & valid[self.target_row]
        anchor_xyz = jax.lax.stop_gradient(jnp.where(anchors[:, None], context.coordinates, 0))
        distance = jnp.linalg.norm(cb[output.binder_rows, None] - anchor_xyz[None], axis=-1)
        nearest = jnp.min(jnp.where(anchors[None], distance, jnp.inf), axis=-1, initial=jnp.inf)
        strength = jnp.where(
            valid[output.binder_rows], self.beta * jax.nn.sigmoid((self.midpoint - nearest) / self.width), 0
        )
        columns = jnp.asarray([AMINO_ACIDS.index(a) for a in self.amino_acids])
        return jnp.zeros((output.binder_rows.size, 20), xyz.dtype).at[:, columns].set(strength[:, None])
