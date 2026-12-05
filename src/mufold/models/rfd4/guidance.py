from collections.abc import Callable, Mapping

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, PRNGKeyArray

from mufold.design.losses import loss_weight
from mufold.design.outputs import OutputCapabilities, OutputRequirements
from mufold.design.structure import OutputLoss, StructureOutput
from mufold.models.rfd4.constants import C_SEQ, PROTEIN_TO_SHARED

type Decoder = Callable[[Array, Array], Mapping[str, Array]]


class GuidanceSchedule(eqx.Module):
    """A nonnegative strength inside an inclusive modality-time window."""

    scale: Array
    t_start: float = eqx.field(static=True)
    t_end: float = eqx.field(static=True)

    def __init__(self, scale: float, *, t_start: float = 0.0, t_end: float = 1.0) -> None:
        strength = np.asarray(scale)
        if strength.ndim or not np.isfinite(strength) or strength < 0:
            raise ValueError("guidance scale must be a finite nonnegative scalar")
        if not np.isfinite((t_start, t_end)).all() or not 0 <= t_start <= t_end <= 1:
            raise ValueError("guidance window must satisfy 0 <= t_start <= t_end <= 1")
        self.scale = loss_weight(scale)
        self.t_start, self.t_end = float(t_start), float(t_end)

    def __call__(self, t: Array) -> Array:
        return jnp.where((t >= self.t_start) & (t <= self.t_end), self.scale, 0)


class Guidance(eqx.Module):
    """Backbone state uses nanometers, loss coordinates use angstroms, and latent strengths use autoencoder units."""

    loss: OutputLoss
    bb_ca: GuidanceSchedule
    local_latents: GuidanceSchedule

    def __init__(
        self,
        loss: OutputLoss,
        *,
        bb_ca: float | GuidanceSchedule = 0.001,
        local_latents: float | GuidanceSchedule = 0.0,
    ) -> None:
        if not isinstance(loss, OutputLoss):
            raise TypeError("guidance requires an OutputLoss or OutputCombination")
        OutputCapabilities(OutputRequirements(backbone=True, coordinates=True)).validate(loss.requirements)
        if not set(loss.backbone_atoms) <= {"N", "CA", "C", "O"}:
            raise ValueError("backbone_atoms must be a subset of N, CA, C, O")
        self.loss = loss
        self.bb_ca = bb_ca if isinstance(bb_ca, GuidanceSchedule) else GuidanceSchedule(bb_ca)
        self.local_latents = (
            local_latents if isinstance(local_latents, GuidanceSchedule) else GuidanceSchedule(local_latents)
        )

    @property
    def requires_decoder(self) -> bool:
        return (
            self.loss.requires_sequence
            or self.loss.requirements.coordinates
            or bool(set(self.loss.backbone_atoms) - {"CA"})
        )

    def _output(
        self,
        ca: Array,
        latents: Array,
        *,
        features: Mapping[str, Array],
        design_rows: Array,
        target_rows: Array,
        decode: Decoder,
    ) -> StructureOutput:
        present = features["padding_mask"]
        protein = present & (features["token_type"] == 0)
        context = present & features["is_in_context_conditioning"]
        native = jnp.where(context, features["residue_type"], features[C_SEQ])
        shared = jnp.asarray(PROTEIN_TO_SHARED)[jnp.clip(native - 1, 0, 19)]
        exact = jax.nn.one_hot(jnp.where((native >= 1) & (native <= 20), shared, 20), 20)
        sequence = exact
        coordinates = atom_mask = None
        if self.requires_decoder:
            decoded = decode(ca, latents)
            coordinates, atom_mask = decoded["coordinates"], decoded["atom_mask"] & present[:, None]
            atom_mask = atom_mask & jnp.isfinite(coordinates).all(-1)
            coordinates = jnp.where(atom_mask[..., None], coordinates, 0)
            slots = jnp.asarray([0, 1, 2, 4])  # Native O is slot 4; slot 3 is CB.
            backbone, backbone_mask = coordinates[:, slots], atom_mask[:, slots] & protein[:, None]
            if self.loss.requires_sequence:
                # Normalize over the 20 canonical amino acids and reorder native logits.
                logits = decoded["seq_logits"][:, 1:21][:, jnp.asarray(np.argsort(PROTEIN_TO_SHARED))]
                probabilities = jax.nn.softmax(logits, axis=-1)
                sequence = jnp.where(((features[C_SEQ] != 0) | context)[:, None], exact, probabilities)
        else:
            xyz = jnp.where(context[:, None], features["coords"][:, 1], ca * 10)
            valid = protein & (~context | features["atom37_mask"][:, 1]) & jnp.isfinite(xyz).all(-1)
            backbone = jnp.zeros((ca.shape[0], 4, 3), xyz.dtype).at[:, 1].set(jnp.where(valid[:, None], xyz, 0))
            backbone_mask = jnp.zeros((ca.shape[0], 4), bool).at[:, 1].set(valid)
        return StructureOutput(
            distogram_logits=None,
            distogram_bins=None,
            full_sequence=sequence * protein[:, None],
            residue_idx=features["residue_index"],
            asym_id=features["chain_iid"],
            token_mask=protein,
            binder_rows=design_rows,
            target_rows=target_rows,
            backbone_coordinates=backbone,
            backbone_mask=backbone_mask,
            structure_coordinates=None if coordinates is None else coordinates.reshape(-1, 3),
            structure_mask=None if atom_mask is None else atom_mask.reshape(-1),
        )

    def delta(
        self,
        ca: Array,
        latents: Array,
        *,
        features: Mapping[str, Array],
        design_rows: Array,
        target_rows: Array,
        times: Array,
        decode: Decoder,
        key: PRNGKeyArray,
    ) -> tuple[Array, Array]:
        """Masked additive updates, differentiated only from detached clean inputs."""
        weights = jnp.stack((self.bb_ca(times[0]), self.local_latents(times[1])))

        def objective(c: Array, z: Array) -> Array:
            output = self._output(
                c, z, features=features, design_rows=design_rows, target_rows=target_rows, decode=decode
            )
            value, _ = self.loss(output.full_sequence[design_rows], output, key=key)
            value = jnp.asarray(value)
            if value.ndim:
                raise ValueError("a guidance OutputLoss must return a scalar")
            return value

        def active(_: None) -> tuple[Array, Array]:
            gradients = jax.grad(objective, argnums=(0, 1))(jax.lax.stop_gradient(ca), jax.lax.stop_gradient(latents))
            ca_mask = features["padding_mask"] & ~features["is_in_context_conditioning"]
            masks = (ca_mask, ca_mask & features["supports_local_latent"])
            updates = tuple(
                -weight
                * jnp.where(mask[:, None], jnp.nan_to_num(jax.lax.stop_gradient(g), nan=0, posinf=0, neginf=0), 0)
                for weight, mask, g in zip(weights, masks, gradients, strict=True)
            )
            return updates[0].astype(ca.dtype), updates[1].astype(latents.dtype)

        return jax.lax.cond(
            jnp.any(weights != 0), active, lambda _: (jnp.zeros_like(ca), jnp.zeros_like(latents)), None
        )
