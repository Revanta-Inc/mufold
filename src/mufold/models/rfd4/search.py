from collections.abc import Mapping
from dataclasses import replace
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from biotite.structure import AtomArray
from jax.core import Tracer
from jaxtyping import Array, PRNGKeyArray
from tensorferry import Pending

from mufold.design.conditions import Condition
from mufold.design.search import DesignedSequence, _positive_integer
from mufold.geometry import weighted_rigid_align
from mufold.models.mpnn.model import MPNNInput
from mufold.models.rfd4.config import SamplerConfig
from mufold.models.rfd4.constants import (
    ALLOWED_RESIDUES,
    C_CENTROID,
    C_CRD,
    C_CRDGRP,
    C_SEQ,
    PROBABILITY_KEYS,
    PROBABILITY_RESIDUES,
    PROTEIN_TO_SHARED,
    RESIDUE_INDEX,
)
from mufold.models.rfd4.data import (
    features_from_backbone,
    features_from_condition,
    features_from_partial_structure,
    prepare_features,
    prepare_inverse_folding,
    prepare_partial_diffusion,
)
from mufold.models.rfd4.diffusion import (
    FlowState,
    SpatialState,
    ca_noise,
    forward_marginal,
    noise_schedule,
    schedule,
    simulation_step,
)
from mufold.models.rfd4.features import randomize_groups
from mufold.models.rfd4.guidance import Guidance
from mufold.models.rfd4.model import RFD4
from mufold.models.rfd4.molecules import SOURCE_KEYS, features_from_structure
from mufold.models.rfd4.spatial import ResolvedSampling, SpatialSampling, resolve_sampling
from mufold.weights import resolve_model

__all__ = ["MPNNAdapter", "RFD4Sample", "RFD4SequenceSampler", "RFD4Trajectory", "to_mpnn_input", "trajectory"]


class RFD4Sample(eqx.Module):
    """One sequence/structure sample, with coordinates in angstroms."""

    sequence: Array
    coordinates: Array
    atom_mask: Array
    residue_type: Array
    conditioned_rmsd: Array
    chain_iid: Array
    residue_index: Array
    insertion_code: Array
    molecular_metadata: dict[str, Array] | None = None


def to_mpnn_input(
    sample: RFD4Sample,
    design_rows: Array,
    *,
    fixed_mask: Array | None = None,
    temperature: float | Array = 0.1,
) -> MPNNInput:
    residue = sample.residue_type
    n = residue.shape[0]
    protein = (residue >= 1) & (residue <= 21)
    slots = jnp.asarray([0, 1, 2, 4])
    xyz = sample.coordinates[:, slots]
    atom_mask = sample.atom_mask[:, slots] & jnp.isfinite(xyz).all(-1) & protein[:, None]
    present = atom_mask[:, 1]
    atom_mask = atom_mask & present[:, None]
    xyz = jnp.where(atom_mask[..., None], xyz, 0)
    shared = jnp.asarray(PROTEIN_TO_SHARED)[jnp.clip(residue - 1, 0, 19)]
    sequence = jnp.where((residue >= 1) & (residue <= 20), shared, 20)
    designed = jnp.zeros(n, bool).at[design_rows].set(True) & present
    if fixed_mask is not None:
        if fixed_mask.shape != (n,):
            raise ValueError("fixed_mask must have one entry per sample token")
        designed = designed & ~fixed_mask

    # Keep author gaps while counting inserted residues as distinct neighbors.
    # The pairwise form also handles native inputs with interleaved chains.
    rows = jnp.arange(n)
    same_chain = sample.chain_iid[:, None] == sample.chain_iid[None, :]
    previous = jnp.max(jnp.where(same_chain & protein[None] & (rows[None] < rows[:, None]), rows[None], -1), -1)
    gaps = jnp.maximum(sample.residue_index - sample.residue_index[jnp.maximum(previous, 0)], 1)
    increments = jnp.where(protein & (previous >= 0), gaps, 0)
    residue_idx = jnp.sum(jnp.where(same_chain & (rows[None] <= rows[:, None]), increments[None], 0), -1)
    return MPNNInput(xyz, atom_mask, sequence, residue_idx, sample.chain_iid, present, designed, temperature)


class MPNNAdapter(eqx.Module):
    supported_kinds: ClassVar[tuple[str, ...]] = ("protein_mpnn", "soluble_mpnn")
    design_rows: Array
    fixed_mask: Array

    def __init__(self, trajectory: "RFD4Trajectory") -> None:
        self.design_rows = trajectory.design_rows
        self.fixed_mask = trajectory.features[C_SEQ] != 0

    def __call__(self, sample: RFD4Sample) -> MPNNInput:
        return to_mpnn_input(sample, self.design_rows, fixed_mask=self.fixed_mask)


class RFD4SequenceSampler(eqx.Module):
    trajectory: "RFD4Trajectory"

    def __init__(
        self,
        model: RFD4 | Pending[RFD4],
        trajectory: "RFD4Trajectory",
        *,
        cfg: SamplerConfig | None = None,
        guidance: Guidance | None = None,
    ) -> None:
        if not len(trajectory.design_rows):
            raise ValueError("native inverse folding requires protein design rows")
        if cfg is None:
            cfg = replace(trajectory.cfg, partial_trajectory_fraction_steps=None)
        cfg = replace(cfg, inverse_folding=True)
        resolved = resolve_model(model)
        _validate_sampler(resolved, cfg, guidance)
        features = dict(trajectory.features)
        origin = trajectory.inverse_center if trajectory.inverse_center is not None else trajectory.partial_center
        if origin is not None:
            # Seeded parents already store centered absolute conditions.
            features[C_CRD] = features[C_CRD] + origin
            features[C_CENTROID] = features[C_CENTROID] + origin
        # Free chains must not inherit relationships inferred from the sequence
        # being discarded, including on partially fixed chains.
        chains = np.asarray(features["chain_iid"])
        rows = np.asarray(trajectory.design_rows)
        free = rows[np.asarray(features[C_SEQ])[rows] == 0]
        entity = np.asarray(features["molecule_entity_id"]).copy()
        next_entity = int(entity.max()) + 1
        for chain in np.unique(chains[free]):
            entity[chains == chain] = next_entity
            next_entity += 1
        features["molecule_entity_id"] = jnp.asarray(entity)
        times, gt, depths = _sampler_schedule(cfg)
        self.trajectory = replace(
            trajectory,
            model=resolved,
            features=features,
            times=times,
            gt=gt,
            depths=depths,
            cfg=cfg,
            guidance=guidance,
            inverse_ca=None,
            inverse_center=None,
            partial_center=None,
            spatial=None if trajectory.spatial is None else trajectory.spatial.without_corruption(),
        )

    def sample_structures(self, sample: RFD4Sample, *, key: PRNGKeyArray, num_sequences: int = 1) -> RFD4Sample:
        num_sequences = _positive_integer(num_sequences, "num_sequences")
        run = _inverse_backbone(self.trajectory, sample)

        def draw(k: PRNGKeyArray) -> RFD4Sample:
            _, initial, steps = jax.random.split(k, 3)
            return run.output(run.advance(run.init(key=initial), jnp.int32(0), jnp.int32(run.num_steps), key=steps))

        return jax.lax.map(draw, jax.random.split(key, num_sequences))

    def __call__(self, sample: RFD4Sample, *, key: PRNGKeyArray, num_sequences: int = 1) -> DesignedSequence:
        return DesignedSequence(self.sample_structures(sample, key=key, num_sequences=num_sequences).sequence, {})


def _inverse_backbone(run: "RFD4Trajectory", sample: RFD4Sample) -> "RFD4Trajectory":
    f = run.features
    if sample.coordinates.shape != f["coords"].shape or sample.atom_mask.shape != f["atom37_mask"].shape:
        raise ValueError("sample must match the trajectory's token and atom layout")
    emit = f["padding_mask"] & ~f["is_in_context_conditioning"]
    valid = sample.atom_mask & jnp.isfinite(sample.coordinates).all(-1) & f["padding_mask"][:, None]
    coords = sample.coordinates
    # Trajectory samples already have resolved anchors. Validate eager inputs
    # without introducing Python callbacks into the vmapped sampling path.
    missing = jnp.any(emit & ~valid[:, 1])
    if not isinstance(missing, Tracer) and bool(missing):
        raise ValueError("native inverse folding requires a resolved finite CA/reference atom for every emitted token")
    conditioned = valid & (f[C_CRDGRP] == 0)
    selected = jnp.where(conditioned.any(), conditioned, valid)
    origin = jnp.where(selected[..., None], coords, 0).sum((0, 1)) / jnp.maximum(selected.sum(), 1)
    centered = jnp.where(valid[..., None], coords - origin, 0)
    designed = jnp.zeros(len(emit), bool).at[run.design_rows].set(True)
    retain = ~designed & f["padding_mask"] & (sample.residue_type > 0)
    sequence = jnp.where(retain, sample.residue_type, f[C_SEQ])
    features = {
        **f,
        "coords": centered,
        "coords_nm": centered / 10,
        "atom37_mask": valid,
        "reference_coordinates": jnp.where(valid[..., None], coords, 0),
        "residue_type": sample.residue_type,
        C_SEQ: sequence,
        C_CRD: f[C_CRD] - origin,
        C_CENTROID: f[C_CENTROID] - origin,
    }
    for name, residue in zip(PROBABILITY_KEYS, PROBABILITY_RESIDUES, strict=True):
        features[name] = jnp.where(sequence != 0, (sequence == RESIDUE_INDEX[residue]).astype(jnp.float32), f[name])
    return replace(run, features=features, inverse_ca=coords[:, 1], inverse_center=origin)


def _validate_sampler(model: RFD4, cfg: SamplerConfig, guidance: Guidance | None) -> None:
    if cfg.condition_decoder_on_sequence_prediction and not model.cfg.nn.sequence_readout_enabled:
        raise ValueError("conditioning the decoder on sequence predictions requires a sequence readout head")
    if cfg.inverse_folding and guidance is not None and np.asarray(guidance.bb_ca.scale) != 0:
        raise ValueError("native inverse folding fixes CA positions; set guidance.bb_ca=0 and guide local_latents")


def _sampler_schedule(cfg: SamplerConfig) -> tuple[Array, Array, Array]:
    times = jnp.asarray(np.stack((schedule(cfg.bb_ca, cfg), schedule(cfg.local_latents, cfg)), -1))
    gt = jnp.stack((noise_schedule(times[:-1, 0], cfg.bb_ca), noise_schedule(times[:-1, 1], cfg.local_latents)), -1)
    start = cfg.num_steps - cfg.sampling_steps
    return times[start:], gt[start:], jnp.asarray(cfg.depths()[start:])


class RFD4Trajectory(eqx.Module):
    model: RFD4
    features: dict[str, Array]
    times: Array
    gt: Array
    depths: Array
    design_rows: Array
    target_rows: Array
    group_masks: Array
    molecule_ids: Array
    cfg: SamplerConfig = eqx.field(static=True)
    guidance: Guidance | None = None
    inverse_ca: Array | None = None
    inverse_center: Array | None = None
    partial_center: Array | None = None
    spatial: ResolvedSampling | None = None

    @property
    def num_steps(self) -> int:
        return self.times.shape[0] - 1

    def _emit(self) -> tuple[Array, Array]:
        ca = self.features["padding_mask"] & ~self.features["is_in_context_conditioning"]
        return ca, ca & self.features["supports_local_latent"]

    def _ca_noise(self, a: PRNGKeyArray, b: PRNGKeyArray) -> Array:
        # Per-molecule x_0 offsets, excluding absolute-coordinate-conditioned tokens.
        offsets = jax.random.normal(b, (self.molecule_ids.shape[0], 3)) * self.model.cfg.stochastic_centering_scale
        return ca_noise(
            jax.random.normal(a, (len(self.features["padding_mask"]), 3)),
            offsets,
            self.features,
            self.molecule_ids,
            zero_com=self.model.cfg.zero_com_noise,
        )

    def _target_ca(self) -> Array:
        return jnp.where(self._emit()[0][:, None], self.features["coords_nm"][:, 1], 0)

    def _inverse_marginal(self, t: Array, *, key: PRNGKeyArray) -> Array:
        def corrupt(_: None) -> Array:
            a, b = jax.random.split(key)
            return forward_marginal(self._target_ca(), self._ca_noise(a, b), t, self._emit()[0])

        return jax.lax.cond(t < 1, corrupt, lambda _: self._target_ca(), None)

    def init(self, *, key: PRNGKeyArray) -> FlowState:
        a, b, c, d = jax.random.split(key, 4)
        ca_mask, latent_mask = self._emit()
        n = ca_mask.shape[0]
        ca = self._ca_noise(a, b)
        if self.cfg.inverse_folding:
            ca = forward_marginal(self._target_ca(), ca, self.times[0, 0], ca_mask)
        latents = jax.random.normal(c, (n, self.model.cfg.nn.latent_dim)) * latent_mask[:, None]
        spatial_state = None
        if self.cfg.partial_trajectory_fraction_steps is not None or (
            self.spatial is not None and self.spatial.requires_seed
        ):
            encoder_key, d = jax.random.split(d)
            clean = self.model.autoencoder.encoder(self.features, key=encoder_key)["z_latent"]
            if self.spatial is not None and self.spatial.holds_tokens:
                spatial_state = SpatialState(clean, ca, latents)
            ca = forward_marginal(self.features["coords_nm"][:, 1], ca, self.times[0, 0], ca_mask)
            latents = forward_marginal(clean, latents, self.times[0, 1], latent_mask)
        return FlowState(
            ca, latents, jnp.zeros((n, self.model.cfg.nn.n_residue_types)), jnp.zeros((n, n)), spatial_state, d
        )

    def _clean(self, state: FlowState, step: Array, velocities: tuple[Array, Array]) -> list[Array]:
        clean = [
            (x + (1 - self.times[step, i]) * v) * mask[:, None]
            for i, (x, v, mask) in enumerate(
                zip((state.bb_ca, state.local_latents), velocities, self._emit(), strict=True)
            )
        ]
        if self.cfg.inverse_folding:
            clean[0] = self._target_ca()
        if state.spatial is not None:
            assert self.spatial is not None
            sources = (self.features["coords_nm"][:, 1], state.spatial.clean_latents)
            clean = [
                jnp.where((step < self.spatial.release_steps[:, i, None]), source, x)
                for i, (source, x) in enumerate(zip(sources, clean, strict=True))
            ]
        return clean

    def _sequence_logits(self, output: dict, state: FlowState, step: Array) -> Array:
        logits = output.get("sequence", {}).get("logits", state.sequence_logits).astype(state.sequence_logits.dtype)
        if state.spatial is not None:
            assert self.spatial is not None
            # A held latent represents its input identity, including when a coarse
            # scoring rollout reaches the end before visiting its release point.
            source = jax.nn.one_hot(self.features["residue_type"], logits.shape[-1])
            held = step < self.spatial.release_steps[:, 1, None]
            logits = jnp.where(held, jnp.where(source != 0, 1e4, -1e4), logits)
        return logits

    def _predict(self, state: FlowState, step: Array) -> dict[str, Any]:
        features = randomize_groups(self.features, key=state.feature_key)
        batch = {
            **features,
            "x_t": {"bb_ca": state.bb_ca, "local_latents": state.local_latents},
            "t": {"bb_ca": self.times[step, 0], "local_latents": self.times[step, 1]},
            "condition_on_recycle_remaining": self.cfg.condition_on_recycle_remaining,
        }
        return self.model.nn(batch, recycling_steps=self.depths[step] - 1)

    def _velocity(self, output: dict, state: FlowState, step: Array) -> tuple[Array, Array]:
        result = []
        for i, (name, x) in enumerate((("bb_ca", state.bb_ca), ("local_latents", state.local_latents))):
            out = output[name]
            result.append(out["v"] if "v" in out else (out["x_1"] - x) / (1 - self.times[step, i] + 1e-5))
        return result[0], result[1]

    def _step(self, state: FlowState, step: Array, next_times: Array, *, key: PRNGKeyArray) -> FlowState:
        output = self._predict(state, step)
        velocities = self._velocity(output, state, step)
        keys = jax.random.split(jax.random.fold_in(key, step), 3)
        result = []
        for i, (x, v, mask, cfg) in enumerate(
            zip(
                (state.bb_ca, state.local_latents),
                velocities,
                self._emit(),
                (self.cfg.bb_ca, self.cfg.local_latents),
                strict=True,
            )
        ):
            if self.cfg.inverse_folding and i == 0:
                result.append(x)
                continue
            noise = jax.random.normal(keys[i], x.shape)
            temperature = {} if self.spatial is None else self.spatial.temperatures(i)
            gt = self.gt[step, i] if self.spatial is None else noise_schedule(self.times[step, i], cfg, **temperature)
            result.append(
                simulation_step(
                    x, v, self.times[step, i], next_times[i] - self.times[step, i], gt, mask, noise, cfg, **temperature
                )
            )
        sequence_logits = self._sequence_logits(output, state, step)
        insertion_logits = (
            output.get("insertion", {}).get("logits", state.insertion_logits).astype(state.insertion_logits.dtype)
        )
        if self.guidance is not None:
            clean_ca, clean_latents = self._clean(state, step, velocities)

            def decode(ca: Array, latents: Array) -> dict[str, Array]:
                return self._decode(state._replace(bb_ca=ca, local_latents=latents, sequence_logits=sequence_logits))

            deltas = self.guidance.delta(
                clean_ca,
                clean_latents,
                features=self.features,
                design_rows=self.design_rows,
                target_rows=self.target_rows,
                times=self.times[step],
                decode=decode,
                # Preserve the unguided sampler's noise and feature-randomization streams.
                key=jax.random.fold_in(keys[2], 0),
            )
            result = [(x + delta) * mask[:, None] for x, delta, mask in zip(result, deltas, self._emit(), strict=True)]
        if self.cfg.inverse_folding:
            result[0] = self._inverse_marginal(next_times[0], key=keys[0])
        if state.spatial is not None:
            assert self.spatial is not None
            for i, (source, noise, mask) in enumerate(
                zip(
                    (self.features["coords_nm"][:, 1], state.spatial.clean_latents),
                    (state.spatial.ca_noise, state.spatial.latent_noise),
                    self._emit(),
                    strict=True,
                )
            ):
                held = step < self.spatial.release_steps[:, i, None]
                known = forward_marginal(source, noise, next_times[i], mask)
                result[i] = jnp.where(held, known, result[i])
        return FlowState(result[0], result[1], sequence_logits, insertion_logits, state.spatial, keys[2])

    def advance(self, state: FlowState, start: Array, stop: Array, *, key: PRNGKeyArray) -> FlowState:
        return jax.lax.fori_loop(start, stop, lambda i, x: self._step(x, i, self.times[i + 1], key=key), state)

    def denoised(self, state: FlowState, step: Array) -> RFD4Sample:
        output = self._predict(state, step)
        v_ca, v_latent = self._velocity(output, state, step)
        clean_ca, clean_latents = self._clean(state, step, (v_ca, v_latent))
        clean = FlowState(
            clean_ca,
            clean_latents,
            self._sequence_logits(output, state, step),
            output.get("insertion", {}).get("logits", state.insertion_logits),
            state.spatial,
            state.feature_key,
        )
        return self.output(clean)

    def lookahead(self, state: FlowState, step: Array, *, key: PRNGKeyArray, num_steps: int) -> RFD4Sample:
        remaining = self.num_steps - step
        count = jnp.minimum(num_steps, remaining)

        def advance(i: Array, x: FlowState) -> FlowState:
            index = step + i * remaining // count
            next_index = step + (i + 1) * remaining // count
            return self._step(x, index, self.times[next_index], key=key)

        return self.output(jax.lax.fori_loop(0, count, advance, state))

    def _decode(self, state: FlowState) -> dict[str, Array]:
        ca = self._target_ca() if self.cfg.inverse_folding else state.bb_ca
        batch = {**self.features, "z_latent": state.local_latents, "ca_coors_nm": ca}
        if self.cfg.condition_decoder_on_sequence_prediction:
            allowed = jnp.asarray(ALLOWED_RESIDUES)[batch["token_type"]]
            residue = jnp.argmax(jnp.where(allowed, state.sequence_logits, jnp.finfo(jnp.float32).min), -1)
            batch[C_SEQ] = jnp.where(batch[C_SEQ] != 0, batch[C_SEQ], residue)
        decoded = self.model.autoencoder.decode(batch)
        coords, mask, residue = decoded["coors_nm"] * 10, decoded["atom_mask"], decoded["residue_type"]
        emit = decoded["emit_mask"]
        # Preserve the generated representative atom for non-latent tokens.
        context = self.features["is_in_context_conditioning"] & self.features["padding_mask"]
        coords = jnp.where(context[:, None, None], self.features["coords"], coords)
        mask = jnp.where(context[:, None], self.features["atom37_mask"], mask)
        residue = jnp.where(context, self.features["residue_type"], residue)
        reference_only = ~emit & ~context & self.features["padding_mask"]
        coords = coords.at[:, 1].set(jnp.where(reference_only[:, None], ca * 10, coords[:, 1]))
        mask = mask.at[:, 1].set(mask[:, 1] | reference_only)
        residue = jnp.where(reference_only | ~self.features["padding_mask"], -1, residue)
        return {**decoded, "coordinates": coords, "atom_mask": mask, "residue_type": residue}

    def output(self, state: FlowState) -> RFD4Sample:
        decoded = self._decode(state)
        coords, mask, residue = decoded["coordinates"], decoded["atom_mask"], decoded["residue_type"]
        context = self.features["is_in_context_conditioning"] & self.features["padding_mask"]
        # Fixed context establishes the sampling frame even without an explicit
        # coordinate group. Centering is a translation, never a context rotation.
        context_atoms = context[:, None] & self.features["atom37_mask"]
        shift = jnp.sum(
            jnp.where(context_atoms[..., None], self.features["reference_coordinates"] - self.features["coords"], 0),
            axis=(0, 1),
        ) / jnp.maximum(context_atoms.sum(), 1)
        if self.partial_center is not None:
            shift = self.partial_center
        if self.cfg.inverse_folding:
            assert self.inverse_ca is not None
            assert self.inverse_center is not None
            coords = coords + self.inverse_center
            # Restore exact input anchors, avoiding the angstrom/nanometer round trip.
            coords = coords.at[:, 1].set(jnp.where(mask[:, 1, None], self.inverse_ca, coords[:, 1]))
        rmsd = jnp.zeros((0,), jnp.float32)
        if self.group_masks.shape[0]:
            reference = self.features["reference_coordinates"].reshape(-1, 3)
            flat = coords.reshape(-1, 3)

            def aligned(group: Array) -> tuple[Array, Array]:
                weights = (group & mask).reshape(-1).astype(jnp.float32)
                moved = weighted_rigid_align(flat[None], reference[None], weights[None], jnp.ones_like(weights)[None])[
                    0
                ]
                error = jnp.sqrt(
                    (weights * jnp.square(moved - reference).sum(-1)).sum() / jnp.maximum(weights.sum(), 1)
                )
                return moved, error

            placed, rmsd = jax.vmap(aligned)(self.group_masks)
            if not self.cfg.inverse_folding:
                coords = jnp.where(context.any(), coords + shift, placed[0].reshape(coords.shape))
        elif not self.cfg.inverse_folding:
            coords = coords + shift
        if not self.cfg.inverse_folding:
            coords = jnp.where(context[:, None, None], self.features["reference_coordinates"], coords)
        coords = jnp.where(mask[..., None], coords, 0)
        design = residue[self.design_rows]
        shared = jnp.asarray(PROTEIN_TO_SHARED)[jnp.clip(design - 1, 0, 19)]
        sequence = jax.nn.one_hot(jnp.where((design >= 1) & (design <= 20), shared, 20), 20)
        return RFD4Sample(
            sequence,
            coords,
            mask,
            residue,
            rmsd,
            self.features["chain_iid"],
            self.features["residue_index"],
            self.features["insertion_code"],
            {
                **{name: self.features[name] for name in SOURCE_KEYS},
                **{
                    name: self.features[name]
                    for name in ("token_type", "residue_type", "atom37_mask", "ground_truth_element", "charge")
                },
            },
        )


def trajectory(
    model: RFD4 | Pending[RFD4],
    condition: int | Condition | Mapping[str, Any] | AtomArray,
    *,
    key: PRNGKeyArray,
    cfg: SamplerConfig | None = None,
    pad_to: int | None = None,
    guidance: Guidance | None = None,
    spatial: SpatialSampling | None = None,
) -> RFD4Trajectory:
    """key controls condition layout and rotations. The trajectory’s initialization key independently controls starting
    noise.
    """
    cfg = SamplerConfig() if cfg is None else cfg
    if spatial is not None and not isinstance(spatial, SpatialSampling):
        raise TypeError("spatial must be a SpatialSampling instance")
    seeded = cfg.partial_trajectory_fraction_steps is not None or (spatial is not None and spatial.requires_seed)
    if seeded and cfg.inverse_folding:
        raise ValueError("partial diffusion or spatial release times cannot be combined with inverse_folding")
    if isinstance(condition, AtomArray):
        if cfg.inverse_folding:
            features = features_from_backbone(condition, pad_to=pad_to)
        elif seeded:
            features = features_from_partial_structure(condition, pad_to=pad_to)
        else:
            seed = int(np.asarray(jax.random.bits(key, (), dtype=jnp.uint32)))
            features = features_from_structure(condition, pad_to=pad_to, rng=np.random.default_rng(seed))
        rows = features.pop("design_rows")
    elif isinstance(condition, Mapping):
        features = prepare_features(condition, pad_to=pad_to)
        protein = np.flatnonzero(features["padding_mask"] & (features["token_type"] == 0))
        default = (
            protein[features["chain_iid"][protein] == features["chain_iid"][protein[0]]]
            if len(protein)
            else np.empty(0, np.int32)
        )
        rows = np.asarray(condition.get("design_rows", default))
    else:
        seed = int(np.asarray(jax.random.bits(key, (), dtype=jnp.uint32)))
        features = features_from_condition(condition, rng=np.random.default_rng(seed), pad_to=pad_to)
        rows = features.pop("design_rows")
    if rows.ndim != 1 or (len(rows) and not np.issubdtype(rows.dtype, np.integer)):
        raise ValueError("design_rows must be an integer vector")
    if not len(rows):
        rows = rows.astype(np.int32)
    if np.any((rows < 0) | (rows >= len(features["padding_mask"]))):
        raise ValueError("design_rows indexes outside the token array")
    if (
        not features["padding_mask"][rows].all()
        or np.any(features["token_type"][rows] != 0)
        or len(np.unique(rows)) != len(rows)
    ):
        raise ValueError("design_rows must select distinct real protein tokens")
    resolved = resolve_model(model)
    _validate_sampler(resolved, cfg, guidance)
    inverse_ca = inverse_center = None
    if cfg.inverse_folding:
        features, ca, origin = prepare_inverse_folding(features)
        inverse_ca, inverse_center = jnp.asarray(ca), jnp.asarray(origin)
    partial_center = None
    if seeded:
        features, origin = prepare_partial_diffusion(features)
        partial_center = jnp.asarray(origin)
    times, gt, depths = _sampler_schedule(cfg)
    controls = None if spatial is None else resolve_sampling(spatial, features, cfg, np.asarray(times))
    groups = features[C_CRDGRP]
    group_masks = [groups == i for i in np.unique(groups[groups >= 0]) if np.sum(groups == i) >= 3]
    masks = np.stack(group_masks) if group_masks else np.zeros((0, *groups.shape), bool)
    molecules = np.unique(features["molecule_iid"][features["padding_mask"]])
    targets = np.flatnonzero(
        features["padding_mask"]
        & (features["token_type"] == 0)
        & ~np.isin(np.arange(len(features["padding_mask"])), rows)
    )
    return RFD4Trajectory(
        resolved,
        jax.tree.map(jnp.asarray, features),
        times,
        gt,
        depths,
        jnp.asarray(rows, jnp.int32),
        jnp.asarray(targets, jnp.int32),
        jnp.asarray(masks),
        jnp.asarray(molecules),
        cfg,
        guidance,
        inverse_ca,
        inverse_center,
        partial_center,
        controls,
    )
