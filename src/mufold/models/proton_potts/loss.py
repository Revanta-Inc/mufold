from collections.abc import Sequence
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from tensorferry import Pending

from mufold.alphabet import AMINO_ACIDS
from mufold.design.outputs import OutputRequirements
from mufold.design.structure import OutputLoss, StructureOutput
from mufold.models.proton_potts.alphabet import CANONICAL, DEP_MAP, TOKEN_TO_IDX
from mufold.models.proton_potts.model import PottsContext, ProtonPottsMPNN, expected_energy
from mufold.weights import resolve_model

_PARENTS = ("HIS", "ASP", "GLU")
_BACKGROUND = ("HIS-S", "ASP-D", "GLU-D")


def _token_indices(states: tuple[str, ...]) -> Array:
    tokens = list(range(20))
    for parent, state in zip(_PARENTS, states, strict=True):
        tokens[AMINO_ACIDS.index(CANONICAL[TOKEN_TO_IDX[parent]])] = TOKEN_TO_IDX[state]
    return jnp.asarray(tokens)


class _AcidContext(NamedTuple):
    full_sequence: Array
    complex: PottsContext
    binder: PottsContext
    target: PottsContext
    scale: Array
    valid_binder: Array
    valid_inputs: Array


class AcidOnLoss(OutputLoss):
    """Binding energy is the complex energy minus the separately encoded binder and target energies on the same
    backbone.
    """

    model: ProtonPottsMPNN
    switch_sites: tuple[tuple[int, str], ...] = eqx.field(static=True)
    on_states: tuple[str, ...] = eqx.field(static=True)
    off_states: tuple[str, ...] = eqx.field(static=True)
    on_weight: float
    gap_weight: float
    margin: float
    temperature: float
    identity_weight: float
    normalize: bool = eqx.field(static=True)

    def __init__(
        self,
        model: ProtonPottsMPNN | Pending[ProtonPottsMPNN],
        *,
        switch_sites: Sequence[tuple[int, str]],
        on_states: tuple[str, ...] = _BACKGROUND,
        off_states: tuple[str, ...] = _BACKGROUND,
        on_weight: float = 1.0,
        gap_weight: float = 1.0,
        margin: float = 1.0,
        temperature: float = 1.0,
        identity_weight: float = 1.0,
        normalize: bool = True,
    ) -> None:
        sites = tuple(tuple(site) for site in switch_sites)
        if not sites or any(
            len(site) != 2
            or not isinstance(site[0], (int, np.integer))
            or isinstance(site[0], bool)
            or site[0] < 0
            or site[1] not in DEP_MAP
            for site in sites
        ):
            raise ValueError("switch_sites must contain (nonnegative prepared row, HIS-P/ASP-P/GLU-P) pairs")
        if len({site[0] for site in sites}) != len(sites):
            raise ValueError("switch_sites must use distinct prepared rows")
        for states in (on_states, off_states):
            if len(states) != 3 or any(
                state not in (f"{parent}-P", f"{parent}-S" if parent == "HIS" else f"{parent}-D")
                for parent, state in zip(_PARENTS, states, strict=True)
            ):
                raise ValueError("background states must be explicit His/Asp/Glu protonated or neutral/anion tokens")
        numbers = (on_weight, gap_weight, margin, temperature, identity_weight)
        if not np.isfinite(numbers).all() or min(numbers) < 0 or gap_weight <= 0 or temperature <= 0:
            raise ValueError("weights/margin must be finite and nonnegative; gap_weight/temperature must be positive")
        if not isinstance(normalize, bool):
            raise ValueError("normalize must be a boolean")
        self.model, self.switch_sites = resolve_model(model), sites
        self.on_states, self.off_states = tuple(on_states), tuple(off_states)
        self.on_weight, self.gap_weight, self.margin = on_weight, gap_weight, margin
        self.temperature, self.identity_weight, self.normalize = temperature, identity_weight, normalize

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(backbone=True)

    @property
    def requires_structure(self) -> bool:
        return True

    def _state_indices(self, n: int, states: tuple[str, ...], *, on: bool) -> Array:
        indices = jnp.broadcast_to(_token_indices(states), (n, 20))
        rows = jnp.asarray([row for row, _ in self.switch_sites])
        parents = jnp.asarray([AMINO_ACIDS.index(CANONICAL[TOKEN_TO_IDX[token]]) for _, token in self.switch_sites])
        tokens = jnp.asarray([TOKEN_TO_IDX[token if on else DEP_MAP[token][0]] for _, token in self.switch_sites])
        return indices.at[rows, parents].set(tokens)

    def _distributions(self, full_sequence: Array, states: tuple[str, ...], *, on: bool) -> Array:
        mapping = jax.nn.one_hot(self._state_indices(len(full_sequence), states, on=on), 30)
        q = jnp.einsum("na,nab->nb", full_sequence, mapping)
        # Shared outputs represent a fixed unknown residue as twenty zeros.
        return q.at[:, TOKEN_TO_IDX["UNK"]].set(jnp.maximum(1 - full_sequence.sum(-1), 0))

    def _prepare(self, sequence: Array, output: StructureOutput) -> _AcidContext:
        if output.backbone_coordinates is None or output.backbone_mask is None:
            raise ValueError("AcidOnLoss requires N/CA/C/O backbone coordinates and masks")
        output.conventions.validate()
        n = output.full_sequence.shape[0]
        for name in ("binder_rows", "target_rows"):
            selected_rows = getattr(output, name)
            if selected_rows.ndim != 1 or not np.issubdtype(selected_rows.dtype, np.integer):
                raise ValueError("binder/target rows must be integer vectors")
        if sequence.shape != (output.binder_rows.size, 20):
            raise ValueError("sequence must have shape [L_binder,20]")
        if output.binder_rows.size == 0 or output.target_rows.size == 0:
            raise ValueError("AcidOnLoss requires nonempty binder and target rows")
        if any(row >= n for row, _ in self.switch_sites):
            raise ValueError("switch site is outside the prepared token rows")
        rows = jnp.arange(n)
        binder = jnp.isin(rows, output.binder_rows)
        target = jnp.isin(rows, output.target_rows)
        xyz = jax.lax.stop_gradient(output.backbone_coordinates)
        atoms = output.backbone_mask.astype(bool) & jnp.isfinite(xyz).all(-1)
        valid = output.token_mask.astype(bool) & atoms.all(-1) & (binder | target)
        xyz = jnp.where((atoms & valid[:, None])[..., None], xyz, 0)
        full = jax.lax.stop_gradient(output.full_sequence).at[output.binder_rows].set(sequence)
        selected = jnp.concatenate((output.binder_rows, output.target_rows))
        valid_inputs = ((selected >= 0) & (selected < n)).all()
        # A duplicate would subtract the same isolated residue twice.
        ordered = jnp.sort(selected)
        valid_inputs &= (ordered[1:] != ordered[:-1]).all()
        valid_inputs &= valid[output.binder_rows].any() & valid[output.target_rows].any()
        site_rows = jnp.asarray([row for row, _ in self.switch_sites])
        parents = jnp.asarray([AMINO_ACIDS.index(CANONICAL[TOKEN_TO_IDX[t]]) for _, t in self.switch_sites])
        valid_inputs &= valid[site_rows].all()
        valid_inputs &= (binder[site_rows] | (full[site_rows, parents] >= 1 - 1e-5)).all()
        # MPS cannot lower Python callbacks (including eqx.error_if's raise
        # mode). Nonfinite scores propagate to the optimizer's host check.
        full = jnp.where(valid_inputs, full, jnp.nan)

        def encode(selected: Array) -> PottsContext:
            context = self.model.encode_arrays(
                xyz[selected], atoms[selected], valid[selected], output.residue_idx[selected], output.asym_id[selected]
            )
            return jax.tree.map(jax.lax.stop_gradient, context)

        scale = jnp.maximum(valid[output.binder_rows].sum(), 1) if self.normalize else jnp.asarray(1)
        return _AcidContext(
            full,
            encode(rows),
            encode(output.binder_rows),
            encode(output.target_rows),
            scale,
            valid[output.binder_rows],
            valid_inputs,
        )

    def _identity(self, full_sequence: Array) -> Array:
        rows = jnp.asarray([row for row, _ in self.switch_sites])
        parents = jnp.asarray([AMINO_ACIDS.index(CANONICAL[TOKEN_TO_IDX[t]]) for _, t in self.switch_sites])
        return (1 - full_sequence[rows, parents]).mean()

    def _objective(self, on_energy: Array, off_energy: Array, identity: Array) -> tuple[Array, Array, Array]:
        gap = off_energy - on_energy
        penalty = self.temperature * jax.nn.softplus((self.margin - gap) / self.temperature)
        loss = self.on_weight * on_energy + self.gap_weight * penalty + self.identity_weight * identity
        return loss, gap, penalty

    def __call__(self, sequence: Array, output: StructureOutput, *, key: Array) -> tuple[Array, dict[str, Array]]:
        del key
        context = self._prepare(sequence, output)

        def binding(q: Array) -> Array:
            return (
                expected_energy(context.complex, q)
                - expected_energy(context.binder, q[output.binder_rows])
                - expected_energy(context.target, q[output.target_rows])
            ) / context.scale

        on_energy = binding(self._distributions(context.full_sequence, self.on_states, on=True))
        off_energy = binding(self._distributions(context.full_sequence, self.off_states, on=False))
        identity = self._identity(context.full_sequence)
        loss, gap, penalty = self._objective(on_energy, off_energy, identity)
        return loss, {
            "acid_on_binding_energy": on_energy,
            "acid_off_binding_energy": off_energy,
            "acid_binding_gap": gap,
            "acid_gap_penalty": penalty,
            "acid_switch_identity_loss": identity,
            "acid_on_loss": loss,
            "acid_valid_inputs": context.valid_inputs,
        }

    def mutation_deltas(self, sequence: Array, output: StructureOutput) -> Array:
        """Exact loss changes [L_binder,20] for single-row one-hot substitutions."""
        context = self._prepare(sequence, output)
        full = context.full_sequence

        def binding_mutations(states: tuple[str, ...], *, on: bool) -> tuple[Array, Array]:
            q = self._distributions(full, states, on=on)
            complex_energy, complex_potential = jax.value_and_grad(expected_energy, argnums=1)(context.complex, q)
            binder_energy, binder_potential = jax.value_and_grad(expected_energy, argnums=1)(
                context.binder, q[output.binder_rows]
            )
            target_energy = expected_energy(context.target, q[output.target_rows])
            binding = (complex_energy - binder_energy - target_energy) / context.scale
            potential = (complex_potential[output.binder_rows] - binder_potential) / context.scale
            tokens = self._state_indices(len(full), states, on=on)[output.binder_rows]
            candidates = jnp.take_along_axis(potential, tokens, axis=-1)
            baseline = (potential * q[output.binder_rows]).sum(-1, keepdims=True)
            return binding, candidates - baseline

        on_energy, on_deltas = binding_mutations(self.on_states, on=True)
        off_energy, off_deltas = binding_mutations(self.off_states, on=False)
        identity = self._identity(full)
        site_rows = jnp.asarray([row for row, _ in self.switch_sites])
        parents = jnp.asarray([AMINO_ACIDS.index(CANONICAL[TOKEN_TO_IDX[t]]) for _, t in self.switch_sites])
        # A mutation changes at most one selected site's parent probability.
        changed_identity = full[site_rows, parents, None] - jax.nn.one_hot(parents, 20)
        matches = output.binder_rows[:, None] == site_rows[None]
        identity_deltas = matches.astype(full.dtype) @ changed_identity / len(self.switch_sites)
        baseline, _, _ = self._objective(on_energy, off_energy, identity)
        candidates, _, _ = self._objective(on_energy + on_deltas, off_energy + off_deltas, identity + identity_deltas)
        deltas = jnp.where(context.valid_binder[:, None], candidates - baseline, 0.0)
        return jnp.where(context.valid_inputs, deltas, jnp.nan)
