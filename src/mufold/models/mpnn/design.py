from collections.abc import Callable
from typing import Any, ClassVar, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from tensorferry import Pending

from mufold.design.bias import ResidueProximityBias as ResidueProximityBias
from mufold.design.bias import SidechainProximityBias as SidechainProximityBias
from mufold.design.outputs import OutputRequirements
from mufold.design.structure import LigandContext, OutputLoss, StructureOutput
from mufold.models.mpnn.layers import dec_layer, linear
from mufold.models.mpnn.model import MPNN, _encode
from mufold.weights import resolve_model


def decode_parallel(
    params: dict[str, jax.Array],
    encoded: tuple[jax.Array, jax.Array, jax.Array],
    sequence: jax.Array,
    mask: jax.Array,
    priority: jax.Array,
) -> jax.Array:
    """Teacher-forced log probabilities [N,21] for a soft sequence [N,21]."""
    h_v, h_e, idx = encoded
    h_s = sequence @ params["W_s.weight"]
    h_es = jnp.concatenate((h_e, h_s[idx]), axis=-1)
    h_exv = jnp.concatenate((h_e, jnp.zeros_like(h_e), h_v[idx]), axis=-1)
    rank = jnp.argsort(jnp.argsort(priority, stable=True), stable=True)
    backward = (rank[idx] < rank[:, None]) & mask[:, None]
    forward = (~(rank[idx] < rank[:, None])) & mask[:, None]
    edge_mask = mask[:, None] & mask[idx]
    for layer in range(3):
        h_esv = jnp.concatenate((h_es, h_v[idx]), axis=-1)
        h_esv = backward[..., None] * h_esv + forward[..., None] * h_exv
        h_v = dec_layer(h_v[None], h_esv[None], params, f"decoder_layers.{layer}", mask[None], edge_mask[None])[0]
    return jax.nn.log_softmax(linear(h_v, params, "W_out"), axis=-1)


class InverseFoldingSequenceRecovery(OutputLoss):
    """The fixed and per-structure logit biases use the shared [length, 20] alphabet. The structure bias is recomputed
    once per sampled structure.
    """

    channel: ClassVar[str] = "mpnn"
    params: dict[str, jax.Array]
    kind: str = eqx.field(static=True)
    temp: float
    num_samples: int = eqx.field(static=True)
    jacobi_iterations: int = eqx.field(static=True)
    bias: jax.Array | None
    structure_bias: Callable[[StructureOutput], jax.Array] | None
    use_atom_context: bool = eqx.field(static=True)
    use_sidechain_context: bool = eqx.field(static=True)
    sidechain_anchor_atoms: tuple[tuple[int, int], ...] = eqx.field(static=True)
    sidechain_anchor_distance: float

    def __init__(
        self,
        mpnn: MPNN | Pending[MPNN],
        *,
        temp: float = 0.01,
        num_samples: int = 16,
        jacobi_iterations: int = 10,
        bias: jax.Array | None = None,
        structure_bias: Callable[[StructureOutput], jax.Array] | None = None,
        use_atom_context: bool = True,
        use_sidechain_context: bool = False,
        sidechain_anchor_atoms: tuple[tuple[int, int], ...] = (),
        sidechain_anchor_distance: float = 8.0,
    ) -> None:
        resolved = resolve_model(mpnn)
        if resolved.kind not in ("protein_mpnn", "soluble_mpnn", "ligand_mpnn"):
            raise ValueError("recovery requires a full-backbone ProteinMPNN, SolubleMPNN or LigandMPNN")
        if temp < 0 or num_samples < 1 or jacobi_iterations < 1:
            raise ValueError("require temp >= 0 and positive samples/iterations")
        self.params, self.kind, self.temp = resolved.params, resolved.kind, temp
        self.num_samples, self.jacobi_iterations = num_samples, jacobi_iterations
        self.bias = None if bias is None else jnp.asarray(bias)
        self.structure_bias = structure_bias
        self.use_atom_context = use_atom_context
        self.use_sidechain_context = use_sidechain_context
        if use_sidechain_context and resolved.kind != "ligand_mpnn":
            raise ValueError("side-chain conditioning requires LigandMPNN")
        self.sidechain_anchor_atoms = tuple(tuple(pair) for pair in sidechain_anchor_atoms)
        self.sidechain_anchor_distance = sidechain_anchor_distance
        if self.sidechain_anchor_atoms and not use_sidechain_context:
            raise ValueError("side-chain anchors require use_sidechain_context=True")
        if any(
            len(pair) != 2
            or any(not isinstance(value, (int, np.integer)) or isinstance(value, bool) for value in pair)
            or pair[0] < 0
            or not 2 <= pair[1] <= 118
            for pair in self.sidechain_anchor_atoms
        ):
            raise ValueError("side-chain anchors must be (nonnegative prepared target row, heavy atomic number) pairs")
        if len(set(self.sidechain_anchor_atoms)) != len(self.sidechain_anchor_atoms):
            raise ValueError("side-chain anchor selectors must be unique")
        if not np.isfinite(sidechain_anchor_distance) or sidechain_anchor_distance <= 0:
            raise ValueError("sidechain_anchor_distance must be positive and finite")

    @property
    def requires_structure(self) -> bool:
        return True

    @property
    def requirements(self) -> OutputRequirements:
        required = OutputRequirements(
            backbone=True,
            ligand_context=self.kind == "ligand_mpnn" and self.use_atom_context,
            sidechain_context=self.use_sidechain_context,
        )
        return required | getattr(self.structure_bias, "requirements", OutputRequirements())

    def _recover_samples(self, output: StructureOutput, *, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Stopped hard samples ``[num_samples, L]`` (``-1`` if invalid) and mean ``log_softmax`` ``[L, 20]``."""
        if output.backbone_coordinates is None or output.backbone_mask is None:
            raise ValueError("MPNN recovery requires backbone coordinates and masks")
        rows = output.binder_rows
        if self.bias is not None and self.bias.shape != (rows.size, 20):
            raise ValueError("bias must have shape [L_design,20] in the shared alphabet")
        bias = 0.0 if self.bias is None else self.bias
        if self.structure_bias is not None:
            dynamic_bias = jnp.asarray(self.structure_bias(output))
            if dynamic_bias.shape != (rows.size, 20):
                raise ValueError("structure_bias must return [L_design,20] in the shared alphabet")
            bias = bias + jax.lax.stop_gradient(dynamic_bias)
        coords = jax.lax.stop_gradient(output.backbone_coordinates)
        atom_mask = output.backbone_mask.astype(bool)
        mask = output.token_mask.astype(bool) & atom_mask.all(-1)
        ligand_args = ()
        if self.kind == "ligand_mpnn":
            context = output.ligand_context
            if context is None:
                if self.use_atom_context:
                    raise ValueError("LigandMPNN recovery requires ligand_context, including an empty context")
                context = LigandContext.empty()
            context.validate()
            ligand_mask = context.mask.astype(bool) & jnp.isfinite(context.coordinates).all(-1)
            ligand_mask &= (context.atomic_numbers > 0) & (context.atomic_numbers <= 118)
            n_ligand = context.atomic_numbers.shape[0]
            owners = jnp.full(context.atomic_numbers.shape, -1, jnp.int32)
            if self.use_sidechain_context:
                sidechains = output.sidechain_context
                if sidechains is None:
                    raise ValueError("side-chain conditioning requires sampled sidechain_context")
                sidechains.validate()
                n_tokens = output.full_sequence.shape[0]
                valid_owner = (sidechains.residue_rows >= 0) & (sidechains.residue_rows < n_tokens)
                safe_owner = jnp.clip(sidechains.residue_rows, 0, n_tokens - 1)
                fixed = ~jnp.isin(sidechains.residue_rows, rows)
                real = sidechains.mask.astype(bool) & valid_owner & fixed & output.token_mask[safe_owner].astype(bool)
                real &= jnp.isfinite(sidechains.coordinates).all(-1)
                real &= (sidechains.atomic_numbers > 1) & (sidechains.atomic_numbers <= 118)
                context = LigandContext(
                    jnp.concatenate((context.coordinates, sidechains.coordinates)),
                    jnp.concatenate((context.atomic_numbers, sidechains.atomic_numbers)),
                )
                ligand_mask = jnp.concatenate((ligand_mask, real))
                owners = jnp.concatenate((owners, sidechains.residue_rows))
            # use_atom_context covers the ligand prefix only. Fixed side chains stay.
            if not self.use_atom_context:
                ligand_mask = ligand_mask.at[:n_ligand].set(False)
            # Sanitize masked atoms before distance/type features, so padding
            # NaNs and out-of-range element indices cannot leak into recovery.
            ligand_args = (
                jax.lax.stop_gradient(jnp.where(ligand_mask[:, None], context.coordinates, 0)),
                jnp.where(ligand_mask, context.atomic_numbers, 0),
                ligand_mask,
            )
            if self.use_sidechain_context:
                ligand_args += (owners,)
            if self.sidechain_anchor_atoms:
                n_tokens = output.full_sequence.shape[0]
                if any(row >= n_tokens for row, _ in self.sidechain_anchor_atoms):
                    raise ValueError("side-chain anchor row is outside the prepared token rows")
                selected_atoms = jnp.zeros(owners.shape, bool)
                for row, number in self.sidechain_anchor_atoms:
                    selected_atoms |= (owners == row) & (context.atomic_numbers == number)
                # Selecting a redesigned row, an absent atom, or a non-target
                # protein never reintroduces it as an anchor. Ligand atoms
                # retain owner -1 and cannot match a selector.
                selected_atoms &= ligand_mask & jnp.isin(owners, output.target_rows)
                query = jnp.isin(jnp.arange(n_tokens), rows)
                ligand_args += (query[:, None] & selected_atoms[None], self.sidechain_anchor_distance)
        # The encoder is deterministic. Compute once for all samples/iterations.
        ligand_args = cast(tuple[Any, ...], ligand_args)
        with jax.named_scope("mpnn_encode"):
            encoded = _encode(
                self.params, coords, atom_mask, mask, output.residue_idx, output.asym_id, self.kind, *ligand_args
            )
        full_sequence = output.full_sequence
        # Preserve the unknown channel for fixed noncanonical/masked residues.
        full_sequence = jnp.concatenate((full_sequence, 1 - full_sequence.sum(-1, keepdims=True)), axis=-1)

        def recover(sample_key: jax.Array) -> tuple[jax.Array, jax.Array]:
            order_key, gumbel_key, initial_key = jax.random.split(sample_key, 3)
            priority = jax.random.uniform(order_key, (full_sequence.shape[0],)).at[rows].add(2.0)
            gumbel = jax.random.gumbel(gumbel_key, (rows.size, 20))
            initial = jax.random.randint(initial_key, (rows.size,), 0, 20)
            init_logits = jnp.zeros((rows.size, 20), dtype=jnp.float32)

            def step(carry: tuple[jax.Array, jax.Array], _: None) -> tuple[tuple[jax.Array, jax.Array], None]:
                sequence, _prev_logits = carry
                seq = full_sequence.at[rows].set(jax.nn.one_hot(sequence, 21))
                logits = decode_parallel(self.params, encoded, seq, mask, priority)[rows, :20].astype(jnp.float32)
                return ((logits + bias + self.temp * gumbel).argmax(-1), logits), None

            with jax.named_scope("mpnn_decode"):
                (sequence, final_logits), _ = jax.lax.scan(
                    step, (initial, init_logits), None, length=self.jacobi_iterations
                )
            log_probs = jax.nn.log_softmax(final_logits + bias, axis=-1)
            return sequence, log_probs

        sequences, log_probs = jax.vmap(recover)(jax.random.split(key, self.num_samples))
        # Invalid scores must reach the optimizer's nonfinite check, rather
        # than silently turn into alanine through argmax(NaN). Negative
        # infinity may still exclude amino acids if each row has a valid choice.
        finite_choices = jnp.isfinite(jnp.broadcast_to(bias, (rows.size, 20))).any(-1).all()
        valid_bias = finite_choices & ~(jnp.isnan(bias) | jnp.isposinf(bias)).any()
        safe_sequences = jax.lax.stop_gradient(jnp.where(valid_bias, sequences, -1))
        mean_log_probs = jax.nn.log_softmax(log_probs.mean(0), axis=-1)
        safe_log_probs = jax.lax.stop_gradient(jnp.where(valid_bias, mean_log_probs, jnp.nan))
        return safe_sequences, safe_log_probs

    def recovery_sequences(self, output: StructureOutput, *, key: jax.Array) -> jax.Array:
        """Stopped hard suggestions [num_samples,L]; -1 marks invalid biases."""
        sequences, _ = self._recover_samples(output, key=key)
        return sequences

    def recovery_target_and_log_probs(self, output: StructureOutput, *, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Stopped ``(target, log_probs)`` pair, each ``[L, 20]``, from one MPNN decode pass."""
        sequences, log_probs = self._recover_samples(output, key=key)
        target = jax.nn.one_hot(sequences, 20).mean(0)
        valid = (sequences >= 0).all()
        return (
            jax.lax.stop_gradient(jnp.where(valid, target, jnp.nan)),
            jax.lax.stop_gradient(jnp.where(valid, log_probs, jnp.nan)),
        )

    def recovery_target(self, output: StructureOutput, *, key: jax.Array) -> jax.Array:
        """Stopped [L,20] ensemble target for the existing recovery objective."""
        sequences = self.recovery_sequences(output, key=key)
        target = jax.nn.one_hot(sequences, 20).mean(0)
        return jax.lax.stop_gradient(jnp.where((sequences >= 0).all(), target, jnp.nan))

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        target = self.recovery_target(output, key=key)
        recovery = (target * sequence).sum(-1).mean()
        return -recovery, {"sequence_recovery": recovery}
