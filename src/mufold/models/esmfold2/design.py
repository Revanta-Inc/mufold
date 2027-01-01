from collections.abc import Sequence
from typing import Any, Literal, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from tensorferry import Pending

from mufold.convert import check_weight_precision
from mufold.design.bias import ResidueProximityBias as ResidueProximityBias
from mufold.design.confidence import StructureAtomLayout
from mufold.design.evaluation import (
    EvaluationOptions,
    GradientPolicy,
    StructureDesignLoss,
    Unset,
    evaluation_options,
    gradient_policy,
)
from mufold.design.inputs import design_target_rows
from mufold.design.outputs import OutputCapabilities, OutputRequirements
from mufold.design.structure import LigandContext, OutputLoss, SidechainContext, StructureOutput
from mufold.models.esmc.model import EsmcModel
from mufold.models.esmfold2.design_features import AA_RES_TYPES, ESMC_VOCAB, ESMFold2DesignFeatures, soft_lm_tokens
from mufold.models.esmfold2.model.common import TrunkDraws
from mufold.models.esmfold2.model.experimental import ESMFold2Experimental
from mufold.models.esmfold2.model.heads import (
    PAE_RANGE,
    ConfidenceHead,
    bin_centers,
    distogram_bin_centers,
    distogram_boundaries,
)
from mufold.models.esmfold2.model.lm import lm_hidden_states
from mufold.models.esmfold2.model.release import ESMFold2
from mufold.models.esmfold2.model.sampler import draw_sampler_noise
from mufold.nn.kernels import TriangleKernel, check_kernel
from mufold.nn.precision import Precision, autocast, precision_dtype, resolve_precision
from mufold.weights import resolve_model

__all__ = [
    "DESIGN_DEFAULTS",
    "ESMFold2DesignLoss",
    "distogram_bin_centers",
    "distogram_boundaries",
    "pae_bin_centers",
]

type Model = ESMFold2Experimental | ESMFold2
type DesignLmInput = Literal["soft", "hard", "straight_through"]

DESIGN_DEFAULTS = EvaluationOptions(recycling_steps=1, sampling_steps=20, num_samples=1)


def _scale_gradient(x: jax.Array, scale: float) -> jax.Array:
    """Identity in the forward pass; multiplies the backward cotangent by ``scale``."""
    if scale == 1.0:
        return x
    if scale == 0.0:
        return jax.lax.stop_gradient(x)
    return scale * x + (1.0 - scale) * jax.lax.stop_gradient(x)


class CachedFixedLm(eqx.Module):
    """Precomputed ESM-C hidden states for fixed chains paired with the mutable chain's compact slice.

    ESM-C attends strictly within each chain (`sequence_id`), so fixed chains' states never change across design
    steps. Retaining each slice's packed ``position_ids`` preserves exact RoPE parity with the packed complex.
    """

    base_states: jax.Array | None
    mutable_input_ids: jax.Array
    mutable_sequence_id: jax.Array
    mutable_position_ids: jax.Array
    mutable_binder_positions: jax.Array
    mutable_token_rows: jax.Array
    mutable_token_lm_index: jax.Array
    n_tokens: int = eqx.field(static=True)

    @classmethod
    def build(
        cls,
        esmc: EsmcModel,
        lm_input_ids: jax.Array,
        lm_sequence_id: jax.Array,
        token_lm_index: jax.Array,
        binder_lm_positions: jax.Array,
        *,
        lm_input: DesignLmInput,
        precision: Precision | None,
    ) -> Self:
        ids = np.asarray(lm_input_ids, dtype=np.int32)
        seq_id = np.asarray(lm_sequence_id, dtype=np.int32)
        tok_idx = np.asarray(token_lm_index, dtype=np.int32)
        binder_pos = np.asarray(binder_lm_positions, dtype=np.int32)
        if binder_pos.size == 0:
            raise ValueError("expected at least one mutable binder position")
        lm_len, n_tokens = len(ids), len(tok_idx)

        mutable_seq_ids = np.unique(seq_id[binder_pos])
        if np.any(mutable_seq_ids < 0):
            raise ValueError("every mutable binder position must belong to a non-padding ESM-C chain")
        is_mutable = np.isin(seq_id, mutable_seq_ids)
        mutable_pos = np.flatnonzero(is_mutable).astype(np.int32)
        fixed_pos = np.flatnonzero((seq_id >= 0) & ~is_mutable).astype(np.int32)

        def remap(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            lookup = np.full(lm_len, -1, dtype=np.int32)
            lookup[positions] = np.arange(len(positions), dtype=np.int32)
            return lookup, np.where(tok_idx >= 0, lookup[np.maximum(tok_idx, 0)], -1).astype(np.int32)

        old_to_mut, mapped_mut = remap(mutable_pos)
        mutable_token_rows = np.flatnonzero(mapped_mut >= 0).astype(np.int32)

        base_states: jax.Array | None = None
        if fixed_pos.size:
            _, fixed_tok_idx = remap(fixed_pos)
            if np.any(fixed_tok_idx >= 0):
                base_states = lm_hidden_states(
                    esmc,
                    jnp.asarray(ids[fixed_pos], jnp.int32),
                    jnp.asarray(seq_id[fixed_pos], jnp.int32),
                    jnp.asarray(fixed_tok_idx, jnp.int32),
                    position_ids=jnp.asarray(fixed_pos, jnp.int32),
                    precision=precision if lm_input == "hard" else "fp32",
                )

        return cls(
            base_states=base_states,
            mutable_input_ids=jnp.asarray(ids[mutable_pos], jnp.int32),
            mutable_sequence_id=jnp.asarray(seq_id[mutable_pos], jnp.int32),
            mutable_position_ids=jnp.asarray(mutable_pos, jnp.int32),
            mutable_binder_positions=jnp.asarray(old_to_mut[binder_pos], jnp.int32),
            mutable_token_rows=jnp.asarray(mutable_token_rows, jnp.int32),
            mutable_token_lm_index=jnp.asarray(mapped_mut[mutable_token_rows], jnp.int32),
            n_tokens=n_tokens,
        )

    def states(
        self,
        esmc: EsmcModel,
        sequence: jax.Array,
        *,
        lm_input: DesignLmInput,
        precision: Precision | None,
        remat: bool = False,
        lm_grad_scale: float = 1.0,
    ) -> jax.Array:
        if sequence.shape != (len(self.mutable_binder_positions), 20):
            raise ValueError("expected [L_design,20] sequence probabilities")
        soft = lm_input != "hard"
        tokens = soft_lm_tokens(
            self.mutable_input_ids,
            self.mutable_binder_positions,
            sequence,
            soft=soft,
            straight_through=(lm_input == "straight_through"),
        )
        # Differentiating through 80-layer ESM-C in bf16 amplifies soft-input cotangents by >16x;
        # run ESM-C compute in fp32 (weights stay bf16) when backpropagating through it.
        mut_states = lm_hidden_states(
            esmc,
            self.mutable_input_ids if soft else tokens,
            self.mutable_sequence_id,
            self.mutable_token_lm_index,
            remat=remat and soft,
            soft_tokens=tokens if soft else None,
            position_ids=self.mutable_position_ids,
            precision="fp32" if soft else precision,
        )
        if soft:
            mut_states = _scale_gradient(mut_states, lm_grad_scale)
        if self.base_states is None:
            if len(self.mutable_token_rows) == self.n_tokens:
                return mut_states
            base = jnp.zeros((self.n_tokens, *mut_states.shape[1:]), dtype=mut_states.dtype)
        else:
            base = self.base_states.astype(mut_states.dtype)
        return base.at[self.mutable_token_rows].set(mut_states)


def soft_alignment(model: Model) -> bool:
    return model.config.type == "release" and model.msa_encoder is not None


def pae_bin_centers(n_bins: int) -> np.ndarray:
    return bin_centers(n_bins, *PAE_RANGE)


class ESMFold2DesignLoss(StructureDesignLoss):
    """The model must have its ESM-C encoder attached. Contact objectives need only the trunk and distogram head."""

    model: Model
    features: ESMFold2DesignFeatures
    output_loss: OutputLoss
    target_rows: jax.Array
    distogram_bins: jax.Array
    distogram_boundaries: jax.Array
    fixed_lm: CachedFixedLm
    lm_dropout: float | None = eqx.field(static=True)
    lm_input: DesignLmInput = eqx.field(static=True)
    lm_grad_scale: float = eqx.field(static=True)
    plddt_token_atom: Literal["ca", "contact"] = eqx.field(static=True)
    kernel: TriangleKernel = eqx.field(static=True)
    trunk_precision: Precision = eqx.field(static=True)

    def __init__(
        self,
        model: Model | Pending[Model],
        features: ESMFold2DesignFeatures,
        *,
        output_loss: OutputLoss,
        target_rows: Sequence[int] | np.ndarray | None = None,
        recycling_steps: int | Unset = Unset.DEFAULT,
        stop_recycling_gradient: bool | None = None,
        remat: bool | Unset = Unset.DEFAULT,
        batch_size: int | Unset | None = Unset.DEFAULT,
        sampling_steps: int | Unset = Unset.DEFAULT,
        num_samples: int | Unset = Unset.DEFAULT,
        coordinate_gradients: bool | None = None,
        plddt_token_atom: Literal["ca", "contact"] = "ca",
        kernel: TriangleKernel = "auto",
        trunk_precision: Precision | None = None,
        lm_dropout: float | None = None,
        lm_input: DesignLmInput = "hard",
        lm_grad_scale: float = 1.0,
        evaluation: EvaluationOptions | None = None,
        gradients: GradientPolicy | None = None,
    ) -> None:
        resolved = resolve_model(model)
        if not isinstance(resolved, ESMFold2Experimental | ESMFold2):
            raise TypeError("model must be an ESMFold2Experimental or ESMFold2")
        if resolved.esmc is None:
            raise ValueError("design needs the model's ESM-C (load_model(esmc=...)): the binder's tokens enter it")
        if resolved.esmc.config.vocab_size != ESMC_VOCAB:
            raise ValueError(f"design expects an ESM-C with a {ESMC_VOCAB}-token vocabulary")
        check_kernel(kernel)
        trunk_precision = resolve_precision(trunk_precision, allow_cpu_bf16=True)
        if plddt_token_atom not in ("ca", "contact"):
            raise ValueError("invalid plddt_token_atom")
        if lm_input not in ("soft", "hard", "straight_through"):
            raise ValueError("lm_input must be 'soft', 'hard', or 'straight_through'")
        if lm_dropout is not None and not 0.0 <= lm_dropout < 1.0:
            raise ValueError("lm_dropout must be None or in [0, 1)")
        if isinstance(lm_grad_scale, bool) or not np.isfinite(lm_grad_scale) or lm_grad_scale < 0.0:
            raise ValueError("lm_grad_scale must be finite and nonnegative")
        self.kernel, self.plddt_token_atom, self.lm_input, self.lm_dropout, self.lm_grad_scale = (
            kernel,
            plddt_token_atom,
            lm_input,
            lm_dropout,
            float(lm_grad_scale),
        )
        self.trunk_precision = trunk_precision
        self.evaluation = evaluation_options(
            evaluation,
            defaults=DESIGN_DEFAULTS,
            recycling_steps=recycling_steps,
            sampling_steps=sampling_steps,
            num_samples=num_samples,
            batch_size=batch_size,
            remat=remat,
        )
        self.gradients = gradient_policy(
            gradients,
            defaults=GradientPolicy(),
            stop_recycling_gradient=stop_recycling_gradient,
            coordinate_gradients=coordinate_gradients,
        )
        rows = design_target_rows(features.n_tokens, features.binder_rows, target_rows)
        if resolved.config.lm_d_model != resolved.esmc.config.hidden_size:
            raise ValueError("the fold model's lm_d_model does not match its ESM-C's hidden size")
        self.model, self.features, self.output_loss = resolved, features, output_loss
        check_weight_precision(resolved.folding_trunk, self.trunk_precision)
        self.target_rows = jnp.asarray(rows, jnp.int32)
        kind, n_bins = resolved.config.type, resolved.config.structure_head.distogram_bins
        self.distogram_bins = jnp.asarray(distogram_bin_centers(kind, n_bins))
        self.distogram_boundaries = jnp.asarray(distogram_boundaries(kind, n_bins))
        self.validate_requirements()
        self.validate_cutoffs()
        self.fixed_lm = CachedFixedLm.build(
            resolved.esmc,
            features.lm_input_ids,
            features.lm_sequence_id,
            features.token_lm_index,
            features.lm_binder_positions,
            lm_input=self.lm_input,
            precision=self.trunk_precision,
        )

    def validate_cutoffs(self) -> None:
        """Refuse a distogram cutoff above the last finite bin boundary, at construction (not under `jit`)."""
        kind, n_bins = self.model.config.type, self.model.config.structure_head.distogram_bins
        last = float(distogram_boundaries(kind, n_bins)[-1])
        too_far: set[float] = set()
        for cutoff in self.output_loss.distogram_cutoffs:
            try:
                if float(cutoff) > last:
                    too_far.add(float(cutoff))
            except jax.errors.ConcretizationTypeError:  # built under jit with a traced cutoff: nothing to check
                continue
        if too_far:
            raise ValueError(
                f"distogram cutoffs {sorted(too_far)} A exceed the {kind} model's last finite bin boundary, "
                f"{last:g} A: its last bin is open-ended, so a contact term could not tell contact from far. "
                f"Use a cutoff of at most {last:g} A (for ESMFoldInterContact, contact_distance=20.0)"
            )

    @property
    def terms(self) -> OutputLoss:
        return self.output_loss

    @property
    def design_length(self) -> int:
        return self.features.design_length

    @property
    def capabilities(self) -> OutputCapabilities:
        confidence = self.model.confidence_head is not None
        return OutputCapabilities(
            OutputRequirements(
                distogram=True,
                backbone=True,
                coordinates=True,
                ligand_context=True,
                sidechain_context=True,
                plddt_token=confidence,
                plddt_atom=confidence,
                plddt_ca=confidence,
                plddt_contact_rep=confidence,
                pae=confidence,
                pae_logits=confidence,
                pde=isinstance(self.model.confidence_head, ConfidenceHead),
            )
        )

    @property
    def soft_msa(self) -> bool:
        return soft_alignment(self.model)

    def sequence_inputs(self, sequence: jax.Array) -> dict[str, jax.Array]:
        f = self.features(sequence)
        alignment = f.pop("alignment")
        if self.soft_msa:
            mask = f["token_attention_mask"][None]
            f = f | {"msa": alignment[None], "msa_attention_mask": mask}
        return f

    def language_model_states(self, sequence: jax.Array) -> jax.Array:
        """ESM-C hidden states ``[n, layers + 1, d_model]`` of the design (hard ids, soft, or straight-through)."""
        assert self.model.esmc is not None
        return self.fixed_lm.states(
            self.model.esmc,
            sequence,
            lm_input=self.lm_input,
            precision=self.trunk_precision,
            remat=self.remat,
            lm_grad_scale=self.lm_grad_scale,
        )

    def trunk_draws(self, key: jax.Array) -> TrunkDraws:
        """The trunk's random draws for one design (the LM dropout mask, the release recurrence's initial state)."""
        return self.model.draw_trunk(
            key,
            self.features.n_tokens,
            msa_depth=1 if self.soft_msa else None,
            num_loops=self.recycling_steps,
            lm_dropout=self.lm_dropout,
        )

    def trunk(self, sequence: jax.Array, /, *, key: jax.Array) -> tuple[dict[str, jax.Array], Any, jax.Array]:
        """Embedded inputs and the pair stream after `recycling_steps + 1` passes."""
        f = self.sequence_inputs(sequence)
        inputs = self.model.embed_inputs(f)
        z = self.model.trunk(
            f,
            inputs,
            self.language_model_states(sequence),
            self.trunk_draws(key),
            num_loops=self.recycling_steps,
            lm_dropout=self.lm_dropout,
            kernel=self.kernel,
            remat=self.remat,
            stop_recycling_gradient=self.stop_recycling_gradient,
            precision=self.trunk_precision,
        )
        return f, inputs, z

    def atom_layout(self, state: Any) -> StructureAtomLayout:
        f = state[0]
        return StructureAtomLayout.from_features(
            f["atom_to_token"], f["ref_atom_name_chars"], f["atom_attention_mask"], f["token_attention_mask"]
        )

    def sample(self, state: Any, *, key: jax.Array) -> jax.Array:
        """[S,A,3] structures sharing a trunk; masked atoms are zero."""
        f, inputs, z = self.gradients.sampling_inputs(state)
        schedule = self.model.structure_head.schedule(self.sampling_steps)
        draws = draw_sampler_noise(key, schedule.num_steps, self.features.atom_capacity, self.num_samples)
        remat = self.remat and self.gradients.coordinate_gradients
        with autocast(precision_dtype(self.trunk_precision)):
            coords = self.model.sample_structures(f, inputs, z, schedule, draws, batch_size=1, remat=remat)
        coords = jnp.where(f["atom_attention_mask"][None, :, None], coords, 0)
        return self.gradients.coordinates(coords)

    def output(self, state: Any, coordinates: jax.Array | None, *, requirements: OutputRequirements) -> StructureOutput:
        """Evaluate only the requested stages on one structure's ``[A,3]`` coordinates."""
        self.capabilities.validate(requirements)
        f, inputs, z = state
        fields: dict[str, Any] = {
            "distogram_logits": self.model.distogram(z) if requirements.distogram else None,
            "distogram_bins": self.distogram_bins if requirements.distogram else None,
            "distogram_boundaries": self.distogram_boundaries if requirements.distogram else None,
            "full_sequence": f["res_type"][:, jnp.asarray(AA_RES_TYPES)],
            "residue_idx": f["residue_index"],
            "asym_id": f["asym_id"],
            "token_mask": f["token_attention_mask"],
            "binder_rows": self.features.binder_rows,
            "target_rows": self.target_rows,
        }
        if requirements.structure:
            if coordinates is None:
                raise ValueError("structure outputs require sampled coordinates")
            coords = self.gradients.coordinates(coordinates)
            fields |= self._structure_fields(f, coords, requirements)
            if requirements.confidence:
                fields |= self._confidence_fields(f, inputs, z, coords, requirements)
        return StructureOutput(**fields)

    def _structure_fields(
        self, f: dict[str, jax.Array], coords: jax.Array, requirements: OutputRequirements
    ) -> dict[str, Any]:
        feats = self.features
        backbone = jnp.where(feats.backbone_mask[..., None], coords[feats.backbone_indices], 0)
        fields: dict[str, Any] = {
            "structure_coordinates": coords,
            "structure_mask": f["atom_attention_mask"],
            "backbone_coordinates": backbone,
            "backbone_mask": feats.backbone_mask,
        }
        if requirements.ligand_context:
            # An atom of an element the featurizer does not know (atomic number 0) is not part of the context.
            numbers = feats.ligand_atomic_numbers
            fields["ligand_context"] = LigandContext(coords[feats.ligand_atoms], numbers, numbers > 0)
        if requirements.sidechain_context:
            # The atoms of complete protein residues; a binder residue's are those of its rounded type.
            owners = f["atom_to_token"]
            protein = f["atom_attention_mask"] & feats.backbone_mask[owners, 0]
            fields["sidechain_context"] = SidechainContext.from_atom_features(
                coords, f["ref_element"], owners, f["ref_atom_name_chars"], protein
            )
        return fields

    def _confidence_fields(
        self, f: dict[str, jax.Array], inputs: Any, z: jax.Array, coords: jax.Array, requirements: OutputRequirements
    ) -> dict[str, Any]:
        """The confidence head on one structure: pLDDT (of CA and of the contact representative), PAE, and PDE."""
        feats = self.features
        confidence = self.model.score(
            f,
            inputs,
            z,
            coords[None],
            f["intra_token_idx"],
            kernel=self.kernel,
            remat=self.remat,
            trunk_dtype=precision_dtype(self.trunk_precision),
        )
        fields: dict[str, Any] = {}
        if (
            requirements.plddt_token
            or requirements.plddt_atom
            or requirements.plddt_ca
            or requirements.plddt_contact_rep
        ):
            atom_plddt = confidence["plddt_per_atom"][0]
            if requirements.plddt_atom:
                fields["plddt_atom"] = atom_plddt
            if requirements.plddt_token or requirements.plddt_ca or requirements.plddt_contact_rep:
                # A token without a CA (a ligand atom, a nucleotide) reads its representative atom.
                ca_atom = jnp.where(feats.backbone_mask[:, 1], feats.backbone_indices[:, 1], f["distogram_atom_idx"])
                ca, contact = atom_plddt[ca_atom], atom_plddt[f["distogram_atom_idx"]]
                if requirements.plddt_token:
                    fields["plddt_token"] = ca if self.plddt_token_atom == "ca" else contact
                if requirements.plddt_ca:
                    fields["plddt_ca"] = ca
                if requirements.plddt_contact_rep:
                    fields["plddt_contact_rep"] = contact
        if requirements.pae:
            fields["pae"] = confidence["pae"][0]
        if requirements.pae_logits:
            fields["pae_logits"] = confidence["pae_logits"][0]
            fields["pae_bins"] = jnp.asarray(pae_bin_centers(fields["pae_logits"].shape[-1]))
        if requirements.pde:
            fields["pde"] = confidence["pde"][0]
        return fields
