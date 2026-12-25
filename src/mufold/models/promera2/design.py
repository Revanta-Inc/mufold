from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from tensorferry import Pending

from mufold.convert import check_weight_precision
from mufold.design import (
    EvaluationOptions,
    GradientPolicy,
    LigandContext,
    OutputCapabilities,
    OutputLoss,
    OutputRequirements,
    SidechainContext,
    StructureDesignLoss,
    StructureOutput,
)
from mufold.design.bias import ResidueProximityBias as ResidueProximityBias
from mufold.design.confidence import StructureAtomLayout
from mufold.design.inputs import check_windows, design_target_rows
from mufold.models.esmfold2.design import DesignLmInput, _scale_gradient
from mufold.models.esmfold2.model.lm import lm_hidden_states
from mufold.models.promera2.config import DiffusionConfig
from mufold.models.promera2.design_features import AA_COLUMNS, ESMC_VOCAB, Promera2DesignFeatures
from mufold.models.promera2.inference import _validate_esmc
from mufold.models.promera2.model.promera2 import Promera2Model, TrunkOutputs
from mufold.models.promera2.sampler import sample_diffusion
from mufold.nn.kernels import TriangleKernel, check_kernel
from mufold.nn.precision import Precision, autocast, precision_dtype, resolve_precision
from mufold.nn.stages import widen_float32
from mufold.weights import resolve_model

__all__ = ["ConfidenceSource", "DesignLmInput", "Promera2DesignLoss", "ResidueProximityBias"]

type ConfidenceSource = Literal["trunk", "sample"]


class Promera2DesignLoss(StructureDesignLoss):
    """Differentiable sequence design adapter for Promera-2.

    Supports both trunk-only PAE confidence (``confidence_source="trunk"``, matching upstream Promera-2 nanobody
    design without diffusion) and sample-conditioned PAE confidence (``confidence_source="sample"``). Promera-2 has
    no pLDDT head.
    """

    model: Promera2Model
    features: Promera2DesignFeatures
    output_loss: OutputLoss
    ligand_context: LigandContext
    target_rows: jax.Array
    diffusion: DiffusionConfig = eqx.field(static=True)
    augment_geometry: bool = eqx.field(static=True)
    kernel: TriangleKernel = eqx.field(static=True)
    trunk_precision: Precision = eqx.field(static=True)
    confidence_source: ConfidenceSource = eqx.field(static=True)
    lm_dropout: float = eqx.field(static=True)
    lm_input: DesignLmInput = eqx.field(static=True)
    lm_grad_scale: float = eqx.field(static=True)

    def __init__(
        self,
        model: Promera2Model | Pending[Promera2Model],
        features: Promera2DesignFeatures,
        *,
        output_loss: OutputLoss,
        ligand_context: LigandContext | None = None,
        target_rows: np.ndarray | None = None,
        evaluation: EvaluationOptions | None = None,
        gradients: GradientPolicy | None = None,
        diffusion: DiffusionConfig | None = None,
        augment_geometry: bool = True,
        kernel: TriangleKernel = "auto",
        trunk_precision: Precision | None = None,
        confidence_source: ConfidenceSource = "trunk",
        lm_dropout: float = 0.0,
        lm_input: DesignLmInput = "hard",
        lm_grad_scale: float = 1.0,
    ) -> None:
        check_kernel(kernel)
        if confidence_source not in ("trunk", "sample"):
            raise ValueError("confidence_source must be 'trunk' or 'sample'")
        if lm_input not in ("soft", "hard", "straight_through"):
            raise ValueError("lm_input must be 'soft', 'hard', or 'straight_through'")
        if not 0.0 <= lm_dropout < 1.0:
            raise ValueError("lm_dropout must be in [0, 1)")
        if isinstance(lm_grad_scale, bool) or not np.isfinite(lm_grad_scale) or lm_grad_scale < 0.0:
            raise ValueError("lm_grad_scale must be finite and nonnegative")

        self.kernel = kernel
        self.trunk_precision = resolve_precision(trunk_precision, allow_cpu_bf16=True)
        self.confidence_source = confidence_source
        self.lm_dropout = float(lm_dropout)
        self.lm_input = lm_input
        self.lm_grad_scale = float(lm_grad_scale)

        self.capabilities.validate(output_loss.requirements)
        rows = design_target_rows(len(features.counts), features.binder_rows, target_rows)
        resolved = resolve_model(model)
        if resolved.esmc is None:
            raise ValueError("design needs the model's ESM-C (`load_model(esmc=...)`): binder tokens enter it")
        _validate_esmc(resolved.esmc, resolved.config)
        if resolved.esmc.config.vocab_size != ESMC_VOCAB:
            raise ValueError(f"design expects an ESM-C with a {ESMC_VOCAB}-token vocabulary")
        check_weight_precision(resolved.pairformer_module, self.trunk_precision)
        check_windows(
            (features.query_window,), (resolved.input_embedder.atom_attention_encoder.atoms_per_window_queries,)
        )
        self.model, self.features, self.output_loss = resolved, features, output_loss
        self.ligand_context = LigandContext.empty() if ligand_context is None else ligand_context
        self.ligand_context.validate(check_values=True)
        self.target_rows = jnp.asarray(rows, jnp.int32)
        self.evaluation = EvaluationOptions() if evaluation is None else evaluation
        self.gradients = GradientPolicy() if gradients is None else gradients
        self.diffusion = DiffusionConfig() if diffusion is None else diffusion
        self.augment_geometry = augment_geometry
        self.validate_requirements()

    @property
    def terms(self) -> OutputLoss:
        return self.output_loss

    @property
    def design_length(self) -> int:
        return len(self.features.binder_rows)

    @property
    def capabilities(self) -> OutputCapabilities:
        return OutputCapabilities(
            OutputRequirements(
                distogram=True,
                backbone=True,
                coordinates=True,
                ligand_context=True,
                sidechain_context=True,
                pae=True,
                pae_logits=True,
            ),
        )

    def _needs_coordinates(self, required: OutputRequirements) -> bool:
        if self.confidence_source == "trunk":
            return required.backbone or required.coordinates or required.ligand_context or required.sidechain_context
        return required.structure

    def language_model_states(self, sequence: jax.Array) -> jax.Array:
        assert self.model.esmc is not None
        feats = self.features
        if self.lm_input == "hard":
            return lm_hidden_states(
                self.model.esmc,
                feats.lm_tokens(sequence, soft=False),
                feats.lm_sequence_id,
                feats.token_lm_index,
                remat=False,
                soft_tokens=None,
                precision=self.trunk_precision,
            )
        states = lm_hidden_states(
            self.model.esmc,
            feats.lm_input_ids,
            feats.lm_sequence_id,
            feats.token_lm_index,
            remat=self.remat,
            soft_tokens=feats.lm_tokens(sequence, soft=True, straight_through=(self.lm_input == "straight_through")),
            precision="fp32",
        )
        return _scale_gradient(states, self.lm_grad_scale)

    def trunk(self, sequence: jax.Array, /, *, key: jax.Array) -> tuple[dict, TrunkOutputs]:
        geometry, trunk_key = jax.random.split(key)
        f = self.features(sequence, key=geometry if self.augment_geometry else None)
        states = self.language_model_states(sequence)
        with autocast(precision_dtype(self.trunk_precision)):
            trunk = self.model.pairformer_forward(
                f,
                self.recycling_steps + 1,
                key=trunk_key,
                hidden_states=states,
                lm_dropout=self.lm_dropout,
                kernel=self.kernel,
                stop_recycling_gradient=self.stop_recycling_gradient,
                remat=self.remat,
                padded=False,
            )
        if self.trunk_precision != "fp32":
            trunk = widen_float32(trunk)
        return f, trunk

    def atom_layout(self, state: Any) -> StructureAtomLayout:
        f = state[0]
        return StructureAtomLayout.from_features(
            f["atom_to_token"], f["ref_atom_name_chars"], f["atom_pad_mask"], f["token_pad_mask"]
        )

    def sample(self, state: Any, *, key: jax.Array) -> jax.Array:
        f, trunk = self.gradients.sampling_inputs(state)
        ctx = self.model.structure_module.score_model.context(
            f, trunk.s_inputs, trunk.z, trunk.relpos, self.num_samples
        )
        coords = sample_diffusion(
            self.model.structure_module,
            f,
            ctx,
            self.diffusion,
            num_samples=self.num_samples,
            num_steps=self.sampling_steps,
            key=key,
            remat=self.remat and self.gradients.coordinate_gradients,
        )
        return self.gradients.coordinates(jnp.where(f["atom_pad_mask"][None, :, None], coords, 0))

    def output(self, state: Any, coordinates: jax.Array | None, *, requirements: OutputRequirements) -> StructureOutput:
        self.capabilities.validate(requirements)
        f, trunk = state
        assert trunk.distogram_logits is not None
        output = StructureOutput(
            distogram_logits=trunk.distogram_logits,
            distogram_bins=jnp.linspace(2.0, 22.0, trunk.distogram_logits.shape[-1]),
            distogram_boundaries=jnp.linspace(2.0, 22.0, trunk.distogram_logits.shape[-1] - 1),
            full_sequence=f["restype_probabilities"][:, jnp.asarray(AA_COLUMNS)],
            residue_idx=f["residue_index"],
            asym_id=f["asym_id"],
            token_mask=f["token_pad_mask"],
            binder_rows=self.features.binder_rows,
            target_rows=self.target_rows,
            ligand_context=(
                LigandContext(
                    self.gradients.coordinates(self.ligand_context.coordinates),
                    self.ligand_context.atomic_numbers,
                    self.ligand_context.mask,
                )
                if requirements.ligand_context
                else None
            ),
        )
        needs_geom = (
            requirements.backbone
            or requirements.coordinates
            or requirements.ligand_context
            or requirements.sidechain_context
        )
        coords: jax.Array | None = None
        if self._needs_coordinates(requirements):
            if coordinates is None:
                raise ValueError("structure outputs require sampled coordinates")
            coords = self.gradients.coordinates(coordinates)
        if needs_geom:
            assert coords is not None
            n_res = f["restype"].shape[0]
            backbone_mask = jnp.broadcast_to(~self.features.ligand_tokens[:, None], (n_res, 4))
            backbone = jnp.where(backbone_mask[..., None], coords[f["backbone_indices"]], 0)
            output = eqx.tree_at(
                lambda o: (o.structure_coordinates, o.structure_mask, o.backbone_coordinates, o.backbone_mask),
                output,
                (coords, f["atom_pad_mask"], backbone, backbone_mask),
                is_leaf=lambda x: x is None,
            )
            if requirements.sidechain_context:
                output = eqx.tree_at(
                    lambda o: o.sidechain_context,
                    output,
                    SidechainContext.from_atom_features(
                        coords, f["ref_element"], f["atom_to_token"], f["ref_atom_name_chars"], f["atom_pad_mask"]
                    ),
                    is_leaf=lambda x: x is None,
                )
        if requirements.confidence:
            with autocast(precision_dtype(self.trunk_precision)):
                if self.confidence_source == "trunk":
                    conf = self.model.trunk_confidence_module(
                        f, trunk, kernel=self.kernel, remat=self.remat, padded=False
                    )
                else:
                    assert coords is not None
                    conf = self.model.sm_confidence_module(
                        f, trunk, coords, kernel=self.kernel, remat=self.remat, padded=False
                    )
            output = eqx.tree_at(
                lambda o: (o.pae, o.pae_logits, o.pae_bins),
                output,
                (conf["pae"], conf["pae_logits"], jnp.arange(0.25, 32.0, 0.5)),
                is_leaf=lambda x: x is None,
            )
        return output
