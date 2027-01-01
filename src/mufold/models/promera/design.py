from typing import Any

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
from mufold.design.inputs import check_windows, design_target_rows
from mufold.models.promera.config import DiffusionConfig
from mufold.models.promera.design_features import AA_COLUMNS, PromeraDesignFeatures
from mufold.models.promera.model.promera import PromeraModel, TrunkOutputs
from mufold.models.promera.sampler import sample_diffusion
from mufold.nn.kernels import TriangleKernel, check_kernel
from mufold.nn.precision import Precision, autocast, precision_dtype, resolve_precision
from mufold.weights import resolve_model


class PromeraDesignLoss(StructureDesignLoss):
    """Design pLDDT is a fraction. Confidence retains trunk gradients when gradients through sampling are stopped."""

    model: PromeraModel
    features: PromeraDesignFeatures
    output_loss: OutputLoss
    ligand_context: LigandContext
    target_rows: jax.Array
    diffusion: DiffusionConfig = eqx.field(static=True)
    augment_geometry: bool = eqx.field(static=True)
    kernel: TriangleKernel = eqx.field(static=True)
    trunk_precision: Precision = eqx.field(static=True)
    sampler_precision: Precision = eqx.field(static=True)

    def __init__(
        self,
        model: PromeraModel | Pending[PromeraModel],
        features: PromeraDesignFeatures,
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
        sampler_precision: Precision | None = None,
    ) -> None:
        check_kernel(kernel)
        self.kernel = kernel
        self.trunk_precision = resolve_precision(trunk_precision, allow_cpu_bf16=True)
        self.sampler_precision = (
            self.trunk_precision
            if sampler_precision is None
            else resolve_precision(sampler_precision, allow_cpu_bf16=True)
        )
        self.capabilities.validate(output_loss.requirements)
        rows = design_target_rows(len(features.counts), features.binder_rows, target_rows)
        resolved = resolve_model(model)
        check_weight_precision(resolved.pairformer_module, self.trunk_precision)
        check_weight_precision(resolved.structure_module, self.sampler_precision)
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
                plddt_token=True,
                pae=True,
                pae_logits=True,
                pde=True,
            ),
        )

    def _trunk_inputs(self, sequence: jax.Array) -> dict[str, Any]:
        """Extra `pairformer_forward` arguments."""
        del sequence
        return {}

    def _score_context(self, f: dict, trunk: Any) -> Any:
        return self.model.structure_module.score_model.context(
            f, trunk.s_inputs, trunk.s, trunk.z, trunk.relpos, self.num_samples
        )

    def _confidence_module(self) -> Any:
        return self.model.sm_confidence_module

    def _confidence(
        self, f: dict, trunk: Any, coordinates: jax.Array | None, *, prepared_stack: Any = None
    ) -> dict[str, jax.Array]:
        return self.model.sm_confidence_module(
            f, trunk, coordinates, kernel=self.kernel, remat=self.remat, padded=False, prepared_stack=prepared_stack
        )

    def prepare_output(self, state: Any, *, requirements: OutputRequirements) -> Any:
        if not requirements.confidence:
            return state
        f, trunk = state
        with autocast(precision_dtype(self.trunk_precision)):
            return f, trunk, self._confidence_module().pairformer_stack.prepare_pair(trunk.z, self.kernel)

    def trunk(self, sequence: jax.Array, *, key: jax.Array) -> tuple[dict, TrunkOutputs]:
        geometry, msa = jax.random.split(key)
        f = self.features(sequence, key=geometry if self.augment_geometry else None)
        extra = self._trunk_inputs(sequence)
        with autocast(precision_dtype(self.trunk_precision)):
            trunk = self.model.pairformer_forward(
                f,
                self.recycling_steps + 1,
                key=msa,
                kernel=self.kernel,
                stop_recycling_gradient=self.stop_recycling_gradient,
                remat=self.remat,
                padded=False,  # design features have no padding tokens
                **extra,
            )
        if self.trunk_precision != "fp32":
            trunk = jax.tree.map(lambda x: x.astype(jnp.float32), trunk)
        return f, trunk

    def sample(self, state: Any, *, key: jax.Array) -> jax.Array:
        f, trunk = self.gradients.sampling_inputs(state)
        with autocast(precision_dtype(self.sampler_precision)):
            coords = sample_diffusion(
                self.model.structure_module,
                f,
                self._score_context(f, trunk),
                self.diffusion,
                num_samples=self.num_samples,
                num_steps=self.sampling_steps,
                key=key,
                remat=self.remat and self.gradients.coordinate_gradients,
            )
        # Preserve native padding inside the rollout (it enters centering), then
        # expose zero padded coordinates with an explicit mask to shared losses.
        return self.gradients.coordinates(jnp.where(f["atom_pad_mask"][None, :, None], coords, 0))

    def output(self, state: Any, coordinates: jax.Array | None, *, requirements: OutputRequirements) -> StructureOutput:
        self.capabilities.validate(requirements)
        f, trunk, *rest = state
        prepared_stack = rest[0] if rest else None
        assert trunk.distogram_logits is not None
        output = StructureOutput(
            distogram_logits=trunk.distogram_logits,
            # Same Boltz-lineage representative convention as the
            # contact losses; native training thresholds are linspace(2,22,K-1).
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
        coords = None
        if self._needs_coordinates(requirements):
            if coordinates is None:
                raise ValueError("structure outputs require sampled coordinates")
            coords = self.gradients.coordinates(coordinates)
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
            assert coords is not None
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
                conf = self._confidence(f, trunk, coords, prepared_stack=prepared_stack)
            output = eqx.tree_at(
                lambda o: (o.plddt_token, o.pae, o.pae_logits, o.pae_bins, o.pde),
                output,
                (conf.get("plddt"), conf["pae"], conf["pae_logits"], jnp.arange(0.25, 32.0, 0.5), conf.get("pde")),
                is_leaf=lambda x: x is None,
            )
        return output
