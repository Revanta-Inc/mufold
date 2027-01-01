from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from tensorferry import Pending

from mufold.convert import check_weight_precision
from mufold.design.evaluation import (
    EvaluationOptions,
    GradientPolicy,
    StructureDesignLoss,
    Unset,
    evaluation_options,
    gradient_policy,
)
from mufold.design.inputs import check_windows, design_target_rows
from mufold.design.outputs import OutputCapabilities, OutputRequirements
from mufold.design.structure import LigandContext, OutputLoss, SidechainContext, StructureOutput
from mufold.models.protenix2.design_features import AA_COLUMNS, ProtenixDesignFeatures
from mufold.models.protenix2.model.protenix import Protenix, TrunkOutputs, draw_trunk
from mufold.models.protenix2.summary import DISTOGRAM_BINS, PAE_BINS, PDE_BINS, PLDDT_BINS
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.nn.kernels import TriangleKernel, check_kernel
from mufold.nn.precision import Precision, autocast, bf16_pair_carry, precision_dtype, resolve_precision
from mufold.weights import resolve_model

__all__ = ["ProtenixDesignLoss"]


class ProtenixDesignLoss(StructureDesignLoss):
    """Contact objectives need only the trunk and distogram head. Structure and confidence objectives also run
    sampling.
    """

    model: Protenix
    features: ProtenixDesignFeatures
    output_loss: OutputLoss
    ligand_context: LigandContext
    target_rows: jax.Array
    distogram_bins: jax.Array
    distogram_boundaries: jax.Array
    augment_geometry: bool = eqx.field(static=True)
    plddt_token_atom: Literal["ca", "contact"] = eqx.field(static=True)
    msa_sampling: bool = eqx.field(static=True)
    mc_dropout: bool | None = eqx.field(static=True)
    kernel: TriangleKernel = eqx.field(static=True)
    trunk_precision: Precision = eqx.field(static=True)

    def __init__(
        self,
        model: Protenix | Pending[Protenix],
        features: ProtenixDesignFeatures,
        *,
        output_loss: OutputLoss,
        ligand_context: LigandContext | None = None,
        target_rows: np.ndarray | None = None,
        recycling_steps: int | Unset = Unset.DEFAULT,
        stop_recycling_gradient: bool | None = None,
        remat: bool | Unset = Unset.DEFAULT,
        augment_geometry: bool = True,
        batch_size: int | Unset | None = Unset.DEFAULT,
        sampling_steps: int | Unset = Unset.DEFAULT,
        num_samples: int | Unset = Unset.DEFAULT,
        coordinate_gradients: bool | None = None,
        plddt_token_atom: Literal["ca", "contact"] = "ca",
        msa_sampling: bool = False,
        mc_dropout: bool | None = False,
        kernel: TriangleKernel = "auto",
        trunk_precision: Precision | None = None,
        evaluation: EvaluationOptions | None = None,
        gradients: GradientPolicy | None = None,
    ) -> None:
        check_kernel(kernel)
        trunk_precision = resolve_precision(trunk_precision, allow_cpu_bf16=True)
        if plddt_token_atom not in ("ca", "contact"):
            raise ValueError("invalid plddt_token_atom")
        self.kernel, self.trunk_precision = kernel, trunk_precision
        self.evaluation = evaluation_options(
            evaluation,
            defaults=EvaluationOptions(sampling_steps=20),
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
        self.plddt_token_atom = plddt_token_atom
        self.msa_sampling, self.mc_dropout = msa_sampling, mc_dropout
        self.capabilities.validate(output_loss.requirements)
        rows = design_target_rows(len(features.counts), features.binder_rows, target_rows)
        resolved = resolve_model(model)
        check_weight_precision(resolved, self.trunk_precision)
        check_windows((features.n_queries, features.n_keys), (resolved.config.n_queries, resolved.config.n_keys))
        self.model, self.features, self.output_loss = resolved, features, output_loss
        self.ligand_context = LigandContext.empty() if ligand_context is None else ligand_context
        self.ligand_context.validate(check_values=True)
        self.target_rows = jnp.asarray(rows, jnp.int32)
        self.distogram_bins = jnp.asarray(DISTOGRAM_BINS.centers())
        # Distogram training boundaries and summary bin centers use different grids.
        self.distogram_boundaries = jnp.linspace(
            DISTOGRAM_BINS.min_bin, DISTOGRAM_BINS.max_bin, DISTOGRAM_BINS.no_bins - 1
        )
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
                plddt_atom=True,
                plddt_ca=True,
                plddt_contact_rep=True,
                pae=True,
                pae_logits=True,
                pde=True,
            )
        )

    def sample(self, state: Any, *, key: jax.Array) -> jax.Array:
        return self.sample_coordinates(*state, key=key)

    def _prepare_confidence(self, trunk: TrunkOutputs) -> tuple[jax.Array, jax.Array, Any]:
        head = self.model.confidence_head
        s, z = head.condition(trunk.s_inputs, trunk.s, trunk.z)
        prepared_groups = head.pairformer_stack.prepare_pair(z, trimul_kernel=self.kernel, triattn_kernel=self.kernel)
        return s, z, prepared_groups

    def prepare_output(self, state: Any, *, requirements: OutputRequirements) -> Any:
        if not requirements.confidence:
            return state
        f, trunk = state
        with autocast(precision_dtype(self.trunk_precision)):
            return f, trunk, self._prepare_confidence(trunk)

    def output(self, state: Any, coordinates: jax.Array | None, *, requirements: OutputRequirements) -> StructureOutput:
        f, trunk, *rest = state
        return self.model_output(
            f,
            trunk,
            coordinates=coordinates,
            requirements=requirements,
            prepared_confidence=rest[0] if rest else None,
        )

    def trunk(self, probabilities: jax.Array, *, key: jax.Array) -> tuple[dict, TrunkOutputs]:
        """One geometry refresh and trunk pass, shared by every output term."""
        key_geometry, key_draws = jax.random.split(key)
        f = self.features(probabilities, key=key_geometry if self.augment_geometry else None)
        n_cycle = self.recycling_steps + 1
        draws = draw_trunk(
            key_draws,
            self.model.config,
            f["msa_row_mask"],
            n_cycle=n_cycle,
            mc_dropout=self.mc_dropout,
            msa_sampling=self.msa_sampling,
        )
        with autocast(precision_dtype(self.trunk_precision)):
            trunk = self.model.embed_trunk(
                f,
                draws,
                n_cycle=n_cycle,
                stop_recycling_gradient=self.stop_recycling_gradient,
                remat=self.remat,
                trimul_kernel=self.kernel,
                triattn_kernel=self.kernel,
                padded=False,
            )
        if self.trunk_precision != "fp32":
            keep_z = bf16_pair_carry(len(self.features.counts), precision=self.trunk_precision, remat=self.remat)
            trunk = TrunkOutputs(
                s_inputs=trunk.s_inputs.astype(jnp.float32),
                s=trunk.s.astype(jnp.float32),
                z=trunk.z if keep_z else trunk.z.astype(jnp.float32),
            )
        return f, trunk

    def sample_coordinates(self, f: dict, trunk: TrunkOutputs, *, key: jax.Array) -> jax.Array:
        """``[S, A, 3]`` structures sharing a trunk; padding atoms are zero."""
        f, trunk = self.gradients.sampling_inputs((f, trunk))
        with autocast(precision_dtype(self.trunk_precision)):
            coords = self.model.sample_coordinates(
                f,
                trunk,
                key=key,
                config=SamplerConfig(num_steps=self.sampling_steps, num_samples=self.num_samples),
                padded=False,
            )
        return self.gradients.coordinates(coords)

    def model_output(
        self,
        f: dict,
        trunk: TrunkOutputs,
        *,
        key: jax.Array | None = None,
        coordinates: jax.Array | None = None,
        requirements: OutputRequirements | None = None,
        prepared_confidence: tuple[jax.Array, jax.Array, Any] | None = None,
    ) -> StructureOutput:
        """Evaluate only the requested stages; supplied ``[A, 3]`` coordinates freeze a structure."""
        required = self.terms.requirements if requirements is None else requirements
        self.capabilities.validate(required)
        output = StructureOutput(
            distogram_logits=self.model.distogram(trunk) if required.distogram else None,
            distogram_bins=self.distogram_bins if required.distogram else None,
            distogram_boundaries=self.distogram_boundaries if required.distogram else None,
            full_sequence=f["restype"][:, jnp.asarray(AA_COLUMNS)],
            residue_idx=f["residue_index"],
            asym_id=f["asym_id"],
            token_mask=jnp.ones(len(self.features.counts), bool),
            binder_rows=self.features.binder_rows,
            target_rows=self.target_rows,
            ligand_context=(
                LigandContext(
                    self.gradients.coordinates(self.ligand_context.coordinates),
                    self.ligand_context.atomic_numbers,
                    self.ligand_context.mask,
                )
                if required.ligand_context
                else None
            ),
        )
        if not required.structure:
            return output
        if coordinates is None:
            if key is None:
                raise ValueError("structure outputs require coordinates or a random key")
            coordinates = self.sample_coordinates(f, trunk, key=key)[0]
        coordinates = self.gradients.coordinates(coordinates)
        n_res = len(self.features.counts)
        backbone_mask = jnp.broadcast_to(~self.features.ligand_tokens[:, None], (n_res, 4))
        backbone = jnp.where(backbone_mask[..., None], coordinates[f["backbone_indices"]], 0)
        output = eqx.tree_at(
            lambda o: (o.backbone_coordinates, o.backbone_mask, o.structure_coordinates, o.structure_mask),
            output,
            (backbone, backbone_mask, coordinates, f["atom_mask"]),
            is_leaf=lambda x: x is None,
        )
        if required.sidechain_context:
            output = eqx.tree_at(
                lambda o: o.sidechain_context,
                output,
                SidechainContext.from_atom_features(
                    coordinates,
                    # The one-hot's index is the atomic number minus one (H = 0); the shared context counts from 1.
                    f["ref_element"].argmax(-1) + 1,
                    f["atom_to_token_idx"],
                    f["ref_atom_name_chars"],
                    f["atom_mask"],
                ),
                is_leaf=lambda x: x is None,
            )
        if not required.confidence:
            return output
        compute = set()
        if required.plddt_token or required.plddt_atom or required.plddt_ca or required.plddt_contact_rep:
            compute.add("plddt")
        if required.pae or required.pae_logits:
            compute.add("pae")
        if required.pde:
            compute.add("pde")
        head = self.model.confidence_head
        with autocast(precision_dtype(self.trunk_precision)):
            s, z, prepared_groups = (
                self._prepare_confidence(trunk) if prepared_confidence is None else prepared_confidence
            )
            confidence = head.score(
                s,
                z,
                coordinates[f["rep_atom_idx"]],
                f["atom_to_token_idx"],
                f["atom_to_tokatom_idx"],
                compute=compute,
                trimul_kernel=self.kernel,
                triattn_kernel=self.kernel,
                remat=self.remat,
                prepared_groups=prepared_groups,
            )
        plddt_token = plddt_atom = ca = contact = pae = pae_bins = pde = None
        if confidence.plddt is not None:
            raw_atom_plddt = jax.nn.softmax(confidence.plddt, -1) @ jnp.asarray(PLDDT_BINS.centers())
            plddt_atom = jnp.where(f["atom_mask"], raw_atom_plddt, 0.0)
            ca, contact = plddt_atom[f["backbone_indices"][:, 1]], plddt_atom[f["rep_atom_idx"]]
            plddt_token = ca if self.plddt_token_atom == "ca" else contact
        if confidence.pae is not None:
            pae_bins = jnp.asarray(PAE_BINS.centers())
            pae = jax.nn.softmax(confidence.pae, -1) @ pae_bins
        if confidence.pde is not None:
            pde = jax.nn.softmax(confidence.pde.astype(jnp.float32), -1) @ jnp.asarray(PDE_BINS.centers())
        return eqx.tree_at(
            lambda o: (
                o.plddt_token,
                o.plddt_atom,
                o.plddt_ca,
                o.plddt_contact_rep,
                o.pae,
                o.pae_logits,
                o.pae_bins,
                o.pde,
            ),
            output,
            (plddt_token, plddt_atom, ca, contact, pae, confidence.pae, pae_bins, pde),
            is_leaf=lambda x: x is None,
        )
