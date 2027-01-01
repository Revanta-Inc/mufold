from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from tensorferry import Pending

from mufold.convert import check_weight_precision
from mufold.design.bias import ResidueProximityBias as ResidueProximityBias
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
from mufold.models.opendde.design_features import AA_COLUMNS, OpenDDEDesignFeatures
from mufold.models.opendde.inference import _template_block, _template_slots
from mufold.models.opendde.model.opendde import OpenDDE, TrunkOutputs
from mufold.models.opendde.model.structural import present_role_pairs
from mufold.models.opendde.summary import DISTOGRAM_BINS, PAE_BINS, PDE_BINS, PLDDT_BINS, BinSpec
from mufold.nn.alphafold3.embedders import relative_position_features
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.nn.kernels import TriangleKernel, check_kernel
from mufold.nn.precision import Precision, autocast, bf16_pair_carry, precision_dtype, resolve_precision
from mufold.weights import resolve_model


class OpenDDEDesignLoss(StructureDesignLoss):
    """Zero recycling steps runs the trunk once. Recycled states are detached by default."""

    model: OpenDDE
    features: OpenDDEDesignFeatures
    output_loss: OutputLoss
    ligand_context: LigandContext
    target_rows: jax.Array
    relp: jax.Array
    template_features: jax.Array | None
    template_multiplicity: jax.Array | None
    distogram_bins: jax.Array
    distogram_boundaries: jax.Array
    augment_geometry: bool = eqx.field(static=True)
    plddt_token_atom: str = eqx.field(static=True)

    kernel: TriangleKernel = eqx.field(static=True)
    trunk_precision: Precision = eqx.field(static=True)
    msa_sampling: bool = eqx.field(static=True)
    msa_depth: int | None = eqx.field(static=True)
    role_pairs: tuple[int, ...] = eqx.field(static=True)
    fold_templates: bool = eqx.field(static=True)

    def __init__(
        self,
        model: OpenDDE | Pending[OpenDDE],
        features: OpenDDEDesignFeatures,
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
        msa_sampling: bool = True,
        msa_depth: int | None = None,
        kernel: TriangleKernel = "auto",
        trunk_precision: Precision | None = None,
        fold_templates: bool = True,
        evaluation: EvaluationOptions | None = None,
        gradients: GradientPolicy | None = None,
    ) -> None:
        check_kernel(kernel)
        if msa_depth is not None and (not isinstance(msa_depth, int) or isinstance(msa_depth, bool) or msa_depth < 1):
            raise ValueError("msa_depth must be a positive integer")
        self.kernel = kernel
        self.msa_sampling = bool(msa_sampling)
        self.msa_depth = msa_depth
        self.fold_templates = fold_templates
        self.trunk_precision = resolve_precision(trunk_precision, allow_cpu_bf16=True)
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
        self.capabilities.validate(output_loss.requirements)
        rows = design_target_rows(len(features.counts), features.binder_rows, target_rows)
        resolved = resolve_model(model)
        check_weight_precision(resolved, self.trunk_precision)
        check_windows((features.n_queries, features.n_keys), (resolved.config.n_queries, resolved.config.n_keys))
        if plddt_token_atom not in ("ca", "contact"):
            raise ValueError("invalid plddt_token_atom")
        self.model, self.features, self.output_loss = resolved, features, output_loss
        self.ligand_context = LigandContext.empty() if ligand_context is None else ligand_context
        self.ligand_context.validate(check_values=True)
        self.target_rows = jnp.asarray(rows, jnp.int32)
        self.relp = resolved.relative_position_encoding.features(features.features)
        # Identical template slots folded into one, weighted by their count (fixed as the sequence changes):
        # without templates, two template-stack evaluations per trunk pass instead of four.
        if fold_templates:
            slots = _template_slots(features.features)
            self.template_features, self.template_multiplicity = (None, None) if slots is None else slots
        else:
            self.template_features, self.template_multiplicity = _template_block(features.features), None
        bins = BinSpec(DISTOGRAM_BINS.min_bin, DISTOGRAM_BINS.max_bin, resolved.config.no_bins)
        self.distogram_bins = jnp.asarray(bins.centers())
        # These are the training boundaries. Confidence summaries use a separate center grid.
        self.distogram_boundaries = jnp.linspace(bins.min_bin, bins.max_bin, bins.no_bins - 1)
        self.augment_geometry = augment_geometry
        self.role_pairs = present_role_pairs(
            np.asarray(features.struct_role), resolved.structural_token_expander.n_roles
        )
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
            ),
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
        """One geometry refresh and residue trunk, shared by all output terms."""
        f = self.features(probabilities, key=key if self.augment_geometry else None)
        f = f | {"relp": self.relp}
        msa = None if "msa" not in f else {k: f[k] for k in ("msa", "has_deletion", "deletion_value")}
        msa_key = jax.random.fold_in(key, 1) if self.msa_sampling else None
        with autocast(precision_dtype(self.trunk_precision)):
            trunk = self.model.embed_trunk(
                f,
                len(self.features.counts),
                n_cycle=self.recycling_steps + 1,
                template_features=self.template_features,
                template_multiplicity=self.template_multiplicity,
                msa=msa,
                msa_key=msa_key,
                msa_depth=self.msa_depth,
                stop_recycling_gradient=self.stop_recycling_gradient,
                remat=self.remat,
                trimul_kernel=self.kernel,
                triattn_kernel=self.kernel,
            )
        if self.trunk_precision != "fp32":
            keep_z = bf16_pair_carry(len(self.features.counts), precision=self.trunk_precision, remat=self.remat)
            trunk = TrunkOutputs(
                s_inputs=trunk.s_inputs.astype(jnp.float32),
                s=trunk.s.astype(jnp.float32),
                z=trunk.z if keep_z else trunk.z.astype(jnp.float32),
            )
        return f, trunk

    def structural_features(self, f: dict) -> tuple[dict, dict]:
        parent = self.features.struct_parent
        prev, next_ = self.features.token_prev, self.features.token_next
        structural = {
            "parent_residue_idx": parent,
            "subtoken_role_id": self.features.struct_role,
            "asym_id": f["asym_id"],
            "structural_polymer_type": self.features.struct_polymer,
            "prev_parent_residue_idx": prev[parent],
            "next_parent_residue_idx": next_[parent],
            "token_mask": f["structural_token_mask"],
        }
        asym, residue = f["asym_id"], f["residue_index"]
        cyclic = f.get("cyclic_period")
        relp = relative_position_features(
            asym[parent],
            residue[parent],
            f["entity_id"][parent],
            jnp.arange(parent.shape[0]),
            f["sym_id"][parent],
            cyclic_period=None if cyclic is None else cyclic[parent],
            r_max=self.model.relative_position_encoding.r_max,
            s_max=self.model.relative_position_encoding.s_max,
        )
        return structural, f | {"relp": relp, "atom_to_token_idx": f["atom_to_structural_token_idx"]}

    def sample_coordinates(self, f: dict, trunk: TrunkOutputs, *, key: jax.Array) -> jax.Array:
        """[S,A,3] structures sharing a trunk; padding atoms are zero."""
        f, trunk = self.gradients.sampling_inputs((f, trunk))
        structural, batch = self.structural_features(f)
        with autocast(precision_dtype(self.trunk_precision)):
            expanded, bias = self.model.expand_structural_tokens(
                trunk,
                structural,
                role_pairs=self.role_pairs,
                remat=self.remat,
                trimul_kernel=self.kernel,
                triattn_kernel=self.kernel,
            )
            coords = self.model.sample_coordinates(
                batch,
                expanded,
                key=key,
                config=SamplerConfig(num_steps=self.sampling_steps, num_samples=self.num_samples),
                extra_attn_bias=bias,
                atom_mask=f["atom_mask"],
            )
        coords = jnp.where(f["atom_mask"][None, :, None], coords, 0)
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
        """Supplied [atoms, 3] coordinates bypass sampling and hold geometry fixed for confidence evaluation."""
        required = self.terms.requirements if requirements is None else requirements
        self.capabilities.validate(required)
        output = StructureOutput(
            distogram_logits=self.model.distogram_head(trunk.z) if required.distogram else None,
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
                    # OpenDDE uses H=0 in its periodic-table one-hot; shared
                    # atom context uses atomic numbers H=1, C=6, N=7.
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
                coordinates[f["distogram_rep_atoms"]],
                f["atom_to_token_idx"],
                f["atom_to_tokatom_idx"],
                compute=compute,
                trimul_kernel=self.kernel,
                triattn_kernel=self.kernel,
                remat=self.remat,
                prepared_groups=prepared_groups,
            )
        plddt_token = atom_plddt = ca = contact = pae = pae_bins = pde = None
        if confidence.plddt is not None:
            raw_atom_plddt = jax.nn.softmax(confidence.plddt, -1) @ jnp.asarray(PLDDT_BINS.centers())
            atom_plddt = jnp.where(f["atom_mask"], raw_atom_plddt, 0.0)
            ca, contact = atom_plddt[f["backbone_indices"][:, 1]], atom_plddt[f["distogram_rep_atoms"]]
            plddt_token = ca if self.plddt_token_atom == "ca" else contact
        pae_logits = None
        if confidence.pae is not None:
            pae_logits = confidence.pae.astype(jnp.float32)
            pae_bins = jnp.asarray(PAE_BINS.centers())
            pae = jax.nn.softmax(pae_logits, -1) @ pae_bins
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
            (
                plddt_token,
                atom_plddt,
                ca,
                contact,
                pae,
                pae_logits,
                pae_bins,
                pde,
            ),
            is_leaf=lambda x: x is None,
        )
