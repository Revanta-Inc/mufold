import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array
from tensorferry import Pending

from mufold.convert import check_weight_precision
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
from mufold.models.bioemu2.design_features import BioEmu2DesignFeatures
from mufold.models.bioemu2.distogram import distogram_bin_centers
from mufold.models.bioemu2.distogram import distogram_boundaries as default_distogram_boundaries
from mufold.models.bioemu2.model import BioEmu2
from mufold.models.bioemu2.sampler import SamplerConfig, sample_structures
from mufold.nn.kernels import TriangleKernel, check_kernel
from mufold.nn.precision import Precision, autocast, default_precision, precision_dtype, resolve_precision
from mufold.weights import resolve_model


class BioEmu2DesignLoss(StructureDesignLoss):
    """Independent [B,L,20] candidates, with S structures averaged per candidate."""

    model: BioEmu2
    features: BioEmu2DesignFeatures
    output_loss: OutputLoss
    target_rows: Array
    distogram_bins: Array
    distogram_boundaries: Array
    sampler: SamplerConfig = eqx.field(static=True)
    kernel: TriangleKernel = eqx.field(static=True)
    trunk_precision: Precision = eqx.field(static=True)
    sampler_precision: Precision = eqx.field(static=True)

    def __init__(
        self,
        model: BioEmu2 | Pending[BioEmu2],
        features: BioEmu2DesignFeatures,
        *,
        output_loss: OutputLoss,
        target_rows: np.ndarray | None = None,
        evaluation: EvaluationOptions | None = None,
        gradients: GradientPolicy | None = None,
        recycling_steps: int | Unset = Unset.DEFAULT,
        sampling_steps: int | Unset = Unset.DEFAULT,
        num_samples: int | Unset = Unset.DEFAULT,
        batch_size: int | Unset | None = Unset.DEFAULT,
        remat: bool | Unset = Unset.DEFAULT,
        coordinate_gradients: bool | None = None,
        stop_recycling_gradient: bool | None = None,
        kernel: TriangleKernel = "auto",
        trunk_precision: Precision | None = None,
        sampler_precision: Precision | None = None,
        sampler: SamplerConfig | None = None,
        distogram_bins: Array | np.ndarray | None = None,
        distogram_boundaries: Array | np.ndarray | None = None,
    ) -> None:
        check_kernel(kernel)
        self.trunk_precision = resolve_precision(trunk_precision)
        self.sampler_precision = resolve_precision(
            sampler_precision, default=self.trunk_precision if default_precision(non_mlx="fp32") == "bf16" else "fp32"
        )
        resolved = resolve_model(model)
        check_weight_precision(resolved.sequence_embedder, self.trunk_precision)
        check_weight_precision(resolved.structure_module, self.sampler_precision)
        if features.window_size != resolved.config.atoms_per_window_queries:
            raise ValueError("design atom windows must match the model")
        self.evaluation = evaluation_options(
            evaluation,
            defaults=EvaluationOptions(),
            recycling_steps=recycling_steps,
            sampling_steps=sampling_steps,
            num_samples=num_samples,
            batch_size=batch_size,
            remat=remat,
        )
        if self.evaluation.sampling_steps < 2:
            raise ValueError("BioEmu2 sampling_steps must be at least 2")
        self.gradients = gradient_policy(
            gradients,
            defaults=GradientPolicy(),
            coordinate_gradients=coordinate_gradients,
            stop_recycling_gradient=stop_recycling_gradient,
        )
        self.model, self.features, self.output_loss, self.kernel = resolved, features, output_loss, kernel
        mode = np.asarray(features.features["method_feature"])
        self.sampler = SamplerConfig(step_scale=1.5 if np.all(mode == 7) else 1.0) if sampler is None else sampler
        if self.sampler.algorithm != "edm":
            raise ValueError(f"BioEmu2 design supports only the edm sampler, not {self.sampler.algorithm}")
        rows = design_target_rows(len(features.full_sequence), features.binder_rows, target_rows)
        self.target_rows = jnp.asarray(rows)
        if (distogram_bins is None) != (distogram_boundaries is None):
            raise ValueError("distogram overrides need both bin representatives and boundaries")
        n = resolved.config.num_bins_distogram
        if distogram_bins is None:
            distogram_bins = distogram_bin_centers(n)
            distogram_boundaries = default_distogram_boundaries(n)
        assert distogram_boundaries is not None
        if distogram_bins.shape != (n,) or distogram_boundaries.shape != (n - 1,):
            raise ValueError("distogram bins must match the checkpoint's output width")
        for values in (distogram_bins, distogram_boundaries):
            array = np.asarray(values)
            if not np.isfinite(array).all() or np.any(array < 0) or np.any(np.diff(array) <= 0):
                raise ValueError("distogram bins and boundaries must be finite, nonnegative and increasing")
        last = float(np.asarray(distogram_boundaries)[-1])
        too_far: set[float] = set()
        for cutoff in output_loss.distogram_cutoffs:
            try:
                if float(cutoff) > last:
                    too_far.add(float(cutoff))
            except jax.errors.ConcretizationTypeError:
                continue
        if too_far:
            raise ValueError(
                f"distogram cutoffs {sorted(too_far)} A exceed BioEmu2's last finite bin boundary, {last:g} A: "
                f"its last bin is open-ended. Use a cutoff of at most {last:g} A"
            )
        self.distogram_bins = jnp.asarray(distogram_bins)
        self.distogram_boundaries = jnp.asarray(distogram_boundaries)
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
            ),
        )

    def trunk(self, sequence: Array, /, *, key: Array) -> tuple:
        del key
        feats, full, bb_index = self.features(sequence)
        with autocast(precision_dtype(self.trunk_precision)):
            trunk = self.model.trunk(
                feats,
                recycling_steps=self.recycling_steps,
                kernel=self.kernel,
                remat=self.remat,
                stop_recycling_gradient=self.stop_recycling_gradient,
            )
        return feats, trunk.float32(), full, bb_index

    def atom_layout(self, state: tuple) -> StructureAtomLayout:
        f = state[0]
        return StructureAtomLayout.from_features(
            f["token_idx_at_atom"], f["name_encoding"], f["atom_pad_mask"], f["token_pad_mask"]
        )

    def sample(self, state: tuple, *, key: Array) -> Array:
        feats, trunk, _, _ = self.gradients.sampling_inputs(state)
        with autocast(precision_dtype(self.sampler_precision)):
            return sample_structures(
                self.model,
                feats,
                trunk,
                key=key,
                num_samples=self.num_samples,
                sampling_steps=self.sampling_steps,
                sampler=self.sampler,
                remat=self.remat,
            )

    def output(self, state: tuple, coordinates: Array | None, *, requirements: OutputRequirements) -> StructureOutput:
        feats, trunk, full, bb_index = state
        backbone, sidechains = None, None
        if coordinates is not None:
            backbone = coordinates[bb_index]
            if requirements.sidechain_context:
                fixed = ~jnp.isin(feats["token_idx_at_atom"], self.features.binder_rows)
                sidechains = SidechainContext.from_atom_features(
                    coordinates,
                    feats["element"],
                    jnp.maximum(feats["token_idx_at_atom"], 0),
                    feats["name_encoding"],
                    feats["atom_pad_mask"] & fixed,
                )
        return StructureOutput(
            distogram_logits=trunk.distogram if requirements.distogram else None,
            distogram_bins=self.distogram_bins if requirements.distogram else None,
            distogram_boundaries=self.distogram_boundaries if requirements.distogram else None,
            full_sequence=full,
            residue_idx=feats["residue_index"],
            asym_id=feats["asym_id"],
            token_mask=feats["token_pad_mask"],
            binder_rows=self.features.binder_rows,
            target_rows=self.target_rows,
            backbone_coordinates=backbone,
            backbone_mask=None
            if backbone is None
            else jnp.broadcast_to(feats["token_pad_mask"][:, None], bb_index.shape),
            structure_coordinates=coordinates,
            structure_mask=None if coordinates is None else feats["atom_pad_mask"],
            ligand_context=LigandContext.empty() if requirements.ligand_context else None,
            sidechain_context=sidechains,
        )
