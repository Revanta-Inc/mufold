from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax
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
from mufold.models.simplefold2.confidence.head import SimpleFold2Confidence, expected_value
from mufold.models.simplefold2.config import SamplerConfig
from mufold.models.simplefold2.design_features import E1_VOCAB_SIZE, ESMC_VOCAB, SimpleFold2DesignFeatures
from mufold.models.simplefold2.inference import _without_plms
from mufold.models.simplefold2.model.e1 import soft_e1_tokens
from mufold.models.simplefold2.model.flow_transformer import BioMoleculeFlowTransformer
from mufold.models.simplefold2.model.plm import (
    E1Plan,
    EsmcPlan,
    e1_layers_from_plan,
    esmc_layers_from_plan,
    soft_esmc_tokens,
    split_plan,
)
from mufold.models.simplefold2.model.sampler import sample_structure
from mufold.nn.kernels import TriangleKernel, check_kernel
from mufold.nn.precision import Precision, autocast, default_precision, precision_dtype, resolve_precision
from mufold.weights import resolve_model

__all__ = [
    "DESIGN_DEFAULTS",
    "SimpleFold2DesignLoss",
    "distogram_bin_centers",
    "distogram_boundaries",
    "pae_bin_centers",
]

DESIGN_DEFAULTS = EvaluationOptions(recycling_steps=0, sampling_steps=16, num_samples=1)


def distogram_bin_centers(n_bins: int = 64) -> np.ndarray:
    edges = np.linspace(2.0, 22.0, n_bins + 1, dtype=np.float32)
    return 0.5 * (edges[:-1] + edges[1:])


def distogram_boundaries(n_bins: int = 64) -> np.ndarray:
    return np.linspace(2.0, 22.0, n_bins + 1, dtype=np.float32)[1:-1]


def pae_bin_centers(n_bins: int = 64) -> np.ndarray:
    return (np.arange(n_bins, dtype=np.float32) + 0.5) * (32.0 / n_bins)


class SimpleFold2DesignLoss(StructureDesignLoss):
    """Differentiable sequence design loss for SimpleFold2 (with optional SimpleFold2-Confidence)."""

    model: BioMoleculeFlowTransformer
    confidence_model: SimpleFold2Confidence | None
    features: SimpleFold2DesignFeatures
    output_loss: OutputLoss
    target_rows: jax.Array
    distogram_bins: jax.Array
    distogram_boundaries: jax.Array
    mutable_esmc_plan: EsmcPlan
    mutable_e1_plan: E1Plan
    fixed_esmc_states: jax.Array | None
    fixed_e1_states: jax.Array | None
    sampler: SamplerConfig = eqx.field(static=True)
    lm_input: Literal["soft", "hard"] = eqx.field(static=True)
    plddt_token_atom: Literal["ca", "contact"] = eqx.field(static=True)
    kernel: TriangleKernel = eqx.field(static=True)
    trunk_precision: Precision = eqx.field(static=True)

    def __init__(
        self,
        model: BioMoleculeFlowTransformer | Pending[BioMoleculeFlowTransformer],
        features: SimpleFold2DesignFeatures,
        *,
        output_loss: OutputLoss,
        confidence_model: SimpleFold2Confidence | Pending[SimpleFold2Confidence] | None = None,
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
        lm_input: Literal["soft", "hard"] = "soft",
        sampler: SamplerConfig | None = None,
        evaluation: EvaluationOptions | None = None,
        gradients: GradientPolicy | None = None,
    ) -> None:
        resolved = resolve_model(model)
        if not isinstance(resolved, BioMoleculeFlowTransformer):
            raise TypeError("model must be a BioMoleculeFlowTransformer")
        if resolved.esmc is None or resolved.e1 is None:
            raise ValueError("design needs both ESM-C and E1 attached (load_model(..., esmc=..., e1=...))")
        if resolved.esmc.config.vocab_size != ESMC_VOCAB:
            raise ValueError(f"design expects an ESM-C with a {ESMC_VOCAB}-token vocabulary")
        if resolved.e1.config.vocab_size != E1_VOCAB_SIZE:
            raise ValueError(f"design expects an E1 with a {E1_VOCAB_SIZE}-token vocabulary")
        resolved_conf = None if confidence_model is None else resolve_model(confidence_model)
        if resolved_conf is not None and not isinstance(resolved_conf, SimpleFold2Confidence):
            raise TypeError("confidence_model must be a SimpleFold2Confidence or None")
        check_kernel(kernel)
        if plddt_token_atom not in ("ca", "contact"):
            raise ValueError("invalid plddt_token_atom")
        if lm_input not in ("soft", "hard"):
            raise ValueError("lm_input must be 'soft' or 'hard'")

        self.kernel, self.plddt_token_atom, self.lm_input = kernel, plddt_token_atom, lm_input
        self.trunk_precision = resolve_precision(trunk_precision, allow_cpu_bf16=True)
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
        self.model, self.confidence_model, self.features, self.output_loss = (
            resolved,
            resolved_conf,
            features,
            output_loss,
        )
        self.sampler = sampler or resolved.config.sampler
        check_weight_precision(_without_plms(resolved), self.trunk_precision)
        if resolved_conf is not None:
            check_weight_precision(resolved_conf, self.trunk_precision)
        self.target_rows = jnp.asarray(
            design_target_rows(features.n_tokens, features.binder_rows, target_rows), jnp.int32
        )
        n_bins = resolved_conf.head.config.num_distogram_bins if resolved_conf is not None else 64
        self.distogram_bins = jnp.asarray(distogram_bin_centers(n_bins))
        self.distogram_boundaries = jnp.asarray(distogram_boundaries(n_bins))
        self.validate_requirements()
        if resolved_conf is not None:
            self.validate_cutoffs()
        fixed_esmc_plan, self.mutable_esmc_plan = split_plan(features.esmc_plan)
        fixed_e1_plan, self.mutable_e1_plan = split_plan(features.e1_plan)
        plm_prec = self._plm_precision
        self.fixed_esmc_states = (
            None
            if fixed_esmc_plan is None
            else esmc_layers_from_plan(resolved.esmc, fixed_esmc_plan, n_tokens=features.n_tokens, precision=plm_prec)
        )
        self.fixed_e1_states = (
            None
            if fixed_e1_plan is None
            else e1_layers_from_plan(resolved.e1, fixed_e1_plan, n_tokens=features.n_tokens, precision=plm_prec)
        )

    def validate_cutoffs(self) -> None:
        assert self.confidence_model is not None
        last = float(distogram_boundaries(self.confidence_model.head.config.num_distogram_bins)[-1])
        too_far: set[float] = set()
        for cutoff in self.output_loss.distogram_cutoffs:
            try:
                if float(cutoff) > last:
                    too_far.add(float(cutoff))
            except jax.errors.ConcretizationTypeError:
                continue
        if too_far:
            raise ValueError(
                f"distogram cutoffs {sorted(too_far)} A exceed SimpleFold2's last finite bin boundary ({last:g} A)"
            )

    @property
    def terms(self) -> OutputLoss:
        return self.output_loss

    @property
    def design_length(self) -> int:
        return self.features.design_length

    @property
    def capabilities(self) -> OutputCapabilities:
        conf = self.confidence_model is not None
        return OutputCapabilities(
            OutputRequirements(
                distogram=conf,
                backbone=True,
                coordinates=True,
                ligand_context=True,
                sidechain_context=True,
                plddt_token=conf,
                plddt_atom=conf,
                plddt_ca=conf,
                plddt_contact_rep=conf,
                pae=conf,
                pae_logits=conf,
                pde=conf,
            )
        )

    def _needs_coordinates(self, required: OutputRequirements) -> bool:
        return required.structure or required.distogram

    @property
    def _plm_precision(self) -> Precision | None:
        if self.trunk_precision == "fp32":
            return "fp32"
        return self.trunk_precision if default_precision(non_mlx="fp32") == "bf16" else None

    def language_model_states(self, sequence: jax.Array) -> tuple[jax.Array, jax.Array]:
        assert self.model.esmc is not None
        assert self.model.e1 is not None
        if sequence.shape != (self.design_length, 20):
            raise ValueError("expected [L_design,20] sequence probabilities")
        feats, soft = self.features, self.lm_input == "soft"
        remat, prec = self.remat and soft, self._plm_precision
        e1_p, esmc_p = self.mutable_e1_plan, self.mutable_esmc_plan
        e1_tok = soft_e1_tokens(e1_p.input_ids, e1_p.binder_b, e1_p.binder_pos, sequence, soft=soft)
        esmc_tok = soft_esmc_tokens(esmc_p.input_ids, esmc_p.binder_b, esmc_p.binder_pos, sequence, soft=soft)
        e1_layers = e1_layers_from_plan(
            self.model.e1,
            e1_p,
            n_tokens=feats.n_tokens,
            input_ids=None if soft else e1_tok,
            soft_tokens=e1_tok if soft else None,
            base=self.fixed_e1_states,
            remat=remat,
            precision=prec,
        )
        esmc_layers = esmc_layers_from_plan(
            self.model.esmc,
            esmc_p,
            n_tokens=feats.n_tokens,
            input_ids=None if soft else esmc_tok,
            soft_tokens=esmc_tok if soft else None,
            base=self.fixed_esmc_states,
            remat=remat,
            precision=prec,
        )
        return e1_layers, esmc_layers

    def trunk(
        self, sequence: jax.Array, /, *, key: jax.Array
    ) -> tuple[dict[str, jax.Array], tuple[jax.Array, jax.Array], jax.Array, jax.Array]:
        del key
        f, esm_layers = self.features(sequence), self.language_model_states(sequence)
        with hpf_jax.allow_fp8(False), autocast(precision_dtype(self.trunk_precision)):
            enc_latent, res_feat = self.model.encode(f, esm_layers=esm_layers, remat=self.remat)
        return f, esm_layers, enc_latent, res_feat

    def atom_layout(self, state: Any) -> StructureAtomLayout:
        f = state[0]
        return StructureAtomLayout.from_features(
            f["atom_to_token_map"][0], f["ref_atom_name_chars"][0], f["atom_pad_mask"][0], f["token_pad_mask"][0]
        )

    def sample(self, state: Any, *, key: jax.Array) -> jax.Array:
        f, _, enc_latent, res_feat = self.gradients.sampling_inputs(state)
        sampler = replace(self.sampler, num_steps=self.sampling_steps, num_samples=1)
        remat = self.remat and self.gradients.coordinate_gradients

        def one(k: jax.Array) -> jax.Array:
            with hpf_jax.allow_fp8(False), autocast(precision_dtype(self.trunk_precision)):
                return sample_structure(
                    self.model,
                    enc_latent,
                    res_feat,
                    f,
                    key=k,
                    sampler=sampler,
                    scale=self.model.config.scale,
                    atom_mask=f["atom_pad_mask"],
                    remat=remat,
                )

        coords = jax.lax.map(one, jax.random.split(key, self.num_samples))
        return self.gradients.coordinates(jnp.where(f["atom_pad_mask"][:, :, None], coords, 0.0))

    def output(self, state: Any, coordinates: jax.Array | None, *, requirements: OutputRequirements) -> StructureOutput:
        self.capabilities.validate(requirements)
        f, esm_layers, _, _ = state
        fields: dict[str, Any] = {
            "distogram_logits": None,
            "distogram_bins": None,
            "distogram_boundaries": None,
            "full_sequence": f["restype"][0, :, :20],
            "residue_idx": f["residue_index"][0],
            "asym_id": f["asym_id"][0],
            "token_mask": f["token_pad_mask"][0],
            "binder_rows": self.features.binder_rows,
            "target_rows": self.target_rows,
        }
        if requirements.structure or requirements.distogram:
            if coordinates is None:
                raise ValueError("structure and distogram outputs require sampled coordinates")
            coords = self.gradients.coordinates(coordinates)
            if requirements.structure:
                fields |= self._structure_fields(f, coords, requirements)
            if requirements.confidence or requirements.distogram:
                fields |= self._confidence_fields(f, esm_layers, coords, requirements)
        return StructureOutput(**fields)

    def _structure_fields(
        self, f: dict[str, jax.Array], coords: jax.Array, requirements: OutputRequirements
    ) -> dict[str, Any]:
        feats, atom_mask = self.features, f["atom_pad_mask"][0]
        fields: dict[str, Any] = {
            "structure_coordinates": coords,
            "structure_mask": atom_mask,
            "backbone_coordinates": jnp.where(feats.backbone_mask[..., None], coords[feats.backbone_indices], 0.0),
            "backbone_mask": feats.backbone_mask,
        }
        if requirements.ligand_context:
            numbers = feats.ligand_atomic_numbers
            fields["ligand_context"] = LigandContext(coords[feats.ligand_atoms], numbers, numbers > 0)
        if requirements.sidechain_context:
            owners = f["atom_to_token_map"][0]
            fields["sidechain_context"] = SidechainContext.from_atom_features(
                coords,
                f["ref_element"][0],
                owners,
                f["ref_atom_name_chars"][0],
                atom_mask & feats.backbone_mask[owners, 0],
            )
        return fields

    def _confidence_fields(
        self,
        f: dict[str, jax.Array],
        esm_layers: tuple[jax.Array, jax.Array],
        coords: jax.Array,
        requirements: OutputRequirements,
    ) -> dict[str, Any]:
        assert self.confidence_model is not None
        with hpf_jax.allow_fp8(False), autocast(precision_dtype(self.trunk_precision)):
            conf = self.confidence_model(
                coords[None],
                f,
                esm_layers=esm_layers,
                atom_mask=f["atom_pad_mask"],
                kernel=self.kernel,
                remat=self.remat,
            )
        feats, fields = self.features, {}
        if requirements.distogram:
            fields |= {
                "distogram_logits": conf["distogram_logits"][0],
                "distogram_bins": self.distogram_bins,
                "distogram_boundaries": self.distogram_boundaries,
            }
        if (
            requirements.plddt_token
            or requirements.plddt_atom
            or requirements.plddt_ca
            or requirements.plddt_contact_rep
        ):
            atom_plddt = conf["plddt"][0]
            if requirements.plddt_atom:
                fields["plddt_atom"] = atom_plddt
            if requirements.plddt_token or requirements.plddt_ca or requirements.plddt_contact_rep:
                rep = f["token_rep_atom_idxs"][0]
                ca = atom_plddt[jnp.where(feats.backbone_mask[:, 1], feats.backbone_indices[:, 1], rep)]
                contact = atom_plddt[rep]
                if requirements.plddt_token:
                    fields["plddt_token"] = ca if self.plddt_token_atom == "ca" else contact
                if requirements.plddt_ca:
                    fields["plddt_ca"] = ca
                if requirements.plddt_contact_rep:
                    fields["plddt_contact_rep"] = contact
        if requirements.pae:
            fields["pae"] = expected_value(conf["pae_logits"][0], end=32.0)
        if requirements.pae_logits:
            pae_logits = conf["pae_logits"][0]
            fields |= {"pae_logits": pae_logits, "pae_bins": jnp.asarray(pae_bin_centers(pae_logits.shape[-1]))}
        if requirements.pde:
            fields["pde"] = expected_value(conf["pde_logits"][0], end=32.0)
        return fields
