from typing import Any, Literal

import equinox as eqx
import jax
import numpy as np
from tensorferry import Pending

from mufold.design import OutputCapabilities, OutputRequirements
from mufold.design.bias import ResidueProximityBias as ResidueProximityBias
from mufold.design.confidence import StructureAtomLayout
from mufold.models.esmfold2.design import DesignLmInput, _scale_gradient
from mufold.models.esmfold2.design_features import ESMC_VOCAB
from mufold.models.esmfold2.model.lm import lm_hidden_states
from mufold.models.promera.design import PromeraDesignLoss
from mufold.models.promera2.design_features import Promera2DesignFeatures
from mufold.models.promera2.inference import _validate_esmc
from mufold.models.promera2.model import Promera2Model, TrunkOutputs
from mufold.models.promera2.model.diffusion import ScoreContext
from mufold.weights import resolve_model

__all__ = ["ConfidenceSource", "DesignLmInput", "Promera2DesignLoss", "ResidueProximityBias"]

type ConfidenceSource = Literal["trunk", "sample"]


class Promera2DesignLoss(PromeraDesignLoss):
    """PAE comes from the trunk alone (`confidence_source="trunk"`, upstream's design mode, which needs no diffusion)
    or from sampled coordinates (`"sample"`). There is no pLDDT head."""

    model: Promera2Model  # ty: ignore[incompatible-attribute-override]
    features: Promera2DesignFeatures  # ty: ignore[incompatible-mutable-override]
    confidence_source: ConfidenceSource = eqx.field(static=True)
    lm_dropout: float = eqx.field(static=True)
    lm_input: DesignLmInput = eqx.field(static=True)
    lm_grad_scale: float = eqx.field(static=True)

    def __init__(
        self,
        model: Promera2Model | Pending[Promera2Model],
        features: Promera2DesignFeatures,
        *,
        confidence_source: ConfidenceSource = "trunk",
        lm_dropout: float = 0.0,
        lm_input: DesignLmInput = "hard",
        lm_grad_scale: float = 1.0,
        **options: Any,
    ) -> None:
        """`options` are those of :class:`PromeraDesignLoss`."""
        if confidence_source not in ("trunk", "sample"):
            raise ValueError("confidence_source must be 'trunk' or 'sample'")
        if lm_input not in ("soft", "hard", "straight_through"):
            raise ValueError("lm_input must be 'soft', 'hard', or 'straight_through'")
        if not 0.0 <= lm_dropout < 1.0:
            raise ValueError("lm_dropout must be in [0, 1)")
        if isinstance(lm_grad_scale, bool) or not np.isfinite(lm_grad_scale) or lm_grad_scale < 0.0:
            raise ValueError("lm_grad_scale must be finite and nonnegative")
        self.confidence_source, self.lm_input = confidence_source, lm_input
        self.lm_dropout, self.lm_grad_scale = float(lm_dropout), float(lm_grad_scale)
        resolved = resolve_model(model)
        if resolved.esmc is None:
            raise ValueError("design needs the model's ESM-C (load_model(esmc=...)): the binder's tokens enter it")
        _validate_esmc(resolved.esmc, resolved.config)
        if resolved.esmc.config.vocab_size != ESMC_VOCAB:
            raise ValueError(f"design expects an ESM-C with a {ESMC_VOCAB}-token vocabulary")
        if options.get("sampler_precision") is None:
            options["sampler_precision"] = "fp32"
        super().__init__(resolved, features, **options)  # ty: ignore[invalid-argument-type]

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

    def _trunk_inputs(self, sequence: jax.Array) -> dict[str, Any]:
        return {"hidden_states": self.language_model_states(sequence), "lm_dropout": self.lm_dropout}

    def _score_context(self, f: dict, trunk: TrunkOutputs) -> ScoreContext:
        return self.model.structure_module.score_model.context(f, trunk.s_inputs, trunk.z, trunk.relpos)

    def _confidence_module(self) -> Any:
        return (
            self.model.sm_confidence_module
            if self.confidence_source == "sample"
            else self.model.trunk_confidence_module
        )

    def _confidence(
        self, f: dict, trunk: TrunkOutputs, coordinates: jax.Array | None, *, prepared_stack: Any = None
    ) -> dict[str, jax.Array]:
        if self.confidence_source == "sample":
            return super()._confidence(f, trunk, coordinates, prepared_stack=prepared_stack)
        return self.model.trunk_confidence_module(
            f, trunk, kernel=self.kernel, remat=self.remat, padded=False, prepared_stack=prepared_stack
        )

    def language_model_states(self, sequence: jax.Array) -> jax.Array:
        feats, esmc = self.features, self.model.esmc
        assert esmc is not None  # checked in __init__
        if self.lm_input == "hard":
            return lm_hidden_states(
                esmc,
                feats.lm_tokens(sequence, soft=False),
                feats.lm_sequence_id,
                feats.token_lm_index,
                precision=self.trunk_precision,
            )
        states = lm_hidden_states(
            esmc,
            feats.lm_input_ids,
            feats.lm_sequence_id,
            feats.token_lm_index,
            remat=self.remat,
            soft_tokens=feats.lm_tokens(sequence, soft=True, straight_through=self.lm_input == "straight_through"),
            precision="fp32",
        )
        return _scale_gradient(states, self.lm_grad_scale)

    def atom_layout(self, state: Any) -> StructureAtomLayout:
        f = state[0]
        return StructureAtomLayout.from_features(
            f["atom_to_token"], f["ref_atom_name_chars"], f["atom_pad_mask"], f["token_pad_mask"]
        )
