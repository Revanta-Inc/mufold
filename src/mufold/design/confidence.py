from contextlib import nullcontext
from dataclasses import replace
from typing import Any, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.prepared import PreparedJob

from .evaluation import StructureDesignLoss
from .outputs import OutputCapabilities, OutputRequirements, validate_output
from .structure import PROTEIN_ATOM_NAMES, OutputLoss, StructureOutput

_CONFIDENCE_FIELDS = ("plddt", "plddt_ca", "plddt_contact_rep", "pae", "pae_logits")


def confidence_requirements(required: OutputRequirements) -> OutputRequirements:
    """Only learned confidence products; the evaluator receives supplied geometry."""
    return OutputRequirements(**{name: getattr(required, name) for name in _CONFIDENCE_FIELDS})


class StructureAtomLayout(eqx.Module):
    """Dynamic canonical-protein atom identities in a fixed-capacity buffer."""

    atom_token: jax.Array
    atom_name_ids: jax.Array
    atom_mask: jax.Array
    token_mask: jax.Array

    @classmethod
    def from_features(cls, owners: jax.Array, names: jax.Array, mask: jax.Array, token_mask: jax.Array) -> Self:
        if names.ndim == 3:
            names = names.argmax(-1)
        if owners.ndim != 1 or names.shape != (len(owners), 4) or mask.shape != owners.shape:
            raise ValueError("atom layout needs owners/mask [A] and ASCII-minus-32 names [A,4]")
        allowed = jnp.asarray([[ord(c) - 32 for c in name.ljust(4)] for name in PROTEIN_ATOM_NAMES])
        matches = jnp.all(names[:, None] == allowed[None], -1)
        ids = jnp.where(matches.any(-1), matches.argmax(-1), -1)
        return cls(owners, ids, mask.astype(bool), token_mask.astype(bool))


class ProteinAtomMapping(eqx.Module):
    destination_to_source: jax.Array
    source_to_destination: jax.Array

    def __init__(self, source: PreparedJob, destination: PreparedJob) -> None:
        def keys(job: PreparedJob) -> list[tuple[str, int, str]]:
            if job.n_token != job.n_allocated_token or not np.all(job.token_mol_type == "protein"):
                raise ValueError("confidence transfer requires unpadded canonical protein tokens")
            result = list(
                zip(job.token_chain_id.tolist(), job.token_res_id.tolist(), job.token_ins_code.tolist(), strict=True)
            )
            if len(set(result)) != len(result):
                raise ValueError("ambiguous chain/residue identities in confidence mapping")
            if not set(job.atom_array.atom_name).issubset(PROTEIN_ATOM_NAMES):
                raise ValueError("confidence transfer supports canonical protein atoms only")
            return result

        source_keys, destination_keys = keys(source), keys(destination)
        if set(source_keys) != set(destination_keys):
            raise ValueError("confidence jobs must have the same chain/residue identities")
        index = {key: i for i, key in enumerate(source_keys)}
        order = np.asarray([index[key] for key in destination_keys], np.int32)
        source_names = source.atom_array.res_name[source.token_atom]
        destination_names = destination.atom_array.res_name[destination.token_atom]
        canonical = {
            "ALA",
            "ARG",
            "ASN",
            "ASP",
            "CYS",
            "GLN",
            "GLU",
            "GLY",
            "HIS",
            "ILE",
            "LEU",
            "LYS",
            "MET",
            "PHE",
            "PRO",
            "SER",
            "THR",
            "TRP",
            "TYR",
            "VAL",
        }
        if not set(source_names).issubset(canonical) or not np.array_equal(source_names[order], destination_names):
            raise ValueError("confidence jobs must have matching canonical protein sequences")
        self.destination_to_source = jnp.asarray(order)
        self.source_to_destination = jnp.asarray(np.argsort(order), jnp.int32)

    def coordinates(
        self, coordinates: jax.Array, source: StructureAtomLayout, destination: StructureAtomLayout
    ) -> jax.Array:
        n, width = len(self.source_to_destination), len(PROTEIN_ATOM_NAMES)
        if source.token_mask.shape != (n,) or destination.token_mask.shape != (n,):
            raise ValueError("atom layouts do not match the mapping's token counts")
        if coordinates.shape != (len(source.atom_token), 3):
            raise ValueError("source coordinates must match its atom buffer")
        valid = source.atom_mask & (source.atom_name_ids >= 0) & (source.atom_token >= 0) & (source.atom_token < n)
        keys = jnp.clip(source.atom_token, 0, n - 1) * width + jnp.maximum(source.atom_name_ids, 0)
        lookup = jnp.full(n * width, -1, jnp.int32).at[keys].max(jnp.where(valid, jnp.arange(len(valid)), -1))
        owners = self.destination_to_source[jnp.clip(destination.atom_token, 0, n - 1)]
        indices = lookup[owners * width + jnp.maximum(destination.atom_name_ids, 0)]
        found = (
            (indices >= 0)
            & (destination.atom_name_ids >= 0)
            & (destination.atom_token >= 0)
            & (destination.atom_token < n)
        )
        missing = jnp.any(destination.atom_mask & ~found)
        message = "a real evaluator atom is missing from the source structure"
        try:
            if bool(missing):
                raise ValueError(message)
        except jax.errors.TracerBoolConversionError:
            pass
        indices = eqx.error_if(indices, missing, message)
        mapped = coordinates[jnp.maximum(indices, 0)]
        return jnp.where(destination.atom_mask[:, None], jnp.where(found[:, None], mapped, jnp.nan), 0)

    def matching_outputs(self, source: StructureOutput, destination: StructureOutput) -> jax.Array:
        order = self.destination_to_source
        if source.full_sequence.shape != destination.full_sequence.shape or len(order) != len(source.full_sequence):
            raise ValueError("confidence outputs must have the mapping's residue counts")
        if (
            source.binder_rows.shape != destination.binder_rows.shape
            or source.target_rows.shape != destination.target_rows.shape
        ):
            raise ValueError("confidence transfer requires matching binder and target selections")
        # Adapters may feed soft or straight-through residue inputs to their
        # trunks. Compare the rounded identities used by both atom topologies.
        valid = jnp.all(source.full_sequence.argmax(-1)[order] == destination.full_sequence.argmax(-1))
        valid &= jnp.all(jnp.isfinite(source.full_sequence)) & jnp.all(jnp.isfinite(destination.full_sequence))
        valid &= jnp.all(order[destination.binder_rows] == source.binder_rows)
        valid &= jnp.all(jnp.sort(order[destination.target_rows]) == jnp.sort(source.target_rows))
        valid &= jnp.all(source.token_mask[order] == destination.token_mask)
        message = "confidence transfer requires matching rounded sequences and binder/target identities"
        try:
            if not bool(valid):
                raise ValueError(message)
        except jax.errors.TracerBoolConversionError:
            pass
        return eqx.error_if(valid, ~valid, message)


class ConfidenceScoredDesignLoss(StructureDesignLoss):
    source: StructureDesignLoss
    confidence: StructureDesignLoss
    mapping: ProteinAtomMapping
    output_loss: OutputLoss

    def __init__(
        self,
        source: StructureDesignLoss,
        confidence: StructureDesignLoss,
        mapping: ProteinAtomMapping,
        *,
        output_loss: OutputLoss,
    ) -> None:
        if isinstance(source, ConfidenceScoredDesignLoss) or isinstance(confidence, ConfidenceScoredDesignLoss):
            raise ValueError("nested confidence transfer is unsupported")
        if source.design_length != confidence.design_length:
            raise ValueError("confidence adapters must design the same binder length")
        self.source, self.confidence, self.mapping, self.output_loss = source, confidence, mapping, output_loss
        self.evaluation, self.gradients = source.evaluation, source.gradients
        self.validate_requirements()
        required = output_loss.requirements
        boundaries = getattr(source, "distogram_boundaries", None)
        if boundaries is not None:
            try:
                last = float(np.asarray(boundaries)[-1])
                if any(float(cutoff) > last for cutoff in output_loss.distogram_cutoffs):
                    raise ValueError(f"distogram cutoffs exceed the source's last finite boundary, {last:g} A")
            except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
                pass
        confidence.validate_requirements(confidence_requirements(required))
        source.validate_requirements(replace(required, **dict.fromkeys(_CONFIDENCE_FIELDS, False)))
        if (
            type(source).atom_layout is StructureDesignLoss.atom_layout
            or type(confidence).atom_layout is StructureDesignLoss.atom_layout
        ):
            raise ValueError("confidence transfer needs atom_layout support on both adapters")

    @property
    def terms(self) -> OutputLoss:
        return self.output_loss

    @property
    def design_length(self) -> int:
        return self.source.design_length

    @property
    def capabilities(self) -> OutputCapabilities:
        outputs = self.source.capabilities.outputs
        outputs = replace(
            outputs, **{name: getattr(self.confidence.capabilities.outputs, name) for name in _CONFIDENCE_FIELDS}
        )
        conventions = replace(
            self.source.capabilities.conventions, plddt=self.confidence.capabilities.conventions.plddt
        )
        return OutputCapabilities(outputs, conventions)

    def trunk(self, sequence: jax.Array, /, *, key: jax.Array) -> tuple[Any, Any]:
        states = []
        for adapter, stream in zip((self.source, self.confidence), jax.random.split(key), strict=True):
            precision = adapter.evaluation.matmul_precision
            with nullcontext() if precision is None else jax.default_matmul_precision(precision):
                states.append(adapter.trunk(sequence, key=stream))
        return states[0], states[1]

    def sample(self, state: tuple[Any, Any], *, key: jax.Array) -> jax.Array:
        return self.source.sample(state[0], key=key)

    def output(
        self, state: tuple[Any, Any], coordinates: jax.Array | None, *, requirements: OutputRequirements
    ) -> StructureOutput:
        self.capabilities.validate(requirements)
        required_confidence = confidence_requirements(requirements)
        native = replace(requirements, **dict.fromkeys(_CONFIDENCE_FIELDS, False))
        output = self.source.output(state[0], coordinates, requirements=native)
        if output.conventions != self.source.capabilities.conventions:
            raise ValueError("source output conventions do not match its declared capabilities")
        validate_output(output, native)
        fields: dict[str, Any] = {"conventions": self.capabilities.conventions}
        if required_confidence.confidence:
            if coordinates is None:
                raise ValueError("transferred confidence requires supplied source coordinates")
            mapped = self.mapping.coordinates(
                jax.lax.stop_gradient(coordinates),
                self.source.atom_layout(state[0]),
                self.confidence.atom_layout(state[1]),
            )
            precision = self.confidence.evaluation.matmul_precision
            with nullcontext() if precision is None else jax.default_matmul_precision(precision):
                scored = self.confidence.output(state[1], mapped, requirements=required_confidence)
            if scored.conventions != self.confidence.capabilities.conventions:
                raise ValueError("confidence output conventions do not match its declared capabilities")
            validate_output(scored, required_confidence)
            valid = self.mapping.matching_outputs(output, scored)
            order = self.mapping.source_to_destination
            for name in _CONFIDENCE_FIELDS:
                if getattr(required_confidence, name):
                    values = getattr(scored, name)[order]
                    if name in ("pae", "pae_logits"):
                        values = values[:, order]
                    fields[name] = jnp.where(valid, values, jnp.nan)
            if required_confidence.pae_logits:
                fields["pae_bins"] = scored.pae_bins
        return replace(output, **fields)
