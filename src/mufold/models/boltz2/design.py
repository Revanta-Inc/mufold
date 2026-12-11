from collections.abc import Collection, Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from tensorferry import Pending

from mufold.alphabet import AMINO_ACIDS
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
from mufold.design.inputs import design_target_rows, token_rows
from mufold.design.outputs import OutputCapabilities, OutputRequirements
from mufold.design.structure import LigandContext, OutputLoss, SidechainContext, StructureOutput
from mufold.models.boltz2.config import DiffusionConfig
from mufold.models.boltz2.data import const
from mufold.models.boltz2.metrics import confidence_features
from mufold.models.boltz2.model.boltz2 import Boltz2, TrunkOutput, distogram_logits
from mufold.models.boltz2.model.trunk import has_templates
from mufold.models.boltz2.sampler import sample
from mufold.nn.kernels import TriangleKernel, check_kernel
from mufold.nn.precision import Precision, autocast, precision_dtype, resolve_precision
from mufold.soft import (
    DEFAULT_STRAIGHT_THROUGH,
    SEQUENCE_INPUTS,
    SoftChannels,
    encode_soft_channel,
    inject_soft_sequence,
    straight_through_inputs,
)
from mufold.soft import straight_through as apply_straight_through
from mufold.weights import resolve_model

AA_COLUMNS = tuple(const.token_ids[const.prot_letter_to_token[a]] for a in AMINO_ACIDS)


def _encode_soft_channel(probs: Any, channel: str, st: frozenset[str]) -> jax.Array:
    p = jnp.asarray(probs)
    p = p if jnp.issubdtype(p.dtype, jnp.floating) else p.astype(jnp.float32)
    width = int(p.shape[-1])
    if width == len(AMINO_ACIDS):
        return encode_soft_channel(p, channel, st, AA_COLUMNS, const.num_tokens)
    if width == const.num_tokens:
        return apply_straight_through(p) if channel in st else p
    raise ValueError(
        f"soft channel {channel!r} must have last dim {len(AMINO_ACIDS)} or {const.num_tokens}, got {width}"
    )


def sequence_features(
    features: Mapping[str, Any],
    probabilities: Any,
    rows: Any,
    straight_through: Collection[str] = (),
    *,
    alignment: Any = None,
    profile: Any = None,
    update_affinity: bool = False,
) -> dict[str, Any]:
    """Replace mutable query positions, retaining fixed MSA rows and gap counts."""
    st = straight_through_inputs(straight_through)
    channels = SoftChannels(
        residues=_encode_soft_channel(probabilities, "residues", st),
        alignment=_encode_soft_channel(probabilities if alignment is None else alignment, "alignment", st),
        profile=_encode_soft_channel(probabilities if profile is None else profile, "profile", st),
    )
    msa_mask = features.get("msa_mask")
    denom = (
        jnp.maximum(jnp.asarray(msa_mask, dtype=jnp.float32)[:, rows].sum(axis=0), 1.0)
        if msa_mask is not None
        else max(int(features["msa"].shape[0]), 1)
    )
    # The featurizer averages all MSA rows (gaps included), not only hits.
    res_type, msa, prof = inject_soft_sequence(
        features["res_type"],
        features["msa"],
        features["profile"],
        rows,
        channels,
        denom=denom,
    )
    out = dict(features) | {"res_type": res_type, "msa_probabilities": msa, "profile": prof}
    if update_affinity and "profile_affinity" in out:
        out["profile_affinity"] = (
            jnp.asarray(out["profile_affinity"], dtype=channels.profile.dtype).at[rows].set(channels.profile)
        )
    return out


class BoltzDesignLoss(StructureDesignLoss):
    """Consumes independent [batch, length, 20] designs with one key per design. Contact-only losses can run from the
    trunk distogram.
    """

    model: Boltz2
    features: dict
    binder_rows: jax.Array
    output_loss: OutputLoss
    target_rows: jax.Array
    backbone_indices: jax.Array
    backbone_mask: jax.Array
    ligand_indices: jax.Array
    ligand_atomic_numbers: jax.Array
    diffusion: DiffusionConfig = eqx.field(static=True)
    templates: bool = eqx.field(static=True)
    padded: bool = eqx.field(static=True)
    kernel: TriangleKernel = eqx.field(static=True)
    trunk_precision: Precision = eqx.field(static=True)
    # Sequence inputs ("residues", "alignment", "profile") that read the rounded sequence (`sequence_features`).
    straight_through: frozenset[str] = eqx.field(static=True)
    soft_inputs = frozenset(SEQUENCE_INPUTS)

    def __init__(
        self,
        model: Boltz2 | Pending[Boltz2],
        features: dict,
        binder_rows: np.ndarray,
        *,
        output_loss: OutputLoss,
        target_rows: np.ndarray | None = None,
        recycling_steps: int | Unset = Unset.DEFAULT,
        stop_recycling_gradient: bool | None = None,
        sampling_steps: int | Unset = Unset.DEFAULT,
        num_samples: int | Unset = Unset.DEFAULT,
        coordinate_gradients: bool | None = None,
        diffusion: DiffusionConfig | None = None,
        batch_size: int | Unset | None = Unset.DEFAULT,
        remat: bool | Unset = Unset.DEFAULT,
        kernel: TriangleKernel = "auto",
        trunk_precision: Precision | None = None,
        evaluation: EvaluationOptions | None = None,
        gradients: GradientPolicy | None = None,
        straight_through: Collection[str] = DEFAULT_STRAIGHT_THROUGH,
    ) -> None:
        self.straight_through = straight_through_inputs(straight_through)
        check_kernel(kernel)
        self.kernel = kernel
        self.trunk_precision = resolve_precision(trunk_precision, allow_cpu_bf16=True)
        self.evaluation = evaluation_options(
            evaluation,
            defaults=EvaluationOptions(randomness="boltz2_legacy", sample_aux="multiple"),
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
        n = features["res_type"].shape[0]
        real = np.asarray(features["token_pad_mask"]) > 0
        binder_rows = token_rows(binder_rows, n, "binder_rows", token_mask=real)
        target_rows = design_target_rows(n, binder_rows, target_rows, token_mask=real)
        self.output_loss = output_loss
        self.target_rows = jnp.asarray(target_rows, jnp.int32)
        self.diffusion = DiffusionConfig() if diffusion is None else diffusion
        # Prepare the output metadata once, independently of the objective.
        a2t = np.asarray(features["atom_to_token"])
        a2t = a2t.argmax(-1) if a2t.ndim == 2 else a2t
        bb = np.asarray(features["atom_backbone_feat"]).argmax(-1)
        indices, present = np.zeros((n, 4), np.int32), np.zeros((n, 4), bool)
        atom_valid = np.asarray(features["atom_pad_mask"]) > 0
        protein = real & (np.asarray(features["mol_type"]) == const.chain_type_ids["PROTEIN"])
        if not protein[binder_rows].all():
            raise ValueError("mutable binder rows must be protein tokens")
        for col, name in enumerate(("N", "CA", "C", "O")):
            atoms = np.flatnonzero(atom_valid & protein[a2t] & (bb == const.protein_backbone_atom_index[name] + 1))
            indices[a2t[atoms], col], present[a2t[atoms], col] = atoms, True
        if not present[protein].all():
            raise ValueError("structure design currently requires N, CA, C, O for every real protein token")
        self.backbone_indices, self.backbone_mask = jnp.asarray(indices), jnp.asarray(present)
        ligand_indices = np.flatnonzero(atom_valid & real[a2t] & ~protein[a2t])
        if ligand_indices.size:
            numbers = np.asarray(features["ref_element"])[ligand_indices].argmax(-1)
            LigandContext(np.zeros((len(numbers), 3)), numbers).validate(check_values=True)
        else:
            numbers = np.zeros((0,), np.int32)
        self.ligand_indices = jnp.asarray(ligand_indices, jnp.int32)
        self.ligand_atomic_numbers = jnp.asarray(numbers, jnp.int32)
        features = features | confidence_features(features, num_chains=len(np.unique(features["asym_id"][real])))
        self.model = resolve_model(model)
        check_weight_precision(self.model, self.trunk_precision)
        self.templates = has_templates(features)
        self.padded = not real.all()
        self.features = {k: jnp.asarray(v) for k, v in features.items() if isinstance(v, (np.ndarray, jax.Array))}
        self.binder_rows = jnp.asarray(binder_rows, jnp.int32)
        self.validate_requirements()

    @property
    def terms(self) -> OutputLoss:
        return self.output_loss

    @property
    def design_length(self) -> int:
        return self.binder_rows.shape[0]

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
            ),
        )

    def trunk(self, sequence: jax.Array, *, key: jax.Array) -> tuple[dict, TrunkOutput]:
        feats = sequence_features(self.features, sequence, self.binder_rows, self.straight_through)
        with autocast(precision_dtype(self.trunk_precision)):
            trunk = self.model.trunk(
                feats,
                recycling_steps=self.recycling_steps,
                templates=self.templates,
                kernel=self.kernel,
                remat=self.remat,
                stop_recycling_gradient=self.stop_recycling_gradient,
                padded=self.padded,
            )
        if self.trunk_precision != "fp32":
            trunk = jax.tree.map(lambda x: x.astype(jnp.float32), trunk)
            # Discard the autocast head; XLA removes that unused computation,
            # keeping the distogram head outside BF16.
            trunk = trunk._replace(pdistogram=distogram_logits(self.model, trunk.z))
        return feats, trunk

    def sample(self, state: Any, *, key: jax.Array) -> jax.Array:
        return self.sample_coordinates(*state, key=key)

    def output(self, state: Any, coordinates: jax.Array | None, *, requirements: OutputRequirements) -> StructureOutput:
        return self.model_output(*state, coordinates=coordinates, requirements=requirements)

    def sample_coordinates(self, feats: dict, trunk: Any, *, key: jax.Array) -> jax.Array:
        """[S,A,3] independent structures sharing one trunk and conditioning."""
        trunk, feats = self.gradients.sampling_inputs((trunk, feats))
        with jax.named_scope("diffusion_context"):
            context = self.model.score_context(feats, trunk)
        with jax.named_scope("diffusion_steps"):
            coords = sample(
                self.model.structure_module,
                context,
                self.diffusion,
                num_samples=self.num_samples,
                num_steps=self.sampling_steps,
                key=jax.random.fold_in(key, 2),
                remat=self.remat and self.coordinate_gradients,
            )
        return self.gradients.coordinates(coords)

    def model_output(
        self,
        feats: dict,
        trunk: Any,
        *,
        key: jax.Array | None = None,
        coordinates: jax.Array | None = None,
        requirements: OutputRequirements | None = None,
    ) -> StructureOutput:
        """Adapt stages to the shared output, evaluating only requested stages."""
        required = self.terms.requirements if requirements is None else requirements
        self.capabilities.validate(required)
        columns = jnp.asarray(AA_COLUMNS)
        output = StructureOutput(
            distogram_logits=trunk.pdistogram,
            distogram_bins=jnp.linspace(2.0, 22.0, trunk.pdistogram.shape[-1]),
            distogram_boundaries=jnp.linspace(2.0, 22.0, trunk.pdistogram.shape[-1] - 1),
            full_sequence=feats["res_type"][:, columns],
            residue_idx=feats["residue_index"],
            asym_id=feats["asym_id"],
            token_mask=feats["token_pad_mask"],
            binder_rows=self.binder_rows,
            target_rows=self.target_rows,
        )
        if not required.structure:
            return output
        if coordinates is None:
            if key is None:
                raise ValueError("structure outputs require coordinates or a random key")
            coordinates = self.sample_coordinates(feats, trunk, key=key)[0]
        coords = self.gradients.coordinates(coordinates)
        output = eqx.tree_at(
            lambda o: (o.structure_coordinates, o.backbone_coordinates, o.backbone_mask, o.structure_mask),
            output,
            (
                coords,
                jnp.where(self.backbone_mask[..., None], coords[self.backbone_indices], 0),
                self.backbone_mask,
                feats["atom_pad_mask"],
            ),
            is_leaf=lambda x: x is None,
        )
        if required.sidechain_context:
            owners = feats["atom_to_token"]
            owners = owners.argmax(-1) if owners.ndim == 2 else owners
            protein = feats["mol_type"] == const.chain_type_ids["PROTEIN"]
            valid = feats["atom_pad_mask"].astype(bool) & output.token_mask[owners].astype(bool) & protein[owners]
            output = eqx.tree_at(
                lambda o: o.sidechain_context,
                output,
                SidechainContext.from_atom_features(
                    coords, feats["ref_element"], owners, feats["ref_atom_name_chars"], valid
                ),
                is_leaf=lambda x: x is None,
            )
        if required.ligand_context:
            output = eqx.tree_at(
                lambda o: o.ligand_context,
                output,
                LigandContext(coords[self.ligand_indices], self.ligand_atomic_numbers),
                is_leaf=lambda x: x is None,
            )
        if required.confidence:
            with autocast(precision_dtype(self.trunk_precision)):
                conf = self.model.confidence(
                    feats,
                    trunk,
                    coords[None],
                    kernel=self.kernel,
                    remat=self.remat,
                    padded=self.padded,
                    keep_pair_logits=True,
                )
            output = eqx.tree_at(
                lambda o: (o.plddt_token, o.pae, o.pae_logits, o.pae_bins),
                output,
                (conf["plddt"][0], conf["pae"][0], conf["pae_logits"][0], jnp.arange(0.25, 32.0, 0.5)),
                is_leaf=lambda x: x is None,
            )
        return output
