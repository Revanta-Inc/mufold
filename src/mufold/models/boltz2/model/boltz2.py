from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.boltz2.config import Boltz2Config
from mufold.models.boltz2.model.affinity import AffinityModule, affinity_modules, predict_affinity
from mufold.models.boltz2.model.confidence import ConfidenceModule, confidence_module
from mufold.models.boltz2.model.diffusion import (
    HOIST_TOKEN_BIASES_ABOVE,
    AtomDiffusion,
    ScoreContext,
    score_model_blocks,
)
from mufold.models.boltz2.model.diffusion_conditioning import DiffusionConditioning
from mufold.models.boltz2.model.encoders import InputEmbedder
from mufold.models.boltz2.model.pairformer import PairformerModule
from mufold.models.boltz2.model.trunk import (
    RECOMPUTE_Z_INIT_ABOVE,
    BFactorModule,
    ContactConditioning,
    DistogramModule,
    MSAModule,
    RelativePositionEncoder,
    TemplateV2Module,
    token_bonds_linear,
    token_bonds_type_embedding,
    trunk_forward,
    trunk_inputs,
)
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import BF16_PAIR_ABOVE, env_threshold
from mufold.nn.recycling import EmbeddedInputs, RecyclingState

__all__ = ["Boltz2", "RecyclingState", "TrunkOutput", "block_lists"]

type Feats = dict[str, Array]


class TrunkOutput(NamedTuple):
    s_inputs: Float[Array, "n c_s"]
    s: Float[Array, "n c_s"]
    z: Float[Array, "n n c_z"]
    relpos: Float[Array, "n n c_z"] | None
    pdistogram: Float[Array, "n n b"]

    @property
    def recycling_state(self) -> RecyclingState:
        return RecyclingState(self.s, self.z)


class Boltz2(eqx.Module):
    input_embedder: InputEmbedder
    s_init: Linear
    z_init_1: Linear
    z_init_2: Linear
    rel_pos: RelativePositionEncoder
    token_bonds: Linear
    token_bonds_type: Embedding
    contact_conditioning: ContactConditioning
    s_norm: LayerNorm
    z_norm: LayerNorm
    s_recycle: Linear
    z_recycle: Linear
    template_module: TemplateV2Module | None
    msa_module: MSAModule
    pairformer_module: PairformerModule
    diffusion_conditioning: DiffusionConditioning
    structure_module: AtomDiffusion
    distogram_module: DistogramModule
    bfactor_module: BFactorModule | None
    confidence_module: ConfidenceModule
    affinity_module1: AffinityModule | None
    affinity_module2: AffinityModule | None
    affinity_mw_correction: bool = eqx.field(static=True)

    def __init__(self, cfg: Boltz2Config, *, key: PRNGKeyArray) -> None:
        d = cfg.dims
        k = iter(jax.random.split(key, 20))
        self.input_embedder = InputEmbedder(d, cfg.embedder, key=next(k))
        self.s_init = linear(d.token_s, d.token_s, next(k))
        self.z_init_1 = linear(d.token_s, d.token_z, next(k))
        self.z_init_2 = linear(d.token_s, d.token_z, next(k))
        self.rel_pos = RelativePositionEncoder(
            d.token_z,
            fix_sym_check=cfg.fix_sym_check,
            cyclic_pos_enc=cfg.cyclic_pos_enc,
            key=next(k),
        )
        self.token_bonds = token_bonds_linear(d.token_z, key=next(k))
        self.token_bonds_type = token_bonds_type_embedding(d.token_z, key=next(k))
        self.contact_conditioning = ContactConditioning(
            d.token_z, cfg.conditioning_cutoff_min, cfg.conditioning_cutoff_max, key=next(k)
        )
        self.s_norm = LayerNorm(d.token_s)
        self.z_norm = LayerNorm(d.token_z)
        self.s_recycle = linear(d.token_s, d.token_s, next(k), init="gating")
        self.z_recycle = linear(d.token_z, d.token_z, next(k), init="gating")
        tk = next(k)
        self.template_module = (
            TemplateV2Module(d.token_z, cfg.template.template_dim, cfg.template.template_blocks, key=tk)
            if cfg.use_templates
            else None
        )
        m = cfg.msa
        self.msa_module = MSAModule(
            m.msa_s,
            d.token_z,
            d.token_s,
            m.msa_blocks,
            m.pairwise_head_width,
            m.pairwise_num_heads,
            m.use_paired_feature,
            key=next(k),
        )
        p = cfg.pairformer
        self.pairformer_module = PairformerModule(
            d.token_s,
            d.token_z,
            p.num_blocks,
            p.num_heads,
            p.pairwise_head_width,
            p.pairwise_num_heads,
            key=next(k),
        )
        self.diffusion_conditioning = DiffusionConditioning(d, cfg.score_model, key=next(k))
        self.structure_module = AtomDiffusion(d, cfg.score_model, key=next(k))
        self.distogram_module = DistogramModule(d.token_z, d.num_bins, key=next(k))
        bk = next(k)
        self.bfactor_module = BFactorModule(d.token_s, d.num_bins, key=bk) if cfg.predict_bfactor else None
        self.confidence_module = confidence_module(cfg, key=next(k))
        ak = next(k)
        if cfg.affinity is not None:
            self.affinity_module1, self.affinity_module2 = affinity_modules(cfg, key=ak)
            self.affinity_mw_correction = cfg.affinity.mw_correction
        else:
            self.affinity_module1 = self.affinity_module2 = None
            self.affinity_mw_correction = False

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.input_embedder,) if self.affinity_module1 is not None else ()

    def embed_inputs(self, feats: Feats, *, s_inputs: Float[Array, "n c_s"] | None = None) -> EmbeddedInputs:
        if s_inputs is None:
            s_inputs = self.input_embedder(feats)
        return trunk_inputs(self, s_inputs, feats)

    def trunk(
        self,
        feats: Feats,
        *,
        recycling_steps: int,
        templates: bool,
        kernel: TriangleKernelSpec = "auto",
        remat: bool = False,
        stop_recycling_gradient: bool = False,
        initial_state: RecyclingState | None = None,
        padded: bool = True,
        embedded: EmbeddedInputs | None = None,
        msa_num_mask: Array | None = None,
        compute_distogram: bool = True,
    ) -> TrunkOutput:
        if embedded is None:
            s_inputs = self.input_embedder(feats)
            n_tok = int(s_inputs.shape[0])
            keep_relpos = n_tok <= env_threshold("MUFOLD_DROP_RELPOS_ABOVE", BF16_PAIR_ABOVE)
            if not keep_relpos and n_tok > env_threshold("MUFOLD_RECOMPUTE_Z_INIT_ABOVE", RECOMPUTE_Z_INIT_ABOVE):
                s_init, z_init, relpos = self.s_init(s_inputs), None, None
            else:
                emb = trunk_inputs(self, s_inputs, feats, return_relpos=keep_relpos)
                assert emb.s_init is not None
                s_init, z_init, relpos = emb.s_init, emb.z_init, emb.relpos
                if msa_num_mask is None:
                    msa_num_mask = emb.msa_num_mask
        else:
            assert embedded.s_init is not None
            s_inputs, s_init, z_init, relpos = embedded.s_inputs, embedded.s_init, embedded.z_init, embedded.relpos
            if msa_num_mask is None:
                msa_num_mask = embedded.msa_num_mask
        s, z = trunk_forward(
            self,
            s_inputs,
            s_init,
            z_init,
            feats,
            recycling_steps=recycling_steps,
            templates=templates and self.template_module is not None,
            kernel=kernel,
            remat=remat,
            stop_recycling_gradient=stop_recycling_gradient,
            initial_state=initial_state,
            padded=padded,
            msa_num_mask=msa_num_mask,
        )
        pdistogram = self.distogram_module(z)[:, :, 0] if compute_distogram else jnp.empty((0,), z.dtype)
        return TrunkOutput(s_inputs, s, z, relpos, pdistogram)

    def bfactor(self, trunk: TrunkOutput) -> Array | None:
        return None if self.bfactor_module is None else self.bfactor_module(trunk.s)

    def score_context(self, feats: Feats, trunk: TrunkOutput) -> ScoreContext:
        n_tok = int(trunk.z.shape[0])
        hoist = n_tok <= env_threshold("MUFOLD_HOIST_TOKEN_BIASES_ABOVE", HOIST_TOKEN_BIASES_ABOVE)
        conditioning, z_cond = self.diffusion_conditioning.encode_pair_and_atoms(
            trunk.s,
            trunk.z,
            trunk.relpos,
            feats,
            rel_pos=self.rel_pos,
            project_token_bias=hoist,
        )
        return self.structure_module.context(
            feats,
            trunk.s_inputs.astype(jnp.float32),
            trunk.s.astype(jnp.float32),
            conditioning,
            z_cond=None if hoist else z_cond,
            token_trans_proj_z=None if hoist else self.diffusion_conditioning.token_trans_proj_z,
        )

    def confidence(
        self,
        feats: Feats,
        trunk: TrunkOutput,
        coords: Float[Array, "S N 3"],
        *,
        kernel: TriangleKernelSpec = "auto",
        remat: bool = False,
        padded: bool = True,
        distogram_contact: Float[Array, "n n"] | None = None,
        keep_pair_logits: bool | None = None,
    ) -> dict[str, Array]:
        return self.confidence_module(
            trunk.s_inputs,
            trunk.s,
            trunk.z,
            coords,
            feats,
            trunk.pdistogram if distogram_contact is None else distogram_contact,
            kernel=kernel,
            remat=remat,
            padded=padded,
            keep_pair_logits=keep_pair_logits,
        )

    def affinity(
        self,
        feats: Feats,
        trunk: TrunkOutput,
        coords: Float[Array, "S N 3"],
        iptm: Float[Array, " S"],
        *,
        kernel: TriangleKernelSpec = "auto",
    ) -> dict[str, Array]:
        """The two-head affinity ensemble on the best-ipTM sample (``boltz2_aff`` only)."""
        if self.affinity_module1 is None or self.affinity_module2 is None:
            raise ValueError("this model has no affinity heads; load it with affinity=True")
        s_inputs = self.input_embedder(feats, affinity=True)
        return predict_affinity(
            (self.affinity_module1, self.affinity_module2),
            s_inputs,
            trunk.z,
            coords,
            iptm,
            feats,
            mw_correction=self.affinity_mw_correction,
            kernel=kernel,
        )


def block_lists(model: Boltz2) -> tuple:
    """Every scanned block list, for :func:`mufold.nn.scan.prestack` after loading."""
    lists = [
        model.input_embedder.atom_attention_encoder.atom_encoder.diffusion_transformer.layers,
        model.pairformer_module.layers,
        model.msa_module.layers,
        model.diffusion_conditioning.atom_enc_proj_z,
        model.diffusion_conditioning.atom_dec_proj_z,
        model.diffusion_conditioning.token_trans_proj_z,
        *score_model_blocks(model.structure_module),
        model.confidence_module.pairformer_stack.layers,
    ]
    if model.template_module is not None:
        lists.append(model.template_module.pairformer.layers)
    for head in (model.affinity_module1, model.affinity_module2):
        if head is not None:
            lists.append(head.pairformer_stack.layers)
    return tuple(lists)
