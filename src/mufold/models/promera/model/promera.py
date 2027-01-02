from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array, PRNGKeyArray

from mufold.models.promera.config import PromeraConfig
from mufold.models.promera.model.confidence import ConfidenceModule, ContactModule
from mufold.models.promera.model.diffusion import AtomDiffusion
from mufold.models.promera.model.encoders import RelativePositionEncoder
from mufold.models.promera.model.trunk import DistogramModule, InputEmbedder, MSAModule, PairformerModule
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.recycling import EmbeddedInputs, RecyclingState, initial_carry, recycle, split_recycling, split_step_keys

__all__ = ["MSA_KEYS", "PromeraModel", "TrunkOutputs", "subsample_msa"]


class TrunkOutputs(eqx.Module):
    s_inputs: Array
    s_init: Array
    z_init: Array
    relpos: Array
    s: Array
    z: Array
    distogram_logits: Array | None = None

    @property
    def recycling_state(self) -> RecyclingState[Array]:
        return RecyclingState(self.s, self.z)


type Feats = dict[str, Array]

MSA_KEYS = ("msa", "msa_probabilities", "msa_mask", "msa_paired", "deletion_value", "has_deletion")


def subsample_msa(feats: Feats, k: int, key: PRNGKeyArray) -> Feats:
    real = feats["msa_mask"].any(axis=-1)
    order = jnp.argsort(jnp.where(real, jax.random.uniform(key, real.shape), 2.0))
    idx = order[:k]
    return feats | {name: feats[name][idx] for name in MSA_KEYS if name in feats}


class PromeraModel(eqx.Module):
    s_init: Linear
    z_init_1: Linear
    z_init_2: Linear
    input_embedder: InputEmbedder
    rel_pos: RelativePositionEncoder
    token_bonds: Linear
    s_norm: LayerNorm
    z_norm: LayerNorm
    s_recycle: Linear
    z_recycle: Linear
    msa_module: MSAModule
    disto_embed: Embedding
    pairformer_module: PairformerModule
    distogram_module: DistogramModule
    structure_module: AtomDiffusion
    inp_confidence_module: ConfidenceModule
    trunk_confidence_module: ConfidenceModule
    sm_confidence_module: ConfidenceModule
    contact_module: ContactModule
    msas_per_trunk_iter: int = eqx.field(static=True)

    def __init__(self, cfg: PromeraConfig, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 18)
        dims = cfg.dims
        s_in = dims.s_input_dim
        self.s_init = linear(s_in, dims.token_s, keys[0])
        self.z_init_1 = linear(s_in, dims.token_z, keys[1])
        self.z_init_2 = linear(s_in, dims.token_z, keys[2])
        self.input_embedder = InputEmbedder(
            dims,
            cfg.input_embedder_atom_encoder_depth,
            cfg.input_embedder_atom_encoder_heads,
            key=keys[3],
        )
        self.rel_pos = RelativePositionEncoder(dims.token_z, key=keys[4])
        self.token_bonds = linear(1, dims.token_z, keys[5])
        self.s_norm = LayerNorm(dims.token_s)
        self.z_norm = LayerNorm(dims.token_z)
        self.s_recycle = linear(dims.token_s, dims.token_s, keys[6], init="gating")
        self.z_recycle = linear(dims.token_z, dims.token_z, keys[7], init="gating")
        self.msa_module = MSAModule(dims.token_z, s_in, cfg.msa, key=keys[8])
        self.disto_embed = Embedding(51, dims.token_z, key=keys[9])
        self.pairformer_module = PairformerModule(dims, cfg.pairformer, key=keys[10])
        self.distogram_module = DistogramModule(dims.token_z, cfg.num_bins, key=keys[11])
        self.structure_module = AtomDiffusion(dims, cfg.score_model, key=keys[12])
        conf: dict[str, Any] = {"num_dist_bins": cfg.num_dist_bins, "max_dist": cfg.max_dist}
        self.inp_confidence_module = ConfidenceModule(
            dims, cfg.confidence_pairformer, inp_only=True, key=keys[13], **conf
        )
        self.trunk_confidence_module = ConfidenceModule(dims, cfg.confidence_pairformer, key=keys[14], **conf)
        self.sm_confidence_module = ConfidenceModule(
            dims, cfg.confidence_pairformer, distogram=True, key=keys[15], **conf
        )
        self.contact_module = ContactModule(dims, cfg.contact_pairformer, key=keys[16], **conf)
        self.msas_per_trunk_iter = cfg.msas_per_trunk_iter

    def embed_inputs(self, feats: Feats, *, padded: bool = True) -> EmbeddedInputs:
        """Everything before the recycling loop."""
        s_inputs = self.input_embedder(feats)
        s_init = self.s_init(s_inputs)
        z_init = self.z_init_1(s_inputs)[:, None] + self.z_init_2(s_inputs)[None, :]
        relpos = self.rel_pos(feats)
        z_init = z_init + relpos
        z_init = z_init + self.token_bonds(feats["token_bonds"][..., None].astype(jnp.float32))
        if "distogram_emb" in feats:
            z_init = z_init + jnp.where(
                feats["distogram_mask"][..., None], self.disto_embed(feats["distogram_emb"]), 0.0
            )
        return EmbeddedInputs(s_inputs=s_inputs, s_init=s_init, z_init=z_init, relpos=relpos)

    def pairformer_forward(
        self,
        feats: Feats,
        recycling_steps: int,
        *,
        key: PRNGKeyArray,
        kernel: TriangleKernelSpec = "auto",
        initial_state: RecyclingState | None = None,
        stop_recycling_gradient: bool = False,
        remat: bool = False,
        padded: bool = True,
        embedded: EmbeddedInputs | None = None,
        compute_distogram: bool = True,
    ) -> TrunkOutputs:
        emb = self.embed_inputs(feats, padded=padded) if embedded is None else embedded
        if stop_recycling_gradient and recycling_steps > 1 and hpf_jax.is_differentiating():
            keys = split_step_keys(key, recycling_steps)
            return split_recycling(
                lambda m, f, k, st, e: m.pairformer_forward(
                    f, recycling_steps - 1, key=k, kernel=kernel, initial_state=st,
                    remat=remat, padded=padded, embedded=e, compute_distogram=False,
                ),
                lambda early: self.pairformer_forward(
                    feats, 1, key=keys[-1:], kernel=kernel, initial_state=RecyclingState(early.s, early.z),
                    remat=remat, padded=padded, embedded=emb, compute_distogram=compute_distogram,
                ),
                recycling_steps,
                self, feats, keys[:-1], initial_state, emb,
            )
        assert emb.s_init is not None
        assert emb.z_init is not None
        assert emb.relpos is not None
        s_init, z_init, s_inputs, relpos = emb.s_init, emb.z_init, emb.s_inputs, emb.relpos
        mask = feats["token_pad_mask"].astype(jnp.float32)
        pair_mask = mask[:, None] * mask[None, :] if padded else None
        subsample = feats["msa"].shape[0] > self.msas_per_trunk_iter
        prepared_msa = self.msa_module.prepare_pair(z_init, kernel, remat=remat)
        prepared_pf = self.pairformer_module.prepare_pair(z_init, kernel, remat=remat)
        msa_num_mask = None
        if not subsample:
            msa_mask_f = feats["msa_mask"].astype(jnp.float32)
            msa_num_mask = jnp.maximum(jnp.einsum("si,sj->ij", msa_mask_f, msa_mask_f), 1)

        def cycle(carry: tuple[Array, Array], cycle_key: Array) -> tuple[Array, Array]:
            s, z = carry
            s = s_init + self.s_recycle(self.s_norm(s))
            z = z_init + self.z_recycle(self.z_norm(z))
            msa_feats = subsample_msa(feats, self.msas_per_trunk_iter, cycle_key) if subsample else feats
            # The MSA stack returns an updated pair state, so the outer residual adds the input pair state twice.
            z = z + self.msa_module(
                z,
                s_inputs,
                msa_feats,
                kernel=kernel,
                remat=remat,
                padded=padded,
                num_mask=msa_num_mask,
                prepared_stack=prepared_msa,
            )
            s, z = self.pairformer_module(
                s, z.astype(jnp.float32), mask, pair_mask, kernel=kernel, remat=remat, prepared_stack=prepared_pf
            )
            # The carry stays float32 across recycles: each cycle re-enters
            # through a LayerNorm, which computes in float32 anyway, so this is
            # exact -- and lax.scan needs one carry dtype under autocast.
            return s.astype(jnp.float32), z.astype(jnp.float32)

        start = initial_carry(initial_state, s_init, z_init, jnp.float32)
        keys = split_step_keys(key, recycling_steps)
        s, z = recycle(cycle, start, recycling_steps, keys, stop_gradient=stop_recycling_gradient)
        return TrunkOutputs(
            s_inputs=s_inputs,
            s_init=s_init,
            z_init=z_init,
            relpos=relpos,
            s=s,
            z=z,
            distogram_logits=self.distogram_module(z) if compute_distogram else None,
        )
