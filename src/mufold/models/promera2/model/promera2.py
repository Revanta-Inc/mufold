import equinox as eqx
import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array, PRNGKeyArray

from mufold.models.esmc.model import EsmcModel
from mufold.models.esmfold2.model.lm import lm_hidden_states
from mufold.models.promera.model.encoders import RelativePositionEncoder
from mufold.models.promera.model.promera import subsample_msa
from mufold.models.promera.model.trunk import DistogramModule, MSAModule, PairformerModule
from mufold.models.promera2.config import Promera2Config
from mufold.models.promera2.model.confidence import PAEConfidenceModule
from mufold.models.promera2.model.diffusion import AtomDiffusion
from mufold.models.promera2.model.trunk import ESMCPairEmbedder, InputEmbedder
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.recycling import EmbeddedInputs, RecyclingState, recycle, split_recycling, split_step_keys

__all__ = ["Promera2Model", "TrunkOutputs"]

type Feats = dict[str, Array]


class TrunkOutputs(eqx.Module):
    s_inputs: Array
    z_init: Array
    relpos: Array
    z: Array
    distogram_logits: Array | None = None

    @property
    def s_init(self) -> None:
        return None

    @property
    def recycling_state(self) -> RecyclingState[Array]:
        return RecyclingState(None, self.z)


def _initial_pair(initial: RecyclingState | None, z_like: Array) -> Array:
    if initial is None:
        return jnp.zeros(z_like.shape, jnp.float32)
    if initial.s is not None:
        raise ValueError("Promera-2 has a pair-only trunk; initial_state.s must be None")
    if initial.z.shape != z_like.shape:
        raise ValueError(f"initial_state.z has shape {initial.z.shape}; the trunk carries {z_like.shape}")
    return initial.z.astype(jnp.float32)


class Promera2Model(eqx.Module):
    z_init_1: Linear
    z_init_2: Linear
    input_embedder: InputEmbedder
    rel_pos: RelativePositionEncoder
    token_bonds: Linear
    esmc_pair_embedder: ESMCPairEmbedder
    z_norm: LayerNorm
    z_recycle: Linear
    msa_module: MSAModule
    disto_embed: Embedding
    pairformer_module: PairformerModule
    distogram_module: DistogramModule
    structure_module: AtomDiffusion
    trunk_confidence_module: PAEConfidenceModule
    sm_confidence_module: PAEConfidenceModule
    config: Promera2Config = eqx.field(static=True)
    msas_per_trunk_iter: int = eqx.field(static=True)
    esmc: EsmcModel | None = None

    def __init__(self, cfg: Promera2Config, *, esmc: EsmcModel | None = None, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 14)
        dims = cfg.dims
        s_in = dims.s_input_dim
        self.config = cfg
        self.z_init_1 = linear(s_in, dims.token_z, keys[0])
        self.z_init_2 = linear(s_in, dims.token_z, keys[1])
        self.input_embedder = InputEmbedder(dims, key=keys[2])
        self.rel_pos = RelativePositionEncoder(dims.token_z, key=keys[3])
        self.token_bonds = linear(1, dims.token_z, keys[4])
        self.esmc_pair_embedder = ESMCPairEmbedder(dims, cfg.esmc, key=keys[5])
        self.z_norm = LayerNorm(dims.token_z)
        self.z_recycle = linear(dims.token_z, dims.token_z, keys[6], init="gating")
        self.msa_module = MSAModule(dims.token_z, s_in, cfg.msa, key=keys[7])
        self.disto_embed = Embedding(51, dims.token_z, key=keys[8])
        self.pairformer_module = PairformerModule(dims, cfg.pairformer, key=keys[9])
        self.distogram_module = DistogramModule(dims.token_z, cfg.num_bins, key=keys[10])
        self.structure_module = AtomDiffusion(dims, cfg.score_model, key=keys[11])
        self.trunk_confidence_module = PAEConfidenceModule(dims, cfg.confidence_pairformer, key=keys[12])
        self.sm_confidence_module = PAEConfidenceModule(
            dims,
            cfg.confidence_pairformer,
            distogram=True,
            num_dist_bins=cfg.num_dist_bins,
            max_dist=cfg.max_dist,
            key=keys[13],
        )
        self.esmc = esmc
        self.msas_per_trunk_iter = cfg.msas_per_trunk_iter

    def compute_lm_hidden_states(self, feats: Feats) -> Array:
        if self.esmc is None:
            raise ValueError("this model has no ESM-C: load one (`load_model(esmc=...)`) or pass `lm_hidden_states`")
        return lm_hidden_states(
            self.esmc,
            feats["esmc_input_ids"],
            feats["esmc_sequence_id"],
            feats["esmc_crop_to_input"],
        )

    def embed_inputs(
        self,
        feats: Feats,
        *,
        hidden_states: Array | None = None,
        lm_dropout: float = 0.0,
        dropout_key: PRNGKeyArray | None = None,
    ) -> EmbeddedInputs:
        """Everything before the recycling loop."""
        s_inputs = self.input_embedder(feats)
        z_init = self.z_init_1(s_inputs)[:, None] + self.z_init_2(s_inputs)[None, :]
        relpos = self.rel_pos(feats)
        z_init = z_init + relpos
        z_init = z_init + self.token_bonds(feats["token_bonds"][..., None].astype(jnp.float32))
        if hidden_states is None:
            hidden_states = self.compute_lm_hidden_states(feats)
        esmc_pair = self.esmc_pair_embedder.language_model(
            hidden_states, lm_dropout=lm_dropout, dropout_key=dropout_key
        )
        z_init = z_init + esmc_pair.astype(z_init.dtype)
        if "distogram_emb" in feats:
            z_init = z_init + jnp.where(
                feats["distogram_mask"][..., None], self.disto_embed(feats["distogram_emb"]), 0.0
            )
        return EmbeddedInputs(s_inputs=s_inputs, s_init=None, z_init=z_init, relpos=relpos)

    def pairformer_forward(
        self,
        feats: Feats,
        recycling_steps: int,
        *,
        key: PRNGKeyArray,
        hidden_states: Array | None = None,
        lm_dropout: float = 0.0,
        kernel: TriangleKernelSpec = "auto",
        initial_state: RecyclingState | None = None,
        stop_recycling_gradient: bool = False,
        remat: bool = False,
        padded: bool = True,
        embedded: EmbeddedInputs | None = None,
        compute_distogram: bool = True,
    ) -> TrunkOutputs:
        if embedded is None:
            k_drop, key = jax.random.split(key) if lm_dropout > 0.0 else (None, key)
            embedded = self.embed_inputs(feats, hidden_states=hidden_states, lm_dropout=lm_dropout, dropout_key=k_drop)
        if stop_recycling_gradient and recycling_steps > 1 and hpf_jax.is_differentiating():
            keys = split_step_keys(key, recycling_steps)
            return split_recycling(
                lambda m, f, k, st, e: m.pairformer_forward(
                    f, recycling_steps - 1, key=k, kernel=kernel, initial_state=st,
                    remat=remat, padded=padded, embedded=e, compute_distogram=False,
                ),
                lambda early: self.pairformer_forward(
                    feats, 1, key=keys[-1:], kernel=kernel, initial_state=RecyclingState(None, early.z),
                    remat=remat, padded=padded, embedded=embedded, compute_distogram=compute_distogram,
                ),
                recycling_steps,
                self, feats, keys[:-1], initial_state, embedded,
            )
        assert embedded.z_init is not None
        assert embedded.relpos is not None
        z_init, s_inputs, relpos = embedded.z_init, embedded.s_inputs, embedded.relpos
        mask = feats["token_pad_mask"].astype(jnp.float32)
        pair_mask = mask[:, None] * mask[None, :] if padded else None
        subsample = feats["msa"].shape[0] > self.msas_per_trunk_iter
        prepared_msa = self.msa_module.prepare_pair(z_init, kernel, remat=remat)
        prepared_pf = self.pairformer_module.prepare_pair(z_init, kernel, remat=remat)
        msa_num_mask = None
        if not subsample:
            msa_mask_f = feats["msa_mask"].astype(jnp.float32)
            msa_num_mask = jnp.maximum(jnp.einsum("si,sj->ij", msa_mask_f, msa_mask_f), 1)

        def cycle(z: Array, cycle_key: Array) -> Array:
            z = z_init + self.z_recycle(self.z_norm(z))
            msa_feats = subsample_msa(feats, self.msas_per_trunk_iter, cycle_key) if subsample else feats
            # As in Promera, the MSA stack returns an updated pair state, so this adds the input pair state twice.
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
            _, z = self.pairformer_module(
                None, z.astype(jnp.float32), mask, pair_mask, kernel=kernel, remat=remat, prepared_stack=prepared_pf
            )
            return z.astype(jnp.float32)

        start = _initial_pair(initial_state, z_init)
        keys = split_step_keys(key, recycling_steps)
        z = recycle(cycle, start, recycling_steps, keys, stop_gradient=stop_recycling_gradient)
        return TrunkOutputs(
            s_inputs=s_inputs,
            z_init=z_init,
            relpos=relpos,
            z=z,
            distogram_logits=self.distogram_module(z) if compute_distogram else None,
        )
