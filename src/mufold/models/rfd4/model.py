from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold.convert import load_prepare, load_weights_async
from mufold.models.rfd4.config import NetworkConfig, RFD4Config, rfd4_release
from mufold.models.rfd4.constants import ALLOWED_RESIDUES, ATOM_MASK, C_CRDGRP, C_SEQ
from mufold.models.rfd4.features import Batch, FeatureFactory
from mufold.models.rfd4.nn import (
    AdaptiveLayerNorm,
    MultiheadAttnAndTransition,
    PairReprUpdate,
    RMSNorm,
    Transition,
    norm,
)
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import Precision
from mufold.nn.scan import Stacked
from mufold.weights import checkpoint_path

__all__ = ["RFD4", "AutoEncoder", "DecoderTransformer", "EncoderTransformer", "LocalLatentsTransformer", "load_model"]


def _readout(dim: int, out: int, *, cfg: NetworkConfig | None = None, key: PRNGKeyArray) -> tuple:
    return (LayerNorm(dim) if cfg is None else norm(dim, cfg), Linear(dim, out, key=key, use_bias=False))


def _head(layers: tuple, x: Array) -> Array:
    return layers[1](layers[0](x))


def _trunk(
    layers: list | Stacked,
    updates: list | Stacked,
    s: Array,
    z: Array | None,
    c: Array,
    mask: Array,
    every: int,
) -> tuple[Array, Array | None]:
    if not isinstance(layers, Stacked):
        assert isinstance(updates, list)
        for i, layer in enumerate(layers):
            s = layer(s, z, c, mask)
            update = updates[i] if i < len(updates) else None
            if update is not None:
                z = update(s, z, mask)
        return s, z

    def step(carry: tuple, item: tuple) -> tuple[tuple, None]:
        s, z = carry
        i, params = item
        s = eqx.combine(params, layers.static)(s, z, c, mask)
        if isinstance(updates, Stacked):
            # Pair updates occur only between selected transformer blocks.
            # Keep their parameters stacked once outside all recycling/flow loops.
            def update(z: Array) -> Array:
                params = jax.tree.map(lambda x: x[i // every], updates.params)
                return eqx.combine(params, updates.static)(s, z, mask)

            z = jax.lax.cond((i % every == 0) & (i < len(layers) - 1), update, lambda z: z, z)
        return (s, z), None

    return jax.lax.scan(step, (s, z), (jnp.arange(len(layers)), layers.params))[0]


class PairReprBuilder(eqx.Module):
    init_repr_factory: FeatureFactory
    cond_factory: FeatureFactory | None
    adaln: AdaptiveLayerNorm | None

    def __init__(self, cfg: NetworkConfig, *, key: PRNGKeyArray) -> None:
        a, b, c = jax.random.split(key, 3)
        self.init_repr_factory = FeatureFactory(
            cfg.feats_pair_repr, cfg.pair_repr_dim, cfg, mode="pair", use_ln_out=True, key=a
        )
        self.cond_factory = self.adaln = None
        if cfg.feats_pair_cond:
            self.cond_factory = FeatureFactory(
                cfg.feats_pair_cond, cfg.dim_cond, cfg, mode="pair", use_ln_out=True, compact=True, key=b
            )
            self.adaln = AdaptiveLayerNorm(cfg.pair_repr_dim, cfg.dim_cond, cfg, key=c)

    def __call__(self, batch: Batch) -> Array:
        z = self.init_repr_factory(batch)
        if self.cond_factory is not None and self.adaln is not None:
            mask = batch["padding_mask"]
            z = self.adaln(z, self.cond_factory(batch), mask[:, None] & mask[None, :])
        return z


class LocalLatentsTransformer(eqx.Module):
    init_repr_factory: FeatureFactory
    cond_factory: FeatureFactory
    transition_c_1: Transition
    transition_c_2: Transition
    pair_repr_builder: PairReprBuilder
    transformer_layers: list[MultiheadAttnAndTransition] | Stacked
    pair_update_layers: list[PairReprUpdate | None] | Stacked
    s_cycle_norm: LayerNorm | RMSNorm | None
    s_cycle_proj: Linear | None
    z_cycle_norm: LayerNorm | RMSNorm | None
    z_cycle_proj: Linear | None
    local_latents_linear: tuple
    ca_linear: tuple
    sequence_readout: tuple | None
    insertion_q_proj: Linear
    insertion_k_proj: Linear
    cfg: NetworkConfig = eqx.field(static=True)

    def __init__(self, cfg: NetworkConfig, *, key: PRNGKeyArray) -> None:
        self.cfg = cfg
        keys = iter(jax.random.split(key, cfg.nlayers * 2 + 16))
        self.init_repr_factory = FeatureFactory(cfg.feats_seq, cfg.token_dim, cfg, key=next(keys))
        self.cond_factory = FeatureFactory(cfg.feats_cond_seq, cfg.dim_cond, cfg, key=next(keys))
        self.transition_c_1 = Transition(cfg.dim_cond, 2, key=next(keys))
        self.transition_c_2 = Transition(cfg.dim_cond, 2, key=next(keys))
        self.pair_repr_builder = PairReprBuilder(cfg, key=next(keys))
        self.transformer_layers = [MultiheadAttnAndTransition(cfg, key=next(keys)) for _ in range(cfg.nlayers)]
        self.pair_update_layers = [
            PairReprUpdate(cfg, key=next(keys))
            if cfg.update_pair_repr and i % cfg.update_pair_repr_every_n == 0
            else None
            for i in range(cfg.nlayers - 1)
        ]
        self.s_cycle_norm = self.z_cycle_norm = self.s_cycle_proj = self.z_cycle_proj = None
        if cfg.recycle_enabled:
            self.s_cycle_norm, self.z_cycle_norm = norm(cfg.token_dim, cfg), norm(cfg.pair_repr_dim, cfg)
            self.s_cycle_proj = Linear(cfg.token_dim, cfg.token_dim, key=next(keys), use_bias=False)
            self.z_cycle_proj = Linear(cfg.pair_repr_dim, cfg.pair_repr_dim, key=next(keys), use_bias=False)
        self.local_latents_linear = _readout(cfg.token_dim, cfg.latent_dim, cfg=cfg, key=next(keys))
        self.ca_linear = _readout(cfg.token_dim, 3, cfg=cfg, key=next(keys))
        self.sequence_readout = (
            _readout(cfg.token_dim, cfg.n_residue_types, cfg=cfg, key=next(keys))
            if cfg.sequence_readout_enabled
            else None
        )
        self.insertion_q_proj = Linear(cfg.token_dim, cfg.token_dim, key=next(keys), use_bias=False)
        self.insertion_k_proj = Linear(cfg.token_dim, cfg.token_dim, key=next(keys), use_bias=False)

    def _condition(self, batch: Batch, mask: Array) -> Array:
        return self.transition_c_2(self.transition_c_1(self.cond_factory(batch), mask), mask)

    def _trunk(self, s: Array, z: Array, c: Array, mask: Array) -> tuple[Array, Array]:
        single, pair = _trunk(
            self.transformer_layers, self.pair_update_layers, s, z, c, mask, self.cfg.update_pair_repr_every_n
        )
        assert pair is not None
        return single, pair

    def __call__(self, batch: Batch, *, recycling_steps: int | Array = 0) -> Batch:
        mask = batch["padding_mask"]
        c = self._condition({**batch, "recycle_remaining": -1}, mask)
        s_init = self.init_repr_factory(batch) * mask[:, None]
        z_init = self.pair_repr_builder(batch)
        if self.cfg.recycle_enabled:
            assert self.s_cycle_norm is not None
            assert self.s_cycle_proj is not None
            assert self.z_cycle_norm is not None
            assert self.z_cycle_proj is not None
            s_proj, s_norm = self.s_cycle_proj, self.s_cycle_norm
            z_proj, z_norm = self.z_cycle_proj, self.z_cycle_norm

            def cycle(i: Array, carry: tuple[Array, Array]) -> tuple[Array, Array]:
                s, z = carry
                s = s_init + s_proj(s_norm(s))
                z = z_init + z_proj(z_norm(z))
                cond = c
                if "recycle_remaining" in self.cfg.feats_cond_seq:
                    remaining = jnp.where(
                        (i > 0) & batch.get("condition_on_recycle_remaining", True), recycling_steps - i, -1
                    )
                    cond = self._condition({**batch, "recycle_remaining": remaining}, mask)
                return self._trunk(s, z, cond, mask)

            s, _ = jax.lax.fori_loop(0, recycling_steps + 1, cycle, (jnp.zeros_like(s_init), jnp.zeros_like(z_init)))
        else:
            s, _ = self._trunk(s_init, z_init, c, mask)
        emit = mask & ~batch["is_in_context_conditioning"]
        output = {
            "bb_ca": {self.cfg.bb_ca_parameterization: _head(self.ca_linear, s) * emit[:, None]},
            "local_latents": {
                self.cfg.local_latents_parameterization: _head(self.local_latents_linear, s)
                * (emit & batch["supports_local_latent"])[:, None]
            },
            "insertion": {"logits": (self.insertion_q_proj(s) @ self.insertion_k_proj(s).T) * self.cfg.token_dim**-0.5},
        }
        if self.sequence_readout is not None:
            output["sequence"] = {"logits": _head(self.sequence_readout, s) * mask[:, None]}
        return output


class AETrunk(eqx.Module):
    init_repr_factory: FeatureFactory
    cond_factory: FeatureFactory
    transition_c_1: Transition
    transition_c_2: Transition
    pair_rep_factory: FeatureFactory | None
    transformer_layers: list[MultiheadAttnAndTransition] | Stacked
    pair_update_layers: list[PairReprUpdate | None] | Stacked
    cfg: NetworkConfig = eqx.field(static=True)

    def __init__(self, cfg: NetworkConfig, *, key: PRNGKeyArray) -> None:
        self.cfg = cfg
        keys = iter(jax.random.split(key, 2 * cfg.nlayers + 5))
        self.init_repr_factory = FeatureFactory(cfg.feats_seq, cfg.token_dim, cfg, key=next(keys))
        self.cond_factory = FeatureFactory(cfg.feats_cond_seq, cfg.dim_cond, cfg, key=next(keys))
        self.transition_c_1 = Transition(cfg.dim_cond, 2, key=next(keys))
        self.transition_c_2 = Transition(cfg.dim_cond, 2, key=next(keys))
        self.pair_rep_factory = (
            FeatureFactory(cfg.feats_pair_repr, cfg.pair_repr_dim, cfg, mode="pair", key=next(keys))
            if cfg.use_attn_pair_bias
            else None
        )
        self.transformer_layers = [MultiheadAttnAndTransition(cfg, key=next(keys)) for _ in range(cfg.nlayers)]
        self.pair_update_layers = [
            PairReprUpdate(cfg, key=next(keys))
            if cfg.update_pair_repr and i % cfg.update_pair_repr_every_n == 0
            else None
            for i in range(cfg.nlayers - 1)
        ]

    def _trunk(self, batch: Batch) -> tuple[Array, Array]:
        mask = batch["padding_mask"] & ~batch["is_in_context_conditioning"]
        emit = mask & batch["supports_local_latent"]
        c = self.transition_c_2(self.transition_c_1(self.cond_factory(batch), mask), mask)
        s = self.init_repr_factory(batch) * mask[:, None]
        z = self.pair_rep_factory(batch) if self.pair_rep_factory is not None else None
        s, _ = _trunk(
            self.transformer_layers, self.pair_update_layers, s, z, c, mask, self.cfg.update_pair_repr_every_n
        )
        return s, emit


class EncoderTransformer(AETrunk):
    latent_decoder_mean_n_log_scale: tuple

    def __init__(self, cfg: NetworkConfig, *, key: PRNGKeyArray) -> None:
        a, b = jax.random.split(key)
        super().__init__(cfg, key=a)
        self.latent_decoder_mean_n_log_scale = _readout(cfg.token_dim, cfg.latent_dim * 2, key=b)

    def __call__(self, batch: Batch, *, key: PRNGKeyArray) -> Batch:
        s, emit = self._trunk(batch)
        mean, log_scale = jnp.split(_head(self.latent_decoder_mean_n_log_scale, s) * emit[:, None], 2, axis=-1)
        z = (mean + jax.random.normal(key, mean.shape) * jnp.exp(log_scale)) * emit[:, None]
        return {"mean": mean, "log_scale": log_scale, "z_latent": z, "z_latent_pre_ln": z, "emit_mask": emit}


class DecoderTransformer(AETrunk):
    logit_linear: tuple
    struct_linear: tuple
    atom_presence_linear: tuple

    def __init__(self, cfg: NetworkConfig, *, key: PRNGKeyArray) -> None:
        a, b, c, d = jax.random.split(key, 4)
        super().__init__(cfg, key=a)
        self.logit_linear = _readout(cfg.token_dim, cfg.n_residue_types, key=b)
        self.struct_linear = _readout(cfg.token_dim, 37 * 3, key=c)
        self.atom_presence_linear = _readout(cfg.token_dim, 37, key=d)

    def __call__(self, batch: Batch) -> Batch:
        s, emit = self._trunk(batch)
        logits = _head(self.logit_linear, s) * emit[:, None]
        allowed = jnp.asarray(ALLOWED_RESIDUES)[batch["token_type"]] | ~emit[:, None]
        logits = jnp.where(allowed, logits, jnp.finfo(logits.dtype).min)
        coordinates = (_head(self.struct_linear, s) * emit[:, None]).reshape(-1, 37, 3)
        coordinates = coordinates.at[:, 1].set(0)
        if self.cfg.abs_coors:
            coordinates = coordinates.at[:, 1].set(batch["ca_coors_nm"])
        else:
            coordinates = coordinates + batch["ca_coors_nm"][:, None]
        coordinates = coordinates * emit[:, None, None]
        residue_type = jnp.argmax(logits, axis=-1) * emit
        presence = _head(self.atom_presence_linear, s)
        atom_mask = jnp.asarray(ATOM_MASK)[residue_type] & (presence > 0).at[:, 1].set(True) & emit[:, None]
        return {
            "coors_nm": coordinates,
            "seq_logits": logits,
            "emit_mask": emit,
            "aatype_max": residue_type,
            "atom_mask": atom_mask,
            "atom_presence_logits": presence,
        }


class AutoEncoder(eqx.Module):
    encoder: EncoderTransformer
    decoder: DecoderTransformer

    def __init__(self, cfg: RFD4Config, *, key: PRNGKeyArray) -> None:
        a, b = jax.random.split(key)
        self.encoder = EncoderTransformer(cfg.encoder, key=a)
        self.decoder = DecoderTransformer(cfg.decoder, key=b)

    def decode(self, batch: Batch) -> Batch:
        out = self.decoder(batch)
        emit = out["emit_mask"]
        residue = jnp.where((batch[C_SEQ] != 0) & emit, batch[C_SEQ], out["aatype_max"])
        required = batch[C_CRDGRP] >= 0
        predicted = (out["atom_presence_logits"] > 0).at[:, 1].set(True) | required
        mask = jnp.asarray(ATOM_MASK)[residue] & predicted & emit[:, None]
        return {**out, "residue_type": residue * emit, "atom_mask": mask, "coors_nm": out["coors_nm"] * mask[..., None]}


class RFD4(eqx.Module):
    nn: LocalLatentsTransformer
    autoencoder: AutoEncoder
    cfg: RFD4Config = eqx.field(static=True)

    def __init__(self, cfg: RFD4Config | None = None, *, key: PRNGKeyArray) -> None:
        self.cfg = rfd4_release() if cfg is None else cfg
        a, b = jax.random.split(key)
        self.nn = LocalLatentsTransformer(self.cfg.nn, key=a)
        self.autoencoder = AutoEncoder(self.cfg, key=b)


def load_model(
    source: str | Path | None = None,
    *,
    cfg: RFD4Config | None = None,
    stacked: bool = True,
    precision: Precision | None = None,
    cache: CacheLike = None,
) -> Pending[RFD4]:
    """Start loading the released bundle through TensorFerry, allocating parameters once."""
    from mufold.models.rfd4.inference import prepare as _prepare

    prep = load_prepare(_prepare, stacked=stacked, precision=precision)
    shape = eqx.filter_eval_shape(RFD4, cfg, key=jax.random.key(0))
    return load_weights_async(
        shape,
        checkpoint_path(source, "rfd4", "model.safetensors.index.json"),
        prepare=prep,
        cache=cache,
    )
