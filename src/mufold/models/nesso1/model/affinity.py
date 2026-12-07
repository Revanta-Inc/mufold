from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.boltz2.model.pairformer import PairformerNoSeqModule
from mufold.models.nesso1.config import NessoConfig
from mufold.models.nesso1.model.crop import PROTEIN
from mufold.nn.conditioning import PairwiseConditioning
from mufold.nn.kernels import TriangleKernel
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast

__all__ = [
    "AffinityHeadsTransformer",
    "AffinityModule",
    "affinity_modules",
    "affinity_pair_mask",
    "ensemble_affinity",
]

type Feats = dict[str, Array]


def _relu(x: Array) -> Array:
    return jax.nn.relu(x)


def _run(layers: list, x: Array) -> Array:
    """An ``nn.Sequential`` kept as a list, so its weights stay at their indices."""
    for layer in layers:
        x = layer(x)
    return x


def affinity_pair_mask(feats: Feats) -> Float[Array, "n n"]:
    pad = (feats["token_pad_mask"] != 0).astype(jnp.float32)
    rec = (feats["mol_type"] == PROTEIN).astype(jnp.float32) * pad
    lig = feats["affinity_token_mask"].astype(jnp.float32) * pad
    return lig[:, None] * rec[None, :] + rec[:, None] * lig[None, :] + lig[:, None] * lig[None, :]


class AffinityHeadsTransformer(eqx.Module):
    affinity_out_mlp: list  # Linear, ReLU, Linear, ReLU
    to_affinity_pred_value: list  # Linear, ReLU, Linear, ReLU, Linear
    to_affinity_pred_score: list
    to_affinity_logits_binary: Linear

    def __init__(self, token_z: int, hidden_dim: int, *, key: PRNGKeyArray) -> None:
        k = jax.random.split(key, 9)
        relu = eqx.nn.Lambda(_relu)

        def head(k1: PRNGKeyArray, k2: PRNGKeyArray, k3: PRNGKeyArray) -> list:
            return [
                linear(hidden_dim, hidden_dim, k1, bias=True),
                relu,
                linear(hidden_dim, hidden_dim, k2, bias=True),
                relu,
                linear(hidden_dim, 1, k3, bias=True),
            ]

        self.affinity_out_mlp = [
            linear(token_z, token_z, k[0], bias=True),
            relu,
            linear(token_z, hidden_dim, k[1], bias=True),
            relu,
        ]
        self.to_affinity_pred_value = head(k[2], k[3], k[4])
        self.to_affinity_pred_score = head(k[5], k[6], k[7])
        self.to_affinity_logits_binary = linear(1, 1, k[8], bias=True)

    def __call__(self, z: Float[Array, "n n c_z"], feats: Feats) -> dict[str, Array]:
        n = z.shape[0]
        mask = affinity_pair_mask(feats) * (1.0 - jnp.eye(n, dtype=jnp.float32))
        g = jnp.sum(z * mask[..., None], axis=(0, 1)) / (jnp.sum(mask) + 1e-7)
        g = _run(self.affinity_out_mlp, g)
        score = _run(self.to_affinity_pred_score, g)
        return {
            "affinity_pred_value": _run(self.to_affinity_pred_value, g)[0],
            "affinity_logits_binary": self.to_affinity_logits_binary(score)[0],
            "affinity_repr": g,
        }


class AffinityModule(eqx.Module):
    fp32_weights: ClassVar[bool] = True
    distogram_proj: Linear
    esm_proj: list  # LayerNorm, Linear, ReLU, Linear -- second Linear at index 3
    z_norm: LayerNorm
    z_linear: Linear
    s_to_z_prod_in1: Linear
    s_to_z_prod_in2: Linear
    pairwise_conditioner: PairwiseConditioning
    pairformer_stack: PairformerNoSeqModule
    affinity_heads: AffinityHeadsTransformer

    def __init__(
        self,
        token_s: int,
        token_z: int,
        num_blocks: int,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        *,
        num_dist_bins: int = 64,
        esm_embed_dim: int = 1280,
        key: PRNGKeyArray,
    ) -> None:
        k = jax.random.split(key, 9)
        self.distogram_proj = linear(num_dist_bins, token_z, k[0], init="gating")
        self.esm_proj = [
            LayerNorm(esm_embed_dim),
            linear(esm_embed_dim, token_s, k[1], bias=True),
            eqx.nn.Lambda(_relu),
            # Zeroing the gate weight and bias initializes the residual to zero.
            Linear(token_s, token_s, key=k[2], initializer="gating", bias_init=0.0),
        ]
        self.z_norm = LayerNorm(token_z)
        self.z_linear = linear(token_z, token_z, k[3])
        self.s_to_z_prod_in1 = linear(token_s, token_z, k[4])
        self.s_to_z_prod_in2 = linear(token_s, token_z, k[5])
        self.pairwise_conditioner = PairwiseConditioning(token_z, token_z, 2, key=k[6])
        self.pairformer_stack = PairformerNoSeqModule(
            token_z, num_blocks, pairwise_head_width, pairwise_num_heads, key=k[7]
        )
        # hidden_dim is the model's token_s; transformer_args["token_s"] is unread.
        self.affinity_heads = AffinityHeadsTransformer(token_z, token_s, key=k[8])

    def __call__(
        self,
        s_inputs: Float[Array, "n c_s"],
        z: Float[Array, "n n c_z"],
        pdistogram: Float[Array, "n n b"],
        feats: Feats,
        *,
        kernel: TriangleKernel = "auto",
        reference_gradients: bool = False,
    ) -> dict[str, Array]:
        if reference_gradients:
            s_inputs, z, pdistogram = jax.lax.stop_gradient((s_inputs, z, pdistogram))

        # Both operations run in float32.
        with autocast(None):
            pad = (feats["token_pad_mask"] != 0).astype(jnp.float32)
            is_protein = ((feats["mol_type"] == PROTEIN).astype(jnp.float32) * pad)[:, None]
            s_inputs = s_inputs + _run(self.esm_proj, feats["s_esm"]) * is_protein

            z = self.z_linear(self.z_norm(z.astype(jnp.float32)))
            z = z + self.s_to_z_prod_in1(s_inputs)[:, None, :] + self.s_to_z_prod_in2(s_inputs)[None, :, :]
            z = z + self.pairwise_conditioner(z, self.distogram_proj(pdistogram))
            z = self.pairformer_stack(z, affinity_pair_mask(feats), kernel=kernel)
            return self.affinity_heads(z, feats)


def ensemble_affinity(out1: dict[str, Array], out2: dict[str, Array]) -> dict[str, Array]:
    p1 = jax.nn.sigmoid(out1["affinity_logits_binary"])
    p2 = jax.nn.sigmoid(out2["affinity_logits_binary"])
    probability = (p1 + p2) / 2.0
    clamped = jnp.clip(probability, 1e-6, 1 - 1e-6)
    return {
        "affinity_pred_value": (out1["affinity_pred_value"] + out2["affinity_pred_value"]) / 2.0,
        "affinity_probability_binary": probability,
        "affinity_logits_binary": jnp.log(clamped) - jnp.log1p(-clamped),
        "affinity_pred_value1": out1["affinity_pred_value"],
        "affinity_pred_value2": out2["affinity_pred_value"],
    }


def affinity_modules(cfg: NessoConfig, *, key: PRNGKeyArray) -> tuple[AffinityModule, AffinityModule]:
    a, d = cfg.affinity, cfg.dims
    first, second = (
        AffinityModule(
            d.token_s,
            d.token_z,
            a.num_blocks,
            a.pairwise_head_width,
            a.pairwise_num_heads,
            num_dist_bins=d.num_dist_bins,
            esm_embed_dim=a.esm_embed_dim,
            key=k,
        )
        for k in jax.random.split(key, 2)
    )
    return first, second
