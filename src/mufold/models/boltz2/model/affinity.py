from collections.abc import Sequence
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.boltz2.config import Boltz2Config
from mufold.models.boltz2.metrics import PROTEIN
from mufold.models.boltz2.model.confidence import distogram_bins, representative_coords, torch_cdist
from mufold.models.boltz2.model.pairformer import PairformerNoSeqModule
from mufold.models.boltz2.model.trunk import torch_linspace
from mufold.nn.conditioning import PairwiseConditioning
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast

__all__ = [
    "MW_CORRECTION",
    "AffinityHeadsTransformer",
    "AffinityModule",
    "affinity_modules",
    "affinity_pair_mask",
    "affinity_sample",
    "ensemble_affinity",
    "predict_affinity",
]

type Feats = dict[str, Array]

MW_CORRECTION = (1.03525938, -0.59992683, 2.83288489)


def _relu(x: Array) -> Array:
    return jax.nn.relu(x)


def _run(layers: list, x: Array) -> Array:
    for layer in layers:
        x = layer(x)
    return x


def affinity_pair_mask(feats: Feats) -> Float[Array, "n n"]:
    pad = feats["token_pad_mask"].astype(jnp.float32)
    rec = (feats["mol_type"] == PROTEIN).astype(jnp.float32) * pad
    lig = (feats["affinity_token_mask"] != 0).astype(jnp.float32) * pad
    return lig[:, None] * rec[None, :] + rec[:, None] * lig[None, :] + lig[:, None] * lig[None, :]


class AffinityHeadsTransformer(eqx.Module):
    affinity_out_mlp: list  # Linear, ReLU, Linear, ReLU
    to_affinity_pred_value: list  # Linear, ReLU, Linear, ReLU, Linear
    to_affinity_pred_score: list
    to_affinity_logits_binary: Linear

    def __init__(self, token_z: int, input_token_s: int, *, key: PRNGKeyArray) -> None:
        k = jax.random.split(key, 9)
        relu = eqx.nn.Lambda(_relu)

        def head(k1: PRNGKeyArray, k2: PRNGKeyArray, k3: PRNGKeyArray) -> list:
            return [
                linear(input_token_s, input_token_s, k1, bias=True),
                relu,
                linear(input_token_s, input_token_s, k2, bias=True),
                relu,
                linear(input_token_s, 1, k3, bias=True),
            ]

        self.affinity_out_mlp = [
            linear(token_z, token_z, k[0], bias=True),
            relu,
            linear(token_z, input_token_s, k[1], bias=True),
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
        }


class AffinityModule(eqx.Module):
    """One affinity head: pair re-embedding, pocket distogram, pair-only pairformer, heads."""

    fp32_weights: ClassVar[bool] = True

    boundaries: Float[Array, " b"]
    dist_bin_pairwise_embed: Embedding
    s_to_z_prod_in1: Linear
    s_to_z_prod_in2: Linear
    z_norm: LayerNorm
    z_linear: Linear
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
        max_dist: float = 22.0,
        heads_token_s: int | None = None,
        key: PRNGKeyArray,
    ) -> None:
        k = jax.random.split(key, 7)
        self.boundaries = jnp.asarray(torch_linspace(2.0, max_dist, num_dist_bins - 1))
        self.dist_bin_pairwise_embed = Embedding(num_dist_bins, token_z, key=k[0], zero_init=True)
        self.s_to_z_prod_in1 = linear(token_s, token_z, k[1])
        self.s_to_z_prod_in2 = linear(token_s, token_z, k[2])
        self.z_norm = LayerNorm(token_z)
        self.z_linear = linear(token_z, token_z, k[3])
        self.pairwise_conditioner = PairwiseConditioning(token_z, token_z, 2, key=k[4])
        self.pairformer_stack = PairformerNoSeqModule(
            token_z, num_blocks, pairwise_head_width, pairwise_num_heads, key=k[5]
        )
        self.affinity_heads = AffinityHeadsTransformer(token_z, heads_token_s or token_s, key=k[6])

    def __call__(
        self,
        s_inputs: Float[Array, "n c_s"],
        z: Float[Array, "n n c_z"],
        x_pred: Float[Array, "N 3"],
        feats: Feats,
        *,
        kernel: TriangleKernelSpec = "auto",
    ) -> dict[str, Array]:
        z = self.z_linear(self.z_norm(z))
        z = z + self.s_to_z_prod_in1(s_inputs)[:, None, :] + self.s_to_z_prod_in2(s_inputs)[None]
        d = torch_cdist(representative_coords(x_pred, feats))
        distogram = self.dist_bin_pairwise_embed(distogram_bins(d, self.boundaries))
        z = z + self.pairwise_conditioner(z, distogram)
        z = self.pairformer_stack(z, affinity_pair_mask(feats), kernel=kernel)
        return self.affinity_heads(z, feats)


def affinity_sample(iptm: Float[Array, " S"]) -> Array:
    """The sample the affinity heads read: the highest ipTM (first on ties)."""
    return jnp.argmax(iptm)


def ensemble_affinity(
    out1: dict[str, Array],
    out2: dict[str, Array],
    *,
    mw: Array | None = None,
) -> dict[str, Array]:
    p1 = jax.nn.sigmoid(out1["affinity_logits_binary"])
    p2 = jax.nn.sigmoid(out2["affinity_logits_binary"])
    value = (out1["affinity_pred_value"] + out2["affinity_pred_value"]) / 2
    if mw is not None:
        a, b, c = MW_CORRECTION
        value = a * value + b * jnp.reshape(mw, (-1,))[0] ** 0.3 + c
    return {
        "affinity_pred_value": value,
        "affinity_probability_binary": (p1 + p2) / 2,
        "affinity_pred_value1": out1["affinity_pred_value"],
        "affinity_probability_binary1": p1,
        "affinity_pred_value2": out2["affinity_pred_value"],
        "affinity_probability_binary2": p2,
    }


def predict_affinity(
    modules: Sequence[AffinityModule],
    s_inputs: Float[Array, "n c_s"],
    z: Float[Array, "n n c_z"],
    x_pred: Float[Array, "S N 3"],
    iptm: Float[Array, " S"],
    feats: Feats,
    *,
    mw_correction: bool = False,
    kernel: TriangleKernelSpec = "auto",
) -> dict[str, Array]:
    f32 = jnp.float32
    module1, module2 = modules
    z_affinity = z.astype(f32) * affinity_pair_mask(feats)[..., None]
    x = x_pred[affinity_sample(iptm)].astype(f32)
    with autocast(None):
        s32 = s_inputs.astype(f32)
        out1 = module1(s32, z_affinity, x, feats, kernel=kernel)
        out2 = module2(s32, z_affinity, x, feats, kernel=kernel)
        mw = feats["affinity_mw"].astype(f32) if mw_correction else None
        return ensemble_affinity(out1, out2, mw=mw)


def affinity_modules(cfg: Boltz2Config, *, key: PRNGKeyArray) -> tuple[AffinityModule, AffinityModule]:
    if cfg.affinity is None:
        raise ValueError("configuration has no affinity heads (use boltz2_affinity())")
    a, p = cfg.affinity, cfg.pairformer
    k1, k2 = jax.random.split(key)
    first, second = (
        AffinityModule(
            cfg.dims.token_s,
            cfg.dims.token_z,
            blocks,
            p.pairwise_head_width,
            p.pairwise_num_heads,
            num_dist_bins=a.num_dist_bins,
            max_dist=a.max_dist,
            key=k,
        )
        for blocks, k in zip(a.pairformer_blocks, (k1, k2), strict=True)
    )
    return first, second
