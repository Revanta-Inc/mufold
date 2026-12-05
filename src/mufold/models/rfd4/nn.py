import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from mufold.models.rfd4.config import NetworkConfig
from mufold.nn.attention import dot_product_attention
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.transition import PairTransition
from mufold.nn.trimul import TriangleMultiplicativeUpdate


class RMSNorm(eqx.Module):
    weight: Array | None
    eps: float = eqx.field(static=True, default=1e-5)

    def __init__(self, dim: int, *, affine: bool = True) -> None:
        self.weight = jnp.ones(dim) if affine else None

    def __call__(self, x: Array) -> Array:
        y = x * jax.lax.rsqrt(jnp.mean(x.astype(jnp.float32) ** 2, axis=-1, keepdims=True) + self.eps)
        y = y if self.weight is None else y * self.weight
        return y.astype(x.dtype)


def norm(dim: int, cfg: NetworkConfig, *, affine: bool = True) -> LayerNorm | RMSNorm:
    if cfg.norm_type == "layer_norm":
        return LayerNorm(dim, create_scale=affine, create_offset=affine)
    if cfg.norm_type in ("rmsnorm_torch", "rmsnorm_torch_fused", "rmsnorm_apex"):
        return RMSNorm(dim, affine=affine)
    raise ValueError(f"Unsupported normalization: {cfg.norm_type}")


class AdaptiveLayerNorm(eqx.Module):
    norm: LayerNorm | RMSNorm
    norm_cond: LayerNorm | RMSNorm
    to_gamma: list[Linear]
    to_beta: Linear

    def __init__(self, dim: int, dim_cond: int, cfg: NetworkConfig, *, key: PRNGKeyArray) -> None:
        a, b = jax.random.split(key)
        self.norm = norm(dim, cfg, affine=False)
        self.norm_cond = norm(dim_cond, cfg)
        self.to_gamma = [Linear(dim_cond, dim, key=a)]
        self.to_beta = Linear(dim_cond, dim, key=b, use_bias=False)

    def __call__(self, x: Array, cond: Array, mask: Array) -> Array:
        c = self.norm_cond(cond)
        gamma, beta = jax.nn.sigmoid(self.to_gamma[0](c)), self.to_beta(c)
        return (self.norm(x) * gamma + beta) * mask[..., None]


class AdaptiveOutputScale(eqx.Module):
    to_adaln_zero_gamma: list[Linear]

    def __init__(self, dim: int, dim_cond: int, *, key: PRNGKeyArray) -> None:
        self.to_adaln_zero_gamma = [Linear(dim_cond, dim, key=key, initializer="final", bias_init=-2.0)]

    def __call__(self, x: Array, cond: Array, mask: Array) -> Array:
        return x * jax.nn.sigmoid(self.to_adaln_zero_gamma[0](cond)) * mask[..., None]


class Transition(eqx.Module):
    swish_linear: list[Linear]
    linear_out: Linear

    def __init__(self, dim: int, expansion_factor: int = 4, *, key: PRNGKeyArray) -> None:
        a, b = jax.random.split(key)
        self.swish_linear = [Linear(dim, 2 * dim * expansion_factor, key=a, use_bias=False)]
        self.linear_out = Linear(dim * expansion_factor, dim, key=b, use_bias=False)

    def __call__(self, x: Array, mask: Array) -> Array:
        x, gates = jnp.split(self.swish_linear[0](x), 2, axis=-1)
        return self.linear_out(x * jax.nn.silu(gates)) * mask[..., None]


class TransitionADALN(eqx.Module):
    adaln: AdaptiveLayerNorm
    transition: Transition
    scale_output: AdaptiveOutputScale

    def __init__(self, cfg: NetworkConfig, *, key: PRNGKeyArray) -> None:
        a, b, c = jax.random.split(key, 3)
        self.adaln = AdaptiveLayerNorm(cfg.token_dim, cfg.dim_cond, cfg, key=a)
        self.transition = Transition(cfg.token_dim, key=b)
        self.scale_output = AdaptiveOutputScale(cfg.token_dim, cfg.dim_cond, key=c)

    def __call__(self, x: Array, cond: Array, mask: Array) -> Array:
        return self.scale_output(self.transition(self.adaln(x, cond, mask), mask), cond, mask)


class PairBiasAttention(eqx.Module):
    node_norm: LayerNorm | RMSNorm
    to_qkv: Linear
    to_g: Linear
    q_layer_norm: LayerNorm | RMSNorm | None
    k_layer_norm: LayerNorm | RMSNorm | None
    to_out_node: Linear
    to_bias: Linear | None
    pair_norm: LayerNorm | RMSNorm | None
    heads: int = eqx.field(static=True)

    def __init__(self, cfg: NetworkConfig, *, key: PRNGKeyArray) -> None:
        a, b, c, d = jax.random.split(key, 4)
        self.heads = cfg.nheads
        self.node_norm = norm(cfg.token_dim, cfg)
        self.to_qkv = Linear(cfg.token_dim, cfg.token_dim * 3, key=a)
        self.to_g = Linear(cfg.token_dim, cfg.token_dim, key=b)
        self.to_out_node = Linear(cfg.token_dim, cfg.token_dim, key=c)
        self.q_layer_norm = norm(cfg.token_dim, cfg) if cfg.use_qkln else None
        self.k_layer_norm = norm(cfg.token_dim, cfg) if cfg.use_qkln else None
        self.pair_norm = norm(cfg.pair_repr_dim, cfg) if cfg.use_attn_pair_bias else None
        self.to_bias = Linear(cfg.pair_repr_dim, cfg.nheads, key=d, use_bias=False) if cfg.use_attn_pair_bias else None

    def __call__(self, x: Array, pair: Array | None, mask: Array) -> Array:
        x = self.node_norm(x)
        q, k, v = jnp.split(self.to_qkv(x), 3, axis=-1)
        q = q if self.q_layer_norm is None else self.q_layer_norm(q)
        k = k if self.k_layer_norm is None else self.k_layer_norm(k)
        q, k, v, g = (y.reshape(y.shape[0], self.heads, -1) for y in (q, k, v, self.to_g(x)))
        bias = jnp.zeros((self.heads, x.shape[0], x.shape[0]), dtype=x.dtype)
        if pair is not None and self.to_bias is not None and self.pair_norm is not None:
            bias = self.to_bias(self.pair_norm(pair)).transpose(2, 0, 1)
        bias = jnp.where(mask[None], bias, -1e4)
        # Clear fully masked rows before attention.
        bias = jnp.where(mask.any(axis=-1)[None, :, None], bias, 0.0)
        out = dot_product_attention(q * q.shape[-1] ** -0.5, k, v, bias=bias)
        return self.to_out_node((jax.nn.sigmoid(g) * out).reshape(x.shape))


class MultiHeadBiasedAttentionADALN(eqx.Module):
    adaln: AdaptiveLayerNorm
    mha: PairBiasAttention
    scale_output: AdaptiveOutputScale

    def __init__(self, cfg: NetworkConfig, *, key: PRNGKeyArray) -> None:
        a, b, c = jax.random.split(key, 3)
        self.adaln = AdaptiveLayerNorm(cfg.token_dim, cfg.dim_cond, cfg, key=a)
        self.mha = PairBiasAttention(cfg, key=b)
        self.scale_output = AdaptiveOutputScale(cfg.token_dim, cfg.dim_cond, key=c)

    def __call__(self, x: Array, pair: Array | None, cond: Array, mask: Array) -> Array:
        x = self.adaln(x, cond, mask)
        x = self.mha(x, pair, mask[:, None] & mask[None, :])
        return self.scale_output(x, cond, mask) * mask[..., None]


class MultiheadAttnAndTransition(eqx.Module):
    mhba: MultiHeadBiasedAttentionADALN
    transition: TransitionADALN

    def __init__(self, cfg: NetworkConfig, *, key: PRNGKeyArray) -> None:
        a, b = jax.random.split(key)
        self.mhba = MultiHeadBiasedAttentionADALN(cfg, key=a)
        self.transition = TransitionADALN(cfg, key=b)

    def __call__(self, x: Array, pair: Array | None, cond: Array, mask: Array) -> Array:
        x = x * mask[..., None]
        x = (x + self.mhba(x, pair, cond, mask)) * mask[..., None]
        return (x + self.transition(x, cond, mask)) * mask[..., None]


class PairReprUpdate(eqx.Module):
    layer_norm_in: LayerNorm
    linear_x: Linear
    tri_mult_out: TriangleMultiplicativeUpdate | None
    tri_mult_in: TriangleMultiplicativeUpdate | None
    transition_out: PairTransition
    pair_write: str = eqx.field(static=True)

    def __init__(self, cfg: NetworkConfig, *, key: PRNGKeyArray) -> None:
        a, b, c, d = jax.random.split(key, 4)
        self.layer_norm_in = LayerNorm(cfg.token_dim)
        self.linear_x = Linear(cfg.token_dim, cfg.pair_repr_dim * 2, key=a, use_bias=False)
        self.pair_write = cfg.pair_write
        self.tri_mult_out = self.tri_mult_in = None
        if cfg.use_tri_mult:
            args = {
                "c_z": cfg.pair_repr_dim,
                "c_hidden": cfg.tri_mult_c,
                "use_bias": cfg.tri_mult_bias,
                "norm_bias": cfg.tri_mult_bias,
            }
            self.tri_mult_out = TriangleMultiplicativeUpdate(**args, outgoing=True, key=b)
            self.tri_mult_in = TriangleMultiplicativeUpdate(**args, outgoing=False, key=c)
        self.transition_out = PairTransition(cfg.pair_repr_dim, 2, key=d)

    def __call__(self, x: Array, pair: Array, mask: Array) -> Array:
        pmask = mask[:, None] & mask[None, :]
        pi, pj = jnp.split(self.linear_x(self.layer_norm_in(x * mask[..., None])), 2, axis=-1)
        write = pi[None, :, :] * pj[:, None, :] if self.pair_write == "hadamard" else pi[None, :, :] + pj[:, None, :]
        pair = (pair + write) * pmask[..., None]
        if self.tri_mult_out is not None and self.tri_mult_in is not None:
            pair = (pair + self.tri_mult_out(pair, pmask)) * pmask[..., None]
            pair = (pair + self.tri_mult_in(pair, pmask)) * pmask[..., None]
        return (pair + self.transition_out(pair, pmask)) * pmask[..., None]
