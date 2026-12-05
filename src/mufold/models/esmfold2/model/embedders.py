import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast, compute_dtype

__all__ = [
    "LanguageModelShim",
    "ResIdxAsymIdSymIdEntityIdEncoding",
    "SingleToPair",
    "lm_dropout_keep",
]

type MlpLayer = Linear | eqx.nn.Lambda


def _gelu(x: Array) -> Array:
    return jax.nn.gelu(x, approximate=False)


class ResIdxAsymIdSymIdEntityIdEncoding(eqx.Module):
    embed: Linear
    n_relative_residx_bins: int = eqx.field(static=True)
    n_relative_chain_bins: int = eqx.field(static=True)

    def __init__(
        self,
        n_relative_residx_bins: int = 32,
        n_relative_chain_bins: int = 2,
        d_pair: int = 256,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.n_relative_residx_bins = n_relative_residx_bins
        self.n_relative_chain_bins = n_relative_chain_bins
        self.embed = Linear(self.n_features, d_pair, key=key, use_bias=False)

    @property
    def n_features(self) -> int:
        residue = token = 2 * self.n_relative_residx_bins + 2
        chain = 2 * self.n_relative_chain_bins + 2
        return residue + token + 1 + chain

    def _indices(
        self,
        residue_index: Int[Array, " n"],
        asym_id: Int[Array, " n"],
        sym_id: Int[Array, " n"],
        entity_id: Int[Array, " n"],
        token_index: Int[Array, " n"],
    ) -> tuple[Array, Array, Array, Array]:
        r, c = self.n_relative_residx_bins, self.n_relative_chain_bins
        same_chain = asym_id[:, None] == asym_id[None, :]
        same_residue = residue_index[:, None] == residue_index[None, :]
        same_entity = entity_id[:, None] == entity_id[None, :]

        residue = jnp.clip(residue_index[:, None] - residue_index[None, :] + r, 0, 2 * r)
        residue = jnp.where(same_chain, residue, 2 * r + 1)

        token = jnp.clip(token_index[:, None] - token_index[None, :] + r, 0, 2 * r)
        token = jnp.where(same_chain & same_residue, token, 2 * r + 1)

        chain = jnp.clip(sym_id[:, None] - sym_id[None, :] + c, 0, 2 * c)
        chain = jnp.where(same_chain, 2 * c + 1, chain)
        return residue, token, same_entity, chain

    def features(
        self,
        residue_index: Int[Array, " n"],
        asym_id: Int[Array, " n"],
        sym_id: Int[Array, " n"],
        entity_id: Int[Array, " n"],
        token_index: Int[Array, " n"],
    ) -> Float[Array, "n n features"]:
        r, c = self.n_relative_residx_bins, self.n_relative_chain_bins
        residue, token, same_entity, chain = self._indices(residue_index, asym_id, sym_id, entity_id, token_index)
        return jnp.concatenate(
            [
                jax.nn.one_hot(residue, 2 * r + 2, dtype=jnp.float32),
                jax.nn.one_hot(token, 2 * r + 2, dtype=jnp.float32),
                same_entity[..., None].astype(jnp.float32),
                jax.nn.one_hot(chain, 2 * c + 2, dtype=jnp.float32),
            ],
            axis=-1,
        )

    def __call__(
        self,
        residue_index: Int[Array, " n"],
        asym_id: Int[Array, " n"],
        sym_id: Int[Array, " n"],
        entity_id: Int[Array, " n"],
        token_index: Int[Array, " n"],
    ) -> Float[Array, "n n d_pair"]:
        # Gather directly from sliced weight tables instead of materializing [n, n, 139] one-hots.
        r = self.n_relative_residx_bins
        n_rt = 2 * r + 2
        residue, token, same_entity, chain = self._indices(residue_index, asym_id, sym_id, entity_id, token_index)
        w = self.embed.weight
        dt = compute_dtype() or w.dtype
        w_dt = w.astype(dt)
        w_res = w_dt[:, :n_rt].T
        w_tok = w_dt[:, n_rt : 2 * n_rt].T
        w_ent = w_dt[:, 2 * n_rt]
        w_chn = w_dt[:, 2 * n_rt + 1 :].T
        out = w_res[residue] + w_tok[token] + w_chn[chain]
        return out + jnp.where(same_entity[..., None], w_ent, jnp.zeros((), dt))


class SingleToPair(eqx.Module):
    downproject: Linear
    output_mlp: list[MlpLayer]

    def __init__(self, input_dim: int, downproject_dim: int, output_dim: int, *, key: PRNGKeyArray) -> None:
        k_down, k_in, k_out = jax.random.split(key, 3)
        self.downproject = Linear(input_dim, downproject_dim, key=k_down)
        self.output_mlp = [
            Linear(2 * downproject_dim, output_dim, key=k_in),
            eqx.nn.Lambda(_gelu),
            Linear(output_dim, output_dim, key=k_out),
        ]

    def __call__(self, x: Float[Array, "n c"]) -> Float[Array, "n n d_out"]:
        x = self.downproject(x)

        def slab(x_i: Array) -> Array:
            pair = jnp.concatenate([x_i[:, None, :] * x[None, :, :], x_i[:, None, :] - x[None, :, :]], axis=-1)
            for layer in self.output_mlp:
                pair = layer(pair)
            return pair

        n, d_down = x.shape
        per_row = n * (2 * d_down) * max(x.dtype.itemsize, 4)
        raw = max(1, (64 << 20) // max(1, per_row))
        row_chunk = min(n, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return slab(x)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        body = jax.checkpoint(
            lambda i0: slab(jax.lax.dynamic_slice_in_dim(x, i0, row_chunk, axis=0)),
            prevent_cse=False,
        )
        out = jax.lax.map(body, starts).reshape(full, n, -1)
        if full != n:
            out = jnp.concatenate((out, slab(x[full:])), axis=0)
        return out


def lm_dropout_keep(key: PRNGKeyArray, shape: tuple[int, ...], p: float) -> Bool[Array, "..."]:
    """A Bernoulli keep mask for `F.dropout(x, p, training=True)`, for `LanguageModelShim`."""
    return jax.random.bernoulli(key, 1.0 - p, shape)


class LanguageModelShim(eqx.Module):
    base_z_mlp: list[SingleToPair | LayerNorm]
    base_z_linear: list[LayerNorm | Linear]
    base_z_combine: Float[Array, " num_layers_plus_1"]

    def __init__(self, d_z: int = 256, d_model: int = 2560, num_layers: int = 80, *, key: PRNGKeyArray) -> None:
        k_pair, k_linear = jax.random.split(key)
        self.base_z_mlp = [SingleToPair(d_z, d_z, d_z, key=k_pair), LayerNorm(d_z)]
        self.base_z_linear = [LayerNorm(d_model), Linear(d_model, d_z, key=k_linear, use_bias=False)]
        self.base_z_combine = jnp.zeros((num_layers + 1,), jnp.float32)

    def __call__(
        self,
        hidden_states: Float[Array, "n layers d_model"],
        *,
        dropout_keep: Bool[Array, "n n d_z"] | None = None,
        lm_dropout: float = 0.0,
    ) -> Float[Array, "n n d_z"]:
        if hidden_states.shape[0] == 1:
            raise ValueError(
                "LanguageModelShim needs at least two tokens: the reference squeezes the token axis of a "
                "one-token input and then fails"
            )
        weights = jax.nn.softmax(self.base_z_combine)
        if (
            len(self.base_z_linear) == 2
            and isinstance(self.base_z_linear[1], Linear)
            and self.base_z_linear[1].bias is None
        ):
            norm, proj = self.base_z_linear
            lm_z = proj(jnp.einsum("l,nld->nd", weights, norm(hidden_states)))
        else:
            lm_z = hidden_states
            for layer in self.base_z_linear:
                lm_z = layer(lm_z)  # [n, layers, d_z]
            lm_z = jnp.einsum("l,nlc->nc", weights, lm_z)
        # Products of two projected ESM-C features can exceed FP16 range before the final LayerNorm.
        dtype = compute_dtype()
        with autocast(jnp.float32 if dtype == jnp.float16 else dtype):
            for layer in self.base_z_mlp:
                lm_z = layer(lm_z)  # [n, n, d_z]
        if lm_dropout > 0:
            if dropout_keep is None:
                raise ValueError("lm_dropout > 0 needs the caller's dropout_keep mask (randomness is an argument)")
            lm_z = lm_z * (dropout_keep.astype(lm_z.dtype) / (1.0 - lm_dropout))
        return lm_z
