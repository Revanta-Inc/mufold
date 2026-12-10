from collections.abc import Callable, Sequence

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

    def _indices_slice(
        self,
        residue_index: Int[Array, " n"],
        asym_id: Int[Array, " n"],
        sym_id: Int[Array, " n"],
        entity_id: Int[Array, " n"],
        token_index: Int[Array, " n"],
        start: Array | int,
        size: int,
    ) -> tuple[Array, Array, Array, Array]:
        r, c = self.n_relative_residx_bins, self.n_relative_chain_bins
        res_i = jax.lax.dynamic_slice_in_dim(residue_index, start, size, axis=0)
        asym_i = jax.lax.dynamic_slice_in_dim(asym_id, start, size, axis=0)
        sym_i = jax.lax.dynamic_slice_in_dim(sym_id, start, size, axis=0)
        ent_i = jax.lax.dynamic_slice_in_dim(entity_id, start, size, axis=0)
        tok_i = jax.lax.dynamic_slice_in_dim(token_index, start, size, axis=0)

        same_chain = asym_i[:, None] == asym_id[None, :]
        same_residue = res_i[:, None] == residue_index[None, :]
        same_entity = ent_i[:, None] == entity_id[None, :]

        residue = jnp.clip(res_i[:, None] - residue_index[None, :] + r, 0, 2 * r)
        residue = jnp.where(same_chain, residue, 2 * r + 1)

        token = jnp.clip(tok_i[:, None] - token_index[None, :] + r, 0, 2 * r)
        token = jnp.where(same_chain & same_residue, token, 2 * r + 1)

        chain = jnp.clip(sym_i[:, None] - sym_id[None, :] + c, 0, 2 * c)
        chain = jnp.where(same_chain, 2 * c + 1, chain)
        return residue, token, same_entity, chain

    def _indices(
        self,
        residue_index: Int[Array, " n"],
        asym_id: Int[Array, " n"],
        sym_id: Int[Array, " n"],
        entity_id: Int[Array, " n"],
        token_index: Int[Array, " n"],
    ) -> tuple[Array, Array, Array, Array]:
        return self._indices_slice(residue_index, asym_id, sym_id, entity_id, token_index, 0, int(asym_id.shape[0]))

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

    def _embed_tables(self) -> tuple[Array, Array, Array, Array, jnp.dtype]:
        r = self.n_relative_residx_bins
        n_rt = 2 * r + 2
        w = self.embed.weight
        dt = jnp.dtype(compute_dtype() or w.dtype)
        w_dt = w.astype(dt)
        return (
            w_dt[:, :n_rt].T,
            w_dt[:, n_rt : 2 * n_rt].T,
            w_dt[:, 2 * n_rt],
            w_dt[:, 2 * n_rt + 1 :].T,
            dt,
        )

    def row_slice(
        self,
        residue_index: Int[Array, " n"],
        asym_id: Int[Array, " n"],
        sym_id: Int[Array, " n"],
        entity_id: Int[Array, " n"],
        token_index: Int[Array, " n"],
        start: Array | int,
        size: int,
    ) -> Float[Array, "r n d_pair"]:
        w_res, w_tok, w_ent, w_chn, dt = self._embed_tables()
        residue, token, same_entity, chain = self._indices_slice(
            residue_index, asym_id, sym_id, entity_id, token_index, start, size
        )
        out = w_res[residue] + w_tok[token] + w_chn[chain]
        return out + jnp.where(same_entity[..., None], w_ent, jnp.zeros((), dt))

    def __call__(
        self,
        residue_index: Int[Array, " n"],
        asym_id: Int[Array, " n"],
        sym_id: Int[Array, " n"],
        entity_id: Int[Array, " n"],
        token_index: Int[Array, " n"],
        *,
        row_chunk: int | None = None,
    ) -> Float[Array, "n n d_pair"]:
        # Gather directly from sliced weight tables instead of materializing [n, n, 139] one-hots.
        w_res, w_tok, w_ent, w_chn, dt = self._embed_tables()

        def slab(start: Array | int, size: int) -> Array:
            residue, token, same_entity, chain = self._indices_slice(
                residue_index, asym_id, sym_id, entity_id, token_index, start, size
            )
            out = w_res[residue] + w_tok[token] + w_chn[chain]
            return out + jnp.where(same_entity[..., None], w_ent, jnp.zeros((), dt))

        n = int(asym_id.shape[0])
        d_pair = self.embed.out_features
        if row_chunk is None:
            per_row = n * d_pair * max(dt.itemsize, 4)
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return slab(0, n)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        body = jax.checkpoint(lambda i0: slab(i0, row_chunk), prevent_cse=False)
        out = jax.lax.map(body, starts).reshape(full, n, d_pair)
        if full != n:
            out = jnp.concatenate((out, slab(full, n - full)), axis=0)
        return out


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

    def slab_from_downprojected(
        self,
        x_down: Float[Array, "n d_down"],
        start: Array | int,
        size: int,
        *,
        post_layers: Sequence[Callable[[Array], Array]] = (),
        dropout_key: PRNGKeyArray | None = None,
        dropout_rate: float = 0.0,
    ) -> Float[Array, "r n d_out"]:
        x_i = jax.lax.dynamic_slice_in_dim(x_down, start, size, axis=0)
        pair = jnp.concatenate([x_i[:, None, :] * x_down[None, :, :], x_i[:, None, :] - x_down[None, :, :]], axis=-1)
        for layer in self.output_mlp:
            pair = layer(pair)
        for layer in post_layers:
            pair = layer(pair)
        if dropout_rate > 0.0 and dropout_key is not None:
            keep = lm_dropout_keep(jax.random.fold_in(dropout_key, start), pair.shape, dropout_rate)
            pair = pair * (keep.astype(pair.dtype) / (1.0 - dropout_rate))
        return pair

    def __call__(
        self,
        x: Float[Array, "n c"],
        *,
        post_layers: Sequence[Callable[[Array], Array]] = (),
        dropout_key: PRNGKeyArray | None = None,
        dropout_rate: float = 0.0,
    ) -> Float[Array, "n n d_out"]:
        x = self.downproject(x)
        n, d_down = x.shape
        if x.dtype == jnp.bfloat16:
            per_row = n * (2 * d_down) * 2
            raw = max(1, (1024 << 20) // max(1, per_row))
            row_chunk = min(n, 128, 1 << (raw.bit_length() - 1))
        else:
            per_row = n * (2 * d_down) * max(x.dtype.itemsize, 4)
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return self.slab_from_downprojected(
                x, 0, n, post_layers=post_layers, dropout_key=dropout_key, dropout_rate=dropout_rate
            )
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        body = jax.checkpoint(
            lambda i0: self.slab_from_downprojected(
                x, i0, row_chunk, post_layers=post_layers, dropout_key=dropout_key, dropout_rate=dropout_rate
            ),
            prevent_cse=False,
        )
        out = jax.lax.map(body, starts).reshape(full, n, -1)
        if full != n:
            tail = self.slab_from_downprojected(
                x, full, n - full, post_layers=post_layers, dropout_key=dropout_key, dropout_rate=dropout_rate
            )
            out = jnp.concatenate((out, tail), axis=0)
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

    def _combine_single(self, hidden_states: Float[Array, "n layers d_model"]) -> Float[Array, "n d_z"]:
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
            return proj(jnp.einsum("l,nld->nd", weights, norm(hidden_states)))
        lm_z = hidden_states
        for layer in self.base_z_linear:
            lm_z = layer(lm_z)  # [n, layers, d_z]
        return jnp.einsum("l,nlc->nc", weights, lm_z)

    def project_down(self, hidden_states: Float[Array, "n layers d_model"]) -> Float[Array, "n d_down"]:
        """1D downprojected token features for :meth:`slab_from_projected`."""
        s2p = self.base_z_mlp[0]
        assert isinstance(s2p, SingleToPair)
        lm_1d = self._combine_single(hidden_states)
        dtype = compute_dtype()
        with autocast(jnp.float32 if dtype == jnp.float16 else dtype):
            return s2p.downproject(lm_1d)

    def slab_from_projected(
        self,
        x_down: Float[Array, "n d_down"],
        start: Array | int,
        size: int,
        *,
        dropout_keep: Bool[Array, "n n d_z"] | None = None,
        dropout_key: PRNGKeyArray | None = None,
        lm_dropout: float = 0.0,
    ) -> Float[Array, "r n d_z"]:
        s2p = self.base_z_mlp[0]
        assert isinstance(s2p, SingleToPair)
        dtype = compute_dtype()
        fused_key = dropout_key if (lm_dropout > 0 and dropout_keep is None) else None
        with autocast(jnp.float32 if dtype == jnp.float16 else dtype):
            slab = s2p.slab_from_downprojected(
                x_down,
                start,
                size,
                post_layers=self.base_z_mlp[1:],
                dropout_key=fused_key,
                dropout_rate=lm_dropout if fused_key is not None else 0.0,
            )
        if lm_dropout > 0 and dropout_keep is not None:
            keep_sl = jax.lax.dynamic_slice_in_dim(dropout_keep, start, size, axis=0)
            slab = slab * (keep_sl.astype(slab.dtype) / (1.0 - lm_dropout))
        return slab

    def __call__(
        self,
        hidden_states: Float[Array, "n layers d_model"],
        *,
        dropout_keep: Bool[Array, "n n d_z"] | None = None,
        dropout_key: PRNGKeyArray | None = None,
        lm_dropout: float = 0.0,
    ) -> Float[Array, "n n d_z"]:
        if lm_dropout > 0 and dropout_keep is None and dropout_key is None:
            raise ValueError(
                "lm_dropout > 0 needs the caller's dropout_keep mask or dropout_key (randomness is an argument)"
            )
        lm_1d = self._combine_single(hidden_states)
        # Products of two projected ESM-C features can exceed FP16 range before the final LayerNorm.
        dtype = compute_dtype()
        fused_key = dropout_key if (lm_dropout > 0 and dropout_keep is None) else None
        with autocast(jnp.float32 if dtype == jnp.float16 else dtype):
            if self.base_z_mlp and isinstance(self.base_z_mlp[0], SingleToPair):
                lm_z = self.base_z_mlp[0](
                    lm_1d,
                    post_layers=self.base_z_mlp[1:],
                    dropout_key=fused_key,
                    dropout_rate=lm_dropout if fused_key is not None else 0.0,
                )
            else:
                lm_z = lm_1d
                for layer in self.base_z_mlp:
                    lm_z = layer(lm_z)  # [n, n, d_z]
        if lm_dropout > 0 and dropout_keep is not None:
            lm_z = lm_z * (dropout_keep.astype(lm_z.dtype) / (1.0 - lm_dropout))
        elif (
            lm_dropout > 0
            and fused_key is not None
            and not (self.base_z_mlp and isinstance(self.base_z_mlp[0], SingleToPair))
        ):
            keep = lm_dropout_keep(fused_key, lm_z.shape, lm_dropout)
            lm_z = lm_z * (keep.astype(lm_z.dtype) / (1.0 - lm_dropout))
        return lm_z
