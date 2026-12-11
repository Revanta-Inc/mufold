from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray

from mufold.nn.alphafold3.transformer import AtomTransformer, Prepared
from mufold.nn.alphafold3.utils import (
    aggregate_atom_to_token,
    block_qk,
    broadcast_token_to_atom,
    gather_pair_in_trunks,
)
from mufold.nn.atoms import mean_over_token_atoms
from mufold.nn.attention import trunk_pad_mask
from mufold.nn.chunk import map_rows, row_chunk_size
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast, large_n_above

__all__ = ["AtomAttentionDecoder", "AtomAttentionEncoder", "AtomConditioning"]

type MlpLayer = Linear | eqx.nn.Lambda

# Widths of the reference-conformer features concatenated into `linear_no_bias_f`.
REF_FEATURE_WIDTHS = {"ref_mask": 1, "ref_element": 128, "ref_atom_name_chars": 4 * 64}


def _relu_mlp(c: int, key: PRNGKeyArray) -> list[MlpLayer]:
    keys = jax.random.split(key, 3)
    relu = eqx.nn.Lambda(jax.nn.relu)
    return [
        relu,
        Linear(c, c, key=keys[0], use_bias=False, initializer="relu"),
        relu,
        Linear(c, c, key=keys[1], use_bias=False, initializer="relu"),
        relu,
        Linear(c, c, key=keys[2], use_bias=False, initializer="zeros"),
    ]


def _apply(layers: list[MlpLayer], x: Array) -> Array:
    for layer in layers:
        x = layer(x)
    return x


class AtomConditioning(eqx.Module):
    """The encoder's noise-independent state inside the diffusion module."""

    c_l: Array
    p_lm: Array
    encoder: Prepared
    decoder: Prepared | None = None


class AtomAttentionEncoder(eqx.Module):
    fp32_weights: ClassVar[bool] = True
    linear_no_bias_ref_pos: Linear
    linear_no_bias_ref_charge: Linear
    linear_no_bias_f: Linear
    linear_no_bias_d: Linear
    linear_no_bias_invd: Linear
    linear_no_bias_v: Linear
    layernorm_s: LayerNorm | None
    linear_no_bias_s: Linear | None
    layernorm_z: LayerNorm | None
    linear_no_bias_z: Linear | None
    linear_no_bias_r: Linear | None
    linear_no_bias_cl: Linear
    linear_no_bias_cm: Linear
    small_mlp: list[MlpLayer]
    atom_transformer: AtomTransformer
    linear_no_bias_q: Linear
    has_coords: bool = eqx.field(static=True)
    n_queries: int = eqx.field(static=True)
    n_keys: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        has_coords: bool,
        c_token: int,
        c_atom: int = 128,
        c_atompair: int = 16,
        c_s: int = 384,
        c_z: int = 128,
        n_blocks: int = 3,
        n_heads: int = 4,
        n_queries: int = 32,
        n_keys: int = 128,
    ) -> None:
        keys = jax.random.split(key, 14)
        f32 = jnp.float32

        def nobias(c_in: int, c_out: int, k: PRNGKeyArray, **kw: object) -> Linear:
            return Linear(c_in, c_out, key=k, use_bias=False, **kw)  # ty: ignore[invalid-argument-type]

        # Keep positions and inter-atom offsets in float32 during bfloat16 inference.
        self.linear_no_bias_ref_pos = nobias(3, c_atom, keys[0], precision=f32)
        self.linear_no_bias_ref_charge = nobias(1, c_atom, keys[1])
        self.linear_no_bias_f = nobias(sum(REF_FEATURE_WIDTHS.values()), c_atom, keys[2])
        self.linear_no_bias_d = nobias(3, c_atompair, keys[3], precision=f32)
        self.linear_no_bias_invd = nobias(1, c_atompair, keys[4])
        self.linear_no_bias_v = nobias(1, c_atompair, keys[5])

        if has_coords:
            self.layernorm_s = LayerNorm(c_s, create_offset=False)
            self.linear_no_bias_s = nobias(c_s, c_atom, keys[6], initializer="zeros", precision=f32)
            self.layernorm_z = LayerNorm(c_z, create_offset=False)
            self.linear_no_bias_z = nobias(c_z, c_atompair, keys[7], initializer="zeros", precision=f32)
            self.linear_no_bias_r = nobias(3, c_atom, keys[8], precision=f32)
        else:
            self.layernorm_s = self.linear_no_bias_s = None
            self.layernorm_z = self.linear_no_bias_z = self.linear_no_bias_r = None

        self.linear_no_bias_cl = nobias(c_atom, c_atompair, keys[9])
        self.linear_no_bias_cm = nobias(c_atom, c_atompair, keys[10])
        self.small_mlp = _relu_mlp(c_atompair, keys[11])
        self.atom_transformer = AtomTransformer(
            key=keys[12],
            c_atom=c_atom,
            c_atompair=c_atompair,
            n_blocks=n_blocks,
            n_heads=n_heads,
            n_queries=n_queries,
            n_keys=n_keys,
        )
        self.linear_no_bias_q = nobias(c_atom, c_token, keys[13])
        self.has_coords = has_coords
        self.n_queries = n_queries
        self.n_keys = n_keys

    def prepare_cache(
        self,
        ref_pos: Float[Array, "... n_atom 3"],
        ref_charge: Float[Array, "... n_atom"],
        ref_mask: Float[Array, "... n_atom"],
        ref_element: Float[Array, "... n_atom 128"],
        ref_atom_name_chars: Float[Array, "... n_atom 4 64"],
        d_lm: Float[Array, "... t q k 3"],
        v_lm: Float[Array, "... t q k 1"],
        atom_to_token_idx: Int[Array, " n_atom"],
        z: Float[Array, "... n_token n_token c_z"] | None = None,
        *,
        window_chunk: int | None = None,
    ) -> tuple[Float[Array, "... t q k c_atompair"], Float[Array, "... n_atom c_atom"]]:
        """Build the noise-independent atom and atom-pair features."""
        with autocast(None):
            n_atom = ref_pos.shape[-2]
            ref_pos = ref_pos.astype(jnp.float32)
            ref_charge = ref_charge.astype(jnp.float32)
            ref_mask = ref_mask.astype(jnp.float32)
            d_lm = d_lm.astype(jnp.float32)
            v_lm = v_lm.astype(jnp.float32)

            c_l = self.linear_no_bias_ref_pos(ref_pos) + self.linear_no_bias_ref_charge(
                # arcsinh keeps formal charges on a comparable scale to the rest.
                jnp.arcsinh(ref_charge)[..., None]
            )
            # Atom names arrive one-hot per character, `[..., n_atom, 4, 64]`; they
            # are consumed as one flat 256-wide block.
            name_chars = ref_atom_name_chars.reshape(*ref_atom_name_chars.shape[:-2], -1)
            features = jnp.concatenate([ref_mask[..., None], ref_element, name_chars], axis=-1)
            c_l = (c_l + self.linear_no_bias_f(features.astype(c_l.dtype))) * ref_mask[..., None]

            mask = trunk_pad_mask(n_atom, self.n_queries, self.n_keys)[..., None]
            p_lm = (self.linear_no_bias_d(d_lm) * v_lm) * mask
            # Inverse square distance, then the validity of the pair itself.
            inv_sq = 1.0 / (1.0 + jnp.sum(jnp.square(d_lm), axis=-1, keepdims=True))
            p_lm = p_lm + self.linear_no_bias_invd(inv_sq) * v_lm
            p_lm = p_lm + self.linear_no_bias_v(v_lm.astype(p_lm.dtype))

            if z is not None:
                if self.layernorm_z is None or self.linear_no_bias_z is None:
                    raise ValueError("z was supplied but this encoder was built without coords")
                idx_q, idx_k = block_qk(atom_to_token_idx, self.n_queries, self.n_keys, axis=-1)
                n_trunks = int(idx_q.shape[0])
                layernorm_z, linear_z = self.layernorm_z, self.linear_no_bias_z

                def _proj_win(iq_sl: Array, ik_sl: Array) -> Array:
                    return linear_z(layernorm_z(gather_pair_in_trunks(z, iq_sl, ik_sl).astype(jnp.float32)))

                lead_size = 1
                for d in z.shape[:-3]:
                    lead_size *= d
                w_chunk = (
                    min(n_trunks, window_chunk)
                    if window_chunk is not None
                    else row_chunk_size(
                        n_trunks,
                        lead_size * self.n_queries * self.n_keys * int(z.shape[-1]) * 4,
                        budget=64 << 20,
                        max_chunk=n_trunks,
                    )
                )
                pair = map_rows(
                    n_trunks,
                    lambda w0, sz: _proj_win(
                        jax.lax.dynamic_slice_in_dim(idx_q, w0, sz, axis=0),
                        jax.lax.dynamic_slice_in_dim(idx_k, w0, sz, axis=0),
                    ),
                    chunk_size=w_chunk,
                    threshold=None if (window_chunk is not None or z.shape[-2] > large_n_above()) else n_trunks,
                    axis=-4,
                )
                p_lm = p_lm + pair
            return p_lm, c_l

    def _condition_on_trunk(self, c_l: Array, s: Float[Array, "... n_token c_s"], atom_to_token_idx: Array) -> Array:
        if self.layernorm_s is None or self.linear_no_bias_s is None:
            raise ValueError("r_l was supplied but this encoder was built without coords")
        return c_l[..., None, :, :] + broadcast_token_to_atom(
            self.linear_no_bias_s(self.layernorm_s(s)), atom_to_token_idx
        )

    def _condition_pairs(self, p_lm: Array, c_l: Array) -> Array:
        c_l_q, c_l_k = block_qk(c_l, self.n_queries, self.n_keys, axis=-2)
        p_lm = (
            p_lm
            + self.linear_no_bias_cl(jax.nn.relu(c_l_q[..., None, :]))
            + self.linear_no_bias_cm(jax.nn.relu(c_l_k[..., None, :, :]))
        )
        return p_lm + _apply(self.small_mlp, p_lm)

    def prepare_conditioning(
        self,
        cache: tuple[Float[Array, "... t q k c_atompair"], Float[Array, "... n_atom c_atom"]],
        s: Float[Array, "... n_token c_s"],
        atom_to_token_idx: Int[Array, " n_atom"],
        *,
        atom_mask: Array | None = None,
    ) -> AtomConditioning:
        with autocast(None):
            p_lm, c_l = cache
            p_lm = p_lm.astype(jnp.float32)
            c_l = c_l.astype(jnp.float32)
            c_l = self._condition_on_trunk(c_l, s.astype(jnp.float32), atom_to_token_idx)
            p_lm = self._condition_pairs(p_lm, c_l)
            return AtomConditioning(c_l, p_lm, self.atom_transformer.prepare(c_l, p_lm, atom_mask=atom_mask))

    def encode(
        self,
        conditioning: AtomConditioning,
        r_l: Float[Array, "... n_atom 3"],
        atom_to_token_idx: Int[Array, " n_atom"],
        n_token: int,
        *,
        atom_mask: Array | None = None,
        token_atom_index: Int[Array, "n_token n_slot"] | None = None,
        token_atom_mask: Float[Array, "n_token n_slot"] | None = None,
    ) -> tuple[Array, Array]:
        """The per-step half of the conditioned encoder: `(a, q_l)`."""
        assert self.linear_no_bias_r is not None
        with autocast(None):
            q_l = conditioning.c_l.astype(jnp.float32) + self.linear_no_bias_r(r_l.astype(jnp.float32))
            q_l = self.atom_transformer(q_l, None, None, prepared=conditioning.encoder, atom_mask=atom_mask)
            q_proj = jax.nn.relu(self.linear_no_bias_q(q_l))
            if token_atom_index is not None and token_atom_mask is not None:
                a = mean_over_token_atoms(q_proj, token_atom_index, token_atom_mask)
            else:
                owner = atom_to_token_idx if atom_mask is None else jnp.where(atom_mask, atom_to_token_idx, n_token)
                a = aggregate_atom_to_token(q_proj, owner, n_token, reduce="mean")
            return a, q_l

    def __call__(
        self,
        ref_pos: Float[Array, "... n_atom 3"],
        ref_charge: Float[Array, "... n_atom"],
        ref_mask: Float[Array, "... n_atom"],
        ref_element: Float[Array, "... n_atom 128"],
        ref_atom_name_chars: Float[Array, "... n_atom 4 64"],
        d_lm: Float[Array, "... t q k 3"],
        v_lm: Float[Array, "... t q k 1"],
        atom_to_token_idx: Int[Array, " n_atom"],
        *,
        r_l: Float[Array, "... n_atom 3"] | None = None,
        s: Float[Array, "... n_token c_s"] | None = None,
        z: Float[Array, "... n_token n_token c_z"] | None = None,
        n_token: int | None = None,
        cache: tuple[Float[Array, "... t q k c_atompair"], Float[Array, "... n_atom c_atom"]] | None = None,
        atom_mask: Array | None = None,
    ) -> tuple[
        Float[Array, "... n_token c_token"],
        Float[Array, "... n_atom c_atom"],
        Float[Array, "... n_atom c_atom"],
        Float[Array, "... t q k c_atompair"],
    ]:
        """Returns `(a, q_l, c_l, p_lm)`: token activations plus the three skips the decoder needs back."""
        if self.has_coords and (r_l is None or s is None or z is None):
            raise ValueError("an encoder built with has_coords=True needs r_l, s and z")
        if s is None and n_token is None:
            raise ValueError("n_token is required when no single embedding is supplied")

        with autocast(None):
            if cache is not None:
                p_lm, c_l = cache
                p_lm = p_lm.astype(jnp.float32)
                c_l = c_l.astype(jnp.float32)
            else:
                p_lm, c_l = self.prepare_cache(
                    ref_pos,
                    ref_charge,
                    ref_mask,
                    ref_element,
                    ref_atom_name_chars,
                    d_lm,
                    v_lm,
                    atom_to_token_idx,
                    z=z if r_l is not None else None,
                )

            if r_l is not None:
                assert s is not None
                assert self.linear_no_bias_r is not None
                n_token = s.shape[-2]
                c_l = self._condition_on_trunk(c_l, s.astype(jnp.float32), atom_to_token_idx)
                q_l = c_l + self.linear_no_bias_r(r_l.astype(jnp.float32))
            else:
                q_l = c_l

            p_lm = self._condition_pairs(p_lm, c_l)
            q_l = self.atom_transformer(q_l, c_l, p_lm, atom_mask=atom_mask)

            assert n_token is not None  # established above
            owner = atom_to_token_idx if atom_mask is None else jnp.where(atom_mask, atom_to_token_idx, n_token)
            a = aggregate_atom_to_token(jax.nn.relu(self.linear_no_bias_q(q_l)), owner, n_token, reduce="mean")
            return a, q_l, c_l, p_lm


class AtomAttentionDecoder(eqx.Module):
    fp32_weights: ClassVar[bool] = True
    linear_no_bias_a: Linear
    layernorm_q: LayerNorm
    linear_no_bias_out: Linear
    atom_transformer: AtomTransformer

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        c_token: int = 384,
        c_atom: int = 128,
        c_atompair: int = 16,
        n_blocks: int = 3,
        n_heads: int = 4,
        n_queries: int = 32,
        n_keys: int = 128,
    ) -> None:
        keys = jax.random.split(key, 3)
        self.linear_no_bias_a = Linear(c_token, c_atom, key=keys[0], use_bias=False)
        self.layernorm_q = LayerNorm(c_atom, create_offset=False)
        # The coordinate head stays in fp32 regardless of the activation dtype.
        self.linear_no_bias_out = Linear(c_atom, 3, key=keys[1], use_bias=False, precision=jnp.float32)
        self.atom_transformer = AtomTransformer(
            key=keys[2],
            c_atom=c_atom,
            c_atompair=c_atompair,
            n_blocks=n_blocks,
            n_heads=n_heads,
            n_queries=n_queries,
            n_keys=n_keys,
        )

    def prepare(self, c_skip: Array, p_skip: Array, *, atom_mask: Array | None = None) -> Prepared:
        with autocast(None):
            return self.atom_transformer.prepare(
                c_skip.astype(jnp.float32), p_skip.astype(jnp.float32), atom_mask=atom_mask
            )

    def __call__(
        self,
        a: Float[Array, "... n_token c_token"],
        q_skip: Float[Array, "... n_atom c_atom"],
        c_skip: Float[Array, "... n_atom c_atom"] | None,
        p_skip: Float[Array, "... t q k c_atompair"] | None,
        atom_to_token_idx: Int[Array, " n_atom"],
        *,
        prepared: Prepared | None = None,
        atom_mask: Array | None = None,
    ) -> Float[Array, "... n_atom 3"]:
        with autocast(None):
            q = broadcast_token_to_atom(
                self.linear_no_bias_a(a.astype(jnp.float32)), atom_to_token_idx
            ) + q_skip.astype(jnp.float32)
            c_in = None if c_skip is None else c_skip.astype(jnp.float32)
            p_in = None if p_skip is None else p_skip.astype(jnp.float32)
            q = self.atom_transformer(q, c_in, p_in, prepared=prepared, atom_mask=atom_mask)
            out = self.linear_no_bias_out(self.layernorm_q(q))
            return out if atom_mask is None else jnp.where(atom_mask[:, None], out, 0)
