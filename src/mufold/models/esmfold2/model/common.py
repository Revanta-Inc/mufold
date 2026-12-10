import abc
from collections.abc import Mapping
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, DTypeLike, Float, PRNGKeyArray

from mufold.models.esmc.model import EsmcModel
from mufold.models.esmfold2.config import ModelConfig
from mufold.models.esmfold2.model.atom import EsmFold2AtomEncoder
from mufold.models.esmfold2.model.embedders import LanguageModelShim, ResIdxAsymIdSymIdEntityIdEncoding
from mufold.models.esmfold2.model.heads import ConfidenceHead, ExperimentalConfidenceHead
from mufold.models.esmfold2.model.pair import FoldingTrunk
from mufold.models.esmfold2.model.structure_head import AtomFeatures, DiffusionStructureHead
from mufold.nn.kernels import TriangleKernel
from mufold.nn.linear import Linear
from mufold.nn.precision import Precision, autocast, compute_dtype, precision_dtype
from mufold.nn.recycling import EmbeddedInputs, RecyclingState
from mufold.sampling import SamplerDraws, SamplerSchedule

__all__ = [
    "NUM_RES_TYPES",
    "ESMFold2Common",
    "InputsEmbedder",
    "TrunkDraws",
    "atoms_of",
    "profile_from_msa",
    "res_type_one_hot",
]

NUM_RES_TYPES = 33


class InputsEmbedder(eqx.Module):
    atom_attention_encoder: EsmFold2AtomEncoder

    def __call__(
        self,
        aatype: Float[Array, "n 33"],
        profile: Float[Array, "n 33"],
        deletion_mean: Float[Array, " n"],
        atoms: AtomFeatures,
        *,
        n_tokens: int,
        windowed: bool = True,
    ) -> Float[Array, "n d_inputs"]:
        a = self.atom_attention_encoder(
            atoms.ref_pos,
            atoms.ref_mask,
            atoms.ref_space_uid,
            atoms.ref_charge,
            atoms.ref_element,
            atoms.ref_atom_name_chars,
            atoms.atom_to_token,
            n_tokens=n_tokens,
            windowed=windowed,
        ).a
        return jnp.concatenate([a, aatype, profile, deletion_mean[:, None]], axis=-1)


def atoms_of(f: Mapping[str, Any]) -> AtomFeatures:
    mask = jnp.asarray(f["atom_attention_mask"]).astype(bool)
    return AtomFeatures(
        jnp.asarray(f["ref_pos"], jnp.float32),
        jnp.asarray(f["ref_charge"]),
        mask,
        jnp.asarray(f["ref_element"]),
        jnp.asarray(f["ref_atom_name_chars"]),
        jnp.asarray(f["ref_space_uid"]),
        jnp.where(mask, jnp.asarray(f["atom_to_token"]), 0),
    )


def res_type_one_hot(res_type: Array, token_mask: Array) -> Float[Array, "n 33"]:
    """One-hot residue types, zeroed on padded tokens (an already-one-hot ``res_type`` passes through)."""
    if res_type.ndim == 2:
        return res_type.astype(jnp.float32)
    return jax.nn.one_hot(res_type, NUM_RES_TYPES, dtype=jnp.float32) * token_mask.astype(jnp.float32)[:, None]


def profile_from_msa(msa: Array, msa_attention_mask: Array | None) -> Float[Array, "n 33"]:
    """Masked mean over MSA rows of the one-hot alignment: `[M, L]` ints to `[L, 33]` frequencies."""
    weight = (
        jnp.ones(msa.shape[:2], jnp.float32) if msa_attention_mask is None else msa_attention_mask.astype(jnp.float32)
    )
    if msa.ndim == 3:
        counts = (msa.astype(jnp.float32) * weight[..., None]).sum(axis=0)
    else:
        n_tokens = msa.shape[1]
        counts = jnp.zeros((n_tokens, NUM_RES_TYPES), jnp.float32).at[jnp.arange(n_tokens)[None, :], msa].add(weight)
    return counts / jnp.maximum(weight.sum(axis=0), 1.0)[:, None]


class TrunkDraws(NamedTuple):
    parcae_init: Array | None = None
    lm_dropout_keep: Array | None = None
    lm_dropout_keys: Array | None = None
    msa_column_keep: Array | None = None
    msa_row_indices: Array | None = None


class ESMFold2Common(eqx.Module):
    """The fields and steps of both models; a subclass adds its recurrence (``_trunk``, ``draw_trunk``) and heads."""

    config: ModelConfig = eqx.field(static=True)
    inputs_embedder: InputsEmbedder
    z_init_1: Linear
    z_init_2: Linear
    rel_pos: ResIdxAsymIdSymIdEntityIdEncoding
    token_bonds: Linear
    language_model: LanguageModelShim
    esmc: EsmcModel | None
    folding_trunk: FoldingTrunk
    structure_head: DiffusionStructureHead
    distogram_head: Linear
    confidence_head: eqx.AbstractVar[ConfidenceHead | ExperimentalConfidenceHead | None]

    def __init__(self, config: ModelConfig, key: PRNGKeyArray, esmc: EsmcModel | None) -> None:
        keys = jax.random.split(key, 9)
        d_inputs, d_pair, atom = config.single_inputs_size, config.pairwise_hidden_size, config.atom_encoder
        self.config = config
        self.inputs_embedder = InputsEmbedder(
            EsmFold2AtomEncoder(
                atom.hidden_size,
                atom.token_width,
                atom.num_hidden_layers,
                atom.num_attention_heads,
                config.sliding_window,
                atom.expansion_ratio,
                False,
                atom.spatial_rope_base_frequency,
                atom.n_spatial_rope_pairs_per_axis,
                atom.n_uid_rope_pairs,
                atom.uid_rope_base_frequency,
                key=keys[0],
            )
        )
        self.z_init_1 = Linear(d_inputs, d_pair, key=keys[1], use_bias=False)
        self.z_init_2 = Linear(d_inputs, d_pair, key=keys[2], use_bias=False)
        self.rel_pos = ResIdxAsymIdSymIdEntityIdEncoding(
            config.n_relative_residx_bins, config.n_relative_chain_bins, d_pair, key=keys[3]
        )
        self.token_bonds = Linear(1, d_pair, key=keys[4], use_bias=False)
        self.language_model = LanguageModelShim(d_pair, config.lm_d_model, config.lm_num_layers, key=keys[5])
        self.esmc = esmc
        self.folding_trunk = FoldingTrunk(config.folding_trunk_num_hidden_layers, d_pair, 4, key=keys[6])
        self.structure_head = DiffusionStructureHead(config, key=keys[7])
        self.distogram_head = Linear(d_pair, config.structure_head.distogram_bins, key=keys[8])

    # ------------------------------------------------------------------ inputs

    def rel_pos_encoding(self, f: Mapping[str, Any]) -> Float[Array, "n n c"]:
        """Relative position pair encoding from raw feature indices."""
        return self.rel_pos(
            jnp.asarray(f["residue_index"]),
            jnp.asarray(f["asym_id"]),
            jnp.asarray(f["sym_id"]),
            jnp.asarray(f["entity_id"]),
            jnp.asarray(f["token_index"]),
        )

    def rel_pos_encoding_slice(self, f: Mapping[str, Any], start: Array | int, size: int) -> Float[Array, "r n c"]:
        """Row slab ``[start : start + size]`` of :meth:`rel_pos_encoding`."""
        return self.rel_pos.row_slice(
            jnp.asarray(f["residue_index"]),
            jnp.asarray(f["asym_id"]),
            jnp.asarray(f["sym_id"]),
            jnp.asarray(f["entity_id"]),
            jnp.asarray(f["token_index"]),
            start,
            size,
        )

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (
            self.esmc,
            self.inputs_embedder,
            self.z_init_1,
            self.z_init_2,
            self.rel_pos,
            self.token_bonds,
            self.distogram_head,
        )

    def token_bonds_encoding(self, f: Mapping[str, Any]) -> Float[Array, "n n c"]:
        return self.token_bonds(jnp.asarray(f["token_bonds"], jnp.float32))

    def token_bonds_encoding_slice(self, f: Mapping[str, Any], start: Array | int, size: int) -> Float[Array, "r n c"]:
        tb = jax.lax.dynamic_slice_in_dim(jnp.asarray(f["token_bonds"]), start, size, axis=0)
        return self.token_bonds(tb.astype(jnp.float32))

    def embed_pair_init_slab(
        self,
        z1: Float[Array, "n c"],
        z2: Float[Array, "n c"],
        f: Mapping[str, Any],
        start: Array | int,
        size: int,
        *,
        out_dtype: DTypeLike | None = None,
    ) -> Float[Array, "r n c"]:
        z1_sl = jax.lax.dynamic_slice_in_dim(z1, start, size, axis=0)
        with autocast(None):
            rel_sl = self.rel_pos_encoding_slice(f, start, size)
            bonds_sl = self.token_bonds_encoding_slice(f, start, size)
        acc = (
            z1_sl[:, None, :].astype(jnp.float32)
            + z2[None, :, :].astype(jnp.float32)
            + rel_sl.astype(jnp.float32)
            + bonds_sl.astype(jnp.float32)
        )
        return acc if out_dtype is None else acc.astype(out_dtype)

    def embed_pair_init(
        self,
        s_inputs: Float[Array, "n d_inputs"],
        f: Mapping[str, Any],
        *,
        out_dtype: DTypeLike | None = None,
        row_chunk: int | None = None,
    ) -> Float[Array, "n n c"]:
        """Row-chunked ``z_init_1(x)[:, None] + z_init_2(x)[None, :] + rel_pos + token_bonds``."""
        with autocast(None):
            z1 = self.z_init_1(s_inputs)
            z2 = self.z_init_2(s_inputs)
        target_dtype = (
            out_dtype if out_dtype is not None else (jnp.bfloat16 if compute_dtype() == jnp.bfloat16 else jnp.float32)
        )
        n, c = int(z1.shape[0]), int(z1.shape[-1])
        if row_chunk is None:
            per_row = n * (3 * c) * 4
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return self.embed_pair_init_slab(z1, z2, f, 0, n, out_dtype=target_dtype)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        body = jax.checkpoint(
            lambda i0: self.embed_pair_init_slab(z1, z2, f, i0, row_chunk, out_dtype=target_dtype),
            prevent_cse=False,
        )
        out = jax.lax.map(body, starts).reshape(full, n, c)
        if full != n:
            tail = self.embed_pair_init_slab(z1, z2, f, full, n - full, out_dtype=target_dtype)
            out = jnp.concatenate((out, tail), axis=0)
        return out

    def embed_inputs(
        self,
        f: Mapping[str, Any],
        *,
        windowed: bool = True,
        retain_encodings: bool = True,
        retain_z_init: bool = True,
        pair_dtype: DTypeLike | None = None,
    ) -> EmbeddedInputs:
        token_mask = jnp.asarray(f["token_attention_mask"]).astype(jnp.float32)
        n_tokens = token_mask.shape[0]
        aatype = res_type_one_hot(jnp.asarray(f["res_type"]), token_mask)
        msa = f.get("msa")
        if f.get("profile") is not None:  # given outright, as a design gives its own (its rounding, say)
            profile = jnp.asarray(f["profile"], jnp.float32)
        elif msa is not None:
            profile = profile_from_msa(
                jnp.asarray(msa), None if f.get("msa_attention_mask") is None else jnp.asarray(f["msa_attention_mask"])
            )
        else:
            profile = aatype
        deletion_mean = f.get("deletion_mean")
        deletion_mean = (
            jnp.zeros((n_tokens,), jnp.float32) if deletion_mean is None else jnp.asarray(deletion_mean, jnp.float32)
        )
        # Both experimental-fast and release-fast Hub checkpoints set disable_msa_features=True
        # and have untrained Kaiming-init weights on the profile/deletion_mean input columns.
        if self.config.disable_msa_features:
            profile, deletion_mean = jnp.zeros_like(profile), jnp.zeros_like(deletion_mean)
        s_inputs = self.inputs_embedder(
            aatype, profile.astype(jnp.float32), deletion_mean, atoms_of(f), n_tokens=n_tokens, windowed=windowed
        )
        pair_mask = token_mask[:, None] * token_mask[None, :]
        if not retain_encodings:
            z_init = self.embed_pair_init(s_inputs, f, out_dtype=pair_dtype) if retain_z_init else None
            return EmbeddedInputs(
                s_inputs=s_inputs,
                s_init=None,
                z_init=z_init,
                relpos=None,
                token_bonds=None,
                token_mask=token_mask,
                pair_mask=pair_mask,
            )
        rel = self.rel_pos_encoding(f)
        bonds = self.token_bonds_encoding(f)
        z_init = self.z_init_1(s_inputs)[:, None, :] + self.z_init_2(s_inputs)[None, :, :] + rel + bonds
        if pair_dtype is not None:
            z_init = z_init.astype(pair_dtype)
        return EmbeddedInputs(
            s_inputs=s_inputs,
            s_init=None,
            z_init=z_init,
            relpos=rel,
            token_bonds=bonds,
            token_mask=token_mask,
            pair_mask=pair_mask,
        )

    # ------------------------------------------------------------------ draws

    @abc.abstractmethod
    def draw_trunk(
        self,
        key: PRNGKeyArray,
        n_tokens: int,
        *,
        msa_depth: int | None = None,
        msa_valid_rows: Array | None = None,
        num_loops: int | None = None,
        msa_max_depth: int | None = None,
        msa_column_mask_rate: float | None = None,
        lm_dropout: float | None = None,
        init_dtype: DTypeLike | None = None,
    ) -> TrunkDraws:
        """Draw what one forward needs (the model's own draws, the MSA column mask and a row subsample per loop)."""

    # ------------------------------------------------------------------ trunk

    def trunk(
        self,
        f: Mapping[str, Any],
        inputs: EmbeddedInputs,
        lm_hidden_states: Float[Array, "n layers d_model"] | None,
        draws: TrunkDraws,
        *,
        num_loops: int | None = None,
        lm_dropout: float | None = None,
        kernel: TriangleKernel = "auto",
        remat: bool = False,
        stop_recycling_gradient: bool = False,
        precision: Precision = "fp32",
        initial_state: RecyclingState | None = None,
        fp32_residuals: bool = False,
    ) -> Float[Array, "n n c"]:
        """The model's recurrence over the pair stream; returns the final pair stream (float32, or bf16 at large N)."""
        compute = precision_dtype(precision)
        with autocast(compute):
            return self._trunk(
                f,
                inputs,
                lm_hidden_states,
                draws,
                compute=compute,
                num_loops=num_loops,
                lm_dropout=lm_dropout,
                kernel=kernel,
                remat=remat,
                stop_recycling_gradient=stop_recycling_gradient,
                initial_state=initial_state,
                fp32_residuals=fp32_residuals,
                return_state=False,
            )[0]

    def trunk_with_state(
        self,
        f: Mapping[str, Any],
        inputs: EmbeddedInputs,
        lm_hidden_states: Float[Array, "n layers d_model"] | None,
        draws: TrunkDraws,
        *,
        num_loops: int | None = None,
        lm_dropout: float | None = None,
        kernel: TriangleKernel = "auto",
        remat: bool = False,
        stop_recycling_gradient: bool = False,
        precision: Precision = "fp32",
        initial_state: RecyclingState | None = None,
        fp32_residuals: bool = False,
    ) -> tuple[Float[Array, "n n c"], RecyclingState]:
        """`trunk` and the carry it ends on, `RecyclingState(s=None, z=...)`."""
        compute = precision_dtype(precision)
        with autocast(compute):
            z, state = self._trunk(
                f,
                inputs,
                lm_hidden_states,
                draws,
                compute=compute,
                num_loops=num_loops,
                lm_dropout=lm_dropout,
                kernel=kernel,
                remat=remat,
                stop_recycling_gradient=stop_recycling_gradient,
                initial_state=initial_state,
                fp32_residuals=fp32_residuals,
                return_state=True,
            )
            assert state is not None
            return z, state

    @abc.abstractmethod
    def _trunk(
        self,
        f: Mapping[str, Any],
        inputs: EmbeddedInputs,
        lm_hidden_states: Float[Array, "n layers d_model"] | None,
        draws: TrunkDraws,
        *,
        compute: Any,
        num_loops: int | None,
        lm_dropout: float | None,
        kernel: TriangleKernel,
        remat: bool,
        stop_recycling_gradient: bool,
        initial_state: RecyclingState | None,
        fp32_residuals: bool = False,
        return_state: bool = True,
    ) -> tuple[Float[Array, "n n c"], RecyclingState | None]:
        """The recurrence under `autocast` (`compute`: its dtype, or None)."""

    # ------------------------------------------------------------ distogram

    def distogram(self, z: Float[Array, "n n c"], *, row_chunk: int | None = None) -> Float[Array, "n n bins"]:
        n, _, c = z.shape
        bins = self.distogram_head.out_features

        def slab(i0: Array | int, size: int) -> Array:
            z_row = jax.lax.dynamic_slice_in_dim(z, i0, size, axis=0).astype(jnp.float32)
            z_col = jax.lax.dynamic_slice_in_dim(z, i0, size, axis=1).astype(jnp.float32)
            return self.distogram_head(z_row + jnp.swapaxes(z_col, 0, 1))

        if row_chunk is None:
            per_row = n * (c + bins) * 4
            budget = (256 << 20) if z.dtype == jnp.bfloat16 else (64 << 20)
            raw = max(1, budget // max(1, per_row))
            row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return slab(0, n)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        body = jax.checkpoint(lambda i0: slab(i0, row_chunk), prevent_cse=False)
        out = jax.lax.map(body, starts).reshape(full, n, bins)
        if full != n:
            out = jnp.concatenate((out, slab(full, n - full)), axis=0)
        return out

    # ------------------------------------------------------------ structure

    def sample_structures(
        self,
        f: Mapping[str, Any],
        inputs: EmbeddedInputs,
        z: Float[Array, "n n c"],
        schedule: SamplerSchedule,
        draws: SamplerDraws,
        *,
        batch_size: int | None = None,
        windowed: bool = True,
        remat: bool = False,
    ) -> Float[Array, "samples atoms 3"]:
        assert inputs.token_mask is not None
        return self.structure_head.sample(
            z.astype(jnp.float32),
            inputs.s_inputs,
            inputs.relpos,
            atoms_of(f),
            inputs.token_mask,
            schedule,
            draws,
            batch_size=batch_size,
            windowed=windowed,
            remat=remat,
            rel_pos_slice=(
                (lambda i0, size: self.rel_pos_encoding_slice(f, i0, size)) if inputs.relpos is None else None
            ),
        )

    def score(
        self,
        f: Mapping[str, Any],
        inputs: EmbeddedInputs,
        z: Float[Array, "n n c"],
        coords: Float[Array, "samples atoms 3"],
        intra_token_idx: Array,
        *,
        kernel: TriangleKernel = "auto",
        batch_size: int | None = None,
        remat: bool = False,
        trunk_dtype: DTypeLike | None = None,
    ) -> dict[str, Array]:
        head = self.confidence_head
        if head is None:
            raise ValueError("this model has no confidence head: it samples structures but cannot score them")
        assert inputs.token_mask is not None
        token_mask = inputs.token_mask
        z = z.astype(jnp.float32)
        atom_to_token = atoms_of(f).atom_to_token
        base_pair = head.initial_pair(inputs.s_inputs, z, inputs.relpos, inputs.token_bonds)

        def one(x_pred: Array) -> dict[str, Array]:
            return head(
                inputs.s_inputs,
                z,
                x_pred,
                jnp.asarray(f["distogram_atom_idx"]),
                token_mask,
                atom_to_token,
                intra_token_idx,
                inputs.relpos,
                inputs.token_bonds,
                initial_pair=base_pair,
                kernel=kernel,
                remat=remat,
                trunk_dtype=trunk_dtype,
            )

        return jax.lax.map(one, coords, batch_size=batch_size)
