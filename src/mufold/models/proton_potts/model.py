from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold.models.mpnn.layers import dec_layer, linear
from mufold.models.mpnn.model import MPNNInput, MPNNOutput, _decode, _encode
from mufold.models.proton_potts.alphabet import CANONICAL, valid_tokens
from mufold.models.proton_potts.input import ProtonInput
from mufold.models.proton_potts.weights import FILENAME, validate_weights
from mufold.nn.precision import Precision, precision_jit
from mufold.weights import checkpoint_path, load_params


class PottsContext(NamedTuple):
    etab: Array  # [L,K,30,30]; slot zero is the diagonal single-site field
    E_idx: Array  # [L,K]
    E_mask: Array  # [L,K]
    h_V: Array  # noqa: N815
    h_E: Array  # noqa: N815


@jax.jit
def energy(context: PottsContext, sequence: Array) -> Array:
    s = jnp.asarray(sequence)
    n, k = context.E_idx.shape
    return context.etab[jnp.arange(n)[:, None], jnp.arange(k), s[:, None], s[context.E_idx]].sum()


@jax.jit
def expected_energy(context: PottsContext, probabilities: Array) -> Array:
    """Exact mean Hamiltonian for independent EV6 distributions [L,30]."""
    q = jnp.asarray(probabilities)
    if q.shape != (context.E_idx.shape[0], context.etab.shape[-1]):
        raise ValueError("probabilities must have shape [L,30] matching the Potts context")
    pair = jnp.einsum("ia,ikab,ikb->ik", q, context.etab, q[context.E_idx])
    fields = jnp.einsum("ia,ika->ik", q, jnp.diagonal(context.etab, axis1=-2, axis2=-1))
    return jnp.where(context.E_idx == jnp.arange(len(q))[:, None], fields, pair).sum()


@jax.jit
def candidate_energies(context: PottsContext, sequence: Array) -> Array:
    """[L,V] exact conditional energies, including nonreciprocal incoming edges."""
    s = jnp.asarray(sequence)
    etab, idx = context.etab, context.E_idx
    n, k, v, _ = etab.shape
    fields = jnp.diagonal(etab[:, 0], axis1=-2, axis2=-1)
    outgoing = jnp.take_along_axis(etab[:, 1:], s[idx[:, 1:]][..., None, None], axis=-1)[..., 0].sum(1)
    incoming_values = etab[jnp.arange(n)[:, None], jnp.arange(1, k), s[:, None], :]
    incoming_values *= (idx[:, 1:] != jnp.arange(n)[:, None])[..., None]
    incoming = jnp.zeros((n, v), etab.dtype).at[idx[:, 1:].reshape(-1)].add(incoming_values.reshape(-1, v))
    return fields + outgoing + incoming


def mutation_deltas(context: PottsContext, sequence: Array) -> Array:
    candidates = candidate_energies(context, sequence)
    return candidates - jnp.take_along_axis(candidates, jnp.asarray(sequence)[:, None], axis=-1)


@precision_jit
def potts_head(params: dict[str, Array], h_V: Array, h_E: Array, idx: Array, mask: Array) -> PottsContext:
    edge_mask = mask[:, None] & mask[idx]
    etab = linear(h_E, params, "etab_out").reshape(*idx.shape, 30, 30) * edge_mask[..., None, None]
    etab = etab.at[:, 0].set(etab[:, 0] * jnp.eye(30))
    matches = idx[idx] == jnp.arange(len(idx))[:, None, None]
    reverse_k = jnp.argmax(matches, -1)
    reverse = etab[idx, reverse_k].swapaxes(-1, -2)
    merge = matches.any(-1) & edge_mask & edge_mask[idx, reverse_k]
    etab = jnp.where(merge[..., None, None], 0.5 * (etab + reverse), etab)
    return PottsContext(etab, idx, edge_mask, h_V, h_E)


@precision_jit
def _encode_potts(params: dict[str, Array], arrays: tuple[Array, ...]) -> PottsContext:
    xyz, atom_mask, residue_mask, residue_idx, chain = arrays
    h_v, h_e, idx = _encode(params, xyz, atom_mask, residue_mask, residue_idx, chain, "protein_mpnn")
    return potts_head(params, h_v, h_e, idx, residue_mask)


@precision_jit
def _teacher_logits(params: dict[str, Array], context: PottsContext, sequence: Array, causal: Array) -> Array:
    h_v, h_e, idx = context.h_V, context.h_E, context.E_idx
    mask = context.E_mask[:, 0]
    causal = causal & mask[:, None]
    anti = (~causal) & mask[:, None]
    h_es = jnp.concatenate((h_e, params["W_s.weight"][sequence][idx]), -1)
    h_exv = jnp.concatenate((h_e, jnp.zeros_like(h_e), h_v[idx]), -1) * anti[..., None]
    for layer in range(3):
        esv = jnp.concatenate((h_es, h_v[idx]), -1)
        edges = causal[..., None] * esv + h_exv
        h_v = dec_layer(h_v[None], edges[None], params, f"decoder_layers.{layer}", mask[None], context.E_mask[None])[0]
    return linear(h_v, params, "W_out")


_decode_jit = precision_jit(_decode)


@precision_jit
def _sample_batch(
    params: dict[str, Array],
    context: PottsContext,
    sequence: Array,
    residue_mask: Array,
    designed_mask: Array,
    temperature: Array,
    bias: Array,
    draw_keys: Array,
    decoding_order: Array | None,
    replay: Array,
) -> tuple:
    """Compile independent draws together, retaining the serial path's keys."""
    n = len(sequence)

    def draw(draw_key: Array) -> tuple:
        order_key, sample_key = jax.random.split(draw_key)
        order = decoding_order
        if order is None:
            last = designed_mask & residue_mask
            order = jnp.argsort((last + 1e-4) * jnp.abs(jax.random.normal(order_key, (n,))))
        output = _decode(
            params,
            context.h_V,
            context.h_E,
            context.E_idx,
            sequence,
            residue_mask,
            designed_mask,
            temperature,
            bias,
            jnp.empty((0,)),
            jnp.arange(n),
            jnp.ones(n),
            sample_key,
            order,
            replay,
        )
        return (*output, order)

    return jax.vmap(draw)(draw_keys)


class ProtonPottsMPNN(eqx.Module):
    params: dict[str, Array]

    @classmethod
    def from_checkpoint(cls, path: str | Path | None = None, *, cache: CacheLike = None) -> "ProtonPottsMPNN":
        return cls.from_checkpoint_async(path, cache=cache).result()

    @classmethod
    def from_checkpoint_async(
        cls, path: str | Path | None = None, *, cache: CacheLike = None
    ) -> Pending["ProtonPottsMPNN"]:
        source = checkpoint_path(path, "proton_potts", FILENAME)

        def build(params: dict[str, Array]) -> ProtonPottsMPNN:
            validate_weights(params)
            return cls(params)

        return load_params(source, build, cache=cache)

    def encode(self, inp: ProtonInput | MPNNInput, *, precision: Precision | None = None) -> PottsContext:
        features = inp.features if isinstance(inp, ProtonInput) else inp
        n = len(features.sequence)
        for name, shape in (
            ("xyz", (n, 4, 3)),
            ("atom_mask", (n, 4)),
            ("sequence", (n,)),
            ("residue_mask", (n,)),
            ("residue_idx", (n,)),
            ("chain", (n,)),
            ("designed_mask", (n,)),
        ):
            if not n or np.shape(getattr(features, name)) != shape:
                raise ValueError(f"{name} must have shape {shape}, with at least one residue")
        for name in ("sequence", "residue_idx", "chain"):
            if not np.issubdtype(np.asarray(getattr(features, name)).dtype, np.integer):
                raise ValueError(f"{name} must contain integers")
        if np.any((np.asarray(features.sequence) < 0) | (np.asarray(features.sequence) >= 30)):
            raise ValueError("sequence must use EV6 indices in [0,30)")
        if not np.isfinite(features.xyz).all():
            raise ValueError("xyz must contain finite coordinates; use atom_mask for missing atoms")
        return self.encode_arrays(
            features.xyz,
            features.atom_mask,
            features.residue_mask,
            features.residue_idx,
            features.chain,
            precision=precision,
        )

    def encode_arrays(
        self,
        xyz: Array | np.ndarray,
        atom_mask: Array | np.ndarray,
        residue_mask: Array | np.ndarray,
        residue_idx: Array | np.ndarray,
        chain: Array | np.ndarray,
        *,
        precision: Precision | None = None,
    ) -> PottsContext:
        n = xyz.shape[0]
        if n < 1 or any(
            value.shape != shape
            for value, shape in (
                (xyz, (n, 4, 3)),
                (atom_mask, (n, 4)),
                (residue_mask, (n,)),
                (residue_idx, (n,)),
                (chain, (n,)),
            )
        ):
            raise ValueError("Expected nonempty xyz [L,4,3], atom_mask [L,4] and residue arrays [L]")
        arrays = (xyz, atom_mask, residue_mask, residue_idx, chain)
        dtypes = (jnp.float32, bool, bool, jnp.int32, jnp.int32)
        return _encode_potts(
            self.params,
            tuple(jnp.asarray(x, dtype) for x, dtype in zip(arrays, dtypes, strict=True)),
            precision=precision,
        )

    def logits(
        self,
        context: PottsContext,
        sequence: Array,
        *,
        decoding_order: Array | None = None,
        precision: Precision | None = None,
    ) -> Array:
        n = context.E_idx.shape[0]
        if decoding_order is None:
            causal = context.E_idx != jnp.arange(n)[:, None]
        else:
            rank = jnp.zeros(n, jnp.int32).at[decoding_order].set(jnp.arange(n))
            causal = rank[context.E_idx] < rank[:, None]
        return _teacher_logits(self.params, context, jnp.asarray(sequence), causal, precision=precision)

    def sample(
        self,
        inp: ProtonInput | MPNNInput,
        key: Array,
        *,
        num_sequences: int = 1,
        temperature: float = 0.1,
        decoding_order: Array | None = None,
        replay_sequence: Array | None = None,
        allowed: np.ndarray | None = None,
        batched: bool = True,
        precision: Precision | None = None,
    ) -> MPNNOutput:
        """Autoregressive EV6 sequences, using batched JIT sampling by default."""
        if num_sequences < 1 or not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("num_sequences and temperature must be positive")
        f = inp.features if isinstance(inp, ProtonInput) else inp
        ctx = self.encode(f, precision=precision)
        n = len(f.sequence)
        valid = valid_tokens() if allowed is None else np.asarray(allowed, bool)
        if valid.shape != (30,) or not valid.any() or valid[20]:
            raise ValueError("allowed must contain 30 entries, exclude UNK, and allow at least one token")
        bias = jnp.where(jnp.asarray(valid), 0.0, -1e8)
        bias = jnp.broadcast_to(bias, (n, 30))
        if f.bias is not None:
            if np.shape(f.bias) != (n, 30) or not np.isfinite(f.bias).all():
                raise ValueError("bias must be finite with shape [L,30]")
            bias = bias + jnp.asarray(f.bias)
        if any(x is not None for x in (f.pair_bias, f.symmetry_group, f.symmetry_weight)):
            raise ValueError("Pair biases and symmetry sampling are not supported by this EV6 API")
        if batched:
            if decoding_order is not None:
                order = np.asarray(decoding_order)
                if order.shape != (n,) or not np.array_equal(np.sort(order), np.arange(n)):
                    raise ValueError("decoding_order must be a permutation of protein rows")
            replay = np.full(n, -1, np.int32) if replay_sequence is None else np.asarray(replay_sequence)
            if replay.shape != (n,) or np.any((replay < -1) | (replay >= 30)):
                raise ValueError("replay_sequence must contain one EV6 token index (or -1) per protein row")
            return MPNNOutput(
                *_sample_batch(
                    self.params,
                    ctx,
                    jnp.asarray(f.sequence),
                    jnp.asarray(f.residue_mask),
                    jnp.asarray(f.designed_mask),
                    jnp.full(n, temperature),
                    bias,
                    jax.random.split(key, num_sequences),
                    None if decoding_order is None else jnp.asarray(decoding_order),
                    jnp.asarray(replay),
                    precision=precision,
                ),
                alphabet=CANONICAL,
            )
        outputs, orders = [], []
        for draw_key in jax.random.split(key, num_sequences):
            order_key, sample_key = jax.random.split(draw_key)
            order = decoding_order
            if order is None:
                last = jnp.asarray(f.designed_mask, bool) & jnp.asarray(f.residue_mask, bool)
                order = jnp.argsort((last + 1e-4) * jnp.abs(jax.random.normal(order_key, (n,))))
            order = jnp.asarray(order)
            if order.shape != (n,) or not np.array_equal(np.sort(np.asarray(order)), np.arange(n)):
                raise ValueError("decoding_order must be a permutation of protein rows")
            replay = jnp.full(n, -1) if replay_sequence is None else jnp.asarray(replay_sequence)
            if replay.shape != (n,) or np.any((np.asarray(replay) < -1) | (np.asarray(replay) >= 30)):
                raise ValueError("replay_sequence must contain one EV6 token index (or -1) per protein row")
            outputs.append(
                _decode_jit(
                    self.params,
                    ctx.h_V,
                    ctx.h_E,
                    ctx.E_idx,
                    jnp.asarray(f.sequence),
                    jnp.asarray(f.residue_mask),
                    jnp.asarray(f.designed_mask),
                    jnp.full(n, temperature),
                    bias,
                    jnp.empty((0,)),
                    jnp.arange(n),
                    jnp.ones(n),
                    sample_key,
                    order,
                    replay,
                    precision=precision,
                )
            )
            orders.append(order)
        sequence, logits, log_probs, probs = (jnp.stack(x) for x in zip(*outputs, strict=True))
        return MPNNOutput(sequence, logits, log_probs, probs, jnp.stack(orders), alphabet=CANONICAL)


def load_model(path: str | Path | None = None, *, cache: CacheLike = None) -> Pending[ProtonPottsMPNN]:
    """Start loading the Proton-PottsMPNN checkpoint."""
    return ProtonPottsMPNN.from_checkpoint_async(path, cache=cache)
