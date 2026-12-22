from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold.models.mpnn.alphabet import LEGACY_ALPHABET, RESTYPE_ALPHABET
from mufold.models.mpnn.graph import backbone_graph, ca_graph
from mufold.models.mpnn.layers import dec_layer, enc_layer, gather_nodes, linear
from mufold.models.mpnn.ligand import encode_ligand_context, ligand_features
from mufold.nn.precision import Precision, precision_jit, with_precision
from mufold.weights import checkpoint_path, load_params, resolve_model

DEFAULT_WEIGHTS = {
    "protein_mpnn": "protein_mpnn_v_48_020.safetensors",
    "soluble_mpnn": "soluble_mpnn_v_48_020.safetensors",
    "ligand_mpnn": "ligand_mpnn_v_32_010_25.safetensors",
    "ca_protein_mpnn": "ca_protein_mpnn_v_48_020.safetensors",
}

type DecodeCarry = tuple[Array, Array, Array, Array, Array, Array, Array, Array]


@dataclass(frozen=True)
class MPNNInput:
    xyz: Array | np.ndarray
    atom_mask: Array | np.ndarray
    sequence: Array | np.ndarray
    residue_idx: Array | np.ndarray
    chain: Array | np.ndarray
    residue_mask: Array | np.ndarray
    designed_mask: Array | np.ndarray
    temperature: float | Array = 0.1
    bias: Array | np.ndarray | None = None
    pair_bias: Array | np.ndarray | None = None
    symmetry_group: Array | np.ndarray | None = None
    symmetry_weight: Array | np.ndarray | None = None
    ligand_xyz: Array | np.ndarray | None = None
    ligand_type: Array | np.ndarray | None = None
    ligand_mask: Array | np.ndarray | None = None


@dataclass(frozen=True)
class MPNNOutput:
    sequence: Array
    logits: Array
    log_probs: Array
    probs: Array
    decoding_order: Array
    alphabet: Sequence[str]

    @property
    def sequences(self) -> list[str]:
        """Decode sampled sequences with the model's own alphabet."""
        seq = np.asarray(self.sequence)
        return ["".join(self.alphabet[int(i)] for i in row) for row in seq]


@dataclass(frozen=True)
class MPNN:
    kind: str
    params: dict[str, Array]

    @classmethod
    def from_checkpoint(cls, kind: str, path: str | Path | None = None, *, cache: CacheLike = None) -> MPNN:
        return cls.from_checkpoint_async(kind, path, cache=cache).result()

    @classmethod
    def from_checkpoint_async(
        cls, kind: str, path: str | Path | None = None, *, cache: CacheLike = None
    ) -> Pending[MPNN]:
        """Start loading; ``pending.shape`` is available once the checkpoint index is read."""
        if kind not in DEFAULT_WEIGHTS:
            raise ValueError(f"unknown MPNN model {kind!r}")
        source = checkpoint_path(path, "mpnn", DEFAULT_WEIGHTS[kind])

        def build(params: dict[str, Array]) -> MPNN:
            expected = 123 if kind == "ca_protein_mpnn" else 197 if kind == "ligand_mpnn" else 118
            if len(params) != expected:
                raise ValueError(f"{source}: expected {expected} tensors, got {len(params)}")
            return cls(kind, params)

        return load_params(source, build, cache=cache)

    @property
    def alphabet(self) -> str:
        return LEGACY_ALPHABET if self.kind == "ca_protein_mpnn" else RESTYPE_ALPHABET

    def sample(
        self,
        inp: MPNNInput,
        key: Array,
        *,
        num_sequences: int = 1,
        decoding_order: Array | None = None,
        replay_sequence: Array | None = None,
        jit: bool = True,
        precision: Precision | None = None,
    ) -> MPNNOutput:
        return sample(
            self,
            inp,
            key,
            num_sequences=num_sequences,
            decoding_order=decoding_order,
            replay_sequence=replay_sequence,
            jit=jit,
            precision=precision,
        )


def _encode(
    p: dict[str, Array],
    xyz: Array,
    atom_mask: Array,
    residue_mask: Array,
    residue_idx: Array,
    chain: Array,
    kind: str,
    ligand_xyz: Array | None = None,
    ligand_type: Array | None = None,
    ligand_mask: Array | None = None,
    ligand_owner: Array | None = None,
    ligand_anchor_mask: Array | None = None,
    anchor_distance: float = 8.0,
) -> tuple[Array, Array, Array]:
    ca_only = kind == "ca_protein_mpnn"
    if ca_only:
        e, idx = ca_graph(xyz[None], residue_mask[None], residue_idx[None], chain[None], p)
    else:
        e, idx = backbone_graph(
            xyz[None],
            atom_mask[None],
            residue_mask[None],
            residue_idx[None],
            chain[None],
            p,
            k=32 if kind == "ligand_mpnn" else 48,
        )
    h_e = linear(e, p, "W_e")
    h_v = jnp.zeros((1, e.shape[1], 128), dtype=e.dtype)
    edge_mask = residue_mask[None, :, None] * gather_nodes(residue_mask[None, :, None], idx)[..., 0]
    for layer in range(3):
        h_v, h_e = enc_layer(h_v, h_e, idx, p, f"encoder_layers.{layer}", residue_mask[None], edge_mask)
    if kind == "ligand_mpnn":
        if ligand_xyz is None or ligand_type is None or ligand_mask is None:
            raise ValueError("LigandMPNN needs ligand arrays, including empty arrays")
        protein_edges, ligand_nodes, ligand_edges, selected_mask = ligand_features(
            xyz,
            atom_mask,
            residue_mask,
            ligand_xyz,
            ligand_type,
            ligand_mask,
            p,
            ligand_owner=ligand_owner,
            protein_neighbors=idx[0],
            ligand_anchor_mask=ligand_anchor_mask,
            anchor_distance=anchor_distance,
        )
        h_v = encode_ligand_context(h_v[0], protein_edges, ligand_nodes, ligand_edges, selected_mask, residue_mask, p)[
            None
        ]
    return h_v[0], h_e[0], idx[0]


def _decode(
    p: dict[str, Array],
    h_v: Array,
    h_e: Array,
    idx: Array,
    sequence: Array,
    residue_mask: Array,
    designed_mask: Array,
    temperature: Array,
    bias: Array,
    pair_bias: Array,
    symmetry_group: Array,
    symmetry_weight: Array,
    key: Array,
    order: Array,
    replay: Array,
) -> tuple[Array, Array, Array, Array]:
    length = h_v.shape[0]
    vocab_size = p["W_out.bias"].shape[0]
    neighbors = h_v[idx]
    h_exv = jnp.concatenate((h_e, jnp.zeros_like(h_e), neighbors), -1)
    rank = jnp.empty_like(order).at[order].set(jnp.arange(length))
    causal = (rank[idx] < rank[:, None]) & (symmetry_group[idx] != symmetry_group[:, None])
    causal = causal & residue_mask[:, None]
    anti = (~causal) & residue_mask[:, None]
    h_exv_anti = h_exv * anti[..., None]
    edge_mask = residue_mask[:, None] & residue_mask[idx]
    unknown = jnp.array(20, jnp.int32)

    initial = (
        jnp.stack((h_v, *[jnp.zeros_like(h_v) for _ in range(3)])),
        jnp.zeros_like(h_v),
        jnp.full((length,), unknown),
        jnp.zeros((length, vocab_size), h_v.dtype),
        jnp.zeros((length, vocab_size), h_v.dtype),
        jnp.zeros((length, vocab_size), h_v.dtype),
        jnp.zeros((vocab_size,), h_v.dtype),
        key,
    )

    def step(carry: DecodeCarry, t: Array) -> tuple[DecodeCarry, None]:
        stack, h_s, seq, logits_all, log_probs_all, probs_all, aggregate, rng = carry
        i = order[t]
        neighbors_i = idx[i]
        h_es = jnp.concatenate((h_e[i], h_s[neighbors_i]), -1)
        layers = [stack[0]]
        for layer in range(3):
            h_esv = jnp.concatenate((h_es, stack[layer, neighbors_i]), -1)
            edge = causal[i, :, None] * h_esv + h_exv_anti[i]
            value = dec_layer(
                stack[layer, i][None, None],
                edge[None, None],
                p,
                f"decoder_layers.{layer}",
                residue_mask[i][None, None],
                edge_mask[i][None, None],
            )[0, 0]
            layers.append(stack[layer + 1].at[i].set(value))
            stack = stack.at[layer + 1, i].set(value)
        raw = linear(stack[-1, i], p, "W_out")
        # Foundry aggregates weighted logits by SUM across a symmetry group.
        aggregate = aggregate + raw * symmetry_weight[i]
        next_group = symmetry_group[order[jnp.minimum(t + 1, length - 1)]]
        end_group = (t == length - 1) | (symmetry_group[i] != next_group)
        # The pair bias is indexed by sequence at every other position.
        if pair_bias.size:
            pair_total = jnp.sum(jnp.take_along_axis(pair_bias[i], seq[None, :, None], axis=-1)[..., 0], axis=-1)
        else:
            pair_total = 0.0
        modified = (aggregate + bias[i] + pair_total) / temperature[i]
        lp = jax.nn.log_softmax(modified)
        prob = jax.nn.softmax(modified)
        sample_prob = prob.at[20].set(0)
        sample_prob = sample_prob / jnp.sum(sample_prob)
        rng, subkey = jax.random.split(rng)
        chosen = jax.random.categorical(subkey, jnp.log(sample_prob))
        chosen = jnp.where(replay[i] >= 0, replay[i], chosen)
        chosen = jnp.where(designed_mask[i] & residue_mask[i], chosen, sequence[i])
        members = symmetry_group == symmetry_group[i]

        def commit(state: DecodeCarry) -> DecodeCarry:
            stack, h_s, seq, logits_all, log_probs_all, probs_all, aggregate, rng = state
            selected = jnp.where(members & designed_mask & residue_mask, chosen, sequence)
            seq = jnp.where(members, selected, seq)
            h_s = jnp.where(members[:, None], p["W_s.weight"][seq], h_s)
            logits_all = jnp.where(members[:, None], aggregate, logits_all)
            log_probs_all = jnp.where(members[:, None], lp, log_probs_all)
            probs_all = jnp.where(members[:, None], prob, probs_all)
            return (
                stack,
                h_s,
                seq,
                logits_all,
                log_probs_all,
                probs_all,
                jnp.zeros_like(aggregate),
                rng,
            )

        new = (stack, h_s, seq, logits_all, log_probs_all, probs_all, aggregate, rng)
        new = jax.lax.cond(end_group, commit, lambda x: x, new)
        return new, None

    final, _ = jax.lax.scan(step, initial, jnp.arange(length))
    return final[2], final[3], final[4], final[5]


def _infer(
    p: dict[str, Array],
    xyz: Array,
    atom_mask: Array,
    sequence: Array,
    residue_idx: Array,
    chain: Array,
    residue_mask: Array,
    designed_mask: Array,
    temperature: Array,
    bias: Array,
    pair_bias: Array,
    symmetry_group: Array,
    symmetry_weight: Array,
    ligand_xyz: Array,
    ligand_type: Array,
    ligand_mask: Array,
    keys: Array,
    order: Array,
    replay: Array,
    *,
    kind: str,
) -> tuple[Array, Array, Array, Array]:
    h_v, h_e, idx = _encode(
        p,
        xyz,
        atom_mask,
        residue_mask,
        residue_idx,
        chain,
        kind,
        ligand_xyz,
        ligand_type,
        ligand_mask,
    )
    seq, logits, lp, prob = jax.vmap(
        lambda k, o, r: _decode(
            p,
            h_v,
            h_e,
            idx,
            sequence,
            residue_mask,
            designed_mask,
            temperature,
            bias,
            pair_bias,
            symmetry_group,
            symmetry_weight,
            k,
            o,
            r,
        )
    )(keys, order, replay)
    return seq, logits, lp, prob


_infer_jit = precision_jit(_infer)
_infer_eager = with_precision(_infer)


def load_model(kind: str = "protein_mpnn", path: str | Path | None = None, *, cache: CacheLike = None) -> Pending[MPNN]:
    """Start loading an MPNN checkpoint (protein_mpnn, soluble_mpnn, ligand_mpnn, or ca_protein_mpnn)."""
    return MPNN.from_checkpoint_async(kind, path, cache=cache)


def sample(
    model: MPNN | Pending[MPNN],
    inp: MPNNInput,
    key: Array,
    *,
    num_sequences: int = 1,
    decoding_order: Array | None = None,
    replay_sequence: Array | None = None,
    jit: bool = True,
    precision: Precision | None = None,
) -> MPNNOutput:
    xyz = jnp.asarray(inp.xyz, jnp.float32)
    atom_mask = jnp.asarray(inp.atom_mask, bool)
    sequence = jnp.asarray(inp.sequence, jnp.int32)
    residue_idx = jnp.asarray(inp.residue_idx, jnp.int32)
    chain = jnp.asarray(inp.chain, jnp.int32)
    residue_mask = jnp.asarray(inp.residue_mask, bool)
    designed_mask = jnp.asarray(inp.designed_mask, bool)
    length = len(sequence)
    if length == 0 or xyz.shape[0] != length:
        raise ValueError("MPNN input must have at least one residue and matching array lengths")
    if num_sequences < 1:
        raise ValueError("num_sequences must be positive")
    temperature = jnp.broadcast_to(jnp.asarray(inp.temperature, jnp.float32), (length,))
    if not isinstance(temperature, Tracer) and not (jnp.isfinite(temperature) & (temperature > 0)).all():
        raise ValueError(f"temperature must be finite and positive, got {inp.temperature}")
    bias = jnp.zeros((length, 21), jnp.float32) if inp.bias is None else jnp.asarray(inp.bias, jnp.float32)
    # The unknown token is excluded by foundry settings and again after softmax.
    bias = bias.at[:, 20].add(-1e8)
    pair_bias = jnp.empty((0,), jnp.float32) if inp.pair_bias is None else jnp.asarray(inp.pair_bias, jnp.float32)
    group = (
        jnp.arange(length, dtype=jnp.int32)
        if inp.symmetry_group is None
        else jnp.asarray(inp.symmetry_group, jnp.int32)
    )
    if not isinstance(group, Tracer) and (group < 0).any():
        raise ValueError(f"symmetry_group ids must be non-negative, got {group.min()}")
    weight = (
        jnp.ones((length,), jnp.float32)
        if inp.symmetry_weight is None
        else jnp.asarray(inp.symmetry_weight, jnp.float32)
    )
    ligand_xyz = jnp.empty((0, 3), jnp.float32) if inp.ligand_xyz is None else jnp.asarray(inp.ligand_xyz, jnp.float32)
    ligand_type = jnp.empty((0,), jnp.int32) if inp.ligand_type is None else jnp.asarray(inp.ligand_type, jnp.int32)
    ligand_mask = jnp.empty((0,), bool) if inp.ligand_mask is None else jnp.asarray(inp.ligand_mask, bool)
    keys = jax.random.split(key, num_sequences + 1)
    if decoding_order is None:
        noise = jax.vmap(lambda k: jax.random.normal(k, (length,)))(keys[1:])
        # Share the noise within a symmetry group, as foundry does.
        if inp.symmetry_group is not None:
            noise = noise[:, jnp.argmax(group[:, None] == group, axis=1)]
        order = jnp.argsort(
            (designed_mask & residue_mask)[None] * jnp.abs(noise) + 1e-4 * jnp.abs(noise),
            axis=-1,
            stable=True,
        )
    else:
        order = jnp.broadcast_to(jnp.asarray(decoding_order, jnp.int32), (num_sequences, length))
    replay = (
        jnp.full((num_sequences, length), -1, jnp.int32)
        if replay_sequence is None
        else jnp.broadcast_to(jnp.asarray(replay_sequence, jnp.int32), (num_sequences, length))
    )
    resolved = resolve_model(model)
    run = _infer_jit if jit else _infer_eager
    seq, logits, lp, prob = run(
        resolved.params,
        xyz,
        atom_mask,
        sequence,
        residue_idx,
        chain,
        residue_mask,
        designed_mask,
        temperature,
        bias,
        pair_bias,
        group,
        weight,
        ligand_xyz,
        ligand_type,
        ligand_mask,
        keys[1:],
        order,
        replay,
        kind=resolved.kind,
        precision=precision,
    )
    return MPNNOutput(seq, logits, lp, prob, order, alphabet=resolved.alphabet)
