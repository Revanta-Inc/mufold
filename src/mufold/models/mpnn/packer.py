from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold import AtomArray
from mufold.atom_array import mse_to_met
from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.model import all_atom, all_atom_multimer, geometry
from mufold.models.mpnn.alphabet import LEGACY_ALPHABET, LEGACY_TO_RESTYPE, RESTYPE_ALPHABET
from mufold.models.mpnn.encodings import PERIODIC_TABLE_GROUPS, PERIODIC_TABLE_PERIODS
from mufold.models.mpnn.input import DesignSettings, atom_occupancy, from_atom_array, protein_residues
from mufold.models.mpnn.layers import dec_layer, enc_layer, linear, norm
from mufold.nn.precision import Precision, precision_jit
from mufold.weights import checkpoint_path, load_params, resolve_model

_TRP = residue_constants.restype_order["W"]
# LigandMPNN's atom14 table lists TRP slots 8-10 as CE2, CE3, NE1; AlphaFold's (and `PackerOutput`'s) is NE1, CE2, CE3.
_NETWORK_TRP_SLOTS = np.asarray([0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 8, 11, 12, 13])
# [21, 4]: which chi angles each AlphaFold residue type (and UNK) defines.
_CHI_EXISTS = np.asarray([*residue_constants.chi_angles_mask, [0] * 4], bool)
type VonMisesCarry = tuple[Array, Array, Array]
type PackingCarry = tuple[Array, Array, Array]


@dataclass(frozen=True)
class PackerInput:
    # atom14 in LigandMPNN's slot order, which differs from AlphaFold's for TRP: see `_network_atom14`.
    xyz14: Array
    atom14_mask: Array
    sequence: Array
    residue_mask: Array
    residue_idx: Array
    chain: Array
    context_xyz: Array
    context_type: Array
    context_mask: Array


class PackerOutput(NamedTuple):
    xyz14: Array
    atom14_mask: Array
    torsion_angles: Array
    log_prob: Array
    b_factors: Array


def _validate_fixed_atoms(sequence: np.ndarray, fixed: np.ndarray, xyz: np.ndarray, atom_mask: np.ndarray) -> None:
    """Require all atoms defining existing fixed chi angles."""
    chi_indices = np.asarray(all_atom.get_chi_atom_indices())[sequence]
    chi_exists = _CHI_EXISTS[sequence]
    present = np.take_along_axis(atom_mask[:, None, :], chi_indices, axis=2).all(-1)
    finite = np.take_along_axis(np.isfinite(xyz).all(-1)[:, None, :], chi_indices, axis=2).all(-1)
    if np.any(fixed[:, None] & chi_exists & ~(present & finite)):
        raise ValueError("fixed residues require finite coordinates for every chi-defining atom")


def _atom37(atoms: AtomArray) -> tuple[np.ndarray, np.ndarray]:
    _, groups = protein_residues(atoms)
    occupancy = atom_occupancy(atoms)
    xyz = np.zeros((len(groups), 37, 3), np.float32)
    mask = np.zeros((len(groups), 37), bool)
    for row, indices in enumerate(groups):
        for i in indices:
            slot = residue_constants.atom_order.get(str(atoms.atom_name[i]))
            if slot is not None and occupancy[i] > 0:
                xyz[row, slot] = atoms.coord[i]
                mask[row, slot] = True
    return xyz, mask


@dataclass(frozen=True)
class PackerNetwork:
    params: dict[str, Array]

    @classmethod
    def from_checkpoint(cls, path: str | Path | None = None, *, cache: CacheLike = None) -> PackerNetwork:
        return cls.from_checkpoint_async(path, cache=cache).result()

    @classmethod
    def from_checkpoint_async(
        cls, path: str | Path | None = None, *, cache: CacheLike = None
    ) -> Pending[PackerNetwork]:
        source = checkpoint_path(path, "mpnn", "ligandmpnn_sc_v_32_002_16.safetensors")

        def build(params: dict[str, Array]) -> PackerNetwork:
            if len(params) != 215:
                raise ValueError(f"{source}: expected 215 packer tensors, got {len(params)}")
            return cls(params)

        return load_params(source, build, cache=cache)

    def encode(self, inp: PackerInput) -> tuple[Array, Array, Array]:
        return _encode(self.params, inp)

    def decode(self, inp: PackerInput, encoded: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        return _decode(self.params, inp, encoded)

    def pack(
        self,
        backbone: Array | np.ndarray,
        sequence: Array | np.ndarray,
        residue_idx: Array | np.ndarray,
        chain: Array | np.ndarray,
        context_xyz: Array | np.ndarray,
        context_type: Array | np.ndarray,
        context_mask: Array | np.ndarray,
        key: Array,
        *,
        num_steps: int = 3,
        num_samples: int = 10,
        alphabet: str = RESTYPE_ALPHABET,
        preserve_backbone: bool = False,
        fixed_mask: Array | np.ndarray | None = None,
        fixed_xyz37: Array | np.ndarray | None = None,
        fixed_atom37_mask: Array | np.ndarray | None = None,
        precision: Precision | None = None,
    ) -> PackerOutput:
        """Supply N, CA, C, O in that order. Packing idealizes backbone geometry. Set preserve_backbone to restore the
        input backbone coordinates in the output.
        """
        if num_steps < 1 or num_samples < 1:
            raise ValueError("num_steps and num_samples must be positive")
        if alphabet not in (RESTYPE_ALPHABET, LEGACY_ALPHABET):
            raise ValueError("alphabet must be a supported MPNN alphabet")
        lookup = jnp.asarray([LEGACY_ALPHABET.index(c) for c in alphabet], jnp.int32)
        legacy_sequence = lookup[jnp.asarray(sequence, jnp.int32)]
        backbone = jnp.asarray(backbone, jnp.float32)
        length = backbone.shape[0]
        supplied = (fixed_mask is not None, fixed_xyz37 is not None, fixed_atom37_mask is not None)
        if any(supplied) and not all(supplied):
            raise ValueError("fixed_mask, fixed_xyz37 and fixed_atom37_mask must be supplied together")
        if not any(supplied):
            fixed_mask = jnp.zeros((length,), bool)
            fixed_xyz37 = jnp.zeros((length, 37, 3), jnp.float32)
            fixed_atom37_mask = jnp.zeros((length, 37), bool)
        else:
            fixed_mask = jnp.asarray(fixed_mask, bool)
            fixed_xyz37 = jnp.asarray(fixed_xyz37, jnp.float32)
            fixed_atom37_mask = jnp.asarray(fixed_atom37_mask, bool)
            if (
                fixed_mask.shape != (length,)
                or fixed_xyz37.shape != (length, 37, 3)
                or fixed_atom37_mask.shape != (length, 37)
            ):
                raise ValueError("fixed inputs must have shapes [L], [L,37,3] and [L,37]")
            # Validate concrete inputs before JIT. Inside another JAX transform,
            # `_pack` instead samples any fixed chi whose atoms are absent or non-finite.
            if not any(isinstance(x, Tracer) for x in (fixed_mask, fixed_xyz37, fixed_atom37_mask, legacy_sequence)):
                seq = np.asarray(jnp.asarray(LEGACY_TO_RESTYPE, jnp.int32)[legacy_sequence])
                _validate_fixed_atoms(
                    seq, np.asarray(fixed_mask), np.asarray(fixed_xyz37), np.asarray(fixed_atom37_mask)
                )
        output = _pack_jit(
            self.params,
            backbone,
            legacy_sequence,
            jnp.asarray(residue_idx, jnp.int32),
            jnp.asarray(chain, jnp.int32),
            jnp.asarray(context_xyz, jnp.float32),
            jnp.asarray(context_type, jnp.int32),
            jnp.asarray(context_mask, bool),
            fixed_mask,
            fixed_xyz37,
            fixed_atom37_mask,
            key,
            num_steps=num_steps,
            num_samples=num_samples,
            has_fixed=all(supplied),
            precision=precision,
        )
        if preserve_backbone:
            output = output._replace(xyz14=output.xyz14.at[:, :4].set(backbone))
        return output


def _rbf(d: Array) -> Array:
    return jnp.exp(-jnp.square((d[..., None] - jnp.linspace(0, 20, 16)) / 1.25))


def _type_features(t: Array) -> Array:
    return jnp.concatenate(
        (
            jax.nn.one_hot(t, 120),
            jax.nn.one_hot(jnp.asarray(PERIODIC_TABLE_GROUPS)[t], 19),
            jax.nn.one_hot(jnp.asarray(PERIODIC_TABLE_PERIODS)[t], 8),
        ),
        -1,
    )


def _angles(xyz: Array, y: Array) -> Array:
    n, ca, c = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    e1 = _normalize(n - ca)
    v2 = c - ca
    e2 = _normalize(v2 - e1 * jnp.sum(e1 * v2, -1, keepdims=True))
    e3 = jnp.cross(e1, e2)
    local = jnp.einsum("lip,lmp->lmi", jnp.stack((e1, e2, e3), -2), y - ca[:, None])
    rxy = jnp.sqrt(local[..., 0] ** 2 + local[..., 1] ** 2 + 1e-8)
    rxyz = jnp.linalg.norm(local, axis=-1) + 1e-8
    return jnp.stack((local[..., 0] / rxy, local[..., 1] / rxy, rxy / rxyz, local[..., 2] / rxyz), -1)


def _normalize(x: Array) -> Array:
    return x * jax.lax.rsqrt(jnp.maximum(jnp.sum(x * x, -1, keepdims=True), 1e-12))


def _encode(p: dict[str, Array], inp: PackerInput) -> tuple[Array, Array, Array]:
    x = jnp.asarray(inp.xyz14, jnp.float32)
    y = jnp.asarray(inp.context_xyz, jnp.float32)
    s = jnp.asarray(inp.sequence, jnp.int32)
    mask = jnp.asarray(inp.residue_mask, bool)
    r_idx = jnp.asarray(inp.residue_idx, jnp.int32)
    chain = jnp.asarray(inp.chain, jnp.int32)
    y_type = jnp.asarray(inp.context_type, jnp.int32)
    y_mask = jnp.asarray(inp.context_mask, bool)
    length, m = y.shape[:2]
    ca = x[:, 1]
    b, c = ca - x[:, 0], x[:, 2] - ca
    cb = ca - 0.58273431 * jnp.cross(b, c) + 0.56802827 * b - 0.54067466 * c
    bb = jnp.concatenate((x[:, :4], cb[:, None]), 1)
    delta = ca[:, None] - ca[None]
    dist = (mask[:, None] & mask[None]) * jnp.sqrt(jnp.sum(delta * delta, -1) + 1e-6)
    dist = dist + (~(mask[:, None] & mask[None])) * jnp.max(dist, -1, keepdims=True)
    idx = jnp.argsort(dist, axis=-1, stable=True)[:, : min(32, length)]
    bb_j = bb[idx]
    d = jnp.sqrt(jnp.sum(jnp.square(bb[:, None, :, None] - bb_j[:, :, None]), -1) + 1e-6)
    rbf = _rbf(d).reshape(length, idx.shape[-1], 400)
    offset = r_idx[:, None] - r_idx[idx]
    same = chain[:, None] == chain[idx]
    pos_idx = jnp.where(same, jnp.clip(offset + 32, 0, 64), 65)
    pos = p["features.positional_embeddings.linear.weight"].T[pos_idx] + p["features.positional_embeddings.linear.bias"]
    e = norm(
        linear(jnp.concatenate((pos, rbf), -1), p, "features.enc_edge_embedding"),
        p,
        "features.enc_norm_edges",
    )
    v = norm(
        linear(jax.nn.one_hot(s, 21), p, "features.enc_node_embedding"),
        p,
        "features.enc_norm_nodes",
    )
    type_features = _type_features(y_type)
    type_embed = linear(type_features, p, "features.type_linear")
    distance = jnp.sqrt(jnp.sum(jnp.square(bb[:, :, None] - y[:, None]), -1) + 1e-6)
    # [L,5,M,16] -> [L,M,80], keeping N,CA,C,O,CB order.
    rbf_y = jnp.swapaxes(_rbf(distance), 1, 2).reshape(length, m, 80)
    e_context = norm(
        linear(jnp.concatenate((rbf_y, type_embed, _angles(x, y)), -1), p, "features.node_project_down"),
        p,
        "features.norm_nodes",
    )
    y_d = jnp.sqrt(jnp.sum(jnp.square(y[:, :, None] - y[:, None]), -1) + 1e-6)
    y_edges = norm(linear(_rbf(y_d), p, "features.y_edges"), p, "features.norm_y_edges")
    y_nodes = norm(linear(type_features, p, "features.y_nodes"), p, "features.norm_y_nodes")
    h_v = linear(v, p, "W_v")
    h_e = linear(e, p, "W_e")
    mask_e = mask[:, None] & mask[idx]
    for i in range(3):
        h_v_b, h_e_b = enc_layer(h_v[None], h_e[None], idx[None], p, f"encoder_layers.{i}", mask[None], mask_e[None])
        h_v, h_e = h_v_b[0], h_e_b[0]
    h_ec = linear(e_context, p, "W_e_context")
    h_vc = linear(h_v, p, "W_c")
    y_nodes = linear(y_nodes, p, "W_nodes_y")
    y_edges = linear(y_edges, p, "W_edges_y")
    y_mask_edges = y_mask[:, :, None] & y_mask[:, None, :]
    for i in range(2):
        y_nodes = dec_layer(
            y_nodes[None],
            y_edges[None],
            p,
            f"y_context_encoder_layers.{i}",
            y_mask[None],
            y_mask_edges[None],
        )[0]
        h_vc = dec_layer(
            h_vc[None],
            jnp.concatenate((h_ec, y_nodes), -1)[None],
            p,
            f"context_encoder_layers.{i}",
            mask[None],
            y_mask[None],
        )[0]
    h_v = h_v + norm(linear(h_vc, p, "V_C"), p, "V_C_norm")
    return h_v, h_e, idx


def _decode(p: dict[str, Array], inp: PackerInput, encoded: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
    x = jnp.asarray(inp.xyz14, jnp.float32)
    x_mask = jnp.asarray(inp.atom14_mask, bool) & jnp.asarray(inp.residue_mask, bool)[:, None]
    y = jnp.asarray(inp.context_xyz, jnp.float32)[:, :16]
    y_mask = jnp.asarray(inp.context_mask, bool)[:, :16]
    y_type = jnp.asarray(inp.context_type, jnp.int32)[:, :16]
    s = jnp.asarray(inp.sequence, jnp.int32)
    mask = jnp.asarray(inp.residue_mask, bool)
    h_v, h_e, idx = encoded
    length, m = y.shape[:2]
    if m != 16:
        raise ValueError("packer expects exactly 16 context atoms per residue")
    delta = x[:, None, :, None] - x[idx][:, :, None]
    dist = jnp.sqrt(jnp.sum(delta * delta, -1) + 1e-6)
    rbf = _rbf(dist) * x_mask[:, None, :, None, None] * x_mask[idx][:, :, None, :, None]
    rbf = rbf.reshape(length, idx.shape[-1], 14 * 14 * 16)
    delta_xy = x[:, :, None] - y[:, None]
    dist_xy = jnp.sqrt(jnp.sum(delta_xy * delta_xy, -1) + 1e-6)
    xy = _rbf(dist_xy) * x_mask[:, :, None, None] * y_mask[:, None, :, None]
    types = jnp.broadcast_to(jax.nn.one_hot(y_type, 120)[:, None], (length, 14, m, 120))
    xy = linear(jnp.concatenate((xy, types), -1), p, "features.W_XY_project_down1")
    v = norm(
        linear(xy.reshape(length, 14 * m * 16), p, "features.dec_node_embedding1"),
        p,
        "features.dec_norm_nodes1",
    )
    one_hot = jax.nn.one_hot(s, 21)
    sequence_pair = jnp.concatenate((jnp.broadcast_to(one_hot[:, None], (length, idx.shape[-1], 21)), one_hot[idx]), -1)
    f = norm(
        linear(jnp.concatenate((rbf, sequence_pair), -1), p, "features.dec_edge_embedding1"),
        p,
        "features.dec_norm_edges1",
    )
    h_f = linear(f, p, "W_f")
    h_ef = jnp.concatenate((h_e, h_f), -1)
    h_v = linear(jnp.concatenate((h_v, linear(v, p, "W_v_sc")), -1), p, "linear_down")
    for i in range(3):
        edge = jnp.concatenate((h_ef, h_v[idx]), -1)
        h_v = dec_layer(h_v[None], edge[None], p, f"decoder_layers.{i}", mask[None])[0]
    torsions = linear(h_v, p, "W_torsions").reshape(length, 4, 3, 3)
    return torsions[..., 0], 0.1 + jax.nn.softplus(torsions[..., 1]), torsions[..., 2]


def _backbone_torsions(backbone: Array) -> Array:
    n, ca, c, o = (backbone[:, i] for i in range(4))
    prev_ca = jnp.pad(ca[:-1], ((1, 0), (0, 0)))
    prev_c = jnp.pad(c[:-1], ((1, 0), (0, 0)))
    atoms = jnp.stack(
        (
            jnp.stack((prev_ca, prev_c, n, ca), 1),
            jnp.stack((prev_c, n, ca, c), 1),
            jnp.stack((n, ca, c, o), 1),
        ),
        1,
    )
    a, b, origin, d = (atoms[:, :, i] for i in range(4))
    x = _normalize(origin - b)
    v = a - origin
    y = _normalize(v - x * jnp.sum(x * v, -1, keepdims=True))
    z = jnp.cross(x, y)
    delta = d - origin
    sincos = jnp.stack((jnp.sum(z * delta, -1), jnp.sum(y * delta, -1)), -1)
    sincos = sincos * jax.lax.rsqrt(jnp.sum(sincos * sincos, -1, keepdims=True) + 1e-8)
    return sincos * jnp.array([1, 1, -1], jnp.float32)[None, :, None]


def _network_atom14(xyz14: Array, aatype: Array) -> Array:
    return jnp.where((aatype == _TRP)[:, None, None], xyz14[:, _NETWORK_TRP_SLOTS], xyz14)


def _atom14_from_torsions(aatype: Array, backbone: Array, torsions: Array) -> Array:
    rigid = all_atom_multimer.make_transform_from_reference(
        geometry.Vec3Array.from_array(backbone[:, 0]),
        geometry.Vec3Array.from_array(backbone[:, 1]),
        geometry.Vec3Array.from_array(backbone[:, 2]),
    )
    frames = all_atom_multimer.torsion_angles_to_frames(aatype, rigid, torsions)
    return all_atom_multimer.frames_and_literature_positions_to_atom14_pos(aatype, frames).to_array()


def _von_mises(key: Array, mean: Array, concentration: Array) -> Array:
    kappa = jnp.maximum(concentration, 1e-4)
    a = 1 + jnp.sqrt(1 + 4 * kappa * kappa)
    b = (a - jnp.sqrt(2 * a)) / (2 * kappa)
    r = (1 + b * b) / (2 * b)
    accepted = jnp.zeros(mean.shape, bool)
    angle = jnp.zeros_like(mean)

    def condition(state: VonMisesCarry) -> Array:
        return jnp.any(~state[1])

    def body(state: VonMisesCarry) -> VonMisesCarry:
        rng, done, result = state
        rng, k1, k2, k3 = jax.random.split(rng, 4)
        u1 = jax.random.uniform(k1, mean.shape)
        u2 = jnp.maximum(jax.random.uniform(k2, mean.shape), 1e-7)
        u3 = jax.random.uniform(k3, mean.shape)
        z = jnp.cos(jnp.pi * u1)
        f = (1 + r * z) / (r + z)
        c = kappa * (r - f)
        passed = (c * (2 - c) >= u2) | (jnp.log(jnp.maximum(c, 1e-30) / u2) + 1 - c >= 0)
        candidate = mean + jnp.where(u3 > 0.5, 1.0, -1.0) * jnp.arccos(jnp.clip(f, -1, 1))
        candidate = jnp.where(concentration < 1e-4, mean + (2 * u1 - 1) * jnp.pi, candidate)
        passed = passed | (concentration < 1e-4)
        result = jnp.where((~done) & passed, candidate, result)
        return rng, done | passed, result

    _, _, angle = jax.lax.while_loop(condition, body, (key, accepted, angle))
    return jnp.arctan2(jnp.sin(angle), jnp.cos(angle))


def _sample_mixture(
    key: Array, mean: Array, concentration: Array, mix_logits: Array, num_samples: int
) -> tuple[Array, Array]:
    keys = jax.random.split(key, num_samples * 2)

    def draw(component_key: Array, angle_key: Array) -> Array:
        component = jax.random.categorical(component_key, mix_logits)
        selected_mean = jnp.take_along_axis(mean, component[..., None], -1)[..., 0]
        selected_kappa = jnp.take_along_axis(concentration, component[..., None], -1)[..., 0]
        return _von_mises(angle_key, selected_mean, selected_kappa)

    angles = jax.vmap(draw)(keys[::2], keys[1::2])
    log_i0 = jnp.log(jax.scipy.special.i0e(concentration)) + concentration
    log_comp = (
        jax.nn.log_softmax(mix_logits)[None]
        + concentration[None] * jnp.cos(angles[..., None] - mean[None])
        - jnp.log(2 * jnp.pi)
        - log_i0[None]
    )
    log_prob = jax.scipy.special.logsumexp(log_comp, axis=-1)
    best = jnp.argmax(log_prob, axis=0)
    return (
        jnp.take_along_axis(angles, best[None], 0)[0],
        jnp.take_along_axis(log_prob, best[None], 0)[0],
    )


def _pack(
    p: dict[str, Array],
    backbone: Array,
    legacy_sequence: Array,
    residue_idx: Array,
    chain: Array,
    context_xyz: Array,
    context_type: Array,
    context_mask: Array,
    fixed_mask: Array,
    fixed_xyz37: Array,
    fixed_atom37_mask: Array,
    key: Array,
    *,
    num_steps: int,
    num_samples: int,
    has_fixed: bool,
) -> PackerOutput:
    length = backbone.shape[0]
    aatype = jnp.asarray(LEGACY_TO_RESTYPE, jnp.int32)[legacy_sequence]
    atom14_mask = jnp.asarray(all_atom_multimer.RESTYPE_ATOM14_MASK)[aatype]
    backbone_torsions = _backbone_torsions(backbone)
    keys = jax.random.split(key, num_steps + 1)
    initial_angle = jax.random.uniform(keys[0], (length, 4), minval=-jnp.pi, maxval=jnp.pi)
    initial_chis = jnp.stack((jnp.sin(initial_angle), jnp.cos(initial_angle)), -1)
    if has_fixed:
        present = fixed_atom37_mask & jnp.isfinite(fixed_xyz37).all(-1)
        fixed_xyz37 = jnp.where(present[..., None], fixed_xyz37, 0)
        fixed_torsions = all_atom.atom37_to_torsion_angles(aatype[None], fixed_xyz37[None], present[None])
        fixed_chis = fixed_torsions["torsion_angles_sin_cos"][0, :, 3:]
        undefined = jnp.asarray(_CHI_EXISTS)[aatype] & (fixed_torsions["torsion_angles_mask"][0, :, 3:] == 0)
        fixed_chi_mask = fixed_mask[:, None] & ~undefined
        initial_chis = jnp.where(fixed_chi_mask[..., None], fixed_chis, initial_chis)
    torsions = jnp.concatenate((backbone_torsions, initial_chis), 1)
    xyz14 = _atom14_from_torsions(aatype, backbone, torsions) * atom14_mask[..., None]
    inp = PackerInput(
        _network_atom14(xyz14, aatype),
        atom14_mask,
        legacy_sequence,
        jnp.ones((length,), bool),
        residue_idx,
        chain,
        context_xyz,
        context_type,
        context_mask,
    )
    encoded = _encode(p, inp)

    def step(carry: PackingCarry, rng: Array) -> tuple[PackingCarry, None]:
        current_xyz, _, _ = carry
        current = PackerInput(
            _network_atom14(current_xyz, aatype),
            atom14_mask,
            legacy_sequence,
            jnp.ones((length,), bool),
            residue_idx,
            chain,
            context_xyz,
            context_type,
            context_mask,
        )
        mean, concentration, mix_logits = _decode(p, current, encoded)
        angle, log_prob = _sample_mixture(rng, mean, concentration, mix_logits, num_samples)
        sampled_chis = jnp.stack((jnp.sin(angle), jnp.cos(angle)), -1)
        chis = sampled_chis
        if has_fixed:
            chis = jnp.where(fixed_chi_mask[..., None], fixed_chis, sampled_chis)
            angle = jnp.where(fixed_chi_mask, jnp.arctan2(fixed_chis[..., 0], fixed_chis[..., 1]), angle)
            log_prob = jnp.where(fixed_chi_mask, 2.0, log_prob)
        updated_torsions = jnp.concatenate((backbone_torsions, chis), 1)
        new_xyz = _atom14_from_torsions(aatype, backbone, updated_torsions)
        new_xyz = new_xyz * atom14_mask[..., None]
        return (new_xyz, angle, log_prob), None

    (xyz14, angle, log_prob), _ = jax.lax.scan(step, (xyz14, initial_angle, jnp.zeros((length, 4))), keys[1:])
    rigid_group = jnp.asarray(residue_constants.restype_atom14_to_rigid_group)[aatype]
    chi_index = jnp.clip(rigid_group - 4, 0, 3)
    b_factors = jnp.take_along_axis(log_prob, chi_index, axis=1)
    return PackerOutput(xyz14, atom14_mask, angle, log_prob, b_factors)


_pack_jit = precision_jit(_pack)


def load_packer(path: str | Path | None = None, *, cache: CacheLike = None) -> Pending[PackerNetwork]:
    """Start loading the LigandMPNN side-chain packer checkpoint."""
    return PackerNetwork.from_checkpoint_async(path, cache=cache)


def pack_side_chains(
    atoms: AtomArray,
    sequence: str,
    key: Array,
    *,
    model: PackerNetwork | Pending[PackerNetwork] | None = None,
    num_steps: int = 3,
    num_samples: int = 10,
    preserve_backbone: bool = False,
    repack_mask: np.ndarray | None = None,
    precision: Precision | None = None,
) -> PackerOutput:
    atoms = mse_to_met(atoms)
    inp = from_atom_array(atoms, DesignSettings(()))
    backbone = np.asarray(inp.xyz, np.float32)
    if not np.asarray(inp.atom_mask).all():
        raise ValueError("side-chain packing requires complete N, CA, C, O coordinates")
    if len(sequence) != len(backbone):
        raise ValueError(f"sequence length {len(sequence)} does not match {len(backbone)} residues")
    try:
        encoded = np.asarray([RESTYPE_ALPHABET.index(aa) for aa in sequence], np.int32)
    except ValueError as error:
        raise ValueError("sequence contains an unsupported amino acid") from error
    fixed = fixed_xyz37 = fixed_atom37_mask = None
    if repack_mask is not None:
        repack = np.asarray(repack_mask)
        if repack.shape != (len(backbone),) or repack.dtype != np.bool_:
            raise ValueError("repack_mask must have one boolean per protein residue")
        fixed = ~repack
        if np.any(fixed & (encoded != np.asarray(inp.sequence))):
            raise ValueError("fixed residue sequence must match the input AtomArray")
        fixed_xyz37, fixed_atom37_mask = _atom37(atoms)
        af2_sequence = np.asarray([residue_constants.restype_order.get(aa, 20) for aa in sequence], np.int32)
        _validate_fixed_atoms(af2_sequence, fixed, fixed_xyz37, fixed_atom37_mask)
    y = np.asarray(inp.ligand_xyz, np.float32)
    y_type = np.asarray(inp.ligand_type, np.int32)
    y_mask = np.asarray(inp.ligand_mask, bool)
    length = len(backbone)
    context_xyz = np.zeros((length, 16, 3), np.float32)
    context_type = np.zeros((length, 16), np.int32)
    context_mask = np.zeros((length, 16), bool)
    if len(y):
        n, ca, c = backbone[:, 0], backbone[:, 1], backbone[:, 2]
        b1, b2 = n - ca, c - ca
        cb = ca + 0.58273431 * np.cross(b1, b2) - 0.56802827 * b1 - 0.54067466 * b2
        distance = np.linalg.norm(cb[:, None] - y[None], axis=-1)
        distance[:, ~y_mask] = 10000.0
        indices = np.argsort(distance, axis=-1, kind="stable")[:, : min(16, len(y))]
        used = indices.shape[1]
        context_xyz[:, :used] = y[indices]
        context_type[:, :used] = y_type[indices]
        context_mask[:, :used] = y_mask[indices]
    packer = resolve_model(model) if model is not None else PackerNetwork.from_checkpoint()
    return packer.pack(
        backbone,
        encoded,
        inp.residue_idx,
        inp.chain,
        context_xyz,
        context_type,
        context_mask,
        key,
        num_steps=num_steps,
        num_samples=num_samples,
        precision=precision,
        preserve_backbone=preserve_backbone,
        fixed_mask=fixed,
        fixed_xyz37=fixed_xyz37,
        fixed_atom37_mask=fixed_atom37_mask,
    )
