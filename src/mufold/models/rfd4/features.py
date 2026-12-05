import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from mufold.models.rfd4.config import NetworkConfig
from mufold.models.rfd4.constants import (
    C_CATH,
    C_CENTROID,
    C_CRD,
    C_CRDGRP,
    C_HOT,
    C_IDXGRP,
    C_INTCRD,
    C_RAS,
    C_SEC,
    C_SEQ,
    PROBABILITY_KEYS,
)
from mufold.models.rfd4.nn import RMSNorm, norm
from mufold.nn.embedding import Embedding
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm

type Batch = dict[str, Any]


def time_embedding(t: Array, dim: int) -> Array:
    half = dim // 2
    frequencies = jnp.exp(jnp.arange(half, dtype=jnp.float32) * (-math.log(2000) / (half - 1)))
    phase = t.astype(jnp.float32) * 2000 * frequencies
    return jnp.pad(jnp.concatenate((jnp.sin(phase), jnp.cos(phase))), (0, dim % 2))


def binned_distances(x: Array, dim: int, low: float, high: float) -> Array:
    distances = jnp.linalg.norm(x[:, None] - x[None, :], axis=-1)
    indices = jnp.searchsorted(jnp.linspace(low, high, dim - 1), distances, side="left")
    return jax.nn.one_hot(indices, dim)


def randomize_groups(batch: Batch, *, key: PRNGKeyArray) -> Batch:
    indices, groups = batch["coord_group_index"], batch["coord_group_ids"]
    if groups.shape[0]:
        permutation = jax.random.permutation(key, groups.shape[0])
        labels = jnp.where(indices >= 0, permutation[jnp.maximum(indices, 0)], -1)
    else:
        labels = jnp.full(indices.shape, -1)
    return {**batch, "coord_group_seq": labels.astype(jnp.float32)}


def proper_rotation(covariance: Array) -> Array:
    u, _, vh = jnp.linalg.svd(covariance.astype(jnp.float32), full_matrices=False)
    sign = jnp.linalg.det(u @ vh)
    correction = jnp.broadcast_to(jnp.ones(3), (*sign.shape, 3)).at[..., -1].set(jnp.sign(sign))
    return (u * correction[..., None, :]) @ vh


def align_chirality(batch: Batch, cfg: NetworkConfig) -> Array:
    vectors = batch["chirality"]
    if not (cfg.noise_align_chirality or cfg.noise_align_chirality_translate):
        return vectors
    n, dim = vectors.shape
    blocks = dim // 3
    packed = vectors.reshape(n, blocks, 3)
    frames, owners = batch["chiral_frame_atoms"], batch["chiral_slot_owner"]
    valid = (frames[..., 0] >= 0) & batch["padding_mask"][:, None]
    neighbors = jnp.maximum(frames[..., 2:], 0)
    present = frames[..., 2:] >= 0
    supplied = packed[neighbors, jnp.arange(blocks)[None, :, None]] * present[..., None]
    origin = batch["x_t"]["bb_ca"][jnp.maximum(frames[..., :2], 0)].mean(axis=-2)
    noisy = batch["x_t"]["bb_ca"][neighbors] - origin[..., None, :]
    noisy = noisy / jnp.maximum(jnp.linalg.norm(noisy, axis=-1, keepdims=True), 1e-8) * present[..., None]
    covariance = jnp.einsum("nskd,nske->nsde", supplied, noisy)
    covariance = jnp.where(valid[..., None, None], covariance, jnp.eye(3))
    rotation = proper_rotation(covariance).reshape(n * blocks, 3, 3)
    rotation = jnp.where(valid.reshape(-1, 1, 1), rotation, jnp.eye(3))
    safe_owners = jnp.clip(owners, 0, n * blocks - 1)
    aligned = jnp.einsum("nsd,nsde->nse", packed, rotation[safe_owners]) if cfg.noise_align_chirality else packed
    if cfg.noise_align_chirality_translate:
        translation = jnp.where(valid[..., None], origin, 0).reshape(n * blocks, 3)
        aligned = aligned + translation[safe_owners]
    aligned = jnp.where((owners >= 0)[..., None], aligned, packed)
    return aligned.reshape(n, dim) * batch["padding_mask"][:, None]


class Feature(eqx.Module):
    name: str = eqx.field(static=True)
    dim: int = eqx.field(static=True)
    cfg: NetworkConfig = eqx.field(static=True)
    embedding: Embedding | None
    ss_embedding: Embedding | None
    embedding_C: Embedding | None  # noqa: N815 -- checkpoint names
    embedding_A: Embedding | None  # noqa: N815
    embedding_T: Embedding | None  # noqa: N815
    element_embedding: Embedding | None
    charge_embedding: Embedding | None

    def __init__(self, name: str, cfg: NetworkConfig, *, key: PRNGKeyArray) -> None:
        self.name, self.cfg = name, cfg
        self.embedding = self.ss_embedding = self.embedding_C = self.embedding_A = self.embedding_T = None
        self.element_embedding = self.charge_embedding = None
        dims = {
            "xt_bb_ca": 3,
            "ca_coors_nm": 3,
            "xt_local_latents": cfg.latent_dim,
            "z_latent_seq": cfg.latent_dim,
            "token_type": cfg.token_type_emb_dim,
            "cond_residue_type": cfg.n_residue_types,
            "sequence_probabilities": len(PROBABILITY_KEYS) * 2,
            "cond_a37coors_nm": 148,
            "cond_a37coors_internal_nm": 148,
            "x1_a37coors_nm": 148,
            "x1_a37coors_nm_rel": 148,
            "rasa_binned": 37,
            "secondary_structure": 16,
            "hbond_modernized": 74,
            "pistack": 37,
            "pication": 74,
            "saltbridge": 37,
            "hydrophobic": 37,
            "metal_coord": 37,
            "na_ss_state": 2,
            "hotspot": 37,
            "atom_charge": cfg.charge_emb_dim,
            "atomic_element": cfg.element_emb_dim,
            "coord_group_seq": 37,
            "chirality": 18,
            "chain_centroid_xyz": 3,
            "cath_code": cfg.cath_emb_dim * 3,
            "time_emb_bb_ca": cfg.t_emb_dim,
            "time_emb_local_latents": cfg.t_emb_dim,
            "recycle_remaining": cfg.recycle_conditioning_dim,
            "xt_bb_ca_pair_dists": cfg.xt_pair_dist_dim,
            "ca_coors_nm_pair_dists": 30,
            "bond_mask": 1,
            "bond_order": 5,
            "is_aromatic": 1,
            "index_group_pair": 1,
            "molecule_idx_pair": 1,
            "molecule_entity_pair": 1,
            "token_bond_path_length": cfg.seq_sep_dim,
            "canonical_polymer_ordering": 1,
            "na_ss_pair": 2,
            "chain_idx_seq": 1,
            "incident_bond_type_counts": 370,
            "atom37_element_charge_embedding": 37 * (8 + cfg.charge_emb_dim),
            "x1_bb_pair_dists_nm": 84,
        }
        if name not in dims:
            raise ValueError(f"Unsupported RFD4 feature: {name}")
        self.dim = dims[name]
        sizes = {"token_type": 7, "cond_residue_type": cfg.n_residue_types, "atom_charge": 11, "atomic_element": 128}
        if name in sizes:
            self.embedding = Embedding(sizes[name], self.dim, key=key)
            if name == "cond_residue_type":
                self.embedding = eqx.tree_at(lambda x: x.weight, self.embedding, jnp.eye(self.dim))
        if name == "secondary_structure":
            self.ss_embedding = Embedding(4, self.dim, key=key)
        if name == "cath_code":
            a, b, c = jax.random.split(key, 3)
            self.embedding_C = Embedding(6, cfg.cath_emb_dim, key=a)
            self.embedding_A = Embedding(44, cfg.cath_emb_dim, key=b)
            self.embedding_T = Embedding(1473, cfg.cath_emb_dim, key=c)
        if name == "atom37_element_charge_embedding":
            a, b = jax.random.split(key)
            self.element_embedding = Embedding(119, 8, key=a)
            self.charge_embedding = Embedding(11, cfg.charge_emb_dim, key=b)

    def __call__(self, b: Batch) -> Array:
        n = b["padding_mask"].shape[0]
        match self.name:
            case "xt_bb_ca":
                return b["x_t"]["bb_ca"]
            case "xt_local_latents":
                return b["x_t"]["local_latents"]
            case "ca_coors_nm":
                return b["ca_coors_nm"] if "ca_coors_nm" in b else b["coords_nm"][:, 1]
            case "z_latent_seq":
                return b["z_latent"]
            case "time_emb_bb_ca" | "time_emb_local_latents":
                return time_embedding(b["t"][self.name.removeprefix("time_emb_")], self.dim)
            case "recycle_remaining":
                return jax.nn.one_hot(jnp.minimum(b.get("recycle_remaining", -1), self.dim - 1), self.dim)
            case "token_type":
                assert self.embedding is not None
                return self.embedding(b["token_type"])
            case "cond_residue_type":
                assert self.embedding is not None
                rtype = b[C_SEQ]
                return self.embedding(jnp.where(rtype != 0, rtype, 0)) * (rtype != 0)[:, None]
            case "sequence_probabilities":
                probs = jnp.stack([b[k] for k in PROBABILITY_KEYS], axis=-1)
                present = ~jnp.isnan(probs)
                return jnp.concatenate((jnp.where(present, probs, 0), present.astype(jnp.float32)), axis=-1)
            case "cond_a37coors_nm" | "cond_a37coors_internal_nm" | "x1_a37coors_nm" | "x1_a37coors_nm_rel":
                return self._coordinates(b)
            case "cath_code":
                assert self.embedding_C is not None
                assert self.embedding_A is not None
                assert self.embedding_T is not None
                code = b[C_CATH] + 1
                return jnp.concatenate(
                    (self.embedding_C(code[:, 0]), self.embedding_A(code[:, 1]), self.embedding_T(code[:, 2])), -1
                )
            case "secondary_structure":
                assert self.ss_embedding is not None
                return self.ss_embedding(b[C_SEC]) if C_SEC in b else jnp.zeros((n, self.dim))
            case "rasa_binned":
                return jnp.where(b["atom37_mask"], b[C_RAS], 0).astype(jnp.float32)
            case "hotspot":
                return (b[C_HOT] * b["atom37_mask"]).astype(jnp.float32)
            case "hbond_modernized" | "pication":
                name = "hbond" if self.name == "hbond_modernized" else "pication"
                values = b[f"condition_{name}_1_atom"]
                return jnp.concatenate(((values == 1) | (values == 3), (values == 2) | (values == 3)), -1) * jnp.tile(
                    b["atom37_mask"], (1, 2)
                )
            case "pistack" | "saltbridge" | "hydrophobic" | "metal_coord":
                name = "metal-coord" if self.name == "metal_coord" else self.name
                return (b[f"condition_{name}_1_atom"] != 0) * b["atom37_mask"]
            case "atom_charge" | "atomic_element":
                assert self.embedding is not None
                value = b["charge"][:, 1] + 4 if self.name == "atom_charge" else b["element"][:, 1]
                return (
                    self.embedding(jnp.clip(value, 0, self.embedding.num_embeddings - 1))
                    * (b["token_type"] == 3)[:, None]
                )
            case "coord_group_seq":
                return b["coord_group_seq"]
            case "chirality":
                return align_chirality(b, self.cfg)
            case "chain_centroid_xyz":
                return jnp.where(jnp.isfinite(b[C_CENTROID]).all(-1, keepdims=True), b[C_CENTROID] / 10, 0)
            case "na_ss_state":
                return jnp.stack((b["na_ss_state"], b["na_ss_state_mask"]), -1)
            case "xt_bb_ca_pair_dists":
                return binned_distances(
                    b["x_t"]["bb_ca"], self.dim, self.cfg.xt_pair_dist_min, self.cfg.xt_pair_dist_max
                )
            case "ca_coors_nm_pair_dists":
                return binned_distances(b["ca_coors_nm"], 30, 0.1, 3.0)
            case "index_group_pair" | "molecule_idx_pair" | "molecule_entity_pair":
                name = {
                    "index_group_pair": C_IDXGRP,
                    "molecule_idx_pair": "molecule_iid",
                    "molecule_entity_pair": "molecule_entity_id",
                }[self.name]
                return (b[name][:, None] == b[name][None, :])[..., None]
            case "token_bond_path_length":
                return jax.nn.one_hot(jnp.minimum(b[self.name], self.dim - 1), self.dim)
            case "bond_order":
                return jax.nn.one_hot(b[self.name], self.dim)
            case "bond_mask" | "is_aromatic" | "canonical_polymer_ordering":
                return b[self.name][..., None]
            case "na_ss_pair":
                return jnp.stack((b["na_ss_pair"], b["na_ss_pair_mask"]), -1)
            case "chain_idx_seq":
                return b["chain_iid"][:, None]
            case "incident_bond_type_counts":
                return (b["incident_bond_type_counts"] * b["atom37_mask"][..., None]).reshape(n, -1)
            case "atom37_element_charge_embedding":
                assert self.element_embedding is not None
                assert self.charge_embedding is not None
                mask = b["atom37_mask"]
                element = self.element_embedding(jnp.where(mask, b["ground_truth_element"], 0))
                charge = self.charge_embedding(jnp.clip(jnp.where(mask, b["charge"], 0) + 4, 0, 10))
                return (jnp.concatenate((element, charge), -1) * mask[..., None]).reshape(n, -1)
            case "x1_bb_pair_dists_nm":
                coords, mask = b["coords_nm"], b["atom37_mask"]
                pair_mask = mask[:, 1, None] & mask[None, :, 1]
                dist = jnp.linalg.norm(coords[:, None, 1, None] - coords[None, :, :4], axis=-1)
                dist = dist.at[..., 3].multiply(mask[None, :, 3]) * pair_mask[..., None]
                one_hot = jax.nn.one_hot(jnp.searchsorted(jnp.linspace(0.1, 2, 20), dist, side="left"), 21)
                return one_hot.reshape(n, n, 84) * pair_mask[..., None]
        raise ValueError(f"Unsupported RFD4 feature: {self.name}")

    def _coordinates(self, b: Batch) -> Array:
        if self.name.startswith("x1_"):
            mask = b["atom37_mask"]
            coords = b["coords_nm"] * mask[..., None]
            if self.name.endswith("_rel"):
                coords = (coords - coords[:, 1, None]) * mask[..., None]
        elif self.name == "cond_a37coors_nm":
            mask = jnp.isfinite(b[C_CRD]).any(-1)
            coords = jnp.nan_to_num(b[C_CRD]) / 10 * mask[..., None]
        else:
            mask = b[C_CRDGRP] > 0
            coords = jnp.nan_to_num(b[C_INTCRD]) / 10 * mask[..., None]
            if self.cfg.noise_align_internal_coords or self.cfg.noise_align_internal_coords_translate:
                raise ValueError("Noise-aligned internal coordinates are not used by the supported release")
        return jnp.concatenate((coords.reshape(coords.shape[0], -1), mask.astype(jnp.float32)), -1)


class FeatureFactory(eqx.Module):
    feat_creators: list[Feature]
    linear_out: Linear | None
    ln_out: LayerNorm | RMSNorm | None
    dim: int = eqx.field(static=True)
    mode: str = eqx.field(static=True)
    compact: bool = eqx.field(static=True)

    def __init__(
        self,
        feats: tuple[str, ...],
        dim: int,
        cfg: NetworkConfig,
        *,
        mode: str = "seq",
        use_ln_out: bool = False,
        compact: bool = False,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, len(feats) + 1)
        self.feat_creators = [Feature(name, cfg, key=k) for name, k in zip(feats, keys[:-1], strict=True)]
        self.dim, self.mode, self.compact = dim, mode, compact
        self.linear_out = (
            Linear(sum(f.dim for f in self.feat_creators), dim, key=keys[-1], use_bias=False) if feats else None
        )
        self.ln_out = norm(dim, cfg) if feats and use_ln_out else None

    def __call__(self, batch: Batch) -> Array:
        mask = batch["padding_mask"]
        n = mask.shape[0]
        spatial = (n,) if self.mode == "seq" else (n, n)
        if not self.feat_creators:
            return jnp.zeros((*spatial, self.dim))
        features = [f(batch).astype(jnp.float32) for f in self.feat_creators]
        compact = self.compact and all(f.ndim == 1 for f in features)
        if not compact:
            features = [jnp.broadcast_to(f, (*spatial, f.shape[-1])) if f.ndim == 1 else f for f in features]
        valid = mask.any() if compact else mask if self.mode == "seq" else mask[:, None] & mask[None, :]
        assert self.linear_out is not None
        x = self.linear_out(jnp.concatenate(features, -1) * jnp.asarray(valid)[..., None])
        x = x if self.ln_out is None else self.ln_out(x)
        return x * jnp.asarray(valid)[..., None]
