import functools
from collections.abc import Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray

__all__ = [
    "create_extra_msa_feature",
    "create_msa_feat",
    "embedding_features",
    "gumbel_argsort_sample_idx",
    "gumbel_max_sample",
    "gumbel_noise",
    "iteration_key",
    "make_masked_msa",
    "make_msa_profile",
    "model_key",
    "nearest_neighbor_clusters",
    "recycling_keys",
    "sample_msa",
]

type Batch = dict[str, Array]




def model_key(rng: PRNGKeyArray) -> PRNGKeyArray:
    """The key `hk.next_rng_key()` returns on its first call in `apply(params, rng, ...)`."""
    return jax.random.split(rng, 2)[1]


def recycling_keys(key: PRNGKeyArray, num_recycles: int) -> list[PRNGKeyArray]:
    keys = []
    for _ in range(num_recycles):
        key, sub = jax.random.split(key)
        keys.append(sub)
    return [*keys, key]


def iteration_key(key: PRNGKeyArray) -> PRNGKeyArray:
    return jax.random.split(key)[1]


# --------------------------------------------------------------------------
# Sampling primitives
# --------------------------------------------------------------------------


def _grid_keys(key: PRNGKeyArray, shape: Sequence[int]) -> PRNGKeyArray:
    """One key per element, ``fold_in`` along each axis in turn (``padding_consistent_rng``)."""
    if not shape:
        return key
    new_keys = jax.vmap(functools.partial(jax.random.fold_in, key))(jnp.arange(shape[0]))
    return jax.vmap(functools.partial(_grid_keys, shape=shape[1:]))(new_keys)


def _padding_consistent_uniform(key: PRNGKeyArray, shape: Sequence[int], **kwargs: Any) -> Float[Array, "..."]:
    keys = _grid_keys(key, tuple(shape))
    typed = jax.dtypes.issubdtype(keys.dtype, jax.dtypes.prng_key)
    return jnp.vectorize(
        functools.partial(jax.random.uniform, shape=(), **kwargs),
        signature="()->()" if typed else "(2)->()",
    )(keys)


def gumbel_noise(key: PRNGKeyArray, shape: Sequence[int]) -> Float[Array, "..."]:
    """Gumbel(0, 1) noise, from padding-consistent uniforms."""
    epsilon = 1e-6
    uniform_noise = _padding_consistent_uniform(key, shape, dtype=jnp.float32, minval=0.0, maxval=1.0)
    return -jnp.log(-jnp.log(uniform_noise + epsilon) + epsilon)


def gumbel_max_sample(key: PRNGKeyArray, logits: Float[Array, "... k"]) -> Float[Array, "... k"]:
    z = gumbel_noise(key, logits.shape)
    return jax.nn.one_hot(jnp.argmax(logits + z, axis=-1), logits.shape[-1], dtype=logits.dtype)


def gumbel_argsort_sample_idx(key: PRNGKeyArray, logits: Float[Array, " k"]) -> Int[Array, " k"]:
    """A random permutation, drawn without replacement with weights `exp(logits)`."""
    z = gumbel_noise(key, logits.shape)
    axis = len(logits.shape) - 1
    iota = jax.lax.broadcasted_iota(jnp.int32, logits.shape, axis)
    _, perm = jax.lax.sort_key_val(logits + z, iota, dimension=-1, is_stable=False)
    return perm[::-1]


# --------------------------------------------------------------------------
# MSA features
# --------------------------------------------------------------------------


def make_msa_profile(batch: Mapping[str, Array]) -> Float[Array, "r 22"]:
    mask = batch["msa_mask"][:, :, None]
    value = jax.nn.one_hot(batch["msa"], 22)
    # utils.mask_mean over axis 0; the mask's channel axis is size 1 but not reduced.
    return jnp.sum(mask * value, axis=0) / (jnp.sum(mask, axis=0) + 1e-10)


def sample_msa(key: PRNGKeyArray, batch: Mapping[str, Array], max_seq: int) -> Batch:
    batch = dict(batch)
    logits = (jnp.clip(jnp.sum(batch["msa_mask"], axis=-1), 0.0, 1.0) - 1.0) * 1e6
    if "cluster_bias_mask" not in batch:
        cluster_bias_mask = jnp.pad(jnp.zeros(batch["msa"].shape[0] - 1), (1, 0), constant_values=1.0)
    else:
        cluster_bias_mask = batch["cluster_bias_mask"]
    logits += cluster_bias_mask * 1e6
    index_order = gumbel_argsort_sample_idx(key, logits)
    sel_idx = index_order[:max_seq]
    extra_idx = index_order[max_seq:]
    for k in ["msa", "deletion_matrix", "msa_mask", "bert_mask"]:
        if k in batch:
            batch["extra_" + k] = batch[k][extra_idx]
            batch[k] = batch[k][sel_idx]
    return batch


def make_masked_msa(batch: Mapping[str, Array], key: PRNGKeyArray, config: Any, epsilon: float = 1e-6) -> Batch:
    batch = dict(batch)
    random_aa = jnp.array([0.05] * 20 + [0.0, 0.0], dtype=jnp.float32)
    categorical_probs = (
        config.uniform_prob * random_aa
        + config.profile_prob * batch["msa_profile"]
        + config.same_prob * jax.nn.one_hot(batch["msa"], 22)
    )
    # All remaining probability goes on [MASK], a new last class.
    pad_shapes = [[0, 0] for _ in range(len(categorical_probs.shape))]
    pad_shapes[-1][1] = 1
    mask_prob = 1.0 - config.profile_prob - config.same_prob - config.uniform_prob
    assert mask_prob >= 0.0
    categorical_probs = jnp.pad(categorical_probs, pad_shapes, constant_values=mask_prob)

    sh = batch["msa"].shape
    _, mask_subkey, gumbel_subkey = jax.random.split(key, 3)
    mask_position = _padding_consistent_uniform(mask_subkey, sh) < config.replace_fraction
    mask_position = mask_position * batch["msa_mask"]

    logits = jnp.log(categorical_probs + epsilon)
    bert_msa = gumbel_max_sample(gumbel_subkey, logits)
    bert_msa = jnp.where(mask_position, jnp.argmax(bert_msa, axis=-1), batch["msa"])
    bert_msa = bert_msa * batch["msa_mask"]

    if "bert_mask" in batch:
        batch["bert_mask"] = batch["bert_mask"] * mask_position.astype(jnp.float32)
    else:
        batch["bert_mask"] = mask_position.astype(jnp.float32)
    batch["true_msa"] = batch["msa"]
    batch["msa"] = bert_msa
    return batch


def _msa_one_hot(msa: Array) -> Float[Array, "... 23"]:
    """One-hot over 23 classes (20 amino acids, X, gap, [MASK])."""
    return jax.nn.one_hot(msa.astype(jnp.int32), 23)


def _nearest_neighbor_clusters_with_count(
    batch: Mapping[str, Array], gap_agreement_weight: float = 0.0
) -> tuple[Float[Array, "s r 23"], Float[Array, "s r"], Float[Array, " s"]]:
    weights = jnp.array([1.0] * 21 + [gap_agreement_weight] + [0.0], dtype=jnp.float32)

    msa_mask = batch["msa_mask"]
    msa_one_hot = _msa_one_hot(batch["msa"])
    extra_mask = batch["extra_msa_mask"]
    extra_one_hot = _msa_one_hot(batch["extra_msa"])

    msa_one_hot_masked = msa_mask[:, :, None] * msa_one_hot
    extra_one_hot_masked = extra_mask[:, :, None] * extra_one_hot

    agreement = jnp.einsum("mrc, nrc->nm", extra_one_hot_masked, weights * msa_one_hot_masked)
    cluster_assignment = jax.nn.softmax(1e3 * agreement, axis=0)
    cluster_assignment *= jnp.einsum("mr, nr->mn", msa_mask, extra_mask)

    cluster_count = jnp.sum(cluster_assignment, axis=-1)
    cluster_count += 1.0  # We always include the sequence itself.

    msa_sum = jnp.einsum("nm, mrc->nrc", cluster_assignment, extra_one_hot_masked)
    msa_sum += msa_one_hot_masked
    cluster_profile = msa_sum / cluster_count[:, None, None]

    del_sum = jnp.einsum("nm, mc->nc", cluster_assignment, extra_mask * batch["extra_deletion_matrix"])
    del_sum += batch["deletion_matrix"]  # Original sequence.
    cluster_deletion_mean = del_sum / cluster_count[:, None]
    return cluster_profile, cluster_deletion_mean, cluster_count


def nearest_neighbor_clusters(
    batch: Mapping[str, Array], gap_agreement_weight: float = 0.0
) -> tuple[Float[Array, "s r 23"], Float[Array, "s r"]]:
    cluster_profile, cluster_deletion_mean, _ = _nearest_neighbor_clusters_with_count(
        batch, gap_agreement_weight=gap_agreement_weight
    )
    return cluster_profile, cluster_deletion_mean


def create_msa_feat(batch: Mapping[str, Array]) -> Float[Array, "s r 49"]:
    msa_1hot = _msa_one_hot(batch["msa"])
    deletion_matrix = batch["deletion_matrix"]
    has_deletion = jnp.clip(deletion_matrix, 0.0, 1.0)[..., None]
    deletion_value = (jnp.arctan(deletion_matrix / 3.0) * (2.0 / jnp.pi))[..., None]
    deletion_mean_value = (jnp.arctan(batch["cluster_deletion_mean"] / 3.0) * (2.0 / jnp.pi))[..., None]
    msa_feat = [
        msa_1hot,
        has_deletion,
        deletion_value,
        batch["cluster_profile"],
        deletion_mean_value,
    ]
    return jnp.concatenate(msa_feat, axis=-1)


def create_extra_msa_feature(
    batch: Mapping[str, Array], num_extra_msa: int
) -> tuple[Float[Array, "e r 25"], Float[Array, "e r"]]:
    """The first `num_extra_msa` extra rows' features (one-hot, has/value of deletion) and mask."""
    extra_msa = batch["extra_msa"][:num_extra_msa]
    deletion_matrix = batch["extra_deletion_matrix"][:num_extra_msa]
    msa_1hot = jax.nn.one_hot(extra_msa, 23)
    has_deletion = jnp.clip(deletion_matrix, 0.0, 1.0)[..., None]
    deletion_value = (jnp.arctan(deletion_matrix / 3.0) * (2.0 / jnp.pi))[..., None]
    extra_msa_mask = batch["extra_msa_mask"][:num_extra_msa]
    return jnp.concatenate([msa_1hot, has_deletion, deletion_value], axis=-1), extra_msa_mask


def embedding_features(
    batch: Mapping[str, Array], key: PRNGKeyArray, config: Any
) -> tuple[Batch, dict[str, Array], PRNGKeyArray]:
    batch = dict(batch)
    batch["msa_profile"] = make_msa_profile(batch)
    target_feat = jax.nn.one_hot(batch["aatype"], 21)
    key, sample_key, mask_key = jax.random.split(key, 3)
    batch = sample_msa(sample_key, batch, config.num_msa)
    batch = make_masked_msa(batch, mask_key, config.masked_msa)
    batch["cluster_profile"], batch["cluster_deletion_mean"], cluster_count = _nearest_neighbor_clusters_with_count(
        batch
    )
    if "soft_mask" in batch:
        batch["cluster_count"] = cluster_count
    msa_feat = create_msa_feat(batch)
    extra_msa_feat, extra_msa_mask = create_extra_msa_feature(batch, config.num_extra_msa)
    features = {
        "target_feat": target_feat,
        "msa_feat": msa_feat,
        "extra_msa_feat": extra_msa_feat,
        "extra_msa_mask": extra_msa_mask,
    }
    return batch, features, key
