from typing import Any

import jax
import numpy as np
import pytest

from mufold.models.alphafold2.config import Config, model_config
from mufold.models.alphafold2.model.sampling import (
    _padding_consistent_uniform,
    create_extra_msa_feature,
    create_msa_feat,
    embedding_features,
    gumbel_argsort_sample_idx,
    gumbel_max_sample,
    gumbel_noise,
    iteration_key,
    make_masked_msa,
    make_msa_profile,
    model_key,
    nearest_neighbor_clusters,
    recycling_keys,
    sample_msa,
)
from mufold.models.alphafold2.tests.parity import compare, load_fixture

ROUNDING = {"atol": 1e-7, "rtol": 5e-7}


def _load(name: str) -> tuple[dict[str, jax.Array], dict[str, np.ndarray], dict[str, Any]]:
    f = load_fixture("functions", f"multimer_sampling_{name}")
    return f.jnp_inputs, f.outputs, f.meta


def test_gumbel(on_cpu):
    inputs, outputs, meta = _load("gumbel")
    keys, rng = [], jax.random.PRNGKey(meta["rng_seed"])
    for _ in range(3):
        rng, sub = jax.random.split(rng)
        keys.append(sub)
    actual = {
        "gumbel_noise": gumbel_noise(keys[0], (5, 9)),
        "gumbel_max_sample": gumbel_max_sample(keys[1], inputs["logits_2d"]),
        "gumbel_argsort_sample_idx": gumbel_argsort_sample_idx(keys[2], inputs["logits_1d"]),
    }
    compare(actual, {k: outputs[k] for k in actual}, **ROUNDING)


@pytest.mark.parametrize("name", ["sample_msa", "sample_msa_no_bias"])
def test_sample_msa(name: str):
    inputs, outputs, meta = _load(name)
    key = model_key(jax.random.PRNGKey(meta["rng_seed"]))
    compare(sample_msa(key, inputs, meta["max_seq"]), outputs, atol=0, rtol=0)


def test_make_masked_msa():
    inputs, outputs, meta = _load("make_masked_msa")
    key = model_key(jax.random.PRNGKey(meta["rng_seed"]))
    compare(make_masked_msa(inputs, key, Config(meta["masked_msa"])), outputs, atol=0, rtol=0)


def test_featurize(on_cpu):
    batch, outputs, meta = _load("featurize")
    profile = make_msa_profile({"msa": batch.pop("full_msa"), "msa_mask": batch.pop("full_msa_mask")})
    batch["cluster_profile"], batch["cluster_deletion_mean"] = nearest_neighbor_clusters(batch)
    extra_feat, extra_mask = create_extra_msa_feature(batch, meta["num_extra_msa"])
    actual = {
        "msa_profile": profile,
        "cluster_profile": batch["cluster_profile"],
        "cluster_deletion_mean": batch["cluster_deletion_mean"],
        "msa_feat": create_msa_feat(batch),
        "extra_msa_feat": extra_feat,
        "extra_msa_mask": extra_mask,
    }
    compare(actual, {k: outputs[k] for k in actual}, **ROUNDING)


def _embedding_config(meta: dict[str, Any], preset: str) -> Config:
    cfg = model_config(preset).model.embeddings_and_evoformer
    return cfg.replace({k: meta["config"][k] for k in ("num_msa", "num_extra_msa")})


@pytest.mark.parametrize("make_key", [jax.random.PRNGKey, jax.random.key])
@pytest.mark.parametrize("jit", [False, True])
def test_embedding_features(make_key, jit: bool, on_cpu):
    inputs, outputs, meta = _load("embedding_features")
    fn = jax.jit(embedding_features, static_argnums=2) if jit else embedding_features
    batch, features, key = fn(
        inputs, model_key(make_key(meta["rng_seed"])), _embedding_config(meta, "model_1_multimer_v3")
    )
    if jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key):
        key = jax.random.key_data(key)
    compare({"batch": batch, "features": features, "key": key}, outputs, **ROUNDING)


@pytest.mark.parametrize("name", ["model", "model_all_recycles"])
def test_model_key_derivation(name: str, on_cpu):
    inputs, outputs, meta = _load(name)
    keys = recycling_keys(model_key(jax.random.PRNGKey(meta["rng_seed"])), int(outputs["num_recycles"]))
    assert len(keys) == len(outputs["sample_keys"])
    for i, key in enumerate(keys):
        _, sample_key, mask_key = jax.random.split(iteration_key(key), 3)
        np.testing.assert_array_equal(sample_key, outputs["sample_keys"][i], f"pass {i}")
        np.testing.assert_array_equal(mask_key, outputs["mask_keys"][i], f"pass {i}")
    fn = jax.jit(embedding_features, static_argnums=2)
    _, features, _ = fn(inputs, iteration_key(keys[-1]), _embedding_config(meta, meta["preset"]))
    actual = {f"final_{k}": features[k] for k in ("msa_feat", "extra_msa_feat")}
    compare(actual, {k: outputs[k] for k in actual}, **ROUNDING)


def test_padding_consistent_draws():
    key = jax.random.PRNGKey(3)
    small, padded = (
        _padding_consistent_uniform(key, (4, 6)),
        _padding_consistent_uniform(key, (9, 11)),
    )
    np.testing.assert_array_equal(small, padded[:4, :6])
    small, padded = gumbel_noise(key, (4, 6)), gumbel_noise(key, (9, 11))
    np.testing.assert_allclose(small, padded[:4, :6], rtol=1e-6, atol=3e-7)
