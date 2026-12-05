import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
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

FIXTURES = Path(__file__).parent / "fixtures" / "functions"
PREFIX = "multimer_sampling_"


def load(name: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    path = FIXTURES / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"{path.name} not captured")
    with np.load(path) as data:
        inputs = {k[6:]: data[k] for k in data.files if k.startswith("input:")}
        outputs = {k[7:]: data[k] for k in data.files if k.startswith("output:")}
        meta = json.loads(str(data["meta"]))
    return inputs, outputs, meta


def haiku_keys(rng: jax.Array, n: int) -> list[jax.Array]:
    keys = []
    for _ in range(n):
        rng, sub = jax.random.split(rng)
        keys.append(sub)
    return keys


def device(arrays: dict[str, np.ndarray]) -> dict[str, jax.Array]:
    return {k: jnp.asarray(v) for k, v in arrays.items()}


def assert_equal(actual: Any, expected: np.ndarray, what: str = "") -> None:
    actual = np.asarray(actual)
    assert actual.shape == expected.shape, f"{what}: shape {actual.shape} != {expected.shape}"
    assert actual.dtype == expected.dtype, f"{what}: dtype {actual.dtype} != {expected.dtype}"
    np.testing.assert_array_equal(actual, expected, err_msg=what)


def assert_msa_feat_across_modes(actual: Any, expected: np.ndarray, what: str = "") -> None:
    actual = np.asarray(actual)
    assert actual.shape == expected.shape, what
    assert actual.dtype == expected.dtype, what
    np.testing.assert_array_equal(np.delete(actual, 48, -1), np.delete(expected, 48, -1), what)
    np.testing.assert_array_max_ulp(actual[..., 48], expected[..., 48], maxulp=2)


def key_bits(key: jax.Array) -> np.ndarray:
    if jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key):
        key = jax.random.key_data(key)
    return np.asarray(key)


def test_gumbel(on_cpu):
    inputs, outputs, meta = load("multimer_sampling_gumbel")
    k1, k2, k3 = haiku_keys(jax.random.PRNGKey(meta["rng_seed"]), 3)
    assert_equal(gumbel_noise(k1, (5, 9)), outputs["gumbel_noise"], "gumbel_noise")
    assert_equal(
        gumbel_max_sample(k2, jnp.asarray(inputs["logits_2d"])),
        outputs["gumbel_max_sample"],
        "gumbel_max_sample",
    )
    # Preserve tie order when sorting logits.
    assert_equal(
        gumbel_argsort_sample_idx(k3, jnp.asarray(inputs["logits_1d"])),
        outputs["gumbel_argsort_sample_idx"],
        "gumbel_argsort_sample_idx",
    )


@pytest.mark.parametrize("name", ["sample_msa", "sample_msa_no_bias"])
def test_sample_msa(name: str):
    inputs, outputs, meta = load(PREFIX + name)
    key = model_key(jax.random.PRNGKey(meta["rng_seed"]))
    out = sample_msa(key, device(inputs), meta["max_seq"])
    assert set(out) == set(outputs)
    for k, v in outputs.items():
        assert_equal(out[k], v, k)


def test_make_masked_msa():
    inputs, outputs, meta = load("multimer_sampling_make_masked_msa")
    key = model_key(jax.random.PRNGKey(meta["rng_seed"]))
    out = make_masked_msa(device(inputs), key, Config(meta["masked_msa"]))
    assert set(out) == set(outputs)
    # Cast the corrupted MSA to float32.
    for k, v in outputs.items():
        assert_equal(out[k], v, k)
    assert int((outputs["msa"] != outputs["true_msa"]).sum()) > 10


def test_featurize(on_cpu):
    inputs, outputs, meta = load("multimer_sampling_featurize")
    batch = device(inputs)
    profile = make_msa_profile({"msa": batch.pop("full_msa"), "msa_mask": batch.pop("full_msa_mask")})
    assert_equal(profile, outputs["msa_profile"], "msa_profile")
    batch["cluster_profile"], batch["cluster_deletion_mean"] = nearest_neighbor_clusters(batch)
    assert_equal(batch["cluster_profile"], outputs["cluster_profile"], "cluster_profile")
    assert_equal(batch["cluster_deletion_mean"], outputs["cluster_deletion_mean"], "cluster_deletion_mean")
    assert_equal(create_msa_feat(batch), outputs["msa_feat"], "msa_feat")
    feat, mask = create_extra_msa_feature(batch, meta["num_extra_msa"])
    assert_equal(feat, outputs["extra_msa_feat"], "extra_msa_feat")
    assert_equal(mask, outputs["extra_msa_mask"], "extra_msa_mask")


def _embedding_config(small: dict[str, Any]) -> Config:
    cfg = model_config("model_1_multimer_v3").model.embeddings_and_evoformer
    assert cfg.masked_msa.to_dict() == small["masked_msa"]
    return cfg.replace({"num_msa": small["num_msa"], "num_extra_msa": small["num_extra_msa"]})


def _check_embedding(out: tuple, outputs: dict[str, np.ndarray], *, jitted: bool = False) -> None:
    batch, features, key = out
    for k, v in outputs.items():
        group, _, name = k.partition("/")
        if group == "batch":
            assert_equal(batch[name], v, k)
        elif group == "features" and name == "msa_feat" and jitted:
            assert_msa_feat_across_modes(features[name], v, k)
        elif group == "features":
            assert_equal(features[name], v, k)
    np.testing.assert_array_equal(key_bits(key), outputs["key"])
    assert {k.partition("/")[2] for k in outputs if k.startswith("batch/")} == set(batch)
    assert {k.partition("/")[2] for k in outputs if k.startswith("features/")} == set(features)


def test_embedding_features(on_cpu):
    inputs, outputs, meta = load("multimer_sampling_embedding_features")
    cfg = _embedding_config(meta["config"])
    key = model_key(jax.random.PRNGKey(meta["rng_seed"]))
    _check_embedding(embedding_features(device(inputs), key, cfg), outputs)


def test_embedding_features_typed_keys(on_cpu):
    inputs, outputs, meta = load("multimer_sampling_embedding_features")
    cfg = _embedding_config(meta["config"])
    key = model_key(jax.random.key(meta["rng_seed"]))
    _check_embedding(embedding_features(device(inputs), key, cfg), outputs)


def test_embedding_features_jit(on_cpu):
    inputs, outputs, meta = load("multimer_sampling_embedding_features")
    cfg = _embedding_config(meta["config"])
    key = model_key(jax.random.PRNGKey(meta["rng_seed"]))
    fn = jax.jit(embedding_features, static_argnums=2)
    _check_embedding(fn(device(inputs), key, cfg), outputs, jitted=True)


@pytest.mark.parametrize("name", ["model", "model_all_recycles"])
def test_model_key_derivation(name: str, on_cpu):
    inputs, outputs, meta = load(PREFIX + name)
    num_recycles = int(outputs["num_recycles"])
    if meta["config"].get("recycle_early_stop_tolerance", 0.5) < 0:
        assert num_recycles == meta["config"]["num_recycle"]
    else:
        assert num_recycles < meta["config"]["num_recycle"]
    keys = recycling_keys(model_key(jax.random.PRNGKey(meta["rng_seed"])), num_recycles)
    assert len(keys) == len(outputs["sample_keys"]) == num_recycles + 1
    assert len({k.tobytes() for k in outputs["sample_keys"]}) == len(keys)
    for i, key in enumerate(keys):
        _, sample_key, mask_key = jax.random.split(iteration_key(key), 3)
        np.testing.assert_array_equal(sample_key, outputs["sample_keys"][i], f"pass {i}")
        np.testing.assert_array_equal(mask_key, outputs["mask_keys"][i], f"pass {i}")
    cfg = model_config(meta["preset"]).model.embeddings_and_evoformer.replace(
        {k: meta["config"][k] for k in ("num_msa", "num_extra_msa")}
    )
    fn = jax.jit(embedding_features, static_argnums=2)
    _, features, _ = fn(device(inputs), iteration_key(keys[-1]), cfg)
    assert_equal(features["msa_feat"], outputs["final_msa_feat"], "msa_feat")
    assert_equal(features["extra_msa_feat"], outputs["final_extra_msa_feat"], "extra_msa_feat")
    _, features, _ = embedding_features(device(inputs), iteration_key(keys[-1]), cfg)
    assert_msa_feat_across_modes(features["msa_feat"], outputs["final_msa_feat"], "msa_feat")


def test_padding_consistent_draws():
    key = jax.random.PRNGKey(3)
    small, padded = (
        _padding_consistent_uniform(key, (4, 6)),
        _padding_consistent_uniform(key, (9, 11)),
    )
    np.testing.assert_array_equal(small, padded[:4, :6])
    small, padded = gumbel_noise(key, (4, 6)), gumbel_noise(key, (9, 11))
    np.testing.assert_allclose(small, padded[:4, :6], rtol=1e-6, atol=3e-7)
