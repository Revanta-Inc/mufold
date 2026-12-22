import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors.numpy import save_file
from tensorferry import Blob, MemoryStore

from mufold.convert.load import CheckpointMismatchError, to_numpy, tree_keys
from mufold.models.esmc import (
    EsmcConfig,
    EsmcForMaskedLM,
    EsmcModel,
    EsmcSaeConfig,
    load_model,
    load_sae,
)
from mufold.tests._fixtures import weights

from .test_parity import CONFIG, close, fixture, load, masked_lm, sae_layer

pytestmark = pytest.mark.usefixtures("fp32_reference")


def write_checkpoint(directory, tensors, shards=1):
    CONFIG.save_pretrained(directory)
    if shards == 1:
        save_file(tensors, str(directory / "model.safetensors"))
        return
    weight_map = {name: f"model-{i % shards}.safetensors" for i, name in enumerate(tensors)}
    for shard in set(weight_map.values()):
        save_file({k: v for k, v in tensors.items() if weight_map[k] == shard}, str(directory / shard))
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def native_weights():
    return weights(fixture("masked_lm"))


@pytest.mark.parametrize(("layout", "shards"), [("native", 1), ("published", 1), ("published", 2)])
def test_local_checkpoint_and_bare_encoder(tmp_path, layout, shards):
    if layout == "native":
        extra_state = {"esmc.transformer.blocks.0.attn.out_proj._extra_state": np.zeros(0, np.uint8)}
        write_checkpoint(tmp_path, native_weights() | extra_state)
    else:
        write_checkpoint(tmp_path, fixture("published", area="loading"), shards)
    model = load_model(tmp_path, EsmcForMaskedLM, dtype=jnp.float32).result()
    encoder = load_model(tmp_path, EsmcModel, dtype=jnp.float32).result()
    data = fixture("masked_lm")
    ids = jnp.asarray(data["in.input_ids"])
    close(eqx.filter_jit(model)(ids).logits, data["out.logits"])
    close(encoder(ids).last_hidden_state, data["out.last_hidden_state"])
    assert {k for k, _ in tree_keys(model)} == native_weights().keys()


@pytest.mark.parametrize("stacked", [False, True])
def test_remote_sharded_encoder_and_cache(tmp_path, monkeypatch, stacked):
    import mufold.models.esmc.loading as loading

    write_checkpoint(tmp_path, fixture("published", area="loading"), shards=2)
    files = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    class RemoteStore(MemoryStore):
        url = "s3://esmc-test"
        reads = 0

        def fetch(self, name, start, stop):
            self.reads += 1
            return super().fetch(name, start, stop)

    store = RemoteStore(files)
    base = "s3://esmc-test/"
    monkeypatch.setattr(loading, "resolve", lambda source: Blob(store, str(source).removeprefix(base)))
    monkeypatch.setattr(loading, "exists", lambda source: str(source).removeprefix(base) in files)
    cache = tmp_path / "cache"
    ids = jnp.asarray(fixture("masked_lm")["in.input_ids"])
    expected = fixture("masked_lm")["out.last_hidden_state"]
    reads = []
    for _ in range(2):
        encoder = load_model(base, EsmcModel, dtype=jnp.float32, stacked=stacked, cache=cache).result()
        close(encoder(ids).last_hidden_state, expected)
        reads.append(store.reads)
    assert reads[0] == reads[1]


@pytest.mark.parametrize("stacked", [False, True])
def test_load_model_returns_a_pending_whose_shape_carries_the_requested_dtype(tmp_path, stacked):
    write_checkpoint(tmp_path, native_weights())
    pending = load_model(tmp_path, EsmcModel, stacked=stacked)
    shapes = jax.tree.leaves(pending.shape)
    assert shapes
    for leaf, shape in zip(jax.tree.leaves(pending.result()), shapes, strict=True):
        assert shape.dtype == to_numpy(leaf).dtype == jnp.bfloat16
        assert shape.shape == leaf.shape


def test_missing_unexpected_and_wrong_shape_are_reported_together(tmp_path):
    tensors = native_weights()
    del tensors["lm_head.0.bias"]
    tensors["bogus"] = np.ones(2, np.float32)
    tensors["lm_head.3.weight"] = tensors["lm_head.3.weight"][:4]
    write_checkpoint(tmp_path, tensors)
    with pytest.raises(CheckpointMismatchError) as error:
        load_model(tmp_path, EsmcForMaskedLM).result()
    for text in ("missing", "unexpected", "shape mismatch", "lm_head.0.bias", "bogus", "lm_head.3.weight"):
        assert text in str(error.value)


def test_incomplete_published_projection_rejected(tmp_path):
    tensors = fixture("published", area="loading")
    del tensors["esmc.layers.0.self_attn.k_proj.weight"]
    write_checkpoint(tmp_path, tensors)
    with pytest.raises(ValueError, match="Incomplete"):
        load_model(tmp_path, EsmcModel).result()


def test_config_legacy_names_and_validation():
    raw = CONFIG.to_dict()
    for old, new in (
        ("d_model", "hidden_size"),
        ("n_heads", "num_attention_heads"),
        ("n_layers", "num_hidden_layers"),
    ):
        raw[old] = raw.pop(new)
    assert EsmcConfig.from_dict(raw) == CONFIG
    del raw["vocab_size"]
    with pytest.raises(KeyError, match="vocab_size"):
        EsmcConfig.from_dict(raw)
    with pytest.raises(ValueError, match="intermediate_size"):
        EsmcConfig(hidden_size=32, num_attention_heads=4, intermediate_size=128)


@pytest.mark.parametrize("attached", [False, True])
def test_save_reload(tmp_path, attached):
    model = masked_lm()
    if attached:
        model = model.add_sae_models([load(sae_layer(), fixture("sae"))])
    model.save_pretrained(tmp_path)
    reloaded = load_model(tmp_path, EsmcForMaskedLM, dtype=jnp.float32).result()
    before, after = dict(tree_keys(model)), dict(tree_keys(reloaded))
    assert before.keys() == after.keys()
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])


def test_save_over_a_sharded_checkpoint_reloads_the_new_weights(tmp_path):
    write_checkpoint(tmp_path, native_weights(), shards=2)
    new = jax.tree.map(lambda x: x + 1, masked_lm())
    new.save_pretrained(tmp_path)
    assert not (tmp_path / "model.safetensors.index.json").exists()
    assert not (tmp_path / "model.safetensors.partial").exists()
    reloaded = dict(tree_keys(load_model(tmp_path, EsmcForMaskedLM, dtype=jnp.float32).result()))
    for key, value in tree_keys(new):
        np.testing.assert_array_equal(reloaded[key], value)


def test_sae_container_lazy_loading_and_save_reload(tmp_path):
    config = EsmcSaeConfig(32, 48, 5, (1, 2))
    config.save_pretrained(tmp_path)
    for index in (1, 2):
        save_file(weights(fixture("sae")), str(tmp_path / f"layer_{index}.safetensors"))
    empty = load_sae(tmp_path)
    assert empty.loaded_layers() == []
    model = empty.initialize_layers([2])
    assert empty.loaded_layers() == []
    assert model.loaded_layers() == [2]
    model = model.initialize_layers([1, 2])
    assert model.loaded_layers() == [1, 2]
    with pytest.raises(ValueError, match="Select"):
        model(jnp.zeros((1, 32)))
    with pytest.raises(KeyError, match="not available"):
        model.initialize_layers([3])
    model = model.release_layer(1)
    model.save_pretrained(tmp_path / "saved")
    loaded = load_sae(tmp_path / "saved")
    assert loaded.config.available_layers == (2,)
    assert loaded.loaded_layers() == [2]
    close(
        loaded(jnp.asarray(fixture("sae")["in.x"])).feature_magnitudes,
        fixture("sae")["out.features"],
    )
    loaded.release_layer(2).save_pretrained(tmp_path / "empty")
    assert load_sae(tmp_path / "empty").loaded_layers() == []
