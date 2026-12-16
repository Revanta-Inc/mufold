import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors.numpy import save_file
from tensorferry import Blob, FormatError, MemoryStore, Pending

from mufold.convert.load import CheckpointMismatchError, tree_keys
from mufold.models.esmc import (
    EsmcConfig,
    EsmcForMaskedLM,
    EsmcMaskedLMOutput,
    EsmcModel,
    EsmcOutput,
    EsmcSaeConfig,
    load_model,
    load_sae,
)

from .test_parity import CONFIG, close, fixture, load, masked_lm, sae_layer


def write_checkpoint(directory, weights=None):
    directory.mkdir(parents=True, exist_ok=True)
    CONFIG.save_pretrained(directory)
    if weights is None:
        weights = {k[2:]: v for k, v in fixture("masked_lm").items() if k.startswith("w.")}
    save_file(weights, str(directory / "model.safetensors"))


@pytest.mark.parametrize("layout", ["native", "published", "sharded"])
def test_local_checkpoint_and_bare_encoder(tmp_path, layout):
    weights = None
    if layout != "native":
        weights = fixture("published", area="loading")
    if layout == "sharded":
        assert weights is not None
        CONFIG.save_pretrained(tmp_path)
        index = {}
        for i in range(2):
            shard = {k: v for j, (k, v) in enumerate(weights.items()) if j % 2 == i}
            name = f"model-{i}.safetensors"
            save_file(shard, str(tmp_path / name))
            index.update(dict.fromkeys(shard, name))
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    else:
        write_checkpoint(tmp_path, weights)
    model = load_model(tmp_path, EsmcForMaskedLM, dtype=jnp.float32).result()
    encoder = load_model(tmp_path, EsmcModel, dtype=jnp.float32).result()
    data = fixture("masked_lm")
    ids = jnp.asarray(data["in.input_ids"])
    out = eqx.filter_jit(model)(ids)
    assert isinstance(out, EsmcMaskedLMOutput)
    close(out.logits, data["out.logits"])
    hidden = encoder(ids)
    assert isinstance(hidden, EsmcOutput)
    close(hidden.last_hidden_state, data["out.last_hidden_state"])
    assert {k for k, _ in tree_keys(model)} == {k[2:] for k in data if k.startswith("w.")}
    assert all(isinstance(value, jax.Array) for _, value in tree_keys(model))


@pytest.mark.parametrize("stacked", [False, True])
def test_remote_sharded_encoder_and_cache(tmp_path, monkeypatch, stacked):
    import mufold.models.esmc.loading as loading

    weights = fixture("published", area="loading")
    CONFIG.save_pretrained(tmp_path)
    weight_map = {}
    for i in range(2):
        name = f"model-{i}.safetensors"
        shard = {k: v for j, (k, v) in enumerate(weights.items()) if j % 2 == i}
        save_file(shard, str(tmp_path / name))
        weight_map.update(dict.fromkeys(shard, name))
    files = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    files["model.safetensors.index.json"] = json.dumps({"weight_map": weight_map}).encode()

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
    encoder = load_model(base, EsmcModel, dtype=jnp.float32, stacked=stacked, cache=cache).result()
    data = fixture("masked_lm")
    ids = jnp.asarray(data["in.input_ids"])
    expected = masked_lm().esmc(ids).last_hidden_state
    close(encoder(ids).last_hidden_state, expected)
    reads = store.reads
    again = load_model(base, EsmcModel, dtype=jnp.float32, stacked=stacked, cache=cache).result()
    close(again(ids).last_hidden_state, expected)
    assert store.reads == reads


@pytest.mark.parametrize("stacked", [False, True])
def test_load_model_returns_a_pending_whose_shape_carries_the_requested_dtype(tmp_path, stacked):
    write_checkpoint(tmp_path)
    pending = load_model(tmp_path, EsmcModel, stacked=stacked)
    assert isinstance(pending, Pending)
    floats = [x for x in jax.tree.leaves(pending.shape) if jnp.issubdtype(x.dtype, jnp.floating)]
    assert floats
    assert {x.dtype for x in floats} == {jnp.dtype(jnp.bfloat16)}
    loaded = pending.result()
    same = jax.tree.map(lambda a, b: (a.shape, a.dtype) == (b.shape, b.dtype), loaded, pending.shape)
    assert all(jax.tree.leaves(same))


def test_missing_unexpected_and_wrong_shape_are_reported_together(tmp_path):
    weights = {k[2:]: v for k, v in fixture("masked_lm").items() if k.startswith("w.")}
    del weights["lm_head.0.bias"]
    weights["bogus"] = np.ones(2, np.float32)
    weights["lm_head.3.weight"] = weights["lm_head.3.weight"][:4]
    write_checkpoint(tmp_path, weights)
    with pytest.raises(CheckpointMismatchError) as error:
        load_model(tmp_path, EsmcForMaskedLM).result()
    for text in (
        "missing",
        "unexpected",
        "shape mismatch",
        "lm_head.0.bias",
        "bogus",
        "lm_head.3.weight",
    ):
        assert text in str(error.value)


def test_incomplete_published_projection_rejected(tmp_path):
    weights = fixture("published", area="loading")
    del weights["esmc.layers.0.self_attn.k_proj.weight"]
    write_checkpoint(tmp_path, weights)
    with pytest.raises(ValueError, match="Incomplete"):
        load_model(tmp_path, EsmcModel).result()


def test_transformer_engine_metadata_is_ignored(tmp_path):
    weights = {k[2:]: v for k, v in fixture("masked_lm").items() if k.startswith("w.")}
    weights["esmc.transformer.blocks.0.attn.out_proj._extra_state"] = np.zeros(0, np.uint8)
    write_checkpoint(tmp_path, weights)
    assert isinstance(load_model(tmp_path, EsmcForMaskedLM).result(), EsmcForMaskedLM)


def test_index_integrity(tmp_path):
    write_checkpoint(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"missing_tensor": "model.safetensors"}})
    )
    with pytest.raises(FormatError, match="the index says"):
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
    old = masked_lm()
    CONFIG.save_pretrained(tmp_path)
    index = {name: f"model-{i % 2}.safetensors" for i, (name, _) in enumerate(tree_keys(old))}
    for shard in set(index.values()):
        tensors = {k: np.asarray(v) for k, v in tree_keys(old) if index[k] == shard}
        save_file(tensors, str(tmp_path / shard))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    new = jax.tree.map(lambda x: x + 1 if eqx.is_inexact_array(x) else x, old)
    new.save_pretrained(tmp_path)
    assert not (tmp_path / "model.safetensors.index.json").exists()
    assert not (tmp_path / "model.safetensors.partial").exists()
    reloaded = dict(tree_keys(load_model(tmp_path, EsmcForMaskedLM, dtype=jnp.float32).result()))
    for key, value in tree_keys(new):
        np.testing.assert_array_equal(reloaded[key], value)


def test_sae_container_lazy_loading_and_save_reload(tmp_path):
    config = EsmcSaeConfig(32, 48, 5, (1, 2))
    config.save_pretrained(tmp_path)
    weights = {k[2:]: v for k, v in fixture("sae").items() if k.startswith("w.")}
    for index in (1, 2):
        save_file(weights, str(tmp_path / f"layer_{index}.safetensors"))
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
