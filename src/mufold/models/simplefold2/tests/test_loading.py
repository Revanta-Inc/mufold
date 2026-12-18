import dataclasses
import threading
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors.numpy import save_file
from tensorferry import Pending

import mufold.models.simplefold2.inference as inference
from mufold import Assembly, Protein
from mufold.convert.load import tree_keys
from mufold.models.esmc.config import EsmcConfig
from mufold.models.esmc.model import EsmcModel
from mufold.models.simplefold2.inference import SamplerConfig, embed, load_model, predict
from mufold.models.simplefold2.tests._tiny import spread_tree, tiny_e1_model, tiny_model


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("simplefold2-loading")
    folds = {}
    for name, seed in (("first", 0), ("second", 1)):
        model = tiny_model(seed=seed)
        path = root / f"{name}.safetensors"
        save_file({k: np.asarray(v) for k, v in tree_keys(model)}, str(path))
        folds[name] = (path, model.config)
    esmc = spread_tree(
        EsmcModel(EsmcConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=3), key=jax.random.key(5)),
        seed=5,
        std=0.1,
    )
    e1 = tiny_e1_model(seed=4)
    return folds, esmc, e1


@pytest.mark.parametrize("pending", [False, True], ids=["loaded", "pending"])
@pytest.mark.parametrize("stacked", [False, True], ids=["unstacked", "stacked"])
def test_two_checkpoints_share_supplied_esmc_and_e1_arrays(checkpoints, pending, stacked):
    folds, esmc, e1 = checkpoints
    if stacked:
        esmc = esmc.prestacked()
        e1 = e1.prestacked()

    ready = threading.Event()

    def finish(encoder):
        def _run(_):
            if not ready.wait(timeout=30):
                raise TimeoutError("load_model waited for PLM before returning")
            return encoder

        return _run

    shared_esmc = Pending(finish(esmc), shape=eqx.filter_eval_shape(lambda: esmc)) if pending else esmc
    shared_e1 = Pending(finish(e1), shape=eqx.filter_eval_shape(lambda: e1)) if pending else e1
    try:
        models = [
            load_model(
                path,
                config=config,
                esmc=shared_esmc,
                e1=shared_e1,
                stacked=not stacked,
                precision="fp32",
                cache=False,
            )
            for path, config in folds.values()
        ]
        for model in models:
            for actual_tree, expected_tree in ((model.shape.esmc, esmc), (model.shape.e1, e1)):
                shapes = jax.tree.leaves(actual_tree)
                arrays = jax.tree.leaves(expected_tree)
                assert jax.tree.structure(actual_tree) == jax.tree.structure(expected_tree)
                for shape, array in zip(shapes, arrays, strict=True):
                    if pending:
                        assert isinstance(shape, jax.ShapeDtypeStruct)
                    else:
                        assert shape is array
                    assert (shape.shape, shape.dtype) == (array.shape, array.dtype)
            if pending:
                assert not model.done()
    finally:
        ready.set()

    first, second = [model.result(timeout=30) for model in models]
    assert first.atom_input_proj.proj.weight is not second.atom_input_proj.proj.weight
    for model in (first, second):
        assert model.esmc is not None
        assert model.e1 is not None
        assert model.esmc.embed.weight.dtype == jnp.float32
        assert model.e1.embed_tokens.weight.dtype == jnp.float32
        for actual_tree, expected_tree in ((model.esmc, esmc), (model.e1, e1)):
            assert jax.tree.structure(actual_tree) == jax.tree.structure(expected_tree)
            for actual, expected in zip(jax.tree.leaves(actual_tree), jax.tree.leaves(expected_tree), strict=True):
                assert actual is expected


def test_loaded_plms_keep_explicit_device_placement_in_compile_view(checkpoints):
    folds, esmc, e1 = checkpoints
    esmc = jax.device_put(esmc, jax.devices()[0])
    e1 = jax.device_put(e1, jax.devices()[0])
    path, config = folds["first"]
    pending = load_model(path, config=config, esmc=esmc, e1=e1, precision="fp32", cache=False)
    loaded = pending.result(timeout=30)
    for view_esmc, view_e1 in ((pending.shape.esmc, pending.shape.e1), (loaded.esmc, loaded.e1)):
        for actual_tree, expected_tree in ((view_esmc, esmc), (view_e1, e1)):
            for actual, expected in zip(jax.tree.leaves(actual_tree), jax.tree.leaves(expected_tree), strict=True):
                assert actual is expected
                assert actual.committed


@pytest.mark.parametrize("bad", ["auto", "s3://bucket/plm", Path("plm")])
def test_esmc_and_e1_require_a_model_or_pending(bad):
    with pytest.raises(TypeError, match="esmc must be"):
        load_model(esmc=bad)
    with pytest.raises(TypeError, match="e1 must be"):
        load_model(e1=bad)


def test_load_model_without_plms_and_embed_matches_attached_prediction(checkpoints):
    folds, esmc, e1 = checkpoints
    path, config = folds["first"]
    job = Assembly([Protein("ACDEFG", ids="A")])
    sampler = SamplerConfig(num_steps=2, num_samples=1)

    with (
        Pending(lambda _: esmc, shape=eqx.filter_eval_shape(lambda: esmc)) as lm_esmc,
        Pending(lambda _: e1, shape=eqx.filter_eval_shape(lambda: e1)) as lm_e1,
    ):
        layers = embed(lm_esmc, lm_e1, job, key=7, config=config, precision="fp32")
    with pytest.raises(RuntimeError, match="closed"):
        lm_esmc.result()
    with pytest.raises(RuntimeError, match="closed"):
        lm_e1.result()

    with load_model(path, config=config, esmc=None, e1=None, precision="fp32", cache=False) as fold_only:
        assert fold_only.shape.esmc is None
        assert fold_only.shape.e1 is None
        with pytest.raises(ValueError, match="load_model"):
            predict(fold_only, job, key=7, sampler=sampler, precision="fp32")
        pred_split = predict(fold_only, job, key=7, sampler=sampler, esm_layers=layers, precision="fp32")

    full = load_model(path, config=config, esmc=esmc, e1=e1, precision="fp32", cache=False).result(timeout=30)
    pred_full = predict(full, job, key=7, sampler=sampler, precision="fp32")
    np.testing.assert_allclose(np.asarray(pred_split.coords), np.asarray(pred_full.coords), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("pending", [False, True], ids=["loaded", "pending"])
@pytest.mark.parametrize("which", ["esmc_dim", "esmc_layers", "e1_dim", "e1_layers"])
def test_incompatible_plm_is_rejected_before_loading_fold_weights(checkpoints, monkeypatch, pending, which):
    folds, esmc, e1 = checkpoints
    path, config = folds["first"]
    if which == "esmc_dim":
        config = dataclasses.replace(config, plm_dims=(config.resolved_plm_dims[0], config.resolved_plm_dims[1] + 1))
    elif which == "esmc_layers":
        config = dataclasses.replace(
            config, plm_num_layers=(config.resolved_plm_num_layers[0], config.resolved_plm_num_layers[1] + 1)
        )
    elif which == "e1_dim":
        config = dataclasses.replace(config, plm_dims=(config.resolved_plm_dims[0] + 1, config.resolved_plm_dims[1]))
    else:
        config = dataclasses.replace(
            config, plm_num_layers=(config.resolved_plm_num_layers[0] + 1, config.resolved_plm_num_layers[1])
        )
    shared_esmc = Pending(lambda _: esmc, shape=eqx.filter_eval_shape(lambda: esmc)) if pending else esmc
    shared_e1 = Pending(lambda _: e1, shape=eqx.filter_eval_shape(lambda: e1)) if pending else e1

    def unexpected_load(*args, **kwargs):
        pytest.fail("an incompatible PLM must be rejected before loading fold weights")

    monkeypatch.setattr(inference, "load_weights_async", unexpected_load)
    with pytest.raises(ValueError, match="must match"):
        load_model(path, config=config, esmc=shared_esmc, e1=shared_e1, precision="fp32", cache=False)


@pytest.mark.parametrize("failing", ["esmc", "e1"])
def test_shared_plm_load_failure_reaches_both_fold_models(checkpoints, failing):
    folds, esmc, e1 = checkpoints

    def fail(_):
        raise RuntimeError(f"shared {failing} load failed")

    shared_esmc = Pending(fail, shape=eqx.filter_eval_shape(lambda: esmc)) if failing == "esmc" else esmc
    shared_e1 = Pending(fail, shape=eqx.filter_eval_shape(lambda: e1)) if failing == "e1" else e1
    models = [
        load_model(path, config=config, esmc=shared_esmc, e1=shared_e1, precision="fp32", cache=False)
        for path, config in folds.values()
    ]
    for model in models:
        with pytest.raises(RuntimeError, match=f"shared {failing} load failed"):
            model.result(timeout=30)
