import threading
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors.numpy import save_file
from tensorferry import Pending

import mufold.models.esmfold2.inference as prediction
from mufold.convert.load import tree_keys
from mufold.models.esmfold2.inference import load_model
from mufold.models.esmfold2.tests._fixtures import tiny_model


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("esmfold2-loading")
    folds = {}
    for kind in ("experimental", "release"):
        model = tiny_model(kind)
        path = root / f"{kind}.safetensors"
        save_file({name: np.asarray(value) for name, value in tree_keys(model)}, str(path))
        folds[kind] = (path, model.config)
    esmc = tiny_model(esmc=True).esmc
    assert esmc is not None
    return folds, esmc


@pytest.mark.parametrize("pending", [False, True], ids=["loaded", "pending"])
@pytest.mark.parametrize("stacked", [False, True], ids=["unstacked", "stacked"])
def test_two_checkpoints_share_the_supplied_esmc_arrays(checkpoints, pending, stacked):
    folds, encoder = checkpoints
    if stacked:
        encoder = encoder.prestacked()

    ready = threading.Event()

    def finish(_):
        if not ready.wait(timeout=30):
            raise TimeoutError("load_model waited for ESM-C before returning")
        return encoder

    shared = Pending(finish, shape=eqx.filter_eval_shape(lambda: encoder)) if pending else encoder
    try:
        models = [
            load_model(path, config=config, esmc=shared, stacked=not stacked, cache=False)
            for path, config in folds.values()
        ]
        for model in models:
            shapes = jax.tree.leaves(model.shape.esmc)
            arrays = jax.tree.leaves(encoder)
            assert jax.tree.structure(model.shape.esmc) == jax.tree.structure(encoder)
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
    assert type(first) is not type(second)
    assert first.distogram_head.weight is not second.distogram_head.weight
    for model in (first, second):
        assert model.esmc is not None
        assert model.esmc.embed.weight.dtype == jnp.float32
        assert jax.tree.structure(model.esmc) == jax.tree.structure(encoder)
        for actual, expected in zip(jax.tree.leaves(model.esmc), jax.tree.leaves(encoder), strict=True):
            assert actual is expected


def test_a_loaded_esmc_keeps_explicit_device_placement_in_the_compile_view(checkpoints):
    folds, encoder = checkpoints
    encoder = jax.device_put(encoder, jax.devices()[0])
    path, config = folds["experimental"]
    pending = load_model(path, config=config, esmc=encoder, cache=False)
    for view in (pending.shape.esmc, pending.result(timeout=30).esmc):
        for actual, expected in zip(jax.tree.leaves(view), jax.tree.leaves(encoder), strict=True):
            assert actual is expected
            assert actual.committed


@pytest.mark.parametrize("esmc", [None, "auto", "s3://bucket/esmc", Path("esmc")])
def test_esmc_requires_a_model_or_pending(esmc):
    with pytest.raises(TypeError, match="esmc must be"):
        load_model(esmc=esmc)


@pytest.mark.parametrize("pending", [False, True], ids=["loaded", "pending"])
@pytest.mark.parametrize("field", ["lm_d_model", "lm_num_layers"])
def test_incompatible_esmc_is_rejected_before_loading_fold_weights(checkpoints, monkeypatch, pending, field):
    folds, encoder = checkpoints
    path, config = folds["experimental"]
    config = config.evolve(**{field: getattr(config, field) + 1})
    shared = Pending(lambda _: encoder, shape=eqx.filter_eval_shape(lambda: encoder)) if pending else encoder

    def unexpected_load(*args, **kwargs):
        pytest.fail("an incompatible ESM-C must be rejected before loading fold weights")

    monkeypatch.setattr(prediction, "load_weights_async", unexpected_load)
    with pytest.raises(ValueError, match=field):
        load_model(path, config=config, esmc=shared, cache=False)


def test_shared_esmc_load_failure_reaches_both_fold_models(checkpoints):
    folds, encoder = checkpoints

    def fail(_):
        raise RuntimeError("shared ESM-C load failed")

    shared = Pending(fail, shape=eqx.filter_eval_shape(lambda: encoder))
    models = [load_model(path, config=config, esmc=shared, cache=False) for path, config in folds.values()]
    for model in models:
        with pytest.raises(RuntimeError, match="shared ESM-C load failed"):
            model.result(timeout=30)
