import equinox as eqx
import jax
import numpy as np
import pytest
import tensorferry.jax as tfj
from tensorferry import Concat, Pending
from tensorferry.formats import Index, Tensor
from tensorferry.plan import Request, Target, build_plan

from mufold.models.alphafold2.config import is_multimer, model_config
from mufold.models.alphafold2.inference import Model, load_model
from mufold.models.alphafold2.model.alphafold import AlphaFold, AlphaFoldMultimer
from mufold.models.alphafold2.nn import Linear, haiku_key


@pytest.mark.parametrize("profile", ["deepmind", "colabfold"])
@pytest.mark.parametrize("name", ["model_1_ptm", "model_1_multimer_v3"])
def test_checkpoint_plan(monkeypatch, name, profile):
    cfg = model_config(name)
    cls = AlphaFoldMultimer if is_multimer(name) else AlphaFold
    reference = eqx.filter_eval_shape(lambda key: cls(cfg.model, key=key), jax.random.key(0))
    tensors = {
        haiku_key(path): Tensor(haiku_key(path), leaf.shape, np.dtype(leaf.dtype))
        for path, leaf in jax.tree_util.tree_leaves_with_path(reference)
        if isinstance(leaf, jax.ShapeDtypeStruct)
    }
    checkpoint = Index(tensors, {})
    fused = []

    def load(shape, source, **kwargs):
        requests = []
        for path, leaf in jax.tree_util.tree_leaves_with_path(shape):
            if not isinstance(leaf, jax.ShapeDtypeStruct):
                continue
            spec = kwargs["keys"](path, leaf)
            if isinstance(spec, Concat):
                fused.append(spec)
            requests.append(Request(len(requests), str(path), Target(leaf.shape, np.dtype(leaf.dtype)), spec))
        plan = build_plan(requests, checkpoint, scope=kwargs.get("prefix", ""), ignore=kwargs.get("ignore", ()))
        assert len(plan.fills) == len(requests) > 100
        return Pending(lambda _: shape, shape=shape)

    monkeypatch.setattr(tfj, "load", load)
    model = load_model(name, profile=profile, recycling_steps=2).result()
    assert model.name == name
    assert model.profile == profile
    assert model.config.model.num_recycle == model.network.num_recycle == 2
    assert bool(fused) == (profile == "colabfold" and not is_multimer(name))


def test_model_metadata_survives_tensorferry_load():
    network = eqx.filter_eval_shape(Linear, 2, 3, key=jax.random.key(0))
    shape = Model("model_1_ptm", model_config("model_1_ptm"), network, options={"rank_by": "plddt"})
    arrays = {
        haiku_key(path): np.full(leaf.shape, i + 1, leaf.dtype)
        for i, (path, leaf) in enumerate(jax.tree_util.tree_leaves_with_path(network))
        if isinstance(leaf, jax.ShapeDtypeStruct)
    }
    pending = tfj.load(shape, arrays, keys=lambda p, _: haiku_key(tuple(p[1:])), cache=False)
    assert pending.shape.config is shape.config
    loaded = pending.result(timeout=5)
    assert loaded.name == shape.name
    assert loaded.options == shape.options
    for path, leaf in jax.tree_util.tree_leaves_with_path(loaded.network):
        if eqx.is_array(leaf):
            np.testing.assert_array_equal(leaf, arrays[haiku_key(path)])
