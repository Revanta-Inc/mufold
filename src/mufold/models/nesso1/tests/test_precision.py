import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax

from mufold.models.nesso1.config import nesso1
from mufold.models.nesso1.inference import Model, predict
from mufold.models.nesso1.model.nesso1 import Nesso1
from mufold.models.nesso1.tests._fixtures import fixture_path, needs
from mufold.models.nesso1.tests.test_end_to_end import _load, _model
from mufold.nn.precision import autocast

# Allow twice the largest observed bfloat16 deviation.
BF16_AFFINITY_TOL = 0.05


def _shaped(budget: int = 40) -> Nesso1:
    cfg = nesso1()
    cfg = cfg.replace(inference=dataclasses.replace(cfg.inference, refine_protein_tokens_budget=budget))
    return eqx.filter_eval_shape(lambda k: Nesso1(cfg, key=k), jax.random.key(0))


@needs("end_to_end")
def test_bf16_keeps_the_references_float32_regions():
    with np.load(fixture_path("end_to_end", "small_refine.npz")) as data:
        feats = {k[5:]: jnp.asarray(data[k]) for k in data.files if k.startswith("feat:")}
    network = _shaped()

    def run(net: Nesso1, f: dict) -> tuple:
        with autocast(jnp.bfloat16):
            s_inputs, masked, out = net.trunk_forward(f, kernel="xla")
            heads = net.affinity_forward(s_inputs, masked, out["z"], out["pdistogram_crop"], kernel="xla")
        return out, heads

    out, heads = eqx.filter_eval_shape(run, network, feats)
    assert out["z"].dtype == jnp.float32
    assert out["pdistogram"].dtype == jnp.bfloat16
    for name in ("affinity_pred_value", "affinity_probability_binary", "affinity_logits_binary"):
        assert heads[name].dtype == jnp.float32, name


@pytest.mark.slow
@pytest.mark.skipif(jax.default_backend() == "cpu" and not hpf_jax.is_stage_backend(), reason="requires GPU inference")
def test_bf16_stays_within_the_references_own_bf16_loss():
    meta, feats, reference, _ = _load("small")
    network = _model(meta)
    result = predict(Model(network, None, network.config), None, feats=feats, precision="bf16", kernel="xla")
    for name in ("affinity_pred_value", "affinity_probability_binary"):
        expected = float(np.asarray(reference[name]).ravel()[0])
        assert getattr(result, name) == pytest.approx(expected, abs=BF16_AFFINITY_TOL), name
