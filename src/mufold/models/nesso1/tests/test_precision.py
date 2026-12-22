import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from highpairformer import jax as hpf_jax

from mufold.models.nesso1.config import nesso1
from mufold.models.nesso1.inference import Model, predict
from mufold.models.nesso1.model.nesso1 import Nesso1
from mufold.models.nesso1.tests._fixtures import load_case, load_network, needs
from mufold.nn.precision import autocast

pytestmark = needs("end_to_end")

# Allow twice the largest observed bfloat16 deviation.
BF16_AFFINITY_TOL = 0.05


def test_bf16_keeps_the_references_float32_regions() -> None:
    feats, _, _ = load_case("small_refine")
    network = eqx.filter_eval_shape(lambda k: Nesso1(nesso1(), key=k), jax.random.key(0))
    with autocast(jnp.bfloat16):
        out = eqx.filter_eval_shape(lambda net, f: net(f, kernel="xla"), network, feats)
    assert out["pdistogram"].dtype == jnp.bfloat16
    for name in ("z", "affinity_pred_value", "affinity_probability_binary", "affinity_logits_binary"):
        assert out[name].dtype == jnp.float32, name


@pytest.mark.slow
@pytest.mark.skipif(jax.default_backend() == "cpu" and not hpf_jax.is_stage_backend(), reason="requires GPU inference")
def test_bf16_stays_within_the_references_own_bf16_loss() -> None:
    feats, reference, options = load_case("small")
    network = load_network(options)
    result = predict(Model(network, None, network.config), None, feats=feats, precision="bf16", kernel="xla")
    for name in ("affinity_pred_value", "affinity_probability_binary"):
        assert getattr(result, name) == pytest.approx(reference[name].item(), abs=BF16_AFFINITY_TOL), name
