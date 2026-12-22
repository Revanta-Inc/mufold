import dataclasses
import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert import load_weights
from mufold.models.esm2 import AMINO_ACIDS
from mufold.models.nesso1.config import InferenceConfig, nesso1
from mufold.models.nesso1.inference import Model, affinity_of_sequence, res_type_probabilities
from mufold.models.nesso1.model.nesso1 import Nesso1
from mufold.models.nesso1.tests._fixtures import fixture_path, needs
from mufold.weights import repo_path

pytestmark = [needs("end_to_end"), pytest.mark.usefixtures("fp32_reference")]

WEIGHTS = repo_path("nesso", "nesso1.safetensors")
SEQUENCE = "MVTPEGNVSLVDESLLVGVTDEDRAVRSAHQFYERLIGLWAPAVMEAAHELGVFAALAEA"


def _case(recycling_steps: int | None = None):
    with np.load(fixture_path("end_to_end", "small.npz")) as data:
        meta = json.loads(str(data["meta"]))
        feats = {k[5:]: np.asarray(data[k]) for k in data.files if k.startswith("feat:")}
        reference = float(np.asarray(data["out:affinity_pred_value"]).ravel()[0])
    config = nesso1()
    fields = {f.name for f in dataclasses.fields(InferenceConfig)}
    overrides = {k: v for k, v in meta["predict_args"].items() if k in fields}
    if recycling_steps is not None:
        overrides["recycling_steps"] = recycling_steps
    config = config.replace(inference=dataclasses.replace(config.inference, **overrides))
    shaped = eqx.filter_eval_shape(lambda k: Nesso1(config, key=k), jax.random.key(0))
    try:
        network = load_weights(shaped, WEIGHTS)
        esm = pytest.importorskip("mufold.models.esm2").load_esm2()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    return Model(network, esm, config), feats, reference


def _onehot() -> jnp.ndarray:
    return jnp.asarray(np.eye(20, dtype=np.float32)[[AMINO_ACIDS.index(c) for c in SEQUENCE]])


def _relaxed() -> jnp.ndarray:
    columns = jnp.asarray([AMINO_ACIDS.index(c) for c in SEQUENCE])
    flat = jnp.full((len(SEQUENCE), 20), 0.1 / 19, dtype=jnp.float32)
    return flat.at[jnp.arange(len(SEQUENCE)), columns].set(0.9)


def test_res_type_scatter_matches_the_hard_one_hot():
    from mufold.models.nesso1.data import const

    for index, letter in enumerate(AMINO_ACIDS):
        probabilities = jnp.zeros((1, 20)).at[0, index].set(1.0)
        expected = np.zeros(const.num_tokens, dtype=np.float32)
        expected[const.token_ids[const.prot_letter_to_token[letter]]] = 1.0
        np.testing.assert_array_equal(np.asarray(res_type_probabilities(probabilities))[0], expected)


@pytest.mark.slow
def test_hard_one_hot_reproduces_the_reference():
    model, feats, reference = _case()
    value = float(affinity_of_sequence(_onehot(), model, None, feats=feats, kernel="xla"))
    assert value == pytest.approx(reference, abs=1e-5)


@pytest.mark.eager
@pytest.mark.slow
def test_gradient_reaches_every_residue():
    model, feats, _ = _case(recycling_steps=1)
    grad = np.asarray(jax.grad(affinity_of_sequence)(_relaxed(), model, None, feats=feats, kernel="xla"))
    assert grad.shape == (len(SEQUENCE), 20)
    assert np.isfinite(grad).all()
    assert int((np.abs(grad).sum(axis=1) > 0).sum()) == len(SEQUENCE)


@pytest.mark.eager
@pytest.mark.slow
def test_gradient_matches_a_central_difference():
    model, feats, _ = _case(recycling_steps=0)
    point = _relaxed()
    rng = np.random.default_rng(0)
    direction = rng.standard_normal(point.shape).astype(np.float32)
    direction = jnp.asarray(direction / np.linalg.norm(direction))

    def affinity(x):
        return affinity_of_sequence(x, model, None, feats=feats, kernel="xla")

    analytic = float(np.sum(np.asarray(jax.grad(affinity)(point)) * np.asarray(direction)))

    eps = 1e-3
    lower = model.network(_arrays(model, feats, point - eps * direction), kernel="xla")
    upper = model.network(_arrays(model, feats, point + eps * direction), kernel="xla")
    np.testing.assert_array_equal(np.asarray(lower["affinity_pocket_mask"]), np.asarray(upper["affinity_pocket_mask"]))
    numeric = float(upper["affinity_pred_value"].ravel()[0] - lower["affinity_pred_value"].ravel()[0])
    numeric /= 2 * eps
    assert numeric == pytest.approx(analytic, rel=0.05)


def _arrays(model, feats, probabilities):
    from mufold.models.esm2 import embed_soft_sequence
    from mufold.models.nesso1.inference import _protein_token_rows

    rows = _protein_token_rows(feats, 0)
    arrays = {k: jnp.asarray(v) for k, v in feats.items()}
    arrays["s_esm"] = arrays["s_esm"].at[rows].set(embed_soft_sequence(model.esm, probabilities)[0][1:-1])
    relaxed = res_type_probabilities(probabilities)
    arrays["res_type"] = arrays["res_type"].astype(relaxed.dtype).at[rows, :].set(relaxed)
    return arrays


@pytest.mark.eager
@pytest.mark.slow
def test_reference_gradients_blocks_the_path():
    model, feats, _ = _case(recycling_steps=0)
    point = _relaxed()
    attached = np.asarray(jax.grad(affinity_of_sequence)(point, model, None, feats=feats, kernel="xla"))
    blocked = np.asarray(
        jax.grad(affinity_of_sequence)(point, model, None, feats=feats, kernel="xla", reference_gradients=True)
    )
    assert np.linalg.norm(blocked) < 0.5 * np.linalg.norm(attached)
