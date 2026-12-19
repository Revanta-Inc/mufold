import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Assembly, Ligand, Protein
from mufold.design import BinderTargetContact, BinderTargetPAE, HelixLoss, IPTMLoss, PLDDTLoss, WithinBinderContact
from mufold.models.esmc.config import EsmcConfig
from mufold.models.esmc.model import EsmcModel
from mufold.models.simplefold2.data.featurize import features_for_job
from mufold.models.simplefold2.design import SimpleFold2DesignLoss
from mufold.models.simplefold2.design_features import (
    SimpleFold2DesignFeatures,
    binder_rows_of_chain,
    build_atom_templates,
)
from mufold.models.simplefold2.inference import embed, prepare
from mufold.models.simplefold2.tests._tiny import spread_tree, tiny_confidence_model, tiny_e1_model, tiny_model
from mufold.tests._helpers import BackboneLoss, one_hot_sequence, soft_probabilities


@pytest.fixture(autouse=True, scope="module")
def highest_precision():
    with jax.default_matmul_precision("highest"):
        yield


@functools.cache
def _bundle():
    e1 = tiny_e1_model(seed=4).prestacked()
    esmc = spread_tree(
        EsmcModel(EsmcConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=3), key=jax.random.key(5)),
        seed=5,
        std=0.1,
    ).prestacked()
    fold = prepare(tiny_model(seed=3))
    return eqx.tree_at(lambda m: (m.esmc, m.e1), fold, (esmc, e1), is_leaf=lambda x: x is None), tiny_confidence_model(
        6
    )


@pytest.fixture(scope="module")
def templates():
    return build_atom_templates()


def _job(binder="WARCK", *, ligand: str | None = "ATP"):
    extra = (Ligand(ligand, ids="L"),) if ligand else ()
    return features_for_job(Assembly((Protein("DCEN", ids="T"), Protein(binder, ids="B"), *extra)))


def _make_loss(templates, objective, *, ligand="ATP", **kw):
    model, conf = _bundle()
    base = _job("GGGGG", ligand=ligand)
    feats = SimpleFold2DesignFeatures(base, binder_rows_of_chain(base, "B"), templates=templates, straight_through=())
    return SimpleFold2DesignLoss(
        model, feats, confidence_model=conf, output_loss=objective, kernel="xla", trunk_precision="fp32", **kw
    )


def test_plm_one_hot_matches_native_embed(templates):
    model, _ = _bundle()
    ref_e1, ref_esmc = embed(model.esmc, model.e1, _job("WARCK"), key=0, config=model.config, precision="fp32")
    for lm_input in ("soft", "hard"):
        got_e1, got_esmc = _make_loss(
            templates, PLDDTLoss(), sampling_steps=1, lm_input=lm_input
        ).language_model_states(jnp.asarray(one_hot_sequence("WARCK")))
        np.testing.assert_allclose(np.asarray(got_e1), ref_e1, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(got_esmc), ref_esmc, atol=1e-5, rtol=1e-5)


def test_hard_lm_drops_plm_gradients_while_keeping_restype_gradients(templates):
    obj = (
        BinderTargetContact(contact_distance=20.0)
        + WithinBinderContact()
        + BinderTargetPAE()
        + IPTMLoss()
        + PLDDTLoss()
    )
    x, key = soft_probabilities("WARCK"), jax.random.key(0)
    grads = [
        jax.grad(
            lambda p, lm=lm: _make_loss(
                templates, obj, sampling_steps=2, coordinate_gradients=False, remat=False, lm_input=lm
            ).evaluate_one(p, key=key)[0]
        )(x)
        for lm in ("soft", "hard")
    ]
    assert not np.allclose(np.asarray(grads[0]), np.asarray(grads[1]), atol=1e-6)


def test_combined_backbone_and_helix_loss_with_confidence_model(templates):
    loss = _make_loss(
        templates,
        BackboneLoss(scale=1e-3) + HelixLoss(),
        ligand=None,
        sampling_steps=2,
        coordinate_gradients=True,
        remat=True,
        lm_input="soft",
    )
    val, grad = jax.value_and_grad(lambda p: loss.evaluate_one(p, key=jax.random.key(2))[0])(
        soft_probabilities("WARCK")
    )
    assert np.isfinite(float(val))
    assert float(jnp.linalg.norm(grad)) > 1e-6
