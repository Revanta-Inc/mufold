import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Assembly, Ligand, Protein
from mufold.design import BinderTargetContact, BinderTargetPAE, IPTMLoss, PLDDTLoss, WithinBinderContact
from mufold.design.optimizers import batch_value_and_grad
from mufold.design.validation import check_directional_derivatives, tangent_direction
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
from mufold.models.simplefold2.model.e1 import E1Model
from mufold.models.simplefold2.model.plm import e1_layers_from_plan, esmc_layers_from_plan, split_plan
from mufold.models.simplefold2.tests._tiny import spread_tree, tiny_confidence_model, tiny_e1_model, tiny_model
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.tests._helpers import BackboneLoss, one_hot_sequence, record_token_shapes, soft_probabilities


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


def _job(binder):
    return features_for_job(Assembly((Protein("DCEN", ids="T"), Protein(binder, ids="B"), Ligand("ATP", ids="L"))))


def _make_loss(templates, objective, *, kernel="xla", **kw):
    model, conf = _bundle()
    base = _job("GGGGG")
    feats = SimpleFold2DesignFeatures(base, binder_rows_of_chain(base, "B"), templates=templates, straight_through=())
    return SimpleFold2DesignLoss(
        model, feats, confidence_model=conf, output_loss=objective, kernel=kernel, trunk_precision="fp32", **kw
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


@pytest.mark.parametrize(
    "objective",
    [BackboneLoss(), BinderTargetContact(contact_distance=20.0) + PLDDTLoss() + BinderTargetPAE()],
    ids=["backbone", "confidence"],
)
def test_gradient_on_the_active_backend_matches_finite_differences(templates, objective):
    x, keys = soft_probabilities("WARCK")[None], jax.random.split(jax.random.key(2), 1)
    with jax.default_device(None):
        loss = _make_loss(templates, objective, kernel="auto", sampling_steps=2, coordinate_gradients=True)
        grad = batch_value_and_grad(loss, x, keys)[1]
        check_directional_derivatives(
            lambda p: batch_value_and_grad(loss, p, keys)[0][0][0], x, grad, tangent_direction(grad), rtol=0.01
        )


def test_fixed_chain_plm_cache_trims_msa_handles_monomer_and_cpu_bf16(templates, monkeypatch, on_cpu):
    model, conf = _bundle()
    # Target (12 aa + 1 MSA homolog) is much longer than binder (5 aa), testing E1 MSA gather + length trimming.
    msa_asm = Assembly(
        (
            Protein("DCENAKLMNPQR", ids="T", unpaired_msa=">q\nDCENAKLMNPQR\n>h1\nDCENAKLMNPQA\n"),
            Protein("GGGGG", ids="B"),
            Ligand("ATP", ids="L"),
        )
    )
    msa_job = features_for_job(msa_asm)
    feats = SimpleFold2DesignFeatures(
        msa_job, binder_rows_of_chain(msa_job, "B"), templates=templates, straight_through=()
    )
    esmc_calls = record_token_shapes(monkeypatch, EsmcModel)
    e1_calls = record_token_shapes(monkeypatch, E1Model)

    loss = SimpleFold2DesignLoss(
        model, feats, confidence_model=conf, output_loss=PLDDTLoss(), kernel="xla", trunk_precision="fp32"
    )
    assert esmc_calls == [(1, 14)]  # T (12+2) once in __init__
    assert e1_calls == [(1, 32)]  # T query (12+4) + homolog (12+4) once in __init__

    esmc_calls.clear()
    e1_calls.clear()
    p_soft = soft_probabilities("WARCK")
    got_e1, got_esmc = loss.language_model_states(p_soft)
    assert esmc_calls == [(1, 7)]  # B (5+2) trimmed from 14
    assert e1_calls == [(1, 9)]  # B (5+4) trimmed from 32

    ref_e1 = e1_layers_from_plan(
        model.e1,
        feats.e1_plan,
        n_tokens=feats.n_tokens,
        soft_tokens=feats.e1_tokens(p_soft, soft=True),
        precision="fp32",
    )
    ref_esmc = esmc_layers_from_plan(
        model.esmc,
        feats.esmc_plan,
        n_tokens=feats.n_tokens,
        soft_tokens=feats.esmc_tokens(p_soft, soft=True),
        precision="fp32",
    )
    np.testing.assert_allclose(np.asarray(got_e1), np.asarray(ref_e1), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(got_esmc), np.asarray(ref_esmc), atol=1e-5, rtol=1e-5)

    # trunk_precision="bf16" stays constructible and callable on XLA CPU (matching ESMFold2/Promera2).
    bf_loss = SimpleFold2DesignLoss(
        model, feats, confidence_model=conf, output_loss=PLDDTLoss(), kernel="xla", trunk_precision="bf16"
    )
    assert np.isfinite(np.asarray(bf_loss.language_model_states(p_soft)[0])).all()

    # Monomer skips fixed-chain PLM calls entirely; empty binder_b is rejected.
    solo_job = features_for_job(Assembly((Protein("GGGGG", ids="B"),)))
    solo_feats = SimpleFold2DesignFeatures(solo_job, binder_rows_of_chain(solo_job, "B"), templates=templates)
    esmc_calls.clear()
    e1_calls.clear()
    solo_loss = SimpleFold2DesignLoss(
        model, solo_feats, confidence_model=conf, output_loss=PLDDTLoss(), kernel="xla", trunk_precision="fp32"
    )
    assert esmc_calls == []
    assert e1_calls == []
    assert solo_loss.fixed_esmc_states is None
    assert solo_loss.fixed_e1_states is None
    with pytest.raises(ValueError, match="mutable binder rows"):
        split_plan(feats.esmc_plan._replace(binder_b=jnp.empty((0,), jnp.int32)))
