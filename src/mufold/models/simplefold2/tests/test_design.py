import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Assembly, Ligand, Protein
from mufold.alphabet import AMINO_ACIDS
from mufold.design import (
    BinderTargetContact,
    BinderTargetPAE,
    HelixLoss,
    IPTMLoss,
    OutputLoss,
    PLDDTLoss,
    WithinBinderContact,
    batched_simplex_APGM,
)
from mufold.design.outputs import OutputRequirements
from mufold.design.validation import check_batch_independence, check_directional_derivatives, tangent_direction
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


@pytest.fixture(autouse=True, scope="module")
def highest_precision():
    with jax.default_matmul_precision("highest"):
        yield


@functools.cache
def _tiny_bundle():
    e1 = tiny_e1_model(seed=4).prestacked()
    esmc = spread_tree(
        EsmcModel(EsmcConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=3), key=jax.random.key(5)),
        seed=5,
        std=0.1,
    ).prestacked()
    fold = prepare(tiny_model(seed=3))
    model = eqx.tree_at(lambda m: (m.esmc, m.e1), fold, (esmc, e1), is_leaf=lambda x: x is None)
    conf = tiny_confidence_model(seed=6)
    return model, conf


@pytest.fixture(scope="module")
def templates():
    return build_atom_templates()


def _job(binder="WARCK", target="DCEN", *, ligand="ATP", binder_first=False):
    entries = [Protein(binder, ids="B"), Protein(target, ids="T")]
    entries = entries if binder_first else entries[::-1]
    return features_for_job(Assembly((*entries, *((Ligand(ligand, ids="L"),) if ligand else ()))))


def _probs(sequence: str) -> jax.Array:
    return jax.nn.one_hot(jnp.asarray([AMINO_ACIDS.index(a) for a in sequence]), 20)


def _interior(sequence: str) -> jax.Array:
    return 0.8 * _probs(sequence) + 0.01


class BackboneLoss(OutputLoss):
    @property
    def requires_structure(self):
        return True

    @property
    def requirements(self):
        return OutputRequirements(backbone=True, coordinate_gradients=True)

    def __call__(self, sequence, output, *, key):
        del sequence, key
        val = jnp.square(output.backbone_coordinates * 1e-3).mean()
        return val, {"backbone": val}


@pytest.mark.parametrize("binder_first", [False, True])
def test_refreshed_atoms_match_native_features_for_every_residue(templates, binder_first):
    sequence = AMINO_ACIDS + "W"
    base = _job("G" * len(sequence), binder_first=binder_first)
    native = _job(sequence, binder_first=binder_first)
    feats = SimpleFold2DesignFeatures(base, binder_rows_of_chain(base, "B"), templates=templates)
    f = eqx.filter_jit(lambda df, p: df(p))(feats, _probs(sequence))

    real = np.asarray(f["atom_pad_mask"][0], bool)
    assert real.sum() == native.n_atom
    layout = np.flatnonzero(real)
    for name in (
        "ref_pos",
        "ref_element",
        "ref_charge",
        "ref_atom_name_chars",
        "ref_space_uid",
        "atom_to_token_map",
        "atom_to_tokatom_idx",
    ):
        np.testing.assert_array_equal(np.asarray(f[name][0])[real], native.features[name], err_msg=name)
    np.testing.assert_array_equal(
        layout[native.features["token_rep_atom_idxs"]], np.asarray(f["token_rep_atom_idxs"][0])
    )
    np.testing.assert_array_equal(np.asarray(f["restype"][0]), native.features["restype"])
    assert not np.asarray(f["ref_pos"][0])[~real].any()


def test_plm_one_hot_matches_native_embed(templates):
    model, conf = _tiny_bundle()
    sequence = "WARCK"
    base = _job("G" * len(sequence))
    native = _job(sequence)
    feats = SimpleFold2DesignFeatures(base, binder_rows_of_chain(base, "B"), templates=templates, straight_through=())

    ref_e1, ref_esmc = embed(model.esmc, model.e1, native, key=0, config=model.config, precision="fp32")
    for lm_input in ("soft", "hard"):
        loss = SimpleFold2DesignLoss(
            model,
            feats,
            confidence_model=conf,
            output_loss=PLDDTLoss(),
            sampling_steps=1,
            kernel="xla",
            trunk_precision="fp32",
            lm_input=lm_input,
        )
        got_e1, got_esmc = loss.language_model_states(_probs(sequence))
        np.testing.assert_allclose(np.asarray(got_e1), ref_e1, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(got_esmc), ref_esmc, atol=1e-5, rtol=1e-5)


def test_confidence_and_distogram_gradients_match_finite_differences(templates):
    model, conf = _tiny_bundle()
    base = _job("GGGGG", target="DCEN", ligand="ATP")
    feats = SimpleFold2DesignFeatures(base, binder_rows_of_chain(base, "B"), templates=templates, straight_through=())
    objective = (
        BinderTargetContact(contact_distance=20.0)
        + WithinBinderContact()
        + BinderTargetPAE()
        + IPTMLoss()
        + PLDDTLoss()
    )
    loss_no_remat = SimpleFold2DesignLoss(
        model,
        feats,
        confidence_model=conf,
        output_loss=objective,
        sampling_steps=2,
        coordinate_gradients=False,
        remat=False,
        kernel="xla",
        trunk_precision="fp32",
        lm_input="soft",
    )
    loss_remat = SimpleFold2DesignLoss(
        model,
        feats,
        confidence_model=conf,
        output_loss=objective,
        sampling_steps=2,
        coordinate_gradients=False,
        remat=True,
        kernel="xla",
        trunk_precision="fp32",
        lm_input="soft",
    )
    x = _interior("WARCK")
    key = jax.random.key(0)
    v1, g1 = jax.value_and_grad(lambda p: loss_no_remat.evaluate_one(p, key=key)[0])(x)
    v2, g2 = jax.value_and_grad(lambda p: loss_remat.evaluate_one(p, key=key)[0])(x)
    assert np.isfinite(float(v1))
    assert float(jnp.linalg.norm(g1)) > 1e-6
    np.testing.assert_allclose(float(v1), float(v2), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(g1), np.asarray(g2), atol=1e-4, rtol=1e-4)

    direction = tangent_direction(jax.random.normal(jax.random.key(11), x.shape))
    check_directional_derivatives(
        lambda p: loss_no_remat.evaluate_one(p, key=key)[0],
        x,
        g1,
        direction,
        epsilons=(1e-3,),
        rtol=2e-2,
        atol=1e-3,
    )

    # Hard LM drops PLM gradients while keeping restype gradients.
    loss_hard = SimpleFold2DesignLoss(
        model,
        feats,
        confidence_model=conf,
        output_loss=objective,
        sampling_steps=2,
        coordinate_gradients=False,
        remat=False,
        kernel="xla",
        trunk_precision="fp32",
        lm_input="hard",
    )
    _, g_hard = jax.value_and_grad(lambda p: loss_hard.evaluate_one(p, key=key)[0])(x)
    assert not np.allclose(np.asarray(g1), np.asarray(g_hard), atol=1e-6)


def test_coordinate_gradients_through_flow_sampler_match_finite_differences(templates):
    model, conf = _tiny_bundle()
    base = _job("GGGGG", target="DCEN", ligand=None)
    feats = SimpleFold2DesignFeatures(base, binder_rows_of_chain(base, "B"), templates=templates, straight_through=())

    # Without confidence_model, confidence and distogram losses are rejected cleanly.
    with pytest.raises(ValueError, match="does not support required outputs"):
        SimpleFold2DesignLoss(model, feats, output_loss=PLDDTLoss(), kernel="xla", trunk_precision="fp32")
    with pytest.raises(ValueError, match="does not support required outputs"):
        SimpleFold2DesignLoss(model, feats, output_loss=HelixLoss(), kernel="xla", trunk_precision="fp32")

    # Coordinate-reading losses require coordinate_gradients=True.
    with pytest.raises(ValueError, match="coordinate_gradients=True"):
        SimpleFold2DesignLoss(
            model, feats, output_loss=BackboneLoss(), coordinate_gradients=False, kernel="xla", trunk_precision="fp32"
        )

    # Pure structure loss works without confidence_model.
    loss_no_conf = SimpleFold2DesignLoss(
        model,
        feats,
        output_loss=BackboneLoss(),
        sampling_steps=2,
        coordinate_gradients=True,
        remat=True,
        kernel="xla",
        trunk_precision="fp32",
        lm_input="soft",
    )
    x = _interior("WARCK")
    key = jax.random.key(2)
    val, grad = jax.value_and_grad(lambda p: loss_no_conf.evaluate_one(p, key=key)[0])(x)
    assert np.isfinite(float(val))
    assert float(jnp.linalg.norm(grad)) > 1e-6

    direction = tangent_direction(jax.random.normal(jax.random.key(13), x.shape))
    check_directional_derivatives(
        lambda p: loss_no_conf.evaluate_one(p, key=key)[0],
        x,
        grad,
        direction,
        epsilons=(5e-3, 2e-3),
        rtol=2e-2,
        atol=1e-3,
    )

    # Combined backbone + helix (distogram) loss works with confidence_model and coordinate_gradients=True.
    loss_helix = SimpleFold2DesignLoss(
        model,
        feats,
        confidence_model=conf,
        output_loss=BackboneLoss() + HelixLoss(),
        sampling_steps=2,
        coordinate_gradients=True,
        remat=True,
        kernel="xla",
        trunk_precision="fp32",
        lm_input="soft",
    )
    h_val, h_grad = jax.value_and_grad(lambda p: loss_helix.evaluate_one(p, key=key)[0])(x)
    assert np.isfinite(float(h_val))
    assert float(jnp.linalg.norm(h_grad)) > 1e-6


def test_batch_independence_and_apgm_step(templates):
    model, conf = _tiny_bundle()
    base = _job("GGGG", target="DCE", ligand=None)
    feats = SimpleFold2DesignFeatures(base, binder_rows_of_chain(base, "B"), templates=templates, straight_through=())
    loss = SimpleFold2DesignLoss(
        model,
        feats,
        confidence_model=conf,
        output_loss=BinderTargetContact(contact_distance=20.0) + PLDDTLoss(),
        sampling_steps=1,
        coordinate_gradients=False,
        remat=False,
        kernel="xla",
        trunk_precision="fp32",
        lm_input="soft",
    )
    xs = jnp.stack([_interior("WARC"), _interior("KLMN")])
    keys = jax.random.split(jax.random.key(7), 2)
    check_batch_independence(loss, xs, keys)

    x_final, x_best, *_ = batched_simplex_APGM(loss_function=loss, x=xs, n_steps=2, stepsize=0.1, key=jax.random.key(9))
    for out in (x_final, x_best):
        assert out.shape == xs.shape
        assert np.isfinite(np.asarray(out)).all()
        np.testing.assert_allclose(np.asarray(out.sum(axis=-1)), 1.0, atol=1e-5)
