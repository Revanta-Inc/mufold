import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Assembly, Ligand, Protein
from mufold.design import (
    AMINO_ACIDS,
    BinderTargetContact,
    IPTMLoss,
    PLDDTLoss,
    WithinBinderContact,
    batch_value_and_grad,
)
from mufold.design.validation import (
    check_batch_independence,
    check_directional_derivatives,
    check_native_parity,
    tangent_direction,
)
from mufold.models.protenix2.data import features_for_job
from mufold.models.protenix2.design import ProtenixDesignLoss
from mufold.models.protenix2.design_features import ProtenixDesignFeatures, build_atom_templates
from mufold.models.protenix2.inputs import model_inputs
from mufold.models.protenix2.model.protenix import draw_trunk
from mufold.models.protenix2.tests._tiny import needs_store, tiny_model

pytestmark = needs_store

TARGET_MSA = ">q\nMKTAYIAKQ\n>a\nMKTAYLAKQ\n>b\nMRTAYIAK-\n"


def job(binder: str = "WWWG", *, with_msa: bool = True):
    target = Protein("MKTAYIAKQ", unpaired_msa=TARGET_MSA if with_msa else None)
    return features_for_job(Assembly((target, Protein(binder), Ligand("ATP")), name="design"), ref_pos_augment=False)


def probabilities(sequence: str) -> jax.Array:
    return jax.nn.one_hot(jnp.asarray([AMINO_ACIDS.index(a) for a in sequence]), 20)


def binder_rows(features: dict) -> np.ndarray:
    return np.flatnonzero(np.asarray(features["asym_id"]) == 1)


@pytest.fixture(scope="module")
def templates():
    return build_atom_templates()


def test_a_hard_sequence_gives_the_native_features_and_trunk(templates) -> None:
    base, native = job("WWWG"), job("AGCW")
    features = ProtenixDesignFeatures(base, binder_rows(base.features), templates=templates)
    loss = ProtenixDesignLoss(
        tiny_model(), features, output_loss=BinderTargetContact(), augment_geometry=False, trunk_precision="fp32"
    )
    designed = features(probabilities("AGCW"))
    reference = model_inputs(native.features)
    n_atom = native.n_atom
    for name in ("ref_pos", "ref_mask", "ref_element", "ref_charge", "atom_to_token_idx", "atom_to_tokatom_idx"):
        np.testing.assert_allclose(np.asarray(designed[name])[:n_atom], np.asarray(reference[name]), err_msg=name)
    np.testing.assert_array_equal(np.asarray(designed["msa"].argmax(-1)), np.asarray(reference["msa"]))
    np.testing.assert_allclose(np.asarray(designed["profile"]), np.asarray(reference["profile"]), atol=1e-6)

    @eqx.filter_jit
    def trunks(loss, reference, p):
        _, actual = loss.trunk(p, key=jax.random.key(0))
        draws = draw_trunk(
            jax.random.key(0),
            loss.model.config,
            reference["msa_row_mask"],
            n_cycle=1,
            mc_dropout=False,
            msa_sampling=False,
        )
        expected = loss.model.embed_trunk(reference, draws, n_cycle=1, trimul_kernel="xla", triattn_kernel="xla")
        return actual, expected

    actual, expected = trunks(loss, reference, probabilities("AGCW"))
    check_native_parity(actual, expected)


def test_query_rows_change_and_target_homologs_do_not(templates) -> None:
    base = job()
    rows = binder_rows(base.features)
    features = ProtenixDesignFeatures(base, rows, templates=templates)
    f = features.sequence_features(probabilities("ACDE"))
    msa = np.asarray(f["msa"])
    query = np.asarray(features.query_entries)[:, 0]
    np.testing.assert_allclose(
        msa[query][:, rows].argmax(-1), np.tile([AMINO_ACIDS.index(a) for a in "ACDE"], (query.sum(), 1))
    )
    target = np.setdiff1d(np.arange(len(f["restype"])), rows)
    np.testing.assert_array_equal(msa[:, target], np.asarray(features.features["msa"])[:, target])


def _design_batch(templates, objective):
    base = job()
    features = ProtenixDesignFeatures(base, binder_rows(base.features), templates=templates, straight_through=())
    loss = ProtenixDesignLoss(
        tiny_model(),
        features,
        output_loss=objective,
        augment_geometry=False,
        sampling_steps=2,
        kernel="xla",
        trunk_precision="fp32",
    )
    x = jnp.stack([0.8 * probabilities("AGWD") + 0.01, 0.8 * probabilities("GWAK") + 0.01])
    return features, loss, x, jax.random.split(jax.random.key(1), 2)


def test_batch_gradients_are_finite_and_independent(templates, on_cpu) -> None:
    features, loss, x, keys = _design_batch(templates, BinderTargetContact() + 0.2 * WithinBinderContact())
    (_, _), grad = batch_value_and_grad(loss, x, keys)
    assert np.isfinite(grad).all()
    assert np.all(np.linalg.norm(grad, axis=-1) > 0)
    parallel = ProtenixDesignLoss(
        loss.model,
        features,
        output_loss=loss.output_loss,
        augment_geometry=False,
        batch_size=None,
        kernel="xla",
        trunk_precision="fp32",
    )
    check_batch_independence(loss, x, keys, alternative=parallel)


def test_gradient_matches_a_directional_difference(templates, on_cpu) -> None:
    _, loss, x, keys = _design_batch(templates, BinderTargetContact() + 0.2 * WithinBinderContact())
    (_, _), grad = batch_value_and_grad(loss, x, keys)
    evaluate = eqx.filter_jit(lambda loss, x, keys: loss(x, key=keys)[0].sum())
    check_directional_derivatives(
        lambda p: evaluate(loss, p, keys),
        x,
        grad,
        tangent_direction(grad),
        epsilons=(0.03,),
        preserve_argmax=True,
        rtol=0.01,
        atol=1e-4,
    )


def test_confidence_objectives_reach_the_sequence(templates, on_cpu) -> None:
    _, loss, x, keys = _design_batch(templates, PLDDTLoss() + IPTMLoss())
    (values, _), grad = batch_value_and_grad(loss, x, keys)
    assert np.isfinite(np.asarray(values)).all()
    assert np.isfinite(grad).all()
    assert np.all(np.linalg.norm(grad, axis=-1) > 0)


def test_binder_homologs_are_rejected(templates) -> None:
    spec = Assembly((Protein("MKTAYIAKQ"), Protein("WWWGKL", unpaired_msa=">q\nWWWGKL\n>h\nWWWAKL\n")), name="homolog")
    base = features_for_job(spec, ref_pos_augment=False)
    with pytest.raises(ValueError, match="query copies and gaps"):
        ProtenixDesignFeatures(base, binder_rows(base.features), templates=templates)


def test_straight_through_inputs_read_the_rounded_sequence_with_the_soft_gradient(templates) -> None:
    from mufold.soft import rounded

    base = job("WWWG")
    rows = binder_rows(base.features)
    p = jax.nn.softmax(jax.random.normal(jax.random.key(0), (len(rows), 20)), -1)
    plain = ProtenixDesignFeatures(base, rows, templates=templates, straight_through=())
    soft, hard = plain.sequence_features(p), plain.sequence_features(rounded(p))
    keys = {"residues": "restype", "alignment": "msa", "profile": "profile"}
    for names in (("profile",), ("residues", "alignment"), ("residues", "alignment", "profile")):
        mixed = ProtenixDesignFeatures(base, rows, templates=templates, straight_through=names)
        found = mixed.sequence_features(p)
        for name, key in keys.items():
            np.testing.assert_allclose(found[key], (hard if name in names else soft)[key], atol=1e-6)
            weights = jax.random.normal(jax.random.key(1), soft[key].shape)

            def linear(q, features=mixed, key=key, weights=weights):
                return (features.sequence_features(q)[key] * weights).sum()

            def reference(q, key=key, weights=weights):
                return (plain.sequence_features(q)[key] * weights).sum()

            np.testing.assert_allclose(jax.grad(linear)(p), jax.grad(reference)(p), atol=1e-5)
    with pytest.raises(ValueError, match="unknown sequence inputs"):
        ProtenixDesignFeatures(base, rows, templates=templates, straight_through=("atoms",))
