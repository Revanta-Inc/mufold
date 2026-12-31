import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold import Assembly, Ligand, Protein
from mufold.design import (
    BinderTargetContact,
    EvaluationOptions,
    OutputRequirements,
    WithinBinderContact,
    batch_value_and_grad,
    optimize_then_sharpen,
)
from mufold.design.validation import check_directional_derivatives, check_native_parity, tangent_direction
from mufold.models.mpnn.design import InverseFoldingSequenceRecovery
from mufold.models.mpnn.model import DEFAULT_WEIGHTS, MPNN
from mufold.models.promera.config import InferenceConfig, PairformerConfig
from mufold.models.promera.data import features_for_job
from mufold.models.promera.data.conditioning import DistanceConditioning
from mufold.models.promera.design import PromeraDesignLoss
from mufold.models.promera.design_features import PromeraDesignFeatures, build_atom_templates
from mufold.models.promera.inference import predict, prepare
from mufold.models.promera.model.promera import subsample_msa
from mufold.models.promera.tests._tiny import needs_store, tiny_model
from mufold.tests._helpers import one_hot_sequence, soft_probabilities
from mufold.weights import repo_path

pytestmark = needs_store


class _CenteredRNG:
    def randn(self, *shape):
        return np.zeros(shape)

    def normal(self, *, size):
        return np.array([0.0, 0.0, 0.0, 1.0])


def _oh(seq: str) -> jax.Array:
    return jnp.asarray(one_hot_sequence(seq), dtype=jnp.float32)


def _featurize(*entries):
    built = features_for_job(Assembly(entries), rng=_CenteredRNG())  # ty: ignore[invalid-argument-type]
    return built.features, built.host


@pytest.fixture(scope="module")
def templates():
    return build_atom_templates()


@pytest.fixture(scope="module")
def model():
    return prepare(tiny_model(seed=10, contact_pairformer=PairformerConfig(num_blocks=0)))


def test_subsample_msa_preserves_argmax_parity(templates):
    feats, host = _featurize(Protein("DC", ids="T", unpaired_msa=""), Protein("WWW", ids="B", unpaired_msa=""))
    feats["msa"] = np.vstack([feats["msa"][0], feats["msa"][0], np.array([2, 3, 0, 0, 0])])
    for name in ("msa_mask", "msa_paired", "has_deletion", "deletion_value"):
        feats[name] = np.repeat(feats[name][:1], 3, axis=0)
    df = PromeraDesignFeatures(feats, np.arange(2, 5), atom_names=host["ref_atom_name"], templates=templates)
    subset = subsample_msa(df(soft_probabilities("AGW")), 2, jax.random.key(2))
    np.testing.assert_array_equal(subset["msa_probabilities"].argmax(-1), subset["msa"])


def test_ligand_atoms_match_native_and_condition_the_trunk(model, templates):
    t, l = Protein("C", ids="T", unpaired_msa=""), Ligand("ATP", ids="L")
    feats, host = _featurize(t, l, Protein("XXX", ids="B", unpaired_msa=""))
    native, exp = _featurize(t, l, Protein("AGW", ids="B", unpaired_msa=""))
    df = PromeraDesignFeatures(
        feats, np.flatnonzero(host["asym_id_"] == "B"), atom_names=host["ref_atom_name"], templates=templates
    )
    f, n = df(_oh("AGW")), len(exp["ref_pos"])
    lig = exp["atom_is_ligand"].astype(bool)
    assert lig.any()
    assert np.unique(exp["ref_space_uid"][lig]).size == 1
    for k in (
        "ref_pos",
        "ref_element",
        "ref_charge",
        "ref_hydrogens",
        "ref_atom_name_chars",
        "atom_to_token",
        "ref_space_uid",
    ):
        np.testing.assert_allclose(f[k][:n], native[k][:n], atol=1e-6, err_msg=k)
    for k in ("token_to_rep_atom", "restype", "profile", "msa", "token_bonds", "is_std", "frames_mask"):
        np.testing.assert_array_equal(f[k], native[k], err_msg=k)
    for k in ("atom_is_ligand", "atom_is_std", "atom_is_protein"):
        np.testing.assert_array_equal(f[k][:n], native[k][:n].astype(bool), err_msg=k)
    assert not f["frames_mask"][df.ligand_tokens].any()

    loss = PromeraDesignLoss(
        model,
        df,
        output_loss=BinderTargetContact(),
        evaluation=EvaluationOptions(recycling_steps=0),
        augment_geometry=False,
        trunk_precision="fp32",
    )
    ref, actual, expected = eqx.filter_jit(
        lambda m, p, nf: (
            *m.trunk(p, key=jax.random.key(0)),
            m.model.pairformer_forward(nf, 1, key=jax.random.key(0), kernel="xla"),
        )
    )(loss, _oh("AGW"), jax.tree.map(jnp.asarray, native))
    check_native_parity(actual, expected)
    out = loss.output(
        (ref, actual),
        jnp.ones((df.atom_capacity, 3)),
        requirements=OutputRequirements(distogram=True, backbone=True, coordinates=True),
    )
    assert out.backbone_mask is not None
    np.testing.assert_array_equal(
        out.backbone_mask, jnp.broadcast_to(~df.ligand_tokens[:, None], out.backbone_mask.shape)
    )
    assert np.all(np.asarray(out.backbone_coordinates)[np.asarray(df.ligand_tokens)] == 0)
    grad = jax.grad(lambda p: loss.trunk(p, key=jax.random.key(0))[1].distogram_logits.sum())(_oh("AGW"))
    assert np.isfinite(grad).all()
    assert np.any(grad)


def test_mpnn_recovery_and_sharpening(model, templates):
    if not exists(repo_path("mpnn", DEFAULT_WEIGHTS["protein_mpnn"])):
        pytest.skip("converted ProteinMPNN checkpoint required for recovery integration")
    feats, host = _featurize(Protein("DC", ids="T", unpaired_msa=""), Protein("WWW", ids="B", unpaired_msa=""))
    df = PromeraDesignFeatures(
        feats, np.arange(2, 5), atom_names=host["ref_atom_name"], templates=templates, straight_through=()
    )
    recovery = InverseFoldingSequenceRecovery(MPNN.from_checkpoint("protein_mpnn"), num_samples=2, jacobi_iterations=2)
    ev = EvaluationOptions(sampling_steps=2)
    loss = PromeraDesignLoss(model, df, output_loss=recovery, augment_geometry=False, evaluation=ev)
    p, key = soft_probabilities("AGW")[None], jax.random.key(2)
    keys = jax.random.split(key, 1)
    (value, _), gradient = batch_value_and_grad(loss, p, keys)

    @eqx.filter_jit
    def target(m, q, k):
        fk, sk, lk = m.evaluation.keys(k)
        st = m.trunk(q, key=fk)
        return m.terms.recovery_target(
            m.output(st, m.sample(st, key=sk)[0], requirements=recovery.requirements), key=m.evaluation.loss_keys(lk)[0]
        )

    rec = target(loss, p[0], keys[0])
    np.testing.assert_allclose(rec.sum(-1), 1)
    np.testing.assert_allclose(value[0], -(rec * p[0]).sum(-1).mean())
    np.testing.assert_allclose(gradient[0], -rec / 3)
    comb = PromeraDesignLoss(
        model,
        df,
        output_loss=2 * BinderTargetContact() + WithinBinderContact() + 5 * recovery,
        augment_geometry=False,
        evaluation=ev,
    )
    for arr in optimize_then_sharpen(comb, p, key=key, soft_steps=1, sharpen_steps=1):
        assert np.isfinite(arr).all()
        assert np.all(arr >= 0)
        np.testing.assert_allclose(arr.sum(-1), 1, atol=1e-6)


@pytest.mark.parametrize("scope", ["target", "binder", "chains", "complex"])
def test_native_conditioned_prediction(model, templates, scope):
    feats, host = _featurize(Protein("DC", ids="T", unpaired_msa=""), Protein("XXX", ids="B", unpaired_msa=""))
    binder = np.arange(5) >= 2
    valid = ~binder if scope == "target" else binder if scope == "binder" else np.ones(5, bool)
    pairs = binder[:, None] == binder[None, :] if scope == "chains" else None
    cond = DistanceConditioning(
        np.array([[0, 0, 0], [9, 0, 0], [0, 4, 0], [4, 4, 0], [8, 4, 0]]), valid, pair_mask=pairs
    )
    feats |= cond.features(5)
    df = PromeraDesignFeatures(
        feats, np.arange(2, 5), atom_names=host["ref_atom_name"], templates=templates, straight_through=()
    )
    for seq in ("AGW", "WGA"):
        ref = df(_oh(seq), key=jax.random.key(5))
        for k in ("distogram_emb", "distogram_mask"):
            np.testing.assert_array_equal(ref[k], feats[k])
    loss = PromeraDesignLoss(
        model,
        df,
        output_loss=BinderTargetContact(),
        evaluation=EvaluationOptions(recycling_steps=0),
        augment_geometry=False,
        trunk_precision="fp32",
    )
    _, trunk = eqx.filter_jit(lambda m: m.trunk(_oh("AGW"), key=jax.random.key(0)))(loss)
    res = predict(
        model,
        Assembly((Protein("DC", ids="T", unpaired_msa=""), Protein("AGW", ids="B", unpaired_msa=""))),
        key=jax.random.key(0),
        conditioning=cond,
        cfg=InferenceConfig(recycling_steps=0, diffusion_steps=2, diffusion_samples=1),
        kernel="xla",
        precision="fp32",
    )
    np.testing.assert_allclose(res.distogram_logits, trunk.distogram_logits, atol=1e-6)
    assert np.isfinite(res.coords).all()
    plain = eqx.tree_at(lambda f: f.features.features["distogram_mask"], loss, jnp.zeros((5, 5), bool))
    _, uncond = eqx.filter_jit(lambda m: m.trunk(_oh("AGW"), key=jax.random.key(0)))(plain)
    assert not np.allclose(trunk.z, uncond.z)
    x, keys = soft_probabilities("AGW")[None], jax.random.split(jax.random.key(1), 1)
    (_, _), grad = batch_value_and_grad(loss, x, keys)
    fwd = eqx.filter_jit(lambda m, p, k: m(p, key=k)[0].sum())
    check_directional_derivatives(lambda p: fwd(loss, p, keys), x, grad, tangent_direction(grad), preserve_argmax=True)
