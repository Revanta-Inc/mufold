from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from biotite.structure import Atom, array
from tensorferry import exists

from mufold import Assembly, Protein
from mufold.design import BinderTargetContact
from mufold.models.boltz2.config import (
    Boltz2Config,
    ConfidenceConfig,
    Dims,
    EmbedderConfig,
    MSAConfig,
    PairformerConfig,
    ScoreModelConfig,
    TemplateConfig,
)
from mufold.models.boltz2.data import const
from mufold.models.boltz2.data.features import features_for_job
from mufold.models.boltz2.data.mols import default_store_path
from mufold.models.boltz2.data.templates import Template
from mufold.models.boltz2.design import BoltzDesignLoss, sequence_features
from mufold.models.boltz2.model.boltz2 import Boltz2
from mufold.models.boltz2.model.encoders import token_atom_features
from mufold.models.boltz2.model.pairformer import PairformerModule
from mufold.models.boltz2.model.trunk import MSAModule


def features():
    ids = jnp.array([[2, 3, 4, 5, 6, 7], [1, 1, 1, 8, 9, 10]])
    return {
        "msa": ids,
        "res_type": jax.nn.one_hot(ids[0], 33),
        "profile": jax.nn.one_hot(ids, 33).mean(0),
        "has_deletion": jnp.zeros_like(ids),
        "deletion_value": jnp.zeros_like(ids),
        "msa_paired": jnp.ones_like(ids),
    }


def test_features_replace_query_and_profile_without_changing_target():
    f = features()
    p = jnp.full((3, 20), 0.05)
    out = sequence_features(f, p, jnp.arange(3))
    np.testing.assert_allclose(out["profile"], out["msa_probabilities"].mean(0), atol=1e-7)
    np.testing.assert_array_equal(out["res_type"][3:], f["res_type"][3:])
    np.testing.assert_array_equal(out["msa_probabilities"][1], jax.nn.one_hot(f["msa"][1], 33))
    np.testing.assert_allclose(out["res_type"].sum(-1), 1, atol=2e-7)
    np.testing.assert_array_equal(f["res_type"], jax.nn.one_hot(f["msa"][0], 33))


def test_straight_through_inputs_read_the_rounded_sequence_with_the_soft_gradient():
    from mufold.soft import rounded

    f = features()
    rows = jnp.arange(3)
    p = jax.nn.softmax(jax.random.normal(jax.random.key(0), (3, 20)), -1)
    soft, hard = sequence_features(f, p, rows), sequence_features(f, rounded(p), rows)
    keys = {"residues": "res_type", "alignment": "msa_probabilities", "profile": "profile"}
    for names in (("profile",), ("residues", "alignment"), ("residues", "alignment", "profile")):
        found = sequence_features(f, p, rows, names)
        for name, key in keys.items():
            np.testing.assert_allclose(found[key], (hard if name in names else soft)[key], atol=1e-6)
            weights = jax.random.normal(jax.random.key(1), soft[key].shape)

            def linear(q, names=names, key=key, weights=weights):
                return (sequence_features(f, q, rows, names)[key] * weights).sum()

            def reference(q, key=key, weights=weights):
                return (sequence_features(f, q, rows)[key] * weights).sum()

            np.testing.assert_allclose(jax.grad(linear)(p), jax.grad(reference)(p), atol=1e-5)
    with pytest.raises(ValueError, match="unknown sequence inputs"):
        sequence_features(f, p, rows, ("atoms",))


def test_soft_msa_parity_and_directional_gradient():
    model = MSAModule(8, 8, 8, 1, 4, 2, key=jax.random.key(1))
    f = features()
    emb = jnp.zeros((6, 8))
    hard = model.embed(emb, f)
    soft = model.embed(emb, f | {"msa_probabilities": jax.nn.one_hot(f["msa"], 33)})
    np.testing.assert_allclose(hard, soft, atol=1e-6)
    probe = jax.random.normal(jax.random.key(2), hard.shape)
    p = jnp.full((3, 20), 0.05)

    def scalar(p):
        return (model.embed(emb, sequence_features(f, p, jnp.arange(3))) * probe).sum()

    grad = jax.grad(scalar)(p)
    direction = jax.random.normal(jax.random.key(3), p.shape)
    direction -= direction.mean(-1, keepdims=True)
    eps = 1e-3
    fd = (scalar(p + eps * direction) - scalar(p - eps * direction)) / (2 * eps)
    np.testing.assert_allclose((grad * direction).sum(), fd, rtol=2e-3, atol=2e-4)
    assert float(jnp.linalg.norm(grad)) > 1e-3


def test_pairformer_remat_preserves_forward_and_backward():
    model = PairformerModule(8, 8, 2, 2, 4, 2, key=jax.random.key(4))
    s = jax.random.normal(jax.random.key(5), (5, 8))
    z = jax.random.normal(jax.random.key(6), (5, 5, 8))

    def scalar(s, z, remat):
        a, b = model(s, z, jnp.ones(5), jnp.ones((5, 5)), kernel="xla", remat=remat)
        return (a * a).sum() + (b * b).sum()

    run = eqx.filter_jit(jax.value_and_grad(scalar, argnums=(0, 1)))
    plain, remat = run(s, z, False), run(s, z, True)
    for a, b in zip(jax.tree.leaves(plain), jax.tree.leaves(remat), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4)


needs_store = pytest.mark.skipif(
    not exists(default_store_path()),
    reason="no converted molecule store (python -m mufold.models.boltz2.data.mols ~/.boltz/mols ...)",
)
BINDER, TARGET = "XXXX", "MKTAYIAKQRQ"


def _template_atoms(sequence: str):
    rng = np.random.default_rng(0)
    atoms = []
    for i, letter in enumerate(sequence):
        base = np.array([3.8 * i, rng.normal(), rng.normal()])
        for name, element, offset in (
            ("N", "N", (-1.2, 0.5, 0.0)),
            ("CA", "C", (0.0, 0.0, 0.0)),
            ("C", "C", (1.2, 0.5, 0.0)),
            ("O", "O", (1.5, 1.6, 0.0)),
            ("CB", "C", (-0.3, -0.8, 1.2)),
        ):
            atoms.append(
                Atom(
                    base + offset,
                    chain_id="T",
                    res_id=i + 1,
                    res_name=const.prot_letter_to_token[letter],
                    atom_name=name,
                    element=element,
                    hetero=False,
                )
            )
    return array(atoms)


def _features(*proteins: Protein, templates=()) -> dict:
    feats = features_for_job(Assembly(tuple(proteins), name="job"), templates=templates).features
    return feats | token_atom_features(feats)


def _setup() -> SimpleNamespace:
    template = (Template(_template_atoms(TARGET), chain_id="T", template_id="T"),)
    feats = _features(Protein(BINDER, ids="B"), Protein(TARGET, ids="T"), templates=template)
    binder = np.flatnonzero(feats["asym_id"] == 0)
    return SimpleNamespace(features=feats, binder_rows=binder)


@pytest.fixture(scope="module")
def model():
    config = Boltz2Config(
        dims=Dims(atom_s=16, atom_z=4, token_s=16, token_z=8),
        embedder=EmbedderConfig(atom_encoder_depth=1, atom_encoder_heads=2),
        msa=MSAConfig(msa_s=8, msa_blocks=1, pairwise_head_width=4, pairwise_num_heads=2),
        pairformer=PairformerConfig(num_blocks=2, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2),
        template=TemplateConfig(template_dim=8, template_blocks=1),
        score_model=ScoreModelConfig(
            dim_fourier=16,
            atom_encoder_depth=1,
            atom_encoder_heads=2,
            token_transformer_depth=1,
            token_transformer_heads=2,
            atom_decoder_depth=1,
            atom_decoder_heads=2,
            conditioning_transition_layers=1,
        ),
        confidence=ConfidenceConfig(
            pairformer=PairformerConfig(num_blocks=1, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2)
        ),
    )
    shape = eqx.filter_eval_shape(Boltz2, config, key=jax.random.key(0))
    rng = np.random.default_rng(10)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x, shape
    )


@pytest.fixture(scope="module")
def recycling() -> SimpleNamespace:
    return _setup()


def _loss(model, setup, **kwargs):
    kwargs.setdefault("output_loss", BinderTargetContact())
    return BoltzDesignLoss(model, setup.features, setup.binder_rows, **kwargs)


@needs_store
def test_an_unpadded_job_skips_the_pair_masks_exactly(model, recycling):
    loss = _loss(model, recycling)
    assert not loss.padded
    feats = loss.features
    coords = 4.0 * jax.random.normal(jax.random.key(1), (1, feats["atom_pad_mask"].shape[0], 3))

    def run(padded: bool) -> tuple:
        def fold(m, f):
            trunk = m.trunk(f, recycling_steps=1, templates=True, kernel="xla", padded=padded)
            return trunk, m.confidence(f, trunk, coords, kernel="xla", padded=padded)

        return eqx.filter_jit(fold)(model, feats)

    (masked, masked_conf), (unmasked, unmasked_conf) = run(True), run(False)
    for name in ("s", "z", "pdistogram"):
        np.testing.assert_allclose(getattr(unmasked, name), getattr(masked, name), rtol=1e-6, atol=1e-6, err_msg=name)
    for name in ("plddt", "pae"):
        np.testing.assert_allclose(unmasked_conf[name], masked_conf[name], rtol=1e-6, atol=1e-6, err_msg=name)
