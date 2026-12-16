from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold import DNA, RNA, Assembly, Ligand, Protein
from mufold.design import PairContacts
from mufold.models.boltz2.config import (
    Boltz2Config,
    ConfidenceConfig,
    Dims,
    EmbedderConfig,
    InferenceConfig,
    MSAConfig,
    PairformerConfig,
    ScoreModelConfig,
)
from mufold.models.boltz2.data import features_for_job
from mufold.models.boltz2.data.mols import default_store_path
from mufold.models.boltz2.inference import PadTo, Prediction, _pass_inputs, predict, steered_predict
from mufold.models.boltz2.model.boltz2 import Boltz2
from mufold.models.boltz2.steering import embed_inputs
from mufold.nn.kernels import mlx_available
from mufold.steering import SteeringConfig
from mufold.tests._steering import check_prediction
from mufold.tests.test_stages import patch_fake_stages

pytestmark = pytest.mark.skipif(
    not exists(default_store_path()),
    reason="no converted molecule store (python -m mufold.models.boltz2.data.mols ~/.boltz/mols ...)",
)

JOB = Assembly(
    [
        Protein("MKTAY", ids=("A", "C")),
        Ligand("EDO", ids=("B",)),
        DNA("ACG", ids=("D",)),
        RNA("GU", ids=("E",)),
    ],
    name="mixed",
)


def toy_model() -> Boltz2:
    config = Boltz2Config(
        dims=Dims(atom_s=16, atom_z=4, token_s=16, token_z=8),
        embedder=EmbedderConfig(atom_encoder_depth=1, atom_encoder_heads=2),
        msa=MSAConfig(msa_s=8, msa_blocks=1, pairwise_head_width=4, pairwise_num_heads=2),
        pairformer=PairformerConfig(num_blocks=1, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2),
        use_templates=False,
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
    rng = np.random.default_rng(0)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x, shape
    )


@pytest.fixture(scope="module")
def padding() -> PadTo:
    fit = PadTo.fit([features_for_job(JOB)])
    return replace(fit, tokens=fit.tokens + 5, atoms=fit.atoms + 64)


@pytest.fixture(scope="module")
def result(padding) -> Prediction:
    cfg = InferenceConfig(recycling_steps=0, sampling_steps=2, diffusion_samples=3)
    return predict(toy_model(), JOB, key=jax.random.key(2), cfg=cfg, precision="fp32", pad_to=padding)


@pytest.mark.skipif(not mlx_available(), reason="requires MLX on Apple Silicon GPU")
def test_mlx_bf16_padded_samples_match_fp32(result, padding):
    cfg = InferenceConfig(recycling_steps=0, sampling_steps=2, diffusion_samples=3)
    got = predict(toy_model(), JOB, key=2, cfg=cfg, precision="bf16", pad_to=padding)
    # Compare each sample's relative coordinate error; toy weights produce coordinates on a 1e3 scale.
    for sample, ref in zip(got.coords, result.coords, strict=True):
        assert np.linalg.norm(sample - ref) < 1e-2 * np.linalg.norm(ref)
    np.testing.assert_allclose(got.confidence.plddt_token, result.confidence.plddt_token, atol=5e-3)


def test_samples_expose_native_coordinates_and_confidences(result, padding):
    feats, conf = result.job.features, result.confidence
    n_token, n_atom = result.job.n_token, result.job.n_atom
    assert padding.tokens > n_token
    assert padding.atoms > int(np.asarray(feats["atom_pad_mask"]).sum()) == n_atom
    assert conf.plddt_token.shape == (3, n_token)
    assert conf.pae.shape == (3, n_token, n_token)
    assert conf.plddt_logits is None
    assert result.coords.shape == (3, n_atom, 3)

    samples = result.samples()
    assert [s.index for s in samples] == [0, 1, 2]
    chain_name = {c.asym_id: c.name for c in result.job.target.chains}
    for s in samples:
        assert (s.n_atom, s.n_token) == (n_atom, n_token)
        plddt = conf.plddt_token[s.index]
        np.testing.assert_array_equal(s.atoms.coord, result.coords[s.index])
        np.testing.assert_allclose(s.plddt_atom, plddt[s.atom_token], rtol=1e-6)
        np.testing.assert_allclose(s.plddt_token, plddt, rtol=1e-6)
        np.testing.assert_array_equal(s.pae, conf.pae[s.index])
        assert s.ptm == float(conf.ptm[s.index])
        assert s.iptm == float(conf.iptm[s.index])

        np.testing.assert_array_equal(s.token_chain_id, [chain_name[a] for a in feats["asym_id"][:n_token]])
        np.testing.assert_array_equal(s.token_res_id, np.asarray(feats["residue_index"])[:n_token] + 1)

    tokens = samples[0]
    assert tokens.token_mol_type.tolist() == ["protein"] * 10 + ["ligand"] * 4 + ["dna"] * 3 + ["rna"] * 2
    assert tokens.chain_ids == ("A", "C", "B", "D", "E")
    assert tokens.token_res_id.tolist() == [1, 2, 3, 4, 5] * 2 + [1] * 4 + [1, 2, 3, 1, 2]


def test_pair_steering_preserves_prediction_and_padding(monkeypatch):
    model = toy_model()
    job = Assembly([Protein("ACDE", ids="A")], name="steering")
    prepared = features_for_job(job)
    pad = replace(PadTo.fit([prepared]), tokens=prepared.n_token + 3, atoms=prepared.n_allocated_atom + 32)
    check_prediction(
        predict,
        steered_predict,
        model,
        job,
        pad_to=pad,
        precision="fp32",
        kernel="xla",
        recycling_steps=0,
        sampling_steps=2,
        num_samples=1,
    )
    stats = patch_fake_stages(monkeypatch, predict, "_compiled", pos=2)
    monkeypatch.setenv("MUFOLD_STREAM_CONFIDENCE_ABOVE", "1")
    cfg = InferenceConfig(recycling_steps=0, sampling_steps=2, diffusion_samples=2)
    res = predict(model, prepared, key=1, cfg=cfg, precision="fp32", kernel="xla", pad_to=pad)
    assert stats["calls"] == [1, 1, 2]
    assert stats["slice_views"] > 0
    assert isinstance(res.coords, np.ndarray)
    assert isinstance(res.distogram_logits, np.ndarray)
    assert res.coords.shape == (2, prepared.n_atom, 3)
    assert res.distogram_logits.shape[:2] == (prepared.n_token, prepared.n_token)
    assert res.confidence.pae is not None
    assert res.confidence.pae.shape == (2, prepared.n_token, prepared.n_token)

    monkeypatch.undo()
    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "1")
    emb = embed_inputs(model, _pass_inputs(model, prepared.features, cfg, kernel="xla", precision="bf16")[0], "bf16")
    assert emb.z_init is None
    assert emb.relpos is None
    steered, rep = steered_predict(
        model,
        prepared,
        objective=PairContacts([[0, 3]], cutoff=6.0),
        config=SteeringConfig(steps=1, release=1),
        key=1,
        cfg=cfg,
        precision="fp32",
        kernel="xla",
    )
    assert rep.steps == 1
    assert np.isfinite(steered.coords).all()
