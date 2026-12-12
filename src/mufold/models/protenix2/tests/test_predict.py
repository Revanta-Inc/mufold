import dataclasses

import jax
import numpy as np
import pytest
from tensorferry import exists

from mufold import Job, Ligand, Protein
from mufold.models.protenix2.data import features_for_job
from mufold.models.protenix2.inference import FoldOptions, Prediction, load_model, precompile, predict
from mufold.models.protenix2.postprocess import fix_cterminal_carboxyl_oxygens
from mufold.models.protenix2.tests._tiny import needs_store, tiny_model
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.nn.kernels import mlx_available
from mufold.prediction import ConfidenceOutputs
from mufold.weights import path as weights_path

pytestmark = needs_store

FAST: FoldOptions = {
    "precision": "fp32",
    "sampler": SamplerConfig(num_steps=4, num_samples=3),
    "recycling_steps": 1,
    "trimul_kernel": "xla",
    "triattn_kernel": "xla",
}
BF16: FoldOptions = {**FAST, "precision": "bf16"}


@pytest.fixture(scope="module")
def job():
    return features_for_job(
        Job("complex", (Protein("MKTAYIAKQRQ"), Protein("GSHMEELL"), Ligand("ATP"))), rng=np.random.default_rng(0)
    )


def test_pair_steering_with_padded_tokens():
    from mufold.models.protenix2.inference import PadTo, steered_predict
    from mufold.tests._steering import check_prediction

    job = features_for_job(Job("steering", (Protein("ACDE"),)), rng=np.random.default_rng(0))
    check_prediction(
        predict,
        steered_predict,
        tiny_model(),
        job,
        precision="fp32",
        kernel="xla",
        sampler=SamplerConfig(num_steps=2, num_samples=1),
        recycling_steps=0,
        mc_dropout=False,
        msa_sampling=False,
        pad_to=PadTo(job.n_token + 3, job.n_atom + 32, len(job.features["msa"])),
    )


def test_prediction_has_the_jobs_shapes_and_ranks_every_sample(job) -> None:
    out = predict(tiny_model(), job, key=jax.random.key(0), **FAST)
    assert isinstance(out, Prediction)
    assert out.coords.shape == (3, job.n_atom, 3)
    assert out.distogram_logits.shape == (job.n_token, job.n_token, 64)
    assert out.confidence.pae is not None
    assert out.confidence.plddt_atom is not None
    assert out.confidence.pae.shape == (3, job.n_token, job.n_token)
    assert out.confidence.plddt_atom.shape == (3, job.n_atom)
    assert out.confidence.plddt_logits is None
    assert np.isfinite(np.asarray(out.coords)).all()
    assert len(out.summaries) == 3
    assert sorted(out.ranking.tolist()) == [0, 1, 2]
    scores = [out.summaries[i].ranking_score for i in out.ranking]
    assert scores == sorted(scores, reverse=True)
    assert float(out.confidence.plddt_atom.min()) >= 0.0
    assert float(out.confidence.plddt_atom.max()) <= 1.0


def test_samples_expose_native_coordinates_and_confidences(job) -> None:
    options: FoldOptions = {**FAST, "sampler": SamplerConfig(num_steps=2, num_samples=2)}
    result = predict(tiny_model(), job, key=jax.random.key(3), **options)
    heads = result.confidence
    assert heads.plddt_atom is not None
    assert heads.pae is not None
    samples = result.samples()
    raw = np.asarray(result.coords)
    repaired = fix_cterminal_carboxyl_oxygens(raw, job.atom_array)
    assert not np.array_equal(repaired, raw)
    assert [s.index for s in samples] == [0, 1]
    for s, summary in zip(samples, result.summaries, strict=True):
        assert (s.n_atom, s.n_token) == (job.n_atom, job.n_token)
        np.testing.assert_array_equal(s.atoms.coord, repaired[s.index])
        np.testing.assert_array_equal(s.atom_token, job.atom_token[job.atom_mask])
        assert s.plddt_atom is not None
        np.testing.assert_allclose(s.plddt_atom, heads.plddt_atom[s.index], rtol=1e-6)
        np.testing.assert_array_equal(s.pae, heads.pae[s.index])
        assert (s.ptm, s.iptm) == (summary.ptm, summary.iptm)
    tokens = samples[0]
    n_residue = 11 + 8
    assert tokens.token_mol_type.tolist() == ["protein"] * n_residue + ["ligand"] * (job.n_token - n_residue)
    assert tokens.chain_ids == ("A", "B", "C")
    assert tokens.token_res_id[:n_residue].tolist() == [*range(1, 12), *range(1, 9)]
    no_pae = dataclasses.replace(heads, pae=None)
    assert all(s.pae is None for s in dataclasses.replace(result, confidence=no_pae).samples())
    no_plddt = ConfidenceOutputs(plddt_token=None, plddt_atom=None, pae=heads.pae)
    with pytest.raises(ValueError, match="pLDDT"):
        dataclasses.replace(result, confidence=no_plddt).samples()
    with pytest.raises(ValueError, match="carries no job"):
        dataclasses.replace(result, job=None).samples()


def test_a_free_amino_acid_is_a_ligand_token() -> None:
    job = features_for_job(Job("free", (Protein("MKTAY"), Ligand("GLY"))), rng=np.random.default_rng(0))
    glycine = job.atom_array.chain_id == "B"
    assert np.asarray(job.features["is_protein"])[glycine].all()
    options: FoldOptions = {**FAST, "sampler": SamplerConfig(num_steps=2, num_samples=1)}
    result = predict(tiny_model(), job, key=jax.random.key(4), **options)
    assert result.samples()[0].token_mol_type.tolist() == ["protein"] * 5 + ["ligand"]


def test_the_key_decides_the_draws(job) -> None:
    a = predict(tiny_model(), job, key=jax.random.key(1), **FAST)
    b = predict(tiny_model(), job, key=jax.random.key(1), **FAST)
    c = predict(tiny_model(), job, key=jax.random.key(2), **FAST)
    np.testing.assert_array_equal(np.asarray(a.coords), np.asarray(b.coords))
    assert not np.allclose(np.asarray(a.coords), np.asarray(c.coords))


def test_deterministic_trunk_ignores_the_key(job) -> None:
    options: FoldOptions = {**FAST, "msa_sampling": False, "mc_dropout": False}
    a = predict(tiny_model(), job, key=jax.random.key(1), **options)
    b = predict(tiny_model(), job, key=jax.random.key(2), **options)
    np.testing.assert_array_equal(np.asarray(a.distogram_logits), np.asarray(b.distogram_logits))


def test_precompile_needs_only_shapes_and_predict_reuses_it(job) -> None:
    import equinox as eqx

    import mufold.models.protenix2.inference as predict_module
    from mufold.models.protenix2.model.protenix import Protenix
    from mufold.models.protenix2.tests._tiny import TINY

    predict_module.compilation_cache.clear()
    shape = eqx.filter_eval_shape(Protenix, TINY, key=jax.random.key(0))
    precompile(shape, job, **FAST)
    assert len(predict_module.compilation_cache) == 1
    predict(tiny_model(), job, key=jax.random.key(0), **FAST)
    assert len(predict_module.compilation_cache) == 1


def test_released_model_folds_a_peptide_confidently() -> None:
    if not exists(weights_path("protenix2", "protenix-v2.safetensors.index.json")):
        pytest.skip("no converted protenix-v2 checkpoint under $MUFOLD_WEIGHTS/protenix2/")
    job = features_for_job(Job("helix", (Protein("AEAAAKEAAAKEAAAKA"),)), rng=np.random.default_rng(0))
    out = predict(
        load_model(), job, key=jax.random.key(0), sampler=SamplerConfig(num_steps=20, num_samples=2), recycling_steps=2
    )
    ca = np.asarray(out.coords)[:, job.atom_array.atom_name == "CA"]
    assert np.isfinite(ca).all()
    gaps = np.linalg.norm(np.diff(ca, axis=1), axis=-1)
    assert np.abs(gaps - 3.8).max() < 0.5, gaps
    assert out.confidence.plddt_atom is not None
    assert 0.4 < float(out.confidence.plddt_atom.mean()) <= 1.0


@pytest.mark.skipif(jax.default_backend() == "cpu" and not mlx_available(), reason="requires GPU inference")
def test_bf16_prediction_is_finite(job) -> None:
    out = predict(tiny_model(), job, key=jax.random.key(0), **BF16)
    assert out.coords.dtype == out.distogram_logits.dtype == np.float32
    assert np.isfinite(np.asarray(out.coords)).all()
    assert np.isfinite(np.asarray(out.distogram_logits)).all()


def test_bf16_fp32_residuals_keeps_streams_float32_with_bf16_matmuls(job, monkeypatch) -> None:
    import equinox as eqx
    import jax.numpy as jnp

    from mufold.models.protenix2.inference import _bind_stages
    from mufold.models.protenix2.inputs import model_inputs
    from mufold.models.protenix2.model.protenix import draw_trunk
    from mufold.nn.precision import autocast

    model, batch = tiny_model(), model_inputs(job.features)
    draws = draw_trunk(
        jax.random.key(0), model.config, batch["msa_row_mask"], n_cycle=2, mc_dropout=False, msa_sampling=False
    )

    def run(fp32_residuals: bool):
        with autocast(jnp.bfloat16):
            return model.embed_trunk(
                batch, draws, n_cycle=2, trimul_kernel="xla", triattn_kernel="xla", fp32_residuals=fp32_residuals
            )

    assert jax.eval_shape(lambda: run(False)).z.dtype == jnp.bfloat16
    out = jax.eval_shape(lambda: run(True))
    assert out.s_inputs.dtype == out.s.dtype == out.z.dtype == jnp.float32
    assert "bf16[" in str(jax.make_jaxpr(lambda: run(True))())

    params, static = eqx.partition(model, eqx.is_array)
    statics = {
        "sampler": SamplerConfig(num_steps=2, num_samples=1),
        "trimul_kernel": "xla",
        "triattn_kernel": "xla",
        "precision": "bf16",
        "padded": False,
        "keep_logits": False,
        "n_cycle": 1,
        "mc_dropout": False,
        "msa_sampling": False,
    }
    trunk_fn, _, _ = _bind_stages(static, statics)
    assert jax.eval_shape(lambda: trunk_fn(params, batch, jax.random.key(0))[0].z).dtype == jnp.float32
    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "0")
    assert jax.eval_shape(lambda: trunk_fn(params, batch, jax.random.key(0))[0].z).dtype == jnp.bfloat16


def test_confidence_fused_reduction_matches_kept_logits_and_skips_resolved(job) -> None:
    from mufold.models.protenix2.inputs import model_inputs
    from mufold.models.protenix2.model.protenix import TrunkOutputs
    from mufold.nn.alphafold3.confidence import ReducedAf3Confidence

    model = tiny_model()
    opts: FoldOptions = {**FAST, "sampler": SamplerConfig(num_steps=2, num_samples=2)}
    reduced_out = predict(model, job, key=jax.random.key(5), keep_confidence_logits=False, **opts)
    kept_out = predict(model, job, key=jax.random.key(5), keep_confidence_logits=True, **opts)
    assert reduced_out.confidence.pae_logits is None
    assert kept_out.confidence.pae_logits is not None
    assert kept_out.confidence.resolved_logits is not None
    for field in ("plddt_atom", "plddt_token", "pae", "pde", "ptm", "iptm", "chain_ptm", "chain_pair_iptm"):
        np.testing.assert_allclose(
            getattr(reduced_out.confidence, field), getattr(kept_out.confidence, field), rtol=1e-5, atol=1e-5
        )

    batch = model_inputs(job.features)
    n_tok = int(batch["asym_id"].shape[0])
    trunk = TrunkOutputs(
        s_inputs=jax.numpy.zeros((n_tok, model.config.c_s_inputs), jax.numpy.float32),
        s=jax.numpy.zeros((n_tok, model.config.c_s), jax.numpy.float32),
        z=jax.numpy.zeros((n_tok, n_tok, model.config.c_z), jax.numpy.float32),
    )
    coords = jax.numpy.zeros((2, int(batch["atom_to_token_idx"].shape[0]), 3), jax.numpy.float32)
    res_shape = jax.eval_shape(
        lambda: model.confidence(batch, trunk, coords, trimul_kernel="xla", triattn_kernel="xla", keep_logits=False)
    )
    assert isinstance(res_shape, ReducedAf3Confidence)
    jaxpr = str(
        jax.make_jaxpr(
            lambda: model.confidence(batch, trunk, coords, trimul_kernel="xla", triattn_kernel="xla", keep_logits=False)
        )()
    )
    assert f"f32[2,{n_tok},{n_tok},64]" not in jaxpr
