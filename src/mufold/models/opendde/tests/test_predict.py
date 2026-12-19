import re

import equinox as eqx
import jax
import numpy as np
import pytest
from highpairformer import jax as hpf_jax
from tensorferry import Pending, exists

import mufold.models.opendde.inference as predict_module
import mufold.nn.stages as stages_module
from mufold import Assembly, Ligand, Protein
from mufold.convert import load_weights
from mufold.models.opendde.config import opendde_v1
from mufold.models.opendde.data.pipeline import features_for_job
from mufold.models.opendde.inference import load_model, predict, prepare
from mufold.models.opendde.model.opendde import OpenDDE
from mufold.models.opendde.tests._tiny import needs_store, tiny_model
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.tests._helpers import synthetic_backbone_template
from mufold.weights import repo_path

WEIGHTS = repo_path("opendde", "opendde.safetensors.index.json")
pytestmark = needs_store


def _weights_available() -> bool:
    try:
        return bool(exists(WEIGHTS))
    except Exception:
        return False


def released(test):
    return pytest.mark.slow(
        pytest.mark.skipif(not _weights_available(), reason=f"no converted checkpoint at {WEIGHTS}")(test)
    )


@pytest.fixture(scope="module")
def model():
    return load_weights(eqx.filter_eval_shape(OpenDDE, opendde_v1(), key=jax.random.key(0)), WEIGHTS)


@pytest.fixture(scope="module")
def peptide():
    return features_for_job(Assembly((Protein("GAWKLDEF"),)), msa_depth=0)


def _fold(net, job, *, num_samples: int = 1, precision: str = "fp32"):
    return predict(
        net,
        job,
        key=jax.random.key(3),
        sampler=SamplerConfig(num_steps=2, num_samples=num_samples),
        recycling_steps=0,
        kernel="xla",
        precision=precision,
    )


def test_a_job_with_templates_folds():
    sequence, net, folds = "MKTAYIAKQR", tiny_model(), []
    for templates in ((), (synthetic_backbone_template(sequence, chain_id="A", include_o=False),)):
        features = features_for_job(
            Assembly((Protein(sequence, templates=templates), Protein("GSHM"), Ligand("EDO"))), msa_depth=0
        )
        assert features.features["template_pseudo_beta_mask"][0, :10, :10].any() == bool(templates)
        folds.append(_fold(net, features))
    assert np.isfinite(np.asarray(folds[1].coords)).all()
    assert not np.allclose(folds[0].distogram_logits, folds[1].distogram_logits)


@released
def test_staged_prediction_matches_a_single_compiled_graph(model, peptide, monkeypatch):
    staged = _fold(model, peptide)
    monkeypatch.setattr(predict_module, "_forward", eqx.filter_jit(predict_module._forward))
    whole = _fold(model, peptide)
    np.testing.assert_allclose(np.asarray(staged.coords), np.asarray(whole.coords), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(
        np.asarray(staged.confidence.plddt_atom), np.asarray(whole.confidence.plddt_atom), rtol=1e-4, atol=1e-3
    )
    np.testing.assert_allclose(
        np.asarray(staged.distogram_logits), np.asarray(whole.distogram_logits), rtol=1e-4, atol=1e-4
    )


@released
def test_every_sample_is_scored_and_ranked(model, peptide):
    out = _fold(model, peptide, num_samples=3)
    assert out.confidence.pae is not None
    assert out.confidence.pae.shape == (3, peptide.n_token, peptide.n_token)
    assert out.confidence.plddt_atom is not None
    assert out.confidence.plddt_atom.shape == (3, peptide.n_atom)
    assert len(out.summaries) == 3
    assert len({s.ranking_score for s in out.summaries}) == 3
    scores = [out.summaries[i].ranking_score for i in out.ranking]
    assert scores == sorted(scores, reverse=True)
    assert out.best == int(out.ranking[0])


@released
@pytest.mark.parametrize("stacked", [False, True])
def test_load_model_fills_what_the_checkpoint_loader_fills(model, stacked):
    pending = load_model(WEIGHTS, stacked=stacked)
    assert isinstance(pending, Pending)
    got = jax.tree_util.tree_leaves_with_path(eqx.filter(pending.result(), eqx.is_array))
    want = jax.tree_util.tree_leaves_with_path(eqx.filter(prepare(model) if stacked else model, eqx.is_array))
    assert [jax.tree_util.keystr(p) for p, _ in got] == [jax.tree_util.keystr(p) for p, _ in want]
    for (path, a), (_, b) in zip(got, want, strict=True):
        assert (a.dtype, a.shape) == (b.dtype, b.shape), jax.tree_util.keystr(path)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=jax.tree_util.keystr(path))


@released
def test_a_loading_model_is_compiled_for_before_its_weights_land(model, peptide, monkeypatch):
    predict_module.compilation_cache.clear()
    pending = load_model(WEIGHTS)
    first = _fold(pending, peptide)
    assert len(predict_module.compilation_cache) == 1
    monkeypatch.setattr(
        stages_module, "compile_stages", lambda *_a, **_kw: pytest.fail("the loaded model compiled again")
    )
    again = _fold(pending.result(), peptide)
    np.testing.assert_array_equal(np.asarray(first.coords), np.asarray(again.coords))
    assert np.isfinite(np.asarray(first.coords)).all()


def _bf16_matmuls(f, *args) -> int:
    return sum(
        1
        for line in str(jax.make_jaxpr(f)(*args)).splitlines()
        if re.search(r"dot_general", line) and "bf16" in line.split("=")[0]
    )


def _stage_matmuls(model, job) -> dict[str, int]:
    arrays, statics = predict_module._prepare(
        model,
        job,
        jax.random.key(3),
        sampler=SamplerConfig(num_steps=2, num_samples=1),
        recycling_steps=0,
        trimul_kernel="xla",
        triattn_kernel="xla",
        precision="bf16",
    )
    batch, structural, structural_batch, msa, templates, rep_atoms, tokatom, key = arrays
    params, static = predict_module.partition_params(model)
    trunk, expand, sample, confidence = predict_module._bind_stages(static, statics)
    trunk_out, _ = jax.eval_shape(trunk, params, batch, msa, templates)
    expanded, bias = jax.eval_shape(expand, params, trunk_out, structural)
    coords = jax.eval_shape(sample, params, structural_batch, expanded, bias, key)
    return {
        "trunk": _bf16_matmuls(trunk, params, batch, msa, templates),
        "expand": _bf16_matmuls(expand, params, trunk_out, structural),
        "sample": _bf16_matmuls(sample, params, structural_batch, expanded, bias, key),
        "confidence": _bf16_matmuls(
            confidence,
            params,
            trunk_out,
            coords,
            rep_atoms,
            batch["atom_to_token_idx"],
            tokatom,
            batch.get("token_mask"),
            batch["asym_id"],
        ),
    }


@released
def test_bf16_follows_the_reference_policy(model, peptide, monkeypatch):
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert {s: c > 0 for s, c in _stage_matmuls(model, peptide).items()} == {
        "trunk": True,
        "expand": True,
        "sample": True,
        "confidence": True,
    }
    monkeypatch.setattr(predict_module, "BF16_CONFIDENCE_ABOVE", 2560)
    monkeypatch.setattr(predict_module, "BF16_SAMPLER_ABOVE", 3840)
    assert {s: c > 0 for s, c in _stage_matmuls(model, peptide).items()} == {
        "trunk": True,
        "expand": True,
        "sample": False,
        "confidence": False,
    }


@released
@pytest.mark.skipif(jax.default_backend() == "cpu" and not hpf_jax.is_stage_backend(), reason="requires GPU inference")
def test_bf16_prediction_stays_close_to_fp32(model, peptide):
    fp32, bf16 = (_fold(model, peptide, precision=p) for p in ("fp32", "bf16"))
    assert bf16.coords.dtype == bf16.distogram_logits.dtype == np.float32
    np.testing.assert_allclose(
        np.asarray(jax.nn.softmax(bf16.distogram_logits, -1)),
        np.asarray(jax.nn.softmax(fp32.distogram_logits, -1)),
        atol=0.05,
    )
    np.testing.assert_allclose(np.asarray(bf16.coords), np.asarray(fp32.coords), atol=1.0)
    np.testing.assert_allclose(
        np.asarray(bf16.confidence.plddt_atom), np.asarray(fp32.confidence.plddt_atom), atol=0.03
    )
