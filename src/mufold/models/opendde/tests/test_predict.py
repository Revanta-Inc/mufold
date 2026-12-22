import re

import equinox as eqx
import jax
import numpy as np
import pytest
import tensorferry as tf
from highpairformer import jax as hpf_jax
from safetensors.numpy import save_file
from tensorferry import exists

import mufold.models.opendde.inference as predict_module
import mufold.nn.stages as stages_module
from mufold import Assembly, Ligand, Modification, Protein
from mufold.convert.load import tree_keys
from mufold.models.opendde.data.pipeline import features_for_job
from mufold.models.opendde.inference import CATALOG, load_model, predict
from mufold.models.opendde.model.opendde import OpenDDE
from mufold.models.opendde.tests._tiny import needs_store, tiny_model
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.tests._helpers import synthetic_backbone_template
from mufold.weights import repo_path

WEIGHTS = repo_path("opendde", "opendde.safetensors.index.json")
pytestmark = needs_store


@pytest.fixture(scope="module")
def peptide():
    return features_for_job(Assembly((Protein("GAWKLDEF"),)), msa_depth=0)


def _fold(net, job, *, num_steps: int = 2, precision: str = "fp32"):
    return predict(
        net,
        job,
        key=jax.random.key(3),
        sampler=SamplerConfig(num_steps=num_steps, num_samples=1),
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


def test_staged_prediction_matches_a_single_compiled_graph(peptide, monkeypatch, on_cpu):
    model = tiny_model()
    staged = _fold(model, peptide)
    monkeypatch.setattr(predict_module, "_forward", eqx.filter_jit(predict_module._forward))
    whole = _fold(model, peptide)
    for got, want in (
        (staged.coords, whole.coords),
        (staged.confidence.plddt_atom, whole.confidence.plddt_atom),
        (staged.distogram_logits, whole.distogram_logits),
    ):
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-4, atol=1e-4)


def test_a_loading_model_is_compiled_for_before_its_weights_land(peptide, monkeypatch, tmp_path):
    model, checkpoint = tiny_model(), tmp_path / "model.safetensors"
    save_file({k: np.asarray(v) for k, v in tree_keys(model)}, checkpoint)
    predict_module.compilation_cache.clear()
    pending = load_model(checkpoint, config=model.config, precision="fp32")
    first = _fold(pending, peptide)
    assert len(predict_module.compilation_cache) == 1
    monkeypatch.setattr(
        stages_module, "compile_stages", lambda *_a, **_kw: pytest.fail("the loaded model compiled again")
    )
    again = _fold(pending.result(), peptide)
    np.testing.assert_array_equal(np.asarray(first.coords), np.asarray(again.coords))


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


def test_bf16_follows_the_reference_policy(peptide, monkeypatch, on_cpu):
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    model = tiny_model()
    assert {stage for stage, count in _stage_matmuls(model, peptide).items() if count} == {
        "trunk",
        "expand",
        "sample",
        "confidence",
    }
    monkeypatch.setattr(predict_module, "BF16_CONFIDENCE_ABOVE", 2560)
    monkeypatch.setattr(predict_module, "BF16_SAMPLER_ABOVE", 3840)
    assert {stage for stage, count in _stage_matmuls(model, peptide).items() if count} == {"trunk", "expand"}


@pytest.mark.slow
@pytest.mark.parametrize("name", CATALOG)
def test_the_model_accounts_for_every_checkpoint_tensor(name):
    path = repo_path("opendde", CATALOG[name].file)
    if not exists(path):
        pytest.skip(f"no converted checkpoint at {path}")
    shape = eqx.filter_eval_shape(OpenDDE, CATALOG[name].config(), key=jax.random.key(0))
    assert {key for key, _ in tree_keys(shape)} == set(tf.index(str(path)).keys())


@pytest.mark.slow
@pytest.mark.skipif(not exists(WEIGHTS), reason=f"no converted checkpoint at {WEIGHTS}")
def test_released_weights_fold_a_modified_peptide():
    chain = Protein("GSPMGAWKLDEF", modifications=(Modification(2, "SEP"), Modification(4, "MSE")))
    job = features_for_job(Assembly((chain,)), msa_depth=0)
    model = load_model(WEIGHTS, precision="fp32").result()
    assert model.structural_token_expander.attn_bias_same_parent.shape == ()
    fp32 = _fold(model, job, num_steps=20)
    trace = np.asarray(fp32.coords)[0][job.atom_array.atom_name == "CA"]
    np.testing.assert_allclose(np.linalg.norm(np.diff(trace, axis=0), axis=-1), 3.8, atol=0.3)
    if jax.default_backend() == "cpu" and not hpf_jax.is_stage_backend():
        return
    bf16 = _fold(model, job, num_steps=20, precision="bf16")
    assert bf16.coords.dtype == bf16.distogram_logits.dtype == np.float32
    probabilities = [np.asarray(jax.nn.softmax(p.distogram_logits, -1)) for p in (bf16, fp32)]
    np.testing.assert_allclose(*probabilities, atol=0.05)
    np.testing.assert_allclose(np.asarray(bf16.coords), np.asarray(fp32.coords), atol=1.0)
    np.testing.assert_allclose(
        np.asarray(bf16.confidence.plddt_atom), np.asarray(fp32.confidence.plddt_atom), atol=0.03
    )
