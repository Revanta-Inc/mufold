import dataclasses
import re
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from biotite.structure import Atom, array
from tensorferry import Pending, exists

import mufold.models.opendde.inference as predict_module
import mufold.nn.stages as stages_module
from mufold import Assembly, Ligand, Protein, Template
from mufold.convert import load_weights
from mufold.models.opendde.config import ModelConfig, StageConfig, opendde_v1
from mufold.models.opendde.data.ccd import get_component
from mufold.models.opendde.data.pipeline import features_for_job
from mufold.models.opendde.inference import load_model, predict, prepare
from mufold.models.opendde.model.opendde import OpenDDE
from mufold.models.opendde.postprocess import repair_terminal_oxt
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.nn.kernels import mlx_available
from mufold.weights import repo_path

WEIGHTS = repo_path("opendde", "opendde.safetensors.index.json")


def _store_available() -> bool:
    try:
        return get_component("ALA") is not None
    except FileNotFoundError:
        return False


pytestmark = pytest.mark.skipif(not _store_available(), reason="no converted conformer store")


def released(test):
    test = pytest.mark.skipif(not exists(WEIGHTS), reason=f"no converted checkpoint at {WEIGHTS}")(test)
    return pytest.mark.slow(test)


@pytest.fixture(scope="module")
def model():
    shape = eqx.filter_eval_shape(OpenDDE, opendde_v1(), key=jax.random.key(0))
    return load_weights(shape, WEIGHTS)


@pytest.fixture(scope="module")
def tiny_model():
    config = ModelConfig(
        c_s=32,
        c_z=32,
        c_s_inputs=73,
        c_atom=8,
        c_atompair=4,
        c_token=8,
        n_blocks=2,
        n_heads=4,
        c_m=8,
        msa_n_blocks=1,
        template_c=32,
        template_n_blocks=1,
        refiner_n_blocks=1,
        confidence_n_blocks=1,
        diffusion_c_token=32,
        c_z_pair_diffusion=8,
        atom_encoder=StageConfig(2, 2),
        atom_decoder=StageConfig(1, 2),
        diffusion_transformer=StageConfig(1, 4),
    )
    shape = eqx.filter_eval_shape(OpenDDE, config, key=jax.random.key(0))
    rng = np.random.default_rng(10)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x, shape
    )


@pytest.fixture(scope="module")
def peptide():
    job = Assembly((Protein("GAWKLDEF"),), name="peptide")
    return features_for_job(job, msa_depth=0)


def test_pair_steering_before_structural_expansion(tiny_model):
    from mufold.models.opendde.inference import steered_predict
    from mufold.tests._steering import check_prediction

    job = features_for_job(Assembly((Protein("ACDE"),), name="steering"), msa_depth=0)
    check_prediction(
        predict,
        steered_predict,
        tiny_model,
        job,
        precision="fp32",
        kernel="xla",
        sampler=SamplerConfig(num_steps=2, num_samples=1),
        recycling_steps=0,
    )


def test_samples_expose_native_coordinates_and_confidences(tiny_model):
    job = features_for_job(Assembly((Protein("MKTAYIAKQR"), Protein("GSHM"), Ligand("EDO")), name="mixed"), msa_depth=0)
    sampler = SamplerConfig(num_steps=2, num_samples=2)
    kernels: dict[str, Any] = {"trimul_kernel": "xla", "triattn_kernel": "xla"}
    result = predict(
        tiny_model, job, key=jax.random.key(1), sampler=sampler, recycling_steps=0, precision="fp32", **kernels
    )
    samples = result.samples()
    heads = result.confidence
    assert heads.plddt_atom is not None
    assert heads.pae is not None
    assert heads.plddt_logits is None
    assert [s.index for s in samples] == [0, 1]
    for s, summary in zip(samples, result.summaries, strict=True):
        assert (s.n_atom, s.n_token) == (job.n_atom, job.n_token)
        repaired = job.atom_array.copy()
        repaired.coord = np.asarray(result.coords[s.index], np.float32).copy()
        repair_terminal_oxt(repaired)
        np.testing.assert_array_equal(s.atoms.coord, repaired.coord)
        np.testing.assert_array_equal(s.atom_token, job.atom_token[job.atom_mask])
        assert s.plddt_atom is not None
        np.testing.assert_allclose(s.plddt_atom, heads.plddt_atom[s.index], rtol=1e-6)
        np.testing.assert_array_equal(s.pae, heads.pae[s.index])
        assert (s.ptm, s.iptm) == (summary.ptm, summary.iptm)
    tokens = samples[0]
    n_residue = 10 + 4
    assert tokens.token_mol_type.tolist() == ["protein"] * n_residue + ["ligand"] * (job.n_token - n_residue)
    assert tokens.chain_ids == ("A", "B", "C")
    assert tokens.token_res_id[:n_residue].tolist() == [*range(1, 11), *range(1, 5)]
    no_pae = dataclasses.replace(heads, pae=None)
    assert all(s.pae is None for s in dataclasses.replace(result, confidence=no_pae).samples())
    no_plddt = dataclasses.replace(heads, plddt_atom=None, plddt_token=None)
    with pytest.raises(ValueError, match="pLDDT"):
        dataclasses.replace(result, confidence=no_plddt).samples()
    with pytest.raises(ValueError, match="carries no job"):
        dataclasses.replace(result, job=None).samples()


def _fold(model, job):
    return predict(
        model,
        job,
        key=jax.random.key(3),
        sampler=SamplerConfig(num_steps=2, num_samples=1),
        recycling_steps=0,
        trimul_kernel="xla",
        triattn_kernel="xla",
        precision="fp32",
    )


def _strand(sequence: str) -> Template:
    offsets = {"N": (-1.2, 0.8, 0.0), "CA": (0.0, 0.0, 0.0), "C": (1.3, 0.4, 0.0), "CB": (0.0, -1.0, 1.0)}
    atoms = [
        Atom(np.array([3.8 * k, k % 2, 0.0]) + offset, chain_id="A", res_id=k + 1, res_name="ALA", atom_name=name)
        for k in range(len(sequence))
        for name, offset in offsets.items()
    ]
    return Template(array(atoms), "A")


def test_a_job_with_templates_folds(tiny_model):
    sequence = "MKTAYIAKQR"
    sampler = SamplerConfig(num_steps=2, num_samples=1)
    kernels: dict[str, Any] = {"trimul_kernel": "xla", "triattn_kernel": "xla"}
    folds = []
    for templates in ((), (_strand(sequence),)):
        job = Assembly((Protein(sequence, templates=templates), Protein("GSHM"), Ligand("EDO")), name="templated")
        features = features_for_job(job, msa_depth=0)
        assert features.features["template_pseudo_beta_mask"][0, :10, :10].any() == bool(templates)
        result = predict(
            tiny_model, features, key=jax.random.key(1), sampler=sampler, recycling_steps=0, precision="fp32", **kernels
        )
        folds.append(result)
    assert np.isfinite(np.asarray(folds[1].coords)).all()
    assert not np.allclose(folds[0].distogram_logits, folds[1].distogram_logits)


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
    out = predict(
        model,
        peptide,
        key=jax.random.key(3),
        sampler=SamplerConfig(num_steps=2, num_samples=3),
        recycling_steps=0,
        trimul_kernel="xla",
        triattn_kernel="xla",
        precision="fp32",
    )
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

    def no_compile(*args, **kwargs):
        raise AssertionError("the loaded model compiled again")

    monkeypatch.setattr(stages_module, "compile_stages", no_compile)
    again = _fold(pending.result(), peptide)
    np.testing.assert_array_equal(np.asarray(first.coords), np.asarray(again.coords))
    assert np.isfinite(np.asarray(first.coords)).all()


def _bf16_matmuls(f, *args) -> int:
    lines = str(jax.make_jaxpr(f)(*args)).splitlines()
    return sum(1 for line in lines if re.search(r"dot_general", line) and "bf16" in line.split("=")[0])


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
    autocast = {stage: count > 0 for stage, count in _stage_matmuls(model, peptide).items()}
    assert autocast == {"trunk": True, "expand": True, "sample": True, "confidence": True}

    monkeypatch.setattr(predict_module, "BF16_CONFIDENCE_ABOVE", 2560)
    monkeypatch.setattr(predict_module, "BF16_SAMPLER_ABOVE", 3840)
    autocast = {stage: count > 0 for stage, count in _stage_matmuls(model, peptide).items()}
    assert autocast == {"trunk": True, "expand": True, "sample": False, "confidence": False}


@released
@pytest.mark.skipif(jax.default_backend() == "cpu" and not mlx_available(), reason="requires GPU inference")
def test_bf16_prediction_stays_close_to_fp32(model, peptide):
    folds = {
        precision: predict(
            model,
            peptide,
            key=jax.random.key(3),
            sampler=SamplerConfig(num_steps=2, num_samples=1),
            recycling_steps=0,
            trimul_kernel="xla",
            triattn_kernel="xla",
            precision=precision,
        )
        for precision in ("fp32", "bf16")
    }
    fp32, bf16 = folds["fp32"], folds["bf16"]
    assert bf16.coords.dtype == bf16.distogram_logits.dtype == np.float32
    distogram = [np.asarray(jax.nn.softmax(f.distogram_logits, -1)) for f in (fp32, bf16)]
    np.testing.assert_allclose(distogram[1], distogram[0], atol=0.05)
    np.testing.assert_allclose(np.asarray(bf16.coords), np.asarray(fp32.coords), atol=1.0)
    np.testing.assert_allclose(
        np.asarray(bf16.confidence.plddt_atom), np.asarray(fp32.confidence.plddt_atom), atol=0.03
    )
