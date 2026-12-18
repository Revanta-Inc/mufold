import dataclasses
import subprocess
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import Pending

from mufold import cif as pdbx
from mufold.job import Assembly, Ligand, Protein
from mufold.models import simplefold2
from mufold.models.esmc.config import EsmcConfig
from mufold.models.esmc.model import EsmcModel
from mufold.models.simplefold2.confidence.head import (
    ConfidenceHead,
    SimpleFold2Confidence,
    TriangleMultiplicativeUpdate,
)
from mufold.models.simplefold2.config import (
    e1_600m,
    simplefold2_3b,
    simplefold2_155m,
    simplefold2_410m,
    simplefold2_850m,
    simplefold2_confidence,
)
from mufold.models.simplefold2.inference import (
    SamplerConfig,
    compilation_cache,
    embed,
    precompile,
    predict,
    prepare,
)
from mufold.models.simplefold2.model.e1 import E1Model
from mufold.models.simplefold2.model.flow_transformer import BioMoleculeFlowTransformer
from mufold.models.simplefold2.tests._tiny import (
    random_esm_layers,
    spread_tree,
    tiny_confidence_model,
    tiny_e1_model,
    tiny_model,
)
from mufold.nn.kernels import highpairformer_available
from mufold.output import write_prediction
from mufold.padding import PadTo
from mufold.registry import resolve_model


def test_predict_and_confidence_and_cif_export(tmp_path):
    job = Assembly([Protein("MGAC", ids="A"), Ligand(smiles="CC(=O)O[C@H](C)C(=O)O", ids="B")])
    prepared = simplefold2.features_for_job(job)
    model = prepare(tiny_model(seed=0))
    conf = tiny_confidence_model(seed=1)
    esm_layers = random_esm_layers(prepared.n_token, seed=2)
    sampler = SamplerConfig(num_steps=3, num_samples=2)

    # Without confidence model.
    pred_no_conf = predict(model, prepared, key=42, sampler=sampler, esm_layers=esm_layers, precision="fp32")
    assert pred_no_conf.coords.shape == (2, prepared.n_atom, 3)
    assert pred_no_conf.confidence is None
    assert np.array_equal(pred_no_conf.ranking, np.array([0, 1]))
    assert len(pred_no_conf.samples()) == 2

    # With confidence model + CIF/BCIF export.
    pred = predict(
        model,
        job,
        key=42,
        sampler=sampler,
        esm_layers=esm_layers,
        confidence_model=conf,
        precision="fp32",
        kernel="xla",
    )
    assert pred.coords.shape == (2, prepared.n_atom, 3)
    assert pred.confidence is not None
    assert pred.confidence.plddt_atom.shape == (2, prepared.n_atom)
    assert pred.confidence.pae.shape == (2, prepared.n_token, prepared.n_token)
    assert pred.distogram_distribution is not None
    samples = pred.samples()
    assert len(samples) == 2
    for s in samples:
        assert s.ranking_score is not None
        assert np.isfinite(s.ranking_score)
        assert "LIG1" in s.components

    manifest = write_prediction(pred, tmp_path / "out", name="sf2_test")
    cif = pdbx.CIFFile.read(manifest.samples[0].structure)
    assert "LIG1" in set(cif.block["chem_comp"]["id"].as_array().tolist())


def test_predict_with_live_plms_and_embed():
    job = Assembly([Protein("MGAC", ids="A")])
    e1 = tiny_e1_model(seed=4).prestacked()
    esmc = spread_tree(
        EsmcModel(EsmcConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=3), key=jax.random.key(5)),
        seed=5,
        std=0.1,
    ).prestacked()
    fold_only = prepare(tiny_model(seed=3))
    attached = eqx.tree_at(lambda m: (m.esmc, m.e1), fold_only, (esmc, e1), is_leaf=lambda x: x is None)

    layers = embed(esmc, e1, job, key=7, config=fold_only.config, precision="fp32")
    assert layers[0].shape == (1, 4, 3, 12)
    assert layers[1].shape == (1, 4, 4, 16)

    sampler = SamplerConfig(num_steps=2, num_samples=1)
    p1 = predict(attached, job, key=7, sampler=sampler, precision="fp32")
    p2 = predict(fold_only, job, key=7, sampler=sampler, esm_layers=layers, precision="fp32")
    assert p1.coords.shape == p2.coords.shape == (1, 23, 3)
    assert np.all(np.isfinite(np.asarray(p1.coords)))
    np.testing.assert_allclose(np.asarray(p1.coords), np.asarray(p2.coords), atol=1e-5, rtol=1e-5)


def test_pad_to_invariance_and_precompile_cache_reuse():
    job = Assembly([Protein("MGAC", ids="A")])
    prepared = simplefold2.features_for_job(job)
    model = prepare(tiny_model(seed=10))
    esm_layers = random_esm_layers(prepared.n_token, seed=11)
    sampler = SamplerConfig(num_steps=3, num_samples=1)

    pad = PadTo(tokens=prepared.n_token + 4, atoms=prepared.n_atom + 9)
    compilation_cache.clear()
    shape = eqx.filter_eval_shape(lambda: model)
    precompile(shape, prepared, key=0, sampler=sampler, pad_to=pad, precision="fp32")
    assert len(compilation_cache) == 1

    # Predict with Pending[model] reuses the exact precompiled executables.
    pending = Pending(lambda _: model, shape=shape)
    res_padded = predict(pending, prepared, key=0, sampler=sampler, pad_to=pad, esm_layers=esm_layers, precision="fp32")
    assert len(compilation_cache) == 1

    # Full sampling trajectory is padding-invariant (atom_noise + masked attention/pooling).
    res_unpadded = predict(model, prepared, key=0, sampler=sampler, esm_layers=esm_layers, precision="fp32")
    assert res_padded.coords.shape == res_unpadded.coords.shape == (1, prepared.n_atom, 3)
    np.testing.assert_allclose(np.asarray(res_padded.coords), np.asarray(res_unpadded.coords), atol=1e-4, rtol=1e-5)


def test_released_configs_eval_shape_and_registry():
    for factory in (simplefold2_155m, simplefold2_410m, simplefold2_850m, simplefold2_3b):
        shape = eqx.filter_eval_shape(BioMoleculeFlowTransformer, factory(), key=jax.random.key(0))
        stacked = eqx.filter_eval_shape(prepare, shape)
        assert stacked is not None
    _trunk_cfg, head_cfg = simplefold2_confidence()
    assert eqx.filter_eval_shape(ConfidenceHead, head_cfg, key=jax.random.key(0)) is not None
    assert eqx.filter_eval_shape(E1Model, e1_600m(), key=jax.random.key(0)) is not None
    for spec_name in ("simplefold2", "simplefold2:3b", "simplefold2:850m", "simplefold2:410m", "simplefold2:155m"):
        spec = resolve_model(spec_name)
        assert spec.family == "simplefold2"


def test_confidence_head_highpairformer_kernel():
    if not highpairformer_available():
        pytest.skip("highpairformer backend unavailable on this device")
    tm = TriangleMultiplicativeUpdate(64, outgoing=True, key=jax.random.key(0))
    for batch in (1, 2):
        z = jax.random.normal(jax.random.key(batch), (batch, 8, 8, 64), dtype=jnp.float32)
        mask = jnp.ones((batch, 8, 8), dtype=jnp.float32)
        got = jax.jit(lambda x, m: tm(x, m, kernel="highpairformer"))(z, mask)
        ref = jax.jit(lambda x, m: tm(x, m, kernel="xla"))(z, mask)
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-4, rtol=1e-4)

    job = Assembly([Protein("MGAC", ids="A")])
    prepared = simplefold2.features_for_job(job)
    model = prepare(tiny_model(seed=0))
    base_conf = tiny_confidence_model(seed=1)
    conf = SimpleFold2Confidence.build(
        base_conf.arch.config, dataclasses.replace(base_conf.head.config, pair_rank=64), key=jax.random.key(1)
    )
    esm = random_esm_layers(prepared.n_token, seed=2)
    sampler = SamplerConfig(num_steps=2, num_samples=1)
    pred = predict(
        model,
        job,
        key=42,
        sampler=sampler,
        esm_layers=esm,
        confidence_model=conf,
        precision="bf16",
        kernel="highpairformer",
    )
    assert pred.confidence is not None
    assert np.all(np.isfinite(pred.confidence.pae))


def test_runtime_does_not_import_torch():
    code = """
import sys
import mufold.models.simplefold2 as sf2
from mufold.job import Assembly, Protein
sf2.features_for_job(Assembly([Protein("MGAC", ids="A")]))
leaked = sorted(m for m in sys.modules if m == "torch" or m.startswith("torch."))
assert not leaked, f"simplefold2 pulled in torch: {leaked}"
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
