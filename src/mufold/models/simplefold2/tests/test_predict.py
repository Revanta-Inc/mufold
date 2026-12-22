import dataclasses
import subprocess
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax

import mufold.models.simplefold2.inference as sf2_inf
from mufold.job import Assembly, Protein
from mufold.models import simplefold2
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
from mufold.models.simplefold2.inference import SamplerConfig, predict, prepare
from mufold.models.simplefold2.model.e1 import E1Model
from mufold.models.simplefold2.model.flow_transformer import BioMoleculeFlowTransformer
from mufold.models.simplefold2.tests._tiny import (
    random_esm_layers,
    tiny_confidence_model,
    tiny_model,
)
from mufold.nn.kernels import highpairformer_available
from mufold.padding import PadTo


def test_predict_without_confidence_and_padding_invariance():
    prepared = simplefold2.features_for_job(Assembly([Protein("MGAC", ids="A")]))
    model, esm = prepare(tiny_model(seed=10)), random_esm_layers(prepared.n_token, seed=11)
    pred = predict(
        model, prepared, key=42, sampler=SamplerConfig(num_steps=3, num_samples=2), esm_layers=esm, precision="fp32"
    )
    assert pred.coords.shape == (2, prepared.n_atom, 3)
    assert pred.confidence is None
    assert np.array_equal(pred.ranking, np.array([0, 1]))
    assert len(pred.samples()) == 2

    pad, single = (
        PadTo(tokens=prepared.n_token + 4, atoms=prepared.n_atom + 9),
        SamplerConfig(num_steps=3, num_samples=1),
    )
    res_pad = predict(model, prepared, key=0, sampler=single, pad_to=pad, esm_layers=esm, precision="fp32")
    res_raw = predict(model, prepared, key=0, sampler=single, esm_layers=esm, precision="fp32")
    assert res_pad.coords.shape == res_raw.coords.shape == (1, prepared.n_atom, 3)
    np.testing.assert_allclose(np.asarray(res_pad.coords), np.asarray(res_raw.coords), atol=1e-4, rtol=1e-5)


def test_released_configs_build():
    for factory in (simplefold2_155m, simplefold2_410m, simplefold2_850m, simplefold2_3b):
        eqx.filter_eval_shape(lambda c: prepare(BioMoleculeFlowTransformer(c, key=jax.random.key(0))), factory())
    eqx.filter_eval_shape(ConfidenceHead, simplefold2_confidence()[1], key=jax.random.key(0))
    eqx.filter_eval_shape(E1Model, e1_600m(), key=jax.random.key(0))


def test_confidence_head_highpairformer_kernel():
    if not highpairformer_available():
        pytest.skip("highpairformer backend unavailable on this device")
    tm = TriangleMultiplicativeUpdate(64, outgoing=True, key=jax.random.key(0))
    for batch in (1, 2):
        z, mask = (
            jax.random.normal(jax.random.key(batch), (batch, 8, 8, 64), jnp.float32),
            jnp.ones((batch, 8, 8), jnp.float32),
        )
        np.testing.assert_allclose(
            np.asarray(jax.jit(lambda x, m: tm(x, m, kernel="highpairformer"))(z, mask)),
            np.asarray(jax.jit(lambda x, m: tm(x, m, kernel="xla"))(z, mask)),
            atol=1e-4,
            rtol=1e-4,
        )
    job = Assembly([Protein("MGAC", ids="A")])
    prepared, base_conf = simplefold2.features_for_job(job), tiny_confidence_model(seed=1)
    conf = SimpleFold2Confidence.build(
        base_conf.arch.config, dataclasses.replace(base_conf.head.config, pair_rank=64), key=jax.random.key(1)
    )
    pred = predict(
        prepare(tiny_model(seed=0)),
        job,
        key=42,
        sampler=SamplerConfig(num_steps=2, num_samples=1),
        esm_layers=random_esm_layers(prepared.n_token, seed=2),
        confidence_model=conf,
        precision="bf16",
        kernel="highpairformer",
    )
    assert pred.confidence is not None
    assert np.all(np.isfinite(pred.confidence.pae))


def test_compile_stages_and_confidence_disable_fp8(monkeypatch):
    seen: list[bool] = []
    orig = sf2_inf.staged_executables

    def spy(*args, **kwargs):
        seen.append(hpf_jax.fp8_allowed())
        return orig(*args, **kwargs)

    monkeypatch.setattr(sf2_inf, "staged_executables", spy)
    job = Assembly([Protein("MGAC", ids="A")])
    model = tiny_model(seed=0)
    conf = tiny_confidence_model(seed=1)
    prepared = sf2_inf.features_for_job(job)
    esm = random_esm_layers(prepared.n_token, seed=2)
    predict(model, job, key=0, sampler=SamplerConfig(num_steps=1, num_samples=1), esm_layers=esm, confidence_model=conf)
    assert seen == [False, False]


def test_runtime_does_not_import_torch():
    code = (
        "import sys; import mufold.models.simplefold2 as sf2; from mufold.job import Assembly, Protein; "
        'sf2.features_for_job(Assembly([Protein("MGAC", ids="A")])); '
        'leaked = sorted(m for m in sys.modules if m == "torch" or m.startswith("torch.")); '
        'assert not leaked, f"simplefold2 pulled in torch: {leaked}"'
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
