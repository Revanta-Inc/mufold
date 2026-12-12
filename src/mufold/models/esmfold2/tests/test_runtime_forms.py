from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Job, Protein
from mufold.design import BinderTargetContact, BinderTargetPAE, IPTMLoss, PairContacts, PLDDTLoss, WithinBinderContact
from mufold.design.optimizers import batch_value_and_grad
from mufold.models.esmfold2.data import features_for_job
from mufold.models.esmfold2.design import ESMFold2DesignLoss
from mufold.models.esmfold2.inference import PadTo, SamplerConfig, embed, predict, prepare, steered_predict
from mufold.models.esmfold2.steering import embed as steer_embed
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.models.esmfold2.tests._fixtures import CCD_STORE, random_lm_states, tiny_model
from mufold.steering import SteeringConfig
from mufold.tests.test_stages import FakeCudaArray, patch_fake_stages


@pytest.fixture(scope="module")
def job():
    if not CCD_STORE.exists():
        pytest.skip("no CCD store")
    return features_for_job(Job("pair", [Protein("MKTAYIAKQRQ"), Protein("GSHSAKVLTG")]), ccd=CCD_STORE)


@pytest.mark.parametrize("kind", ["experimental", "release"])
def test_a_stacked_esmc_predicts_what_the_unrolled_one_does(kind, job):
    model = tiny_model(kind, esmc=True)
    kwargs: dict[str, Any] = {
        "sampler": SamplerConfig(num_steps=3, num_samples=1),
        "recycling_steps": 1,
        "lm_dropout": None,
    }
    a = predict(model, job, key=jax.random.key(1), **kwargs)
    b = predict(prepare(model), job, key=jax.random.key(1), **kwargs)
    np.testing.assert_allclose(np.asarray(b.distogram_logits), np.asarray(a.distogram_logits), atol=1e-4, rtol=1e-4)
    deviation = float(jnp.abs(b.coords - a.coords).max() / jnp.abs(a.coords).max())
    assert deviation < 5e-4, deviation


def trunk_inputs(model, job, key):
    f = {k: jnp.asarray(v) for k, v in job.features.items()}
    draws = model.draw_trunk(key, job.n_token, msa_depth=f["msa"].shape[0], num_loops=2)
    return f, model.embed_inputs(f), random_lm_states(job.n_token), draws


@pytest.mark.parametrize("kind", ["experimental", "release"])
@pytest.mark.parametrize("fp32_residuals", [False, True])
def test_the_bf16_trunk_runs_in_bfloat16_and_follows_float32(kind, fp32_residuals, job):
    model = tiny_model(kind)
    f, inputs, hidden, draws = trunk_inputs(model, job, jax.random.key(2))

    def trunk(precision):
        return model.trunk_with_state(
            f,
            inputs,
            hidden,
            draws,
            num_loops=2,
            kernel="xla",
            precision=precision,
            fp32_residuals=fp32_residuals and precision == "bf16",
        )

    jaxpr = {p: str(jax.make_jaxpr(lambda p=p: trunk(p))()) for p in ("fp32", "bf16")}
    assert "bf16[" not in jaxpr["fp32"]
    assert jaxpr["bf16"].count("bf16[") > 100
    (z32, _), (z16, state16) = trunk("fp32"), trunk("bf16")
    assert z16.dtype == state16.z.dtype == jnp.float32
    assert np.isfinite(np.asarray(z16)).all()
    assert not np.array_equal(np.asarray(z16), np.asarray(z32))
    is_bf16_rounded = np.array_equal(
        np.asarray(state16.z), np.asarray(state16.z.astype(jnp.bfloat16).astype(jnp.float32))
    )
    assert is_bf16_rounded is (not fp32_residuals)
    relative = float(jnp.abs(z16 - z32).max() / jnp.abs(z32).max())
    assert relative < 5e-2, relative


def test_bf16_leaves_the_structure_head_and_confidence_readouts_float32(job):
    model = tiny_model("experimental", esmc=True)
    result = predict(
        model,
        job,
        key=jax.random.key(1),
        sampler=SamplerConfig(num_steps=3, num_samples=1),
        recycling_steps=1,
        precision="bf16",
    )
    assert result.coords.dtype == jnp.float32
    assert result.confidence.plddt_atom.dtype == jnp.float32
    assert result.confidence.plddt_token.dtype == jnp.float32
    assert np.isfinite(np.asarray(result.coords)).all()


def test_the_gradient_of_a_bf16_trunk_points_where_the_float32_one_does(job):
    model = tiny_model("experimental")
    f, inputs, hidden, draws = trunk_inputs(model, job, jax.random.key(2))

    def loss(h, precision):
        z = model.trunk(f, inputs, h, draws, num_loops=2, kernel="xla", precision=precision)
        return jnp.sum(jnp.sin(model.distogram(z)))

    g32 = jax.grad(lambda h: loss(h, "fp32"))(hidden)
    g16 = jax.grad(lambda h: loss(h, "bf16"))(hidden)
    cosine = float(jnp.vdot(g32, g16) / (jnp.linalg.norm(g32) * jnp.linalg.norm(g16)))
    assert cosine > 0.98, cosine


@pytest.mark.slow
@pytest.mark.parametrize("objective", ["contact", "confidence"])
def test_bf16_trunk_gives_design_the_same_step_on_the_released_weights(objective, weights_root):
    model = fx_.released_model(weights_root)
    binder = 24
    features = fx_.released_binder(weights_root, binder, "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQ")
    terms = (
        BinderTargetContact() + WithinBinderContact()
        if objective == "contact"
        else PLDDTLoss() + BinderTargetPAE() + IPTMLoss()
    )
    x = jax.nn.softmax(jax.random.normal(jax.random.key(0), (1, binder, 20)) * 2)
    keys = jax.random.split(jax.random.key(100), 1)
    steps = {}
    for precision in ("fp32", "bf16"):
        loss = ESMFold2DesignLoss(
            model,
            features,
            output_loss=terms,
            kernel="xla",
            trunk_precision=precision,
            recycling_steps=1,
            sampling_steps=2,
        )
        (value, _), grad = batch_value_and_grad(loss, x, keys)
        steps[precision] = (float(value[0]), np.asarray(grad[0] - grad[0].mean(-1, keepdims=True)))
    (l32, g32), (l16, g16) = steps["fp32"], steps["bf16"]
    assert np.isfinite(g16).all()
    assert abs(l16 - l32) / abs(l32) < 5e-3
    cosine = float((g32 * g16).sum() / (np.linalg.norm(g32) * np.linalg.norm(g16)))
    assert cosine > (0.97 if objective == "contact" else 0.99), cosine


def test_bf16_trunk_stage_keeps_fp32_residuals_below_threshold_and_bf16_above(monkeypatch):
    import equinox as eqx

    from mufold.models.esmfold2._inference_stages import _bind_stages, _without_esmc

    pair_job = features_for_job(Job("pair", [Protein("MKTAYIAK"), Protein("GSHSAKVL")]))
    model = tiny_model("release")
    params, static = eqx.partition(model, eqx.is_array)
    fold_params = _without_esmc(params)
    f = {k: jnp.asarray(v) for k, v in pair_job.features.items()}
    hidden = random_lm_states(pair_job.n_token)
    statics: dict[str, Any] = {
        "precision": "bf16",
        "trimul_kernel": "xla",
        "recycling_steps": 1,
        "lm_dropout": 0.25,
        "msa_max_depth": None,
        "msa_column_mask_rate": None,
        "padded_msa": False,
        "sampler": SamplerConfig(num_steps=2, num_samples=1),
        "keep_confidence_logits": False,
    }
    _, trunk_stage, _, _ = _bind_stages(static, statics)

    _, _, z_small, _ = trunk_stage(fold_params, f, hidden, jax.random.key(0))
    assert z_small.dtype == jnp.float32
    assert not np.array_equal(np.asarray(z_small), np.asarray(z_small.astype(jnp.bfloat16).astype(jnp.float32)))

    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "4")
    _, _, z_large, _ = trunk_stage(fold_params, f, hidden, jax.random.key(0))
    assert z_large.dtype == jnp.bfloat16


def test_fake_cuda_stage_outputs_and_large_n_steering(monkeypatch):
    job = features_for_job(Job("p", [Protein("MKTAY")]))
    model = tiny_model("release", esmc=True)
    assert model.esmc is not None

    stats = patch_fake_stages(monkeypatch, predict, "staged_executables", "_executables")
    monkeypatch.setenv("MUFOLD_STREAM_CONFIDENCE_ABOVE", "1")
    states = embed(model.esmc, job, precision="fp32")
    res = predict(
        model,
        job,
        key=0,
        recycling_steps=0,
        sampler=SamplerConfig(2, 2),
        pad_to=PadTo(job.n_token + 2, job.n_allocated_atom + 32),
        lm_hidden_states=FakeCudaArray(states),  # type: ignore[arg-type]
        keep_confidence_logits=True,
    )
    assert stats["calls"] == [1, 1, 1, 2]
    assert stats["slice_views"] > 0
    assert isinstance(states, np.ndarray)
    assert isinstance(res.coords, np.ndarray)
    assert isinstance(res.distogram_logits, np.ndarray)
    assert isinstance(res.confidence.plddt_logits, np.ndarray)
    assert res.coords.shape == (2, job.n_allocated_atom, 3)
    assert res.distogram_logits.shape[:2] == (job.n_token, job.n_token)

    monkeypatch.undo()
    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "2")
    features_dev = {k: jnp.asarray(v) for k, v in job.features.items()}
    emb_bf = steer_embed(model, features_dev, precision="bf16")
    emb_fp = steer_embed(model, features_dev, precision="fp32")
    assert emb_bf.z_init is None
    assert emb_bf.relpos is None
    assert emb_fp.z_init is None
    assert emb_fp.relpos is None

    steered, rep = steered_predict(
        model,
        job,
        objective=PairContacts([[0, 4]], cutoff=6.0),
        config=SteeringConfig(1, release=1),
        key=0,
        precision="fp32",
        recycling_steps=0,
        sampler=SamplerConfig(2, 1),
    )
    assert rep.steps == 1
    assert np.isfinite(steered.coords).all()
