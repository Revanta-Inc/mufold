import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax
from tensorferry import exists

from mufold.convert import load_weights
from mufold.models.promera.config import promera_2606
from mufold.models.promera.data.features import MODEL_KEYS, to_model_dtypes
from mufold.models.promera.model import PromeraModel
from mufold.models.promera.model.trunk import PairformerLayer
from mufold.models.promera.tests._fixtures import load_fixture, needs
from mufold.nn.precision import autocast
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import repo_path

AREA = "promera"
WEIGHTS = repo_path("promera", "promera.safetensors.index.json")
CCD = repo_path("promera", "ccd_ideal.npz")
TAGS = ("ubiquitin", "dimer_atp_zn")
REL_TOL = 5e-5

needs_weights = pytest.mark.skipif(not exists(WEIGHTS), reason="promera weights not converted")
needs_backend = pytest.mark.skipif(not hpf_jax.available(), reason="no highpairformer backend on this device")


def _feats(ref: dict[str, np.ndarray]) -> dict[str, jax.Array]:
    feats = {k.removeprefix("feat."): v for k, v in ref.items() if k.startswith("feat.")}
    return {k: jnp.asarray(v) for k, v in to_model_dtypes(feats).items()}


def assert_close(actual: jax.Array | np.ndarray, expected: np.ndarray, rel: float = REL_TOL) -> None:
    actual = np.asarray(actual)
    assert actual.shape == expected.shape
    scale = max(float(np.abs(expected).max()), 1e-6)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=rel * scale)


@pytest.fixture(scope="module")
def model() -> PromeraModel:
    shape = eqx.filter_eval_shape(PromeraModel, promera_2606(), key=jax.random.key(0))
    return load_weights(shape, WEIGHTS)


@pytest.fixture(scope="module", params=TAGS)
def case(request: pytest.FixtureRequest, model: PromeraModel) -> tuple:
    ref = load_fixture(AREA, request.param)
    feats = _feats(ref)
    trunks = {
        n: eqx.filter_jit(lambda m, f, n=n: m.pairformer_forward(f, n, key=jax.random.key(0), kernel="xla"))(
            model, feats
        )
        for n in (1, 2)
    }
    return ref, feats, trunks


@pytest.mark.skipif(not exists(CCD), reason="no weights/promera/ccd_ideal.npz")
@needs(AREA)
@pytest.mark.parametrize("tag", TAGS)
def test_pipeline_matches_reference_features(tag, monkeypatch):
    from mufold import Assembly, Ligand, Protein
    from mufold.models.promera.data import features_for_job

    monkeypatch.setenv("PROMERA_CCD", str(CCD))

    ubiquitin = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    dimer = "GSHMKTAYIAKQRQISFVKSHFSRQ"
    jobs = {
        "ubiquitin": Assembly((Protein(ubiquitin, ids="A1"),)),
        "dimer_atp_zn": Assembly((Protein(dimer, ids=("A1", "A2")), Ligand("ATP", ids="B1"), Ligand("ZN", ids="C1"))),
    }
    # Seed NumPy before conformer jitter.
    feats = features_for_job(jobs[tag], rng=np.random.RandomState(0)).features
    ref = load_fixture(AREA, tag)
    for key in MODEL_KEYS:
        if f"feat.{key}" not in ref:
            continue
        np.testing.assert_array_equal(feats[key], ref[f"feat.{key}"].astype(feats[key].dtype), key)


@needs_weights
@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize(
    ("attr", "ref_key"),
    [(k, k) for k in ("s_inputs", "s_init", "z_init", "relpos", "s", "z")] + [("distogram_logits", "pdistogram")],
)
def test_trunk_matches_reference(case, n, attr, ref_key):
    ref, _, trunks = case
    assert_close(getattr(trunks[n], attr), ref[f"trunk{n}.{ref_key}"])


def _denoise(case, model, sigma, edit=lambda ctx: ctx):
    ref, feats, trunks = case
    t, diffusion = trunks[2], model.structure_module
    ctx = edit(diffusion.score_model.context(feats, t.s_inputs, t.s, t.z, t.relpos, 2))
    return eqx.filter_jit(diffusion.denoise)(feats, ctx, jnp.asarray(ref["denoise.noisy"]), jnp.asarray(sigma))


@needs_weights
def test_denoiser_at_multiplicity_two_matches_reference(case, model):
    def reference_window_order(ctx):
        """The reference repeats each window's bias in place, so its samples read other windows' biases."""

        def repeat(b):
            return jnp.repeat(b, 2, axis=1).reshape(len(b), 2, *b.shape[1:])

        return dataclasses.replace(
            ctx, encoder_biases=repeat(ctx.encoder_biases), decoder_biases=repeat(ctx.decoder_biases)
        )

    assert_close(_denoise(case, model, case[0]["denoise.sigma"], reference_window_order), case[0]["denoise.out"])


@needs_weights
def test_hoisted_conditioning_and_a_shared_noise_level_match_the_plain_path(case, model):
    def per_step(ctx):
        assert ctx.encoder_conditions is not None
        return dataclasses.replace(ctx, encoder_conditions=None, decoder_conditions=None)

    out = _denoise(case, model, [12.0, 12.0])
    assert_close(_denoise(case, model, [12.0, 12.0], per_step), out)
    assert_close(_denoise(case, model, [12.0]), out)


@needs_weights
def test_confidence_and_contact_heads_match_reference(case, model):
    ref, feats, trunks = case
    x = jnp.asarray(ref["conf.x_pred"][0])
    conf = eqx.filter_jit(lambda c, f, t, x: c(f, t, x, kernel="xla"))(model.sm_confidence_module, feats, trunks[2], x)
    for key in ("plddt_logits", "pae_logits", "pde_logits", "plddt", "pae", "pde"):
        assert_close(conf[key], ref[f"conf.{key}"])
    contact = eqx.filter_jit(lambda c, f, t, x: c(f, t, x, kernel="xla"))(model.contact_module, feats, trunks[2], x)
    assert_close(contact["contact_logits"], ref["contact.contact_logits"])
    np.testing.assert_allclose(contact["pred_dist"], ref["contact.pred_dist"], atol=1e-2)


def _backend_trunk(model, feats, passes):
    with jax.default_device(None), jax.default_matmul_precision(None):
        run = hpf_jax.filter_jit(
            lambda m, f: m.pairformer_forward(f, passes, key=jax.random.key(0), kernel="highpairformer")
        )
        out = run(model, feats)
        return {k: np.asarray(hpf_jax.to_numpy(getattr(out, k)), np.float32) for k in ("s", "z", "distogram_logits")}


@needs_weights
@needs_backend
def test_trunk_with_highpairformer_kernels_matches_reference(case, model):
    ref, feats, _ = case
    out = _backend_trunk(model, feats, 1)
    for attr, ref_key in (("s", "s"), ("z", "z"), ("distogram_logits", "pdistogram")):
        assert_close(out[attr], ref[f"trunk1.{ref_key}"], rel=2e-2)


@needs_weights
@needs_backend
def test_bf16_trunk_agrees_with_fp32_as_closely_as_the_references_does(case, model):
    outs = []
    for dtype in (None, jnp.bfloat16):
        with autocast(dtype):
            outs.append(_backend_trunk(model, case[1], 4)["distogram_logits"])
    assert np.isfinite(outs[1]).all()
    agree = (outs[1].argmax(-1) == outs[0].argmax(-1)).mean()
    assert agree > 0.65, agree


@pytest.mark.parametrize("pair_dtype", [jnp.float32, jnp.bfloat16])
def test_autocast_keeps_the_single_residual_float32_and_the_pair_carry_dtype(pair_dtype):
    cfg = promera_2606()
    layer = PairformerLayer(32, 32, cfg.pairformer.__class__(num_heads=4, pairwise_head_width=8), key=jax.random.key(0))
    s, z = jnp.ones((5, 32), jnp.bfloat16), jnp.ones((5, 5, 32), pair_dtype)
    with autocast(jnp.bfloat16):
        s_out, z_out = layer(s, z, jnp.ones(5), jnp.ones((5, 5)), kernel="xla")
    assert (s_out.dtype, z_out.dtype) == (jnp.float32, pair_dtype)


def test_bf16_atom_encoder_preserves_coordinate_precision():
    from mufold.convert import cast_projections
    from mufold.models.promera.model.encoders import AtomAttentionEncoder

    enc32 = AtomAttentionEncoder(16, 8, 16, 8, 8, 16, 389, 1, 2, structure_prediction=True, key=jax.random.key(0))
    enc16 = cast_projections(enc32, jnp.bfloat16)
    feats = {
        "ref_pos": jax.random.normal(jax.random.key(1), (8, 3)),
        "ref_charge": jnp.zeros((8,), jnp.float32),
        "atom_pad_mask": jnp.ones((8,), jnp.float32),
        "ref_element": jnp.zeros((8,), jnp.int32),
        "ref_atom_name_chars": jnp.zeros((8, 4), jnp.int32),
        "atom_is_std": jnp.ones((8,), jnp.float32),
        "ref_hydrogens": jnp.zeros((8,), jnp.int32),
        "ref_space_uid": jnp.arange(8, dtype=jnp.int32) // 2,
        "atom_to_token": jnp.arange(8, dtype=jnp.int32) // 2,
        "restype": jnp.zeros((4,), jnp.int32),
    }
    s, z = jax.random.normal(jax.random.key(2), (4, 16)), jax.random.normal(jax.random.key(3), (4, 4, 8))
    r0, dr = (
        jax.random.normal(jax.random.key(4), (1, 8, 3)) * 2.0,
        jax.random.normal(jax.random.key(5), (1, 8, 3)) * 1e-3,
    )

    def run(enc):
        ctx = enc.context(feats, s, z)
        b, cond = enc.pair_biases(ctx), enc.atom_encoder.conditions(ctx.c)
        return enc(feats, ctx, b, r0, cond)[1], enc(feats, ctx, b, r0 + dr, cond)[1]

    with autocast(jnp.bfloat16):
        q0_16, q1_16 = run(enc16)
    q0_32, q1_32 = run(enc32)
    assert q0_16.dtype == jnp.float32
    dq16, dq32 = np.asarray(q1_16 - q0_16), np.asarray(q1_32 - q0_32)
    assert float(np.sum(dq16 * dq32) / (np.linalg.norm(dq16) * np.linalg.norm(dq32))) > 0.99


def test_sample_diffusion_flows_alignment_gradient():
    from types import SimpleNamespace
    from typing import Any, cast

    from mufold.models.promera.config import DiffusionConfig
    from mufold.models.promera.sampler import sample_diffusion

    feats = {"atom_pad_mask": jnp.ones((12,), jnp.float32)}
    probe = jax.random.normal(jax.random.key(10), (1, 12, 3))
    target = jax.random.normal(jax.random.key(11), (1, 12, 3)) * 5.0
    d = jax.random.normal(jax.random.key(12), target.shape)
    d = d / jnp.linalg.norm(d)
    diff: Any = SimpleNamespace(denoise=lambda _f, ctx, noisy, _s: ctx + 0.05 * noisy)

    def loss(ctx):
        coords = sample_diffusion(
            diff,
            feats,
            cast(Any, ctx),
            DiffusionConfig(sigma_max=1.0),
            num_samples=1,
            num_steps=2,
            key=jax.random.key(0),
        )
        return jnp.sum(coords * probe)

    eps = 1e-3
    fd = float((loss(target + eps * d) - loss(target - eps * d)) / (2 * eps))
    np.testing.assert_allclose(float(jnp.sum(jax.grad(loss)(target) * d)), fd, rtol=2e-2, atol=2e-2)
