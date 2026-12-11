import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.convert import load_weights
from mufold.models.promera.config import promera_2606
from mufold.models.promera.data.features import MODEL_KEYS, to_model_dtypes
from mufold.models.promera.model import PromeraModel
from mufold.models.promera.model.transformers import AtomTransformer
from mufold.models.promera.tests._fixtures import FIXTURES, fixture_path, missing
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import repo_path

AREA = "promera"
WEIGHTS = repo_path("promera", "promera.safetensors.index.json")
CCD = repo_path("promera", "ccd_ideal.npz")
TAGS = ("ubiquitin", "dimer_atp_zn")
REL_TOL = 5e-5

needs_weights = pytest.mark.skipif(not exists(WEIGHTS), reason="promera weights not converted")
needs_captures = pytest.mark.skipif(
    any(not (FIXTURES / AREA / f"{tag}.npz").exists() for tag in TAGS), reason=missing(AREA)
)


def _fixture(tag: str) -> dict[str, np.ndarray]:
    return dict(np.load(fixture_path(AREA, f"{tag}.npz")))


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
    ref = _fixture(request.param)
    feats = _feats(ref)
    trunks = {
        n: eqx.filter_jit(lambda m, f, n=n: m.pairformer_forward(f, n, key=jax.random.key(0), kernel="xla"))(
            model, feats
        )
        for n in (1, 2)
    }
    return ref, feats, trunks


@pytest.mark.skipif(not exists(CCD), reason="no weights/promera/ccd_ideal.npz")
@needs_captures
@pytest.mark.parametrize("tag", TAGS)
def test_pipeline_matches_reference_features(tag, monkeypatch):
    from mufold import Job, Ligand, Protein
    from mufold.models.promera.data import features_for_job

    monkeypatch.setenv("PROMERA_CCD", str(CCD))

    ubiquitin = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    dimer = "GSHMKTAYIAKQRQISFVKSHFSRQ"
    jobs = {
        "ubiquitin": Job("ubiquitin", (Protein(ubiquitin, ids="A1"),)),
        "dimer_atp_zn": Job(
            "dimer_atp_zn", (Protein(dimer, ids=("A1", "A2")), Ligand("ATP", ids="B1"), Ligand("ZN", ids="C1"))
        ),
    }
    # Seed NumPy before conformer jitter.
    feats = features_for_job(jobs[tag], rng=np.random.RandomState(0)).features
    ref = _fixture(tag)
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


@needs_weights
def test_denoiser_at_multiplicity_two_matches_reference(case, model):
    ref, feats, trunks = case
    trunk = trunks[2]
    sm = model.structure_module

    @eqx.filter_jit
    def denoise(sm, feats, trunk, noisy, sigma):
        ctx = sm.score_model.context(feats, trunk.s_inputs, trunk.s, trunk.z, trunk.relpos, 2)
        return sm.denoise(feats, ctx, noisy, sigma)

    out = denoise(sm, feats, trunk, jnp.asarray(ref["denoise.noisy"]), jnp.asarray(ref["denoise.sigma"]))
    assert_close(out, ref["denoise.out"])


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


def test_atom_bias_sample_window_interleave_matches_reference():
    at = AtomTransformer(32, 128, dim=16, dim_single_cond=16, dim_pairwise=4, depth=1, heads=2, key=jax.random.key(0))
    K, S = 3, 2
    p = jnp.arange(K, dtype=jnp.float32)[:, None, None, None] * jnp.ones((K, 32, 128, 4))
    assert isinstance(at.diffusion_transformer.layers, list)
    layer = at.diffusion_transformer.layers[0].pair_bias_attn
    layer = eqx.tree_at(lambda l: l.proj_z[1].weight, layer, jnp.ones((2, 4)))
    at = eqx.tree_at(lambda a: a.diffusion_transformer.layers[0].pair_bias_attn, at, layer)
    biases = at.pair_biases(p, S)
    per_window = at.diffusion_transformer.pair_biases(p)[0]
    for s in range(S):
        for k in range(K):
            np.testing.assert_array_equal(biases[0, s, k], per_window[(s * K + k) // S])
    np.testing.assert_array_equal(at.pair_biases(p, 1)[0, 0], per_window)


@needs_weights
@pytest.mark.skipif(
    not __import__("mufold.nn.kernels", fromlist=["highpairformer_available"]).highpairformer_available(),
    reason="highpairformer kernels unavailable on this device",
)
def test_trunk_with_highpairformer_kernels_matches_reference(case, model):
    ref, feats, _ = case
    with jax.default_matmul_precision(None):
        out = eqx.filter_jit(lambda m, f: m.pairformer_forward(f, 1, key=jax.random.key(0), kernel="highpairformer"))(
            model, feats
        )
    for attr, ref_key in (("s", "s"), ("z", "z"), ("distogram_logits", "pdistogram")):
        assert_close(getattr(out, attr), ref[f"trunk1.{ref_key}"], rel=2e-2)


def test_autocast_keeps_pair_and_single_residuals_float32():
    from mufold.models.promera.model.trunk import PairformerLayer
    from mufold.nn.precision import autocast

    cfg = promera_2606()
    layer = PairformerLayer(32, 32, cfg.pairformer.__class__(num_heads=4, pairwise_head_width=8), key=jax.random.key(0))
    s = jnp.ones((5, 32), jnp.bfloat16)
    z = jnp.ones((5, 5, 32), jnp.bfloat16)
    with autocast(jnp.bfloat16):
        s_out, z_out = layer(s, z, jnp.ones(5), jnp.ones((5, 5)), kernel="xla")
    assert z_out.dtype == jnp.float32
    assert s_out.dtype == jnp.float32


def test_bf16_atom_encoder_preserves_coordinate_precision():
    from mufold.convert import cast_projections
    from mufold.models.promera.model.encoders import AtomAttentionEncoder
    from mufold.nn.precision import autocast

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
        b, cond = enc.pair_biases(ctx, 1), enc.atom_encoder.conditions(ctx.c)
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


@pytest.mark.skipif(jax.default_backend() == "cpu", reason="bf16 runs on GPU/MPS only")
@needs_weights
def test_bf16_trunk_agrees_with_fp32_as_closely_as_the_references_does(case, model):
    from mufold.nn.precision import autocast

    _, feats, _ = case
    outs = {}
    for name, dtype in (("fp32", None), ("bf16", jnp.bfloat16)):
        with jax.default_matmul_precision(None), autocast(dtype):
            f = eqx.filter_jit(lambda m, f: m.pairformer_forward(f, 4, key=jax.random.key(0)))
            outs[name] = np.asarray(f(model, feats).distogram_logits.astype(jnp.float32))
    assert np.isfinite(outs["bf16"]).all()
    agree = (outs["bf16"].argmax(-1) == outs["fp32"].argmax(-1)).mean()
    assert agree > 0.65, agree
