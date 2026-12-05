import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.convert import load_weights
from mufold.models.genie3.config import genie3_v1
from mufold.models.genie3.frames import canonical_sign, is_rotation, quat_to_rot, rot_to_quat
from mufold.models.genie3.model.denoiser import V1Denoiser
from mufold.models.genie3.tests._fixtures import load_fixture, names, needs
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import repo_path

AREA = "genie3"
WEIGHTS = repo_path("genie3", "genie3_v1.safetensors")
CASES = names(AREA, "unconditional_*")

REL_TOL = 5e-5

needs_weights = pytest.mark.skipif(not exists(WEIGHTS), reason="genie3 weights not converted")


def _fixture(name: str) -> dict[str, np.ndarray]:
    return load_fixture(AREA, name)


def _feats(ref: dict[str, np.ndarray]) -> dict[str, jnp.ndarray]:
    return {k.removeprefix("feat."): jnp.asarray(v) for k, v in ref.items() if k.startswith("feat.")}


def assert_close(actual: jax.Array | np.ndarray, expected: np.ndarray, rel: float = REL_TOL) -> None:
    actual = np.asarray(actual)
    assert actual.shape == expected.shape
    scale = max(float(np.abs(expected).max()), 1e-6)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=rel * scale)


@pytest.fixture(scope="module")
def model() -> V1Denoiser:
    shape = eqx.filter_eval_shape(V1Denoiser, genie3_v1(), key=jax.random.key(0))
    return load_weights(shape, WEIGHTS)


@needs_weights
@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("tag", ["t900", "t100"])
def test_denoiser_matches_reference(model, name, tag):
    ref = _fixture(name)
    assert np.abs(ref[f"{tag}.out"]).max() > 1.0
    feats = _feats(ref)
    out = eqx.filter_jit(V1Denoiser.__call__)(
        model, feats, jnp.asarray(ref[f"{tag}.xl"]), jnp.asarray(ref[f"{tag}.t"])[0]
    )
    assert_close(out, ref[f"{tag}.out"])


@needs_weights
@pytest.mark.parametrize("name", ["unconditional_16", "binder_bhrf1"])
@pytest.mark.parametrize("pad", [1, 2])
def test_padding_preserves_denoiser_output(model, name, pad):
    from mufold.models.genie3.features import pad_features

    ref = _fixture(name)
    features = {k.removeprefix("feat."): v for k, v in ref.items() if k.startswith("feat.")}
    xl = ref["t900.xl"] if name.startswith("unconditional") else ref["xl"]
    n = len(xl)
    padded = pad_features(features, n + pad)
    noise = np.random.default_rng(0).normal(size=(pad, 3)).astype(xl.dtype)
    padded_xl = np.concatenate([xl, noise])
    denoise = eqx.filter_jit(V1Denoiser.__call__)
    t = jnp.asarray(0.5)
    baseline = np.asarray(denoise(model, jax.tree.map(jnp.asarray, features), jnp.asarray(xl), t))
    actual = np.asarray(denoise(model, jax.tree.map(jnp.asarray, padded), jnp.asarray(padded_xl), t))
    np.testing.assert_allclose(actual[:n], baseline, rtol=0, atol=1e-4)
    np.testing.assert_array_equal(actual[n:], 0)


@needs_weights
@needs(AREA)
def test_denoiser_is_jittable_and_traces_once(model):
    ref = _fixture(CASES[0])
    feats = _feats(ref)
    traces = 0

    def counted(m, f, xl, t):
        nonlocal traces
        traces += 1
        return m(f, xl, t)

    fn = eqx.filter_jit(counted)
    xl, t = jnp.asarray(ref["t900.xl"]), jnp.asarray(ref["t900.t"])[0]
    first = fn(model, feats, xl, t)
    second = fn(model, feats, xl * 1.5, t)
    assert traces == 1
    changed = not np.allclose(np.asarray(first), np.asarray(second))
    assert changed


def test_quaternion_sign_is_canonical():
    key = jax.random.key(0)
    q, r = jnp.linalg.qr(jax.random.normal(key, (300, 3, 3)))
    q = q * jnp.sign(jnp.diagonal(r, axis1=-2, axis2=-1))[:, None, :]
    q = q.at[jnp.linalg.det(q) < 0, :, 0].multiply(-1)
    assert bool(is_rotation(q).all())
    quat = rot_to_quat(q)
    lead = jnp.take_along_axis(quat, jnp.argmax(jnp.abs(quat), -1, keepdims=True), -1)
    assert bool((lead > 0).all())
    # Canonical signs make the quaternion comparison eigensolver-independent.
    assert np.allclose(np.asarray(canonical_sign(-quat)), np.asarray(quat))


@needs_weights
@needs(AREA)
def test_unconditional_features_match_the_reference_pipeline():
    from mufold.models.genie3.features import features_from_length

    assert CASES, "no unconditional genie3 fixtures captured"
    for name in CASES:
        ref = _fixture(name)
        length = int(ref["feat.token_mask"].sum())
        mine = features_from_length(length)
        for key, value in mine.items():
            want = ref[f"feat.{key}"]
            np.testing.assert_array_equal(np.asarray(value).astype(want.dtype), want, err_msg=key)


@needs_weights
@pytest.mark.slow
def test_generated_backbone_has_protein_geometry(model):
    from mufold.models.genie3.generate import generate

    coords = generate(model, 50, key=jax.random.key(0))
    steps = np.linalg.norm(coords[1:] - coords[:-1], axis=-1)
    assert 3.6 < steps.mean() < 4.0, steps.mean()
    assert steps.std() < 0.2, steps.std()

    pair = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
    np.fill_diagonal(pair, np.inf)
    assert pair.min() > 3.0, pair.min()

    radius = np.sqrt(((coords - coords.mean(0)) ** 2).sum(-1).mean())
    assert 8.0 < radius < 16.0, radius


def test_closed_form_quaternion_matches_an_eigendecomposition():
    def via_eigh(rot):
        r00, r01, r02 = rot[..., 0, 0], rot[..., 0, 1], rot[..., 0, 2]
        r10, r11, r12 = rot[..., 1, 0], rot[..., 1, 1], rot[..., 1, 2]
        r20, r21, r22 = rot[..., 2, 0], rot[..., 2, 1], rot[..., 2, 2]
        k = (
            jnp.stack(
                [
                    jnp.stack([r00 + r11 + r22, r21 - r12, r02 - r20, r10 - r01], -1),
                    jnp.stack([r21 - r12, r00 - r11 - r22, r01 + r10, r02 + r20], -1),
                    jnp.stack([r02 - r20, r01 + r10, r11 - r00 - r22, r12 + r21], -1),
                    jnp.stack([r10 - r01, r02 + r20, r12 + r21, r22 - r00 - r11], -1),
                ],
                -2,
            )
            / 3.0
        )
        return canonical_sign(jnp.linalg.eigh(k)[1][..., -1])

    key = jax.random.key(0)
    q, r = jnp.linalg.qr(jax.random.normal(key, (2000, 3, 3)))
    rots = q * jnp.sign(jnp.diagonal(r, axis1=-2, axis2=-1))[:, None, :]
    rots = rots.at[jnp.linalg.det(rots) < 0, :, 0].multiply(-1)
    assert bool(is_rotation(rots).all())
    np.testing.assert_allclose(rot_to_quat(rots), via_eigh(rots), atol=1e-5)


def test_quaternion_handles_half_turns():
    turns = jnp.stack(
        [jnp.eye(3)]
        + [jnp.diag(jnp.asarray(d, jnp.float32)) for d in ([1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0])]
    )
    quats = rot_to_quat(turns)
    assert bool(jnp.isfinite(quats).all())
    np.testing.assert_allclose(quat_to_rot(quats), turns, atol=1e-6)


CONDITIONAL = ["motif_1LDB", "motif_rsvf", "binder_bhrf1"]


@needs_weights
@pytest.mark.parametrize("name", CONDITIONAL)
def test_conditional_denoiser_matches_reference(model, name):
    from mufold.models.genie3.model.embedders import conditional_structure_frames

    ref = _fixture(name)
    assert ref["feat.cond_struct_mask"].sum() > 0
    assert ref["feat.cond_seq_mask"].sum() > 0
    if name == "motif_rsvf":
        assert ref["feat.cond_group"].max() >= 3, "needs >1 group to test the group sum"
    if name == "binder_bhrf1":
        assert ref["feat.cond_interface_mask"].sum() > 0
        assert ref["feat.is_atomized"].sum() > 0
    feats = _feats(ref)

    cond = conditional_structure_frames(feats)
    assert_close(cond.rots, ref["cond_fi_rots"])
    assert_close(cond.trans, ref["cond_fi_trans"])

    out = eqx.filter_jit(V1Denoiser.__call__)(model, feats, jnp.asarray(ref["xl"]), jnp.asarray(ref["t"])[0])
    assert_close(out, ref["out"])


@needs_weights
def test_the_structure_decoder_ignores_tokens_without_a_frame(model):
    ref = _fixture("unconditional_50")
    feats = _feats(ref)
    run = eqx.filter_jit(V1Denoiser.__call__)
    xl, t = jnp.asarray(ref["t900.xl"]), jnp.asarray(ref["t900.t"])[0]

    assert bool((feats["token_struct_frame_mask"] == feats["token_mask"]).all())
    without = feats | {"token_struct_frame_mask": feats["token_struct_frame_mask"].at[7].set(0.0)}
    masked, unmasked = np.asarray(run(model, without, xl, t)), np.asarray(run(model, feats, xl, t))
    assert not np.allclose(masked, unmasked)
    assert float(np.abs(masked - unmasked).max()) > 1e-4


def test_conditioning_groups_are_not_capped():
    from mufold.models.genie3.model.embedders import V1PairFeatureNet

    n = 12
    feats = {
        "cond_group": jnp.arange(1, n + 1, dtype=jnp.int32),
        "cond_struct_mask": jnp.ones(n),
    }
    mask = V1PairFeatureNet._cond_group_pair_mask(feats)
    np.testing.assert_array_equal(np.asarray(mask), np.eye(n))

    shared = {
        "cond_group": jnp.asarray([0, 9, 9, 3]),
        "cond_struct_mask": jnp.asarray([0.0, 1, 1, 1]),
    }
    expected = np.zeros((4, 4))
    expected[1:3, 1:3] = 1.0
    expected[3, 3] = 1.0
    np.testing.assert_array_equal(np.asarray(V1PairFeatureNet._cond_group_pair_mask(shared)), expected)
