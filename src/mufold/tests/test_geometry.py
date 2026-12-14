import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.geometry import random_rotations, rotations_from_normals, weighted_rigid_align


def _inputs():
    k1, k2 = jax.random.split(jax.random.key(0))
    true = jax.random.normal(k1, (2, 16, 3))
    pred = jax.random.normal(k2, (2, 16, 3))
    ones = jnp.ones((2, 16))
    return true, pred, ones


def test_align_gradient_flows_through_true_coords_only():
    true, pred, ones = _inputs()
    target = jax.random.normal(jax.random.key(1), true.shape)

    def loss(t, p):
        return jnp.sum(weighted_rigid_align(t, p, ones, ones) * target)

    g_true, g_pred = jax.grad(loss, argnums=(0, 1))(true, pred)
    assert g_pred.shape == pred.shape
    np.testing.assert_array_equal(g_pred, 0.0)

    centered = target - target.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(jnp.linalg.norm(g_true, axis=(1, 2)), jnp.linalg.norm(centered, axis=(1, 2)), rtol=1e-4)


def test_align_is_a_rigid_transform_of_true_coords():
    true, pred, ones = _inputs()
    aligned = weighted_rigid_align(true, pred, ones, ones)
    d_true = jnp.linalg.norm(true[:, :, None] - true[:, None], axis=-1)
    d_aligned = jnp.linalg.norm(aligned[:, :, None] - aligned[:, None], axis=-1)
    np.testing.assert_allclose(d_true, d_aligned, atol=1e-5)
    np.testing.assert_allclose(aligned.mean(1), pred.mean(1), atol=1e-5)


def test_full_alignment_gradients_match_directional_derivatives():
    true, pred, ones = _inputs()
    probe = jax.random.normal(jax.random.key(10), true.shape)
    direction = jax.random.normal(jax.random.key(11), true.shape)
    direction /= jnp.linalg.norm(direction)

    def loss(t, p):
        aligned = weighted_rigid_align(t, p, ones, ones, stop_alignment_gradient=False)
        return jnp.sum(aligned * probe)

    grads = jax.grad(loss, argnums=(0, 1))(true, pred)
    for axis, gradient in enumerate(grads):
        plus, minus = [true, pred], [true, pred]
        plus[axis] += 1e-3 * direction
        minus[axis] -= 1e-3 * direction
        numerical = (loss(*plus) - loss(*minus)) / 2e-3
        np.testing.assert_allclose(jnp.sum(gradient * direction), numerical, rtol=1e-2, atol=2e-3)
    assert float(jnp.linalg.norm(grads[1])) > 0.1


def test_random_rotations_are_orthonormal():
    rot = random_rotations(jax.random.key(2), 4)
    np.testing.assert_allclose(rot @ jnp.swapaxes(rot, -1, -2), jnp.broadcast_to(jnp.eye(3), rot.shape), atol=1e-5)


def test_rotations_from_normals_is_the_quaternion_rotation():
    c = np.sqrt(0.5)
    quarter_turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for sign in (1.0, -1.0):
        rot = rotations_from_normals(jnp.array([sign * 3 * c, 0.0, 0.0, sign * 3 * c]))
        np.testing.assert_allclose(rot, quarter_turn, atol=1e-6)
    batch = rotations_from_normals(jax.random.normal(jax.random.key(3), (5, 2, 4)))
    assert batch.shape == (5, 2, 3, 3)
    np.testing.assert_allclose(jnp.linalg.det(batch), 1.0, atol=1e-5)


def test_align_never_reflects():
    rng = np.random.default_rng(2)
    x = jnp.asarray(rng.standard_normal((20, 3)).astype(np.float32) * 3.0)
    mirrored = x * jnp.array([1.0, 1.0, -1.0])
    ones = jnp.ones(20)
    aligned = weighted_rigid_align(x, mirrored, ones, ones, precision=jax.lax.Precision.HIGHEST)
    distances = lambda p: jnp.linalg.norm(p[:, None] - p[None], axis=-1)  # noqa: E731
    np.testing.assert_allclose(np.asarray(distances(aligned)), np.asarray(distances(x)), atol=1e-4)
    assert float(jnp.abs(aligned - mirrored).max()) > 0.5


@pytest.mark.parametrize("use_mlx", [False, True])
def test_horn_rotation_matches_svd_on_edge_cases(monkeypatch, use_mlx):
    import mufold.geometry as geom
    from mufold.geometry import _horn_rotation, _svd_rotation

    monkeypatch.setattr(geom, "mlx_available", lambda: use_mlx)

    eye = jnp.eye(3, dtype=jnp.float32)
    rot_180 = jnp.diag(jnp.array([-1.0, -1.0, 1.0], dtype=jnp.float32))
    planar = jnp.array([[2.0, 0.5, 0.0], [-0.3, 1.5, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float32)
    collinear = jnp.array([[3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float32)
    huge = eye * jnp.float32(1e38)
    zeros = jnp.zeros((3, 3), dtype=jnp.float32)
    rng = np.random.default_rng(7)
    rand = jnp.asarray(rng.standard_normal((2, 4, 3, 3)).astype(np.float32))

    r_horn = jax.vmap(_horn_rotation)(rand)
    r_svd = jax.vmap(_svd_rotation)(rand)
    assert jnp.isfinite(r_horn).all()
    np.testing.assert_allclose(np.asarray(jnp.linalg.det(r_horn)), 1.0, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(jnp.einsum("...ij,...ij->...", r_horn, rand)),
        np.asarray(jnp.einsum("...ij,...ij->...", r_svd, rand)),
        rtol=1e-5,
        atol=1e-5,
    )

    cases = jnp.stack([eye, rot_180, planar, collinear, huge, zeros])
    rh = _horn_rotation(cases)
    assert jnp.isfinite(rh).all()
    np.testing.assert_allclose(np.asarray(jnp.linalg.det(rh)), 1.0, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(jnp.einsum("bij,bkj->bik", rh, rh)),
        np.broadcast_to(np.eye(3), (len(cases), 3, 3)),
        atol=1e-5,
    )
    rs = _svd_rotation(cases[:4])
    np.testing.assert_allclose(
        np.asarray(jnp.einsum("bij,bij->b", rh[:4], cases[:4])),
        np.asarray(jnp.einsum("bij,bij->b", rs, cases[:4])),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(np.asarray(rh[4]), np.eye(3), atol=1e-5)


@pytest.mark.parametrize(
    ("case", "smooth"),
    [
        ("regular", True),
        ("neg_det", True),
        ("identity", True),
        ("planar", True),
        ("colinear", False),
        ("ambiguous_reflection", False),
    ],
)
def test_kabsch_vjp(case: str, smooth: bool) -> None:
    from mufold.geometry import _kabsch_rotation

    q, _ = jnp.linalg.qr(jax.random.normal(jax.random.key(1), (3, 3)))
    covs = {
        "regular": jax.random.normal(jax.random.key(0), (3, 3)),
        "neg_det": jnp.diag(jnp.array([3.0, 2.0, -1.0])),
        "identity": jnp.eye(3),
        "planar": jnp.diag(jnp.array([3.0, 2.0, 0.0])),
        "colinear": q @ jnp.diag(jnp.array([3.0, 0.0, 0.0])) @ q.T,
        "ambiguous_reflection": q @ jnp.diag(jnp.array([3.0, 1.0, -1.0])) @ q.T,
    }
    cov = covs[case].astype(jnp.float32)
    probe = jnp.arange(9, dtype=jnp.float32).reshape(3, 3)
    rot, vjp_fn = jax.vjp(_kabsch_rotation, cov)
    (g,) = vjp_fn(probe)
    assert jnp.isfinite(g).all()
    assert float(jnp.abs(g).max()) < 1e2
    if smooth:
        np.testing.assert_allclose(vjp_fn(rot @ (probe + probe.T))[0], 0.0, atol=1e-5)
        d = jax.random.normal(jax.random.key(3), (3, 3))
        d = d / jnp.linalg.norm(d)
        eps = 1e-3
        fd = float(jnp.sum((_kabsch_rotation(cov + eps * d) - _kabsch_rotation(cov - eps * d)) * probe) / (2 * eps))
        np.testing.assert_allclose(float(jnp.sum(g * d)), fd, rtol=2e-3, atol=2e-3)


def test_weighted_rigid_align_dispatches_highest_precision(monkeypatch):
    import mufold.geometry as geom

    true, pred, ones = _inputs()
    calls = []

    def fake_align(tc, pc, wt, mk, *, min_weight=0.0, fallback=None):
        calls.append(tc.shape)
        assert fallback is not None
        return fallback(tc, pc, wt, mk)

    monkeypatch.setattr(geom, "cuda_dt_op", lambda flag, op: fake_align)
    weighted_rigid_align(true, pred, ones, ones, precision=None)
    weighted_rigid_align(true, pred, ones, ones, precision=jax.lax.Precision.HIGHEST)
    assert len(calls) == 2
    weighted_rigid_align(true, pred, ones, ones, precision=jax.lax.Precision.DEFAULT)
    assert len(calls) == 2
