import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.boltz2.config import SteeringConfig
from mufold.models.boltz2.potentials import geometry
from mufold.models.boltz2.potentials import potentials as pt
from mufold.models.boltz2.potentials.schedules import table
from mufold.models.boltz2.potentials.steering import (
    build_steering,
    guidance_update,
    resampling_energy,
)
from mufold.models.boltz2.tests._fixtures import load_fixture
from mufold.tests._fixtures import highest_precision as highest_precision

pytestmark = pytest.mark.parity

AREA = "potentials"
N_STEPS, STEPS = 20, (1, 10, 19)
REFERENCE_NAME = {pt.ContactPotential: "ContactPotentital"}


def _features(fx: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k.removeprefix("feat."): v for k, v in fx.items() if k.startswith("feat.")}


def _all_potentials() -> dict[type[pt.Potential], dict]:
    return dict(pt.get_potentials(fk_steering=True, physical_guidance_update=True, contact_guidance_update=True))


def _build(cls: type[pt.Potential], fx: dict, **kwargs) -> pt.Potential:
    potential = cls.build(_features(fx), _all_potentials()[cls], N_STEPS, **kwargs)
    assert potential is not None
    return potential


@eqx.filter_jit
def _energy(potential: pt.Potential, coords: jax.Array, step: int) -> jax.Array:
    return jax.vmap(potential.energy, in_axes=(0, None))(coords, jnp.int32(step))


@eqx.filter_jit
def _gradient(potential: pt.Potential, coords: jax.Array, step: int) -> jax.Array:
    return jax.vmap(potential.gradient, in_axes=(0, None))(coords, jnp.int32(step))


@pytest.fixture(scope="module")
def fx() -> dict[str, np.ndarray]:
    return load_fixture(AREA, "potentials")


@pytest.mark.parametrize("cls", list(_all_potentials()), ids=lambda c: c.__name__)
def test_energy_and_reference_gradient(fx, cls):
    name = REFERENCE_NAME.get(cls, cls.__name__)
    coords = jnp.asarray(fx["coords"])
    for pad in (1, 7):
        potential = _build(cls, fx, reference_gradients=True, pad_multiple=pad)
        for i, step in enumerate(STEPS):
            energy = _energy(potential, coords, step)
            np.testing.assert_allclose(energy, fx[f"{name}.{i}.energy"], rtol=1e-5, atol=1e-5)
            grad = _gradient(potential, coords, step)
            np.testing.assert_allclose(grad, fx[f"{name}.{i}.gradient"], rtol=0, atol=5e-5)


@pytest.mark.parametrize(
    "cls",
    [c for c in _all_potentials() if c not in (pt.ContactPotential, pt.TemplateReferencePotential)],
    ids=lambda c: c.__name__,
)
def test_default_gradient_is_the_reference_gradient(fx, cls):
    coords = jnp.asarray(fx["coords"])
    potential = _build(cls, fx)
    for i, step in enumerate(STEPS):
        grad = _gradient(potential, coords, step)
        np.testing.assert_allclose(grad, fx[f"{cls.__name__}.{i}.gradient"], atol=5e-5)


def test_contact_default_gradient_is_autograd_of_reference_energy(fx):
    coords = jnp.asarray(fx["coords"])
    potential = _build(pt.ContactPotential, fx)
    for i, step in enumerate(STEPS):
        grad = np.asarray(_gradient(potential, coords, step))
        auto = fx[f"ContactPotentital.{i}.autograd"]
        finite = np.isfinite(auto)
        np.testing.assert_allclose(grad[finite], auto[finite], atol=5e-5)
        # Autograd returns NaN at the underflow cutoff.
        np.testing.assert_array_equal(grad[~finite], 0.0)
        assert np.isfinite(grad).all()


def test_template_default_gradient_is_autograd_broadcast_to_tokens(fx):
    coords = jnp.asarray(fx["coords"])
    potential = _build(pt.TemplateReferencePotential, fx)
    assert isinstance(potential, pt.TemplateReferencePotential)
    rep = np.asarray(potential.ref_atom_index)
    tok = np.asarray(potential.ref_token_index)
    for i, step in enumerate(STEPS):
        grad = _gradient(potential, coords, step)
        auto = fx[f"TemplateReferencePotential.{i}.autograd"][:, rep][:, tok]
        np.testing.assert_allclose(grad, auto, atol=5e-5)


def test_template_multi_force_gradient_tiling(fx):
    coords = jnp.asarray(fx["coords"])
    feats = _features(fx)
    params = _all_potentials()[pt.TemplateReferencePotential]
    grads = []
    for r in (True, False):
        p = pt.TemplateReferencePotential.build(feats, params, N_STEPS, reference_gradients=r)
        assert p is not None
        grads.append(np.asarray(_gradient(p, coords, 1)))
    assert np.abs(grads[0] - grads[1]).max() > 0.5

    single = dict(feats, template_force=np.asarray([True, False]))
    for r in (True, False):
        p = pt.TemplateReferencePotential.build(single, params, N_STEPS, reference_gradients=r)
        assert p is not None
        np.testing.assert_allclose(_energy(p, coords, 1), fx["TemplateSingle.energy"], rtol=1e-5)
        np.testing.assert_allclose(_gradient(p, coords, 1), fx["TemplateSingle.gradient"], atol=5e-5)


def test_contact_union_gradient_sign(on_cpu):
    fx = load_fixture(AREA, "union")
    feats = _features(fx)
    params = _all_potentials()[pt.ContactPotential]
    with jax.enable_x64(True):
        coords = jnp.asarray(fx["coords"], jnp.float64)
        for i in range(3):
            lam = float(fx[f"{i}.union_lambda"])
            grads = {}
            for flag in (True, False):
                p = pt.ContactPotential.build(feats, params, 1, reference_gradients=flag)
                p = eqx.tree_at(lambda q: q.union_lambda, p, jnp.asarray([lam], jnp.float64))
                np.testing.assert_allclose(_energy(p, coords, 0), fx[f"{i}.energy"], rtol=1e-12)
                grads[flag] = np.asarray(_gradient(p, coords, 0))
            np.testing.assert_allclose(grads[True], fx[f"{i}.reference"], atol=1e-10)
            np.testing.assert_allclose(grads[False], fx[f"{i}.finite_difference"], atol=1e-6)
            np.testing.assert_allclose(grads[False], fx[f"{i}.autograd"], atol=1e-10)
            gap = np.abs(grads[True] - grads[False]).max()
            assert gap > 0.1 if lam > 0 else gap < 1e-12

        singles = dict(feats, contact_union_index=np.arange(feats["contact_union_index"].size))
        both = []
        for flag in (True, False):
            p = pt.ContactPotential.build(singles, params, 1, reference_gradients=flag)
            p = eqx.tree_at(lambda q: q.union_lambda, p, jnp.asarray([2.0], jnp.float64))
            both.append(np.asarray(_gradient(p, coords, 0)))
        np.testing.assert_allclose(both[0], both[1], atol=1e-12)


def _two_atom_contact(distance: float, lam: float) -> tuple[pt.ContactPotential, jax.Array]:
    feats = {
        "contact_pair_index": np.asarray([[0], [1]]),
        "contact_union_index": np.asarray([0]),
        "contact_negation_mask": np.asarray([True]),
        "contact_thresholds": np.asarray([1.0], np.float32),
    }
    params = _all_potentials()[pt.ContactPotential]
    p = pt.ContactPotential.build(feats, params, 1)
    assert p is not None
    p = eqx.tree_at(lambda q: q.union_lambda, p, jnp.asarray([lam], jnp.float32))
    return p, jnp.asarray([[[0.0, 0.0, 0.0], [distance, 0.0, 0.0]]])


def test_union_underflow_zeroes_energy_at_ieee_subnormal_limit():
    lam = 8.0
    for violation, expected in ((96.0 / lam, 96.0 / lam), (108.0 / lam, 0.0), (10.0, 10.0)):
        p, coords = _two_atom_contact(1.0 + violation, lam)
        energy = float(_energy(p, coords, 0)[0])
        assert energy == pytest.approx(expected, rel=1e-5), violation
        assert np.isfinite(np.asarray(_gradient(p, coords, 0))).all()


def test_com_mean_counts_the_zero_seed(fx):
    p = _build(pt.SymmetricChainCOMPotential, fx)
    assert isinstance(p, pt.SymmetricChainCOMPotential)
    coords = fx["coords"][0]
    feats = _features(fx)
    chain = (feats["atom_to_token"] @ feats["asym_id"]).astype(int)
    real = feats["atom_pad_mask"] > 0
    com = np.asarray(p.reduce(jnp.asarray(coords)))
    for c in range(p.n_com):
        members = coords[real & (chain == c)]
        np.testing.assert_allclose(com[c], members.sum(0) / (len(members) + 1), rtol=1e-6)
        assert not np.allclose(com[c], members.mean(0), rtol=1e-3)


def test_com_gradient_translates_whole_chain(fx):
    p = _build(pt.SymmetricChainCOMPotential, fx)
    assert isinstance(p, pt.SymmetricChainCOMPotential)
    coords = jnp.asarray(fx["coords"][0])
    grad = np.asarray(p.gradient(coords, jnp.int32(STEPS[0])))
    com_grad = np.asarray(jax.grad(p.variable_energy)(p.reduce(coords), jnp.int32(STEPS[0])))
    assert np.abs(com_grad).max() > 0.1
    np.testing.assert_array_equal(grad, com_grad[np.asarray(p.com_index)])


def test_dihedral_value_is_clamped_arccos_and_gradient_is_analytic(on_cpu):
    rng = np.random.default_rng(0)
    base = rng.standard_normal((64, 4, 3))
    for twist in (1e-5, 0.3, math.pi - 1e-5):
        pts = base.copy()
        pts[:, 1] = [0.0, 0.0, 0.0]
        pts[:, 2] = [1.5, 0.0, 0.0]
        pts[:, 0] = [-0.5, 1.2, 0.0]
        pts[:, 3] = [2.0, 1.2 * math.cos(twist), 1.2 * math.sin(twist)]
        pts = pts + 1e-3 * rng.standard_normal(pts.shape)

        def phi(x: jax.Array) -> jax.Array:
            return geometry.dihedral(x[:, 0] - x[:, 1], x[:, 2] - x[:, 1], x[:, 2] - x[:, 3])

        with jax.enable_x64(True):
            x64 = jnp.asarray(pts)
            reference = geometry._dihedral_arccos(x64[:, 0] - x64[:, 1], x64[:, 2] - x64[:, 1], x64[:, 2] - x64[:, 3])
            np.testing.assert_allclose(phi(x64), reference, atol=1e-12)
            exact = jax.grad(lambda x: jnp.sum(jnp.sin(3 * phi(x))))(x64)

        x32 = jnp.asarray(pts, jnp.float32)
        grad = jax.grad(lambda x: jnp.sum(jnp.sin(3 * phi(x))))(x32)
        assert np.isfinite(grad).all()
        np.testing.assert_allclose(grad, exact, atol=2e-3 * np.abs(exact).max())


def test_exactly_planar_trans_dihedral_reads_zero():
    r_ij = jnp.asarray([[-1.0, 1.0, 0.0]])
    r_kj = jnp.asarray([[1.0, 0.0, 0.0]])
    r_kl = jnp.asarray([[1.0, 1.0, 0.0]])
    assert float(geometry.dihedral(r_ij, r_kj, r_kl)[0]) == 0.0
    assert float(geometry._dihedral_atan2(r_ij, r_kj, r_kl)[0]) == pytest.approx(math.pi)
    grad = jax.grad(lambda r: geometry.dihedral(r, r_kj, r_kl)[0])(r_ij)
    assert np.isfinite(grad).all()
    assert np.abs(grad).max() > 0.1


def test_abs_dihedral_derivative_is_plus_one_at_zero():
    assert float(jax.grad(lambda p: geometry.abs_dihedral(p).sum())(jnp.zeros(1))[0]) == 1.0
    feats = {
        "stereo_bond_index": np.asarray([[0], [1], [2], [3]]),
        "stereo_bond_orientations": np.asarray([True]),
    }
    params = _all_potentials()[pt.StereoBondPotential]
    p = pt.StereoBondPotential.build(feats, params, 1)
    assert p is not None
    coords = jnp.asarray([[-0.5, 1.2, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.0, 1.2, 1e-5]])
    assert float(p.energy(coords, jnp.int32(0))) > 2.0
    assert np.abs(np.asarray(p.gradient(coords, jnp.int32(0)))).max() > 0.1


def test_schedules_match_reference(fx):
    for cls, params in _all_potentials().items():
        name = REFERENCE_NAME.get(cls, cls.__name__)
        for key, value in params.items():
            want = fx[f"schedule.{name}.{key}"]
            np.testing.assert_array_equal(table(value, 200), want.astype(np.float32), err_msg=key)


def test_guidance_loop_and_fk_energy_match_reference():
    fx = load_fixture(AREA, "guidance")
    config = SteeringConfig(fk_steering=True, physical_guidance_update=True)
    steering = build_steering(_features(fx), config, int(fx["num_sampling_steps"]), reference_gradients=True)
    assert len(steering.potentials) == 9
    coords = jnp.asarray(fx["coords"])
    update = eqx.filter_jit(guidance_update)
    energy = eqx.filter_jit(resampling_energy)
    for i, step in enumerate(fx["steps"]):
        got = update(steering, coords, jnp.int32(step))
        np.testing.assert_allclose(got, fx[f"{i}.update"], atol=2e-4)
        e = energy(steering, coords, jnp.int32(step))
        np.testing.assert_allclose(e, fx[f"{i}.fk_energy"], rtol=1e-5, atol=1e-4)


def test_build_drops_potentials_without_work():
    feats = {
        "atom_pad_mask": np.ones(4, np.float32),
        "asym_id": np.zeros(2, np.int64),
        "atom_to_token": np.repeat(np.eye(2, dtype=np.int64), 2, axis=0),
        "ref_element": np.eye(128, dtype=np.int64)[[6, 6, 7, 8]],
        "connected_chain_index": np.zeros((2, 0), np.int64),
        "connected_atom_index": np.zeros((2, 0), np.int64),
        "symmetric_chain_index": np.zeros((2, 0), np.int64),
        "rdkit_bounds_index": np.zeros((2, 0), np.int64),
        "rdkit_bounds_bond_mask": np.zeros(0, bool),
        "rdkit_bounds_angle_mask": np.zeros(0, bool),
        "rdkit_lower_bounds": np.zeros(0, np.float32),
        "rdkit_upper_bounds": np.zeros(0, np.float32),
        "chiral_atom_index": np.zeros((4, 0), np.int64),
        "chiral_atom_orientations": np.zeros(0, bool),
        "stereo_bond_index": np.zeros((4, 0), np.int64),
        "stereo_bond_orientations": np.zeros(0, bool),
        "planar_bond_index": np.zeros((6, 0), np.int64),
        "contact_pair_index": np.zeros((2, 0), np.int64),
        "contact_union_index": np.zeros(0, np.int64),
        "contact_negation_mask": np.zeros(0, bool),
        "contact_thresholds": np.zeros(0, np.float32),
    }
    use_potentials = SteeringConfig(fk_steering=True, physical_guidance_update=True)
    steering = build_steering(feats, use_potentials, 10)
    assert steering.potentials == ()
    assert not steering.guidance
    assert steering.particles_per_sample == 3
