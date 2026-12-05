import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.opendde.tfg import GuidanceConfig, Term, total_energy
from mufold.models.opendde.tfg.engine import guided_step
from mufold.models.opendde.tfg.geometry import abs_dihedral, angle, dihedral, distance
from mufold.models.opendde.tfg.potentials import (
    flat_bottom_linear,
    flat_bottom_parabolic,
    interchain_bond_energy,
    vdw_radii,
)
from mufold.nn.alphafold3.sampler import SamplerConfig, sample_diffusion


def test_distance_on_known_points():
    coords = jnp.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 1.0]])
    got = distance(coords, jnp.array([[0, 0], [1, 2]]))
    np.testing.assert_allclose(got, [5.0, 1.0], atol=1e-5)


@pytest.mark.parametrize(
    ("third", "expected"),
    [([1.0, 0.0, 0.0], 0.0), ([0.0, 1.0, 0.0], jnp.pi / 2), ([-1.0, 0.0, 0.0], jnp.pi)],
)
def test_angle_on_known_geometry(third, expected):
    coords = jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], third])
    got = angle(coords, jnp.array([[0], [1], [2]]))
    np.testing.assert_allclose(got, [expected], atol=1e-5)


def test_dihedral_is_zero_when_planar_and_cis():
    coords = jnp.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0]])
    got = abs_dihedral(coords, jnp.array([[0], [1], [2], [3]]))
    np.testing.assert_allclose(got, [0.0], atol=1e-4)


def test_dihedral_is_pi_when_trans():
    coords = jnp.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 1e-4]])
    got = abs_dihedral(coords, jnp.array([[0], [1], [2], [3]]))
    np.testing.assert_allclose(got, [jnp.pi], atol=1e-3)


def test_exactly_planar_trans_dihedral_is_degenerate():
    coords = jnp.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    index = jnp.array([[0], [1], [2], [3]])
    np.testing.assert_allclose(abs_dihedral(coords, index), [0.0], atol=1e-6)
    nudged = coords.at[3, 2].set(1e-6)
    np.testing.assert_allclose(abs_dihedral(nudged, index), [jnp.pi], atol=1e-3)


def test_dihedral_sign_flips_with_chirality():
    base = jnp.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 1.0]])
    mirrored = base.at[3, 2].set(-1.0)
    index = jnp.array([[0], [1], [2], [3]])
    np.testing.assert_allclose(dihedral(base, index), -dihedral(mirrored, index), atol=1e-4)


def test_flat_bottom_is_zero_inside_the_interval():
    value = jnp.array([1.0, 1.5, 2.0])
    np.testing.assert_allclose(flat_bottom_linear(value, lower=0.5, upper=2.5), 0.0)
    np.testing.assert_allclose(flat_bottom_parabolic(value, lower=0.5, upper=2.5), 0.0)


def test_flat_bottom_penalizes_both_directions():
    value = jnp.array([0.0, 3.0])
    np.testing.assert_allclose(flat_bottom_linear(value, lower=1.0, upper=2.0), [1.0, 1.0])
    np.testing.assert_allclose(flat_bottom_parabolic(value, lower=1.0, upper=2.0), [0.5, 0.5])


def test_one_sided_bounds_are_honored():
    value = jnp.array([0.0, 5.0])
    np.testing.assert_allclose(flat_bottom_linear(value, upper=1.0), [0.0, 4.0])
    np.testing.assert_allclose(flat_bottom_linear(value, lower=1.0), [1.0, 0.0])


def test_vdw_table_matches_rdkit():
    from rdkit.Chem import GetPeriodicTable

    table = vdw_radii()
    assert table.shape == (128,)
    np.testing.assert_allclose(table[0], GetPeriodicTable().GetRvdw(1))
    np.testing.assert_allclose(table[5], GetPeriodicTable().GetRvdw(6))
    np.testing.assert_array_equal(table[118:], 0.0)


@pytest.fixture
def stretched_bond():
    coords = jnp.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    feats = {"interchain_bond_index": jnp.array([[0], [1]])}
    return coords, feats


def test_term_weight_scales_the_energy(stretched_bond):
    coords, feats = stretched_bond
    single = total_energy(coords, feats, [Term.named("InterchainBondPotential", weight=1.0)])
    double = total_energy(coords, feats, [Term.named("InterchainBondPotential", weight=2.0)])
    np.testing.assert_allclose(double, 2.0 * single, rtol=1e-6)
    np.testing.assert_allclose(single, 8.0, atol=1e-4)


def test_term_interval_gates_by_step(stretched_bond):
    coords, feats = stretched_bond
    term = Term.named("InterchainBondPotential", weight=1.0, interval=3)
    on = [int(step) for step in range(6) if float(total_energy(coords, feats, [term], step)) > 0]
    assert on == [0, 3]


def test_unknown_potential_is_rejected():
    with pytest.raises(ValueError, match="unknown potential"):
        Term.named("NoSuchPotential", weight=1.0)


def test_energy_gradient_points_the_atoms_together(stretched_bond):
    coords, feats = stretched_bond
    terms = [Term.named("InterchainBondPotential", weight=1.0)]
    grad = jax.grad(lambda c: total_energy(c, feats, terms))(coords)
    assert float(grad[0, 0]) < 0
    assert float(grad[1, 0]) > 0


def identity_denoiser(x_noisy, noise_level):
    return x_noisy


def test_guided_step_reduces_the_restraint_energy(stretched_bond):
    coords, feats = stretched_bond
    config = GuidanceConfig(
        terms=[Term.named("InterchainBondPotential", weight=1.0)],
        rho=0.0,
        mu=0.05,
        inner_steps=10,
    )
    x = coords[None]
    before = float(interchain_bond_energy(x[0], feats))
    out = guided_step(
        identity_denoiser,
        x,
        jnp.array([1.0]),
        jnp.float32(0.0),
        key=jax.random.key(0),
        feats=feats,
        config=config,
        step=0,
        step_scale=1.0,
    )
    after = float(interchain_bond_energy(out[0], feats))
    assert after < before, f"guidance did not help: {before:.3f} -> {after:.3f}"


def test_denoiser_path_guidance_differentiates_through_the_network(stretched_bond):
    coords, feats = stretched_bond
    config = GuidanceConfig(terms=[Term.named("InterchainBondPotential", weight=1.0)], rho=0.1, mu=0.0)
    x = coords[None]

    def scaling_denoiser(x_noisy, noise_level):
        return 0.5 * x_noisy

    out = guided_step(
        scaling_denoiser,
        x,
        jnp.array([1.0]),
        jnp.float32(0.0),
        key=jax.random.key(1),
        feats=feats,
        config=config,
        step=0,
        step_scale=1.0,
    )
    assert jnp.isfinite(out).all()
    unguided = guided_step(
        scaling_denoiser,
        x,
        jnp.array([1.0]),
        jnp.float32(0.0),
        key=jax.random.key(1),
        feats=feats,
        config=GuidanceConfig(terms=config.terms, rho=0.0, mu=0.0),
        step=0,
        step_scale=1.0,
    )
    assert not jnp.allclose(out, unguided)


def test_zero_strength_guidance_is_the_plain_predictor(stretched_bond):
    coords, feats = stretched_bond
    x = coords[None]
    t_hat, c_tau = jnp.array([2.0]), jnp.float32(0.0)

    def denoiser(x_noisy, noise_level):
        return 0.25 * x_noisy

    guided = guided_step(
        denoiser,
        x,
        t_hat,
        c_tau,
        key=jax.random.key(2),
        feats=feats,
        config=GuidanceConfig(terms=(), rho=0.0, mu=0.0),
        step=0,
        step_scale=1.5,
    )
    x0 = denoiser(x, t_hat)
    direction = (x - x0) / t_hat[..., None, None]
    expected = x + 1.5 * (c_tau - t_hat[..., None, None]) * direction
    np.testing.assert_allclose(guided, expected, atol=1e-5)


def test_guidance_plugs_into_the_sampler(stretched_bond):
    _, feats = stretched_bond
    config = GuidanceConfig(terms=[Term.named("InterchainBondPotential", weight=1.0)], rho=0.0, mu=0.02)

    def guidance(x_noisy, t_hat, c_tau, key, step):
        return guided_step(
            identity_denoiser,
            x_noisy,
            t_hat,
            c_tau,
            key=key,
            feats=feats,
            config=config,
            step=step,
            step_scale=1.0,
        )

    out = sample_diffusion(
        identity_denoiser,
        jax.random.key(3),
        (1, 2, 3),
        config=SamplerConfig(num_steps=4),
        guidance=guidance,
    )
    assert out.shape == (1, 2, 3)
    assert jnp.isfinite(out).all()


def test_monte_carlo_smoothing_runs_and_stays_finite(stretched_bond):
    coords, feats = stretched_bond
    config = GuidanceConfig(
        terms=[Term.named("InterchainBondPotential", weight=1.0)],
        rho=0.0,
        mu=0.05,
        inner_steps=3,
        eps_std=0.1,
        eps_batch=4,
    )
    out = guided_step(
        identity_denoiser,
        coords[None],
        jnp.array([1.0]),
        jnp.float32(0.0),
        key=jax.random.key(4),
        feats=feats,
        config=config,
        step=0,
        step_scale=1.0,
    )
    assert jnp.isfinite(out).all()


def test_outer_steps_must_be_positive(stretched_bond):
    coords, feats = stretched_bond
    with pytest.raises(ValueError, match="outer_steps"):
        guided_step(
            identity_denoiser,
            coords[None],
            jnp.array([1.0]),
            jnp.float32(0.0),
            key=jax.random.key(5),
            feats=feats,
            config=GuidanceConfig(terms=(), outer_steps=0),
            step=0,
            step_scale=1.0,
        )
