import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.opendde.tfg import (
    GuidanceConfig,
    RigidConfig,
    Term,
    TFGConstraint,
    engine,
    guided_sample_diffusion,
    guided_step,
    total_energy,
)
from mufold.models.opendde.tfg.geometry import abs_dihedral, angle, dihedral, distance
from mufold.models.opendde.tfg.potentials import (
    flat_bottom_linear,
    flat_bottom_parabolic,
    interchain_bond_energy,
    vdw_radii,
)
from mufold.nn.alphafold3.sampler import SamplerConfig, sample_diffusion


@pytest.mark.parametrize(
    ("measure", "coords", "expected"),
    [
        (distance, [[0, 0, 0], [3, 4, 0]], 5.0),
        (angle, [[1, 0, 0], [0, 0, 0], [1, 0, 0]], 0.0),
        (angle, [[1, 0, 0], [0, 0, 0], [0, 1, 0]], np.pi / 2),
        (angle, [[1, 0, 0], [0, 0, 0], [-1, 0, 0]], np.pi),
        (abs_dihedral, [[1, 1, 0], [0, 0, 0], [1, 0, 0], [2, 1, 0]], 0.0),
        (abs_dihedral, [[1, 1, 0], [0, 0, 0], [1, 0, 0], [0, -1, 1e-6]], np.pi),
        # Exactly planar trans is degenerate.
        (abs_dihedral, [[1, 1, 0], [0, 0, 0], [1, 0, 0], [0, -1, 0]], 0.0),
        (dihedral, [[1, 1, 0], [0, 0, 0], [1, 0, 0], [2, 0, 1]], np.pi / 2),
        (dihedral, [[1, 1, 0], [0, 0, 0], [1, 0, 0], [2, 0, -1]], -np.pi / 2),
    ],
)
def test_geometry_on_known_points(measure, coords, expected):
    got = measure(jnp.array(coords, jnp.float32), jnp.arange(len(coords))[:, None])
    np.testing.assert_allclose(got, [expected], atol=1e-3)


@pytest.mark.parametrize(
    ("bounds", "violation"),
    [
        ({"lower": 1.0, "upper": 2.0}, [1.0, 0.0, 3.0]),
        ({"upper": 1.0}, [0.0, 0.5, 4.0]),
        ({"lower": 1.0}, [1.0, 0.0, 0.0]),
    ],
)
def test_flat_bottom_penalizes_only_outside_its_bounds(bounds, violation):
    value, violation = jnp.array([0.0, 1.5, 5.0]), np.array(violation)
    np.testing.assert_allclose(flat_bottom_linear(value, **bounds), violation)
    np.testing.assert_allclose(flat_bottom_parabolic(value, **bounds), 0.5 * violation**2)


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


def test_terms_are_weighted_and_gated_by_step(stretched_bond):
    coords, feats = stretched_bond
    term = Term.named("InterchainBondPotential", weight=2.0, interval=3)
    energies = [float(total_energy(coords, feats, [term], step)) for step in range(4)]
    np.testing.assert_allclose(energies, [16.0, 0.0, 0.0, 16.0], atol=1e-4)


def test_unknown_potential_is_rejected():
    with pytest.raises(ValueError, match="unknown potential"):
        Term.named("NoSuchPotential", weight=1.0)


def _step(denoise, coords, feats, config, *, t_hat=1.0, step_scale=1.0):
    return guided_step(
        denoise,
        coords[None],
        jnp.array([t_hat]),
        jnp.float32(0.0),
        key=jax.random.key(0),
        feats=feats,
        config=config,
        step=0,
        step_scale=step_scale,
    )[0]


BOND = (Term.named("InterchainBondPotential", weight=1.0),)


@pytest.mark.parametrize("smoothing", [{}, {"eps_std": 0.1, "eps_batch": 4}])
def test_guided_step_reduces_the_restraint_energy(stretched_bond, smoothing):
    coords, feats = stretched_bond
    config = GuidanceConfig(terms=BOND, mu=0.05, inner_steps=10, **smoothing)
    out = _step(lambda x, t: x, coords, feats, config)
    assert interchain_bond_energy(out, feats) < interchain_bond_energy(coords, feats)


def test_denoiser_path_guidance_differentiates_through_the_network(stretched_bond):
    coords, feats = stretched_bond
    guided, plain = (
        _step(lambda x, t: 0.5 * x, coords, feats, GuidanceConfig(terms=BOND, rho=rho, mu=0.0)) for rho in (0.1, 0.0)
    )
    assert jnp.isfinite(guided).all()
    assert not jnp.allclose(guided, plain)


def test_zero_strength_guidance_is_the_plain_predictor(stretched_bond):
    coords, feats = stretched_bond
    out = _step(lambda x, t: 0.25 * x, coords, feats, GuidanceConfig(mu=0.0), t_hat=2.0, step_scale=1.5)
    np.testing.assert_allclose(out, coords - 1.5 * 0.75 * coords, atol=1e-5)


def test_each_outer_step_draws_new_noise(stretched_bond, monkeypatch):
    coords, feats = stretched_bond
    keys = []

    def record(key, shape, dtype):
        keys.append(tuple(np.asarray(jax.random.key_data(key)).tolist()))
        return jnp.zeros(shape, dtype)

    monkeypatch.setattr(engine, "atom_noise", record)
    _step(lambda x, t: x, coords, feats, GuidanceConfig(mu=0.0, outer_steps=3))
    assert len(set(keys)) == 3
    with pytest.raises(ValueError, match="outer_steps"):
        _step(lambda x, t: x, coords, feats, GuidanceConfig(outer_steps=0))


def test_guidance_plugs_into_the_sampler(stretched_bond):
    _, feats = stretched_bond

    def denoise(x, t):
        return x

    def guidance(x_noisy, t_hat, c_tau, key, step):
        config = GuidanceConfig(terms=BOND, mu=0.02)
        return guided_step(
            denoise, x_noisy, t_hat, c_tau, key=key, feats=feats, config=config, step=step, step_scale=1.0
        )

    out = sample_diffusion(denoise, jax.random.key(3), (1, 2, 3), config=SamplerConfig(num_steps=4), guidance=guidance)
    assert out.shape == (1, 2, 3)
    assert jnp.isfinite(out).all()


@pytest.mark.parametrize(("contact", "pulled"), [("auto", True), ("off", True), ("control", False)])
def test_a_contact_among_three_chains_falls_back_to_the_atom_restraint(contact, pulled):
    chains = np.arange(3)
    feats = {
        "asym_id": chains,
        "atom_to_token_idx": chains,
        "user_distance_restraint_index": np.array([[0], [2]]),
        "user_distance_restraint_lower_bound": np.array([3.5]),
        "user_distance_restraint_upper_bound": np.array([8.0]),
    }
    apart = jnp.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [60.0, 0.0, 0.0]])
    out = guided_sample_diffusion(
        lambda x, t: jnp.broadcast_to(apart, x.shape),
        jax.random.key(0),
        (1, 3, 3),
        feats=feats,
        config=GuidanceConfig(rigid=RigidConfig(contact=contact)),
        num_steps=4,
        step_scale=1.0,
    )[0]
    assert (float(jnp.linalg.norm(out[0] - out[2])) < 30.0) == pulled


def test_a_contact_defaults_to_the_reference_window():
    ends = {"chain1": "A", "position1": 1, "chain2": "B", "position2": 2}
    (contact,) = TFGConstraint.from_dict({"contact": [ends]}).contact
    assert (contact.min_distance, contact.max_distance) == (3.5, 8.0)
