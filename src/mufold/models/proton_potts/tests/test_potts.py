import itertools

import jax
import jax.numpy as jnp
import numpy as np

from mufold.models.proton_potts import candidate_energies, energy, gibbs_sample
from mufold.models.proton_potts.potts import block_potentials, joint_table, selective_energy, selective_unary
from mufold.models.proton_potts.tests.test_parity import engine_fixture


def test_every_single_mutation_matches_full_hamiltonian():
    f, ctx, _ = engine_fixture()
    s = jnp.asarray(f["sequence"])
    cand = np.asarray(candidate_energies(ctx, s))
    h = float(energy(ctx, s))
    for p, a in itertools.product(range(7), range(30)):
        expected = float(energy(ctx, s.at[p].set(a))) - h
        np.testing.assert_allclose(cand[p, a] - cand[p, int(s[p])], expected, atol=2e-6)


def test_reversed_block_order_and_exact_joint_energies():
    f, ctx, _ = engine_fixture()
    s = jnp.asarray(f["sequence"])
    block = jnp.array([4, 2, 1])
    unary, pairs = block_potentials(ctx, s, block)
    joint = np.asarray(joint_table(unary, pairs))
    reference = joint[tuple(np.asarray(s)[np.asarray(block)])]
    h = float(energy(ctx, s))
    for assignment in itertools.product((0, 7, 21, 25), repeat=3):
        actual = float(energy(ctx, s.at[block].set(jnp.asarray(assignment)))) - h
        np.testing.assert_allclose(joint[assignment] - reference, actual, atol=2e-6)


def test_selectivity_is_exactly_unary_away_from_pins():
    f, ctx, pins = engine_fixture()
    s = jnp.asarray(f["sequence"])
    unary = np.asarray(selective_unary(ctx, pins))
    before = float(selective_energy(ctx, s, pins))
    for assignment in itertools.product((0, 7, 21), repeat=2):
        new = s.at[jnp.array([1, 4])].set(jnp.asarray(assignment))
        actual = float(selective_energy(ctx, new, pins)) - before
        expected = sum(unary[p, a] - unary[p, int(s[p])] for p, a in zip((1, 4), assignment, strict=True))
        np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_gibbs_preserves_fixed_residues_and_reduces_energy_at_zero_temperature():
    f, ctx, _ = engine_fixture()
    s = jnp.asarray(f["sequence"])
    free = jnp.array([False, True, True, True, True, False, False])
    result, h = gibbs_sample(ctx, s, free, f["valid"], jax.random.key(1), temperature=0)
    np.testing.assert_array_equal(result[~free], s[~free])
    assert float(h) <= float(energy(ctx, s)) + 1e-5
    assert f["valid"][np.asarray(result[free])].all()
