import jax
import jax.numpy as jnp
import numpy as np
import pytest
from biotite.structure import AtomArray

from mufold.guidance import (
    AtomDistanceRestraint,
    CoordinateGuidance,
    InterchainClashPotential,
    PatchContactRestraint,
)
from mufold.nn.alphafold3.sampler import SamplerConfig, sample_diffusion


def test_atom_distance_restraint_handles_long_distances_and_from_atoms():
    atoms = AtomArray(3)
    atoms.chain_id = np.array(["A", "A", "B"])
    atoms.res_id = np.array([1, 2, 1])
    atoms.atom_name = np.array(["NZ", "CA", "NZ"])
    atoms.coord = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [45.0, 0.0, 0.0]], dtype=np.float32)

    # 30 A crosslink ceiling (past typical 22-25 A distograms) on named NZ atoms.
    pot = AtomDistanceRestraint.from_atoms(atoms, [(("A", 1, "NZ"), ("B", 1, "NZ"), 10.0, 30.0)], weight=1.0)
    coords = jnp.asarray(atoms.coord)
    assert float(pot.energy(coords)) == pytest.approx(0.5 * 15.0**2, rel=1e-4)

    guidance = CoordinateGuidance((pot,), step_size=0.1, inner_steps=30, max_shift=1.0)
    refined = guidance.refine(coords)
    dist = float(jnp.linalg.norm(refined[0] - refined[2]))
    assert dist <= 30.05
    # Unrestrained atom 1 stays untouched.
    np.testing.assert_allclose(refined[1], coords[1], atol=1e-6)

    with pytest.raises(ValueError, match="expected 1 atom"):
        AtomDistanceRestraint.from_atoms(atoms, [(("A", 99, "NZ"), ("B", 1, "NZ"), 0.0, 10.0)])


def test_patch_contact_restraint_pulls_top_k_target_groups():
    # 3 target groups at x=10, 12, 50; binder atom at x=0; k=2 pulls the 2 closest groups within 5 A.
    coords = jnp.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [12.0, 0.0, 0.0], [50.0, 0.0, 0.0]], jnp.float32)
    pot = PatchContactRestraint([[1, -1], [2, -1], [3, -1]], [0], k=2, cutoff=5.0, weight=1.0)
    before = float(pot.energy(coords))
    assert before == pytest.approx(0.5 * (5.0**2 + 7.0**2), rel=1e-4)

    refined = CoordinateGuidance((pot,), step_size=0.2, inner_steps=20, max_shift=1.0).refine(coords)
    assert float(pot.energy(refined)) < 1e-2
    # Distant 3rd group (index 3) was outside top-k and stays untouched.
    np.testing.assert_allclose(refined[3], coords[3], atol=1e-6)


def test_interchain_clash_potential_separates_only_cross_chain_overlaps():
    # Atoms 0,1 on chain 0 overlap (intra-chain -> ignored); atom 2 on chain 1 overlaps atom 1 (-> repelled).
    coords = jnp.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]], jnp.float32)
    pot = InterchainClashPotential([0, 0, 1], min_distance=2.2, weight=1.0)
    e0 = float(pot.energy(coords))
    assert e0 > 0.0
    refined = CoordinateGuidance((pot,), step_size=0.2, inner_steps=25, max_shift=0.5).refine(coords)
    assert float(jnp.linalg.norm(refined[2] - refined[1])) >= 2.15
    assert float(jnp.linalg.norm(refined[2] - refined[0])) >= 2.15
    assert float(pot.energy(refined)) < 1e-3


def test_coordinate_guidance_integrates_with_sample_diffusion_and_respects_schedule():
    pot = AtomDistanceRestraint([[0, 1]], min_distance=0.0, max_distance=4.0, weight=2.0)
    guidance = CoordinateGuidance((pot,), step_size=0.2, inner_steps=10, start_frac=0.5, end_frac=1.0, max_shift=2.0)
    target = jnp.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], jnp.float32)

    def constant_denoiser(x_noisy, _t):
        return jnp.broadcast_to(target, x_noisy.shape)

    cfg = SamplerConfig(num_steps=4, num_samples=2, gamma_0=0.0, noise_scale=0.0, step_scale=1.0)
    plain = sample_diffusion(constant_denoiser, jax.random.key(0), (2, 2, 3), config=cfg)
    guided = sample_diffusion(constant_denoiser, jax.random.key(0), (2, 2, 3), config=cfg, guide=guidance)
    d_plain = np.linalg.norm(np.asarray(plain[:, 0] - plain[:, 1]), axis=-1)
    d_guided = np.linalg.norm(np.asarray(guided[:, 0] - guided[:, 1]), axis=-1)
    assert (d_guided < d_plain - 5.0).all()
