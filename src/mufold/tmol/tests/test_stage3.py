from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer.jax import _mlx as hpf_mlx

from mufold.tmol import (
    CoordinateRestraint,
    DihedralRestraint,
    DistanceRestraint,
    FastRelaxOptions,
    KinematicMoveMap,
    KinematicTree,
    MinimizationOptions,
    PackingOptions,
    PoseStack,
    RestraintSet,
    _metal,
    blocks,
    complete_atoms,
    fast_relax,
    kinematic_relax,
    prepare,
    relax,
    relax_batch,
)
from mufold.tmol._kinematics import torsion
from mufold.tmol.nonbonded import database
from mufold.tmol.tests._fixtures import load_fixture
from mufold.tmol.tests.test_disulfide import cystines
from mufold.tmol.tests.test_nonbonded import structure

pytestmark = pytest.mark.usefixtures("on_cpu")


def _fd_grad(fn, x: jnp.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(x, np.float64)
    out = np.zeros_like(arr)
    flat = arr.reshape(-1)
    flat_out = out.reshape(-1)
    for i in range(len(flat)):
        p = flat.copy()
        m = flat.copy()
        p[i] += eps
        m[i] -= eps
        flat_out[i] = float((fn(jnp.asarray(p.reshape(arr.shape))) - fn(jnp.asarray(m.reshape(arr.shape)))) / (2 * eps))
    return out


def test_restraints_energy_and_gradients_match_finite_differences():
    sys = prepare(structure(load_fixture("fast_relax", "beta2016")), score_function="beta2016")
    with jax.enable_x64():
        x = jnp.asarray(sys.coordinates, jnp.float64)
        perturbed = x + jnp.asarray(np.random.default_rng(0).normal(0, 0.3, x.shape), jnp.float64)
        coord_r = CoordinateRestraint.ca(sys, coordinates=x, weight=2.5, tolerance=0.1)
        bb_r = CoordinateRestraint.backbone(sys, coordinates=x, weight=1.0, tolerance=0.0)
        heavy_r = CoordinateRestraint.heavy(sys, coordinates=x, weight=0.5, tolerance=0.0)
        dist_r = DistanceRestraint.from_pairs([(0, 10), (2, 15)], target=5.0, weight=1.5, tolerance=0.2)
        upper_r = DistanceRestraint.from_pairs([(0, 10)], target=2.0, weight=1.0, upper_only=True)
        dihed_r = DihedralRestraint.from_quads([(0, 1, 2, 3)], target=0.5, weight=2.0)
        rset = RestraintSet((coord_r, bb_r, heavy_r, dist_r, upper_r, dihed_r))

        assert float(coord_r(x)) == 0.0
        assert float(bb_r(x)) == 0.0
        assert float(rset(perturbed)) > 0.0
        g = np.asarray(jax.grad(rset)(perturbed))
        fd = _fd_grad(rset, perturbed)
        np.testing.assert_allclose(g, fd, atol=1e-5, rtol=1e-5)


def test_kinematic_tree_roundtrip_torsions_and_jumps():
    for suite, name in (("fast_relax", "beta2016"), ("lkball", "mixed")):
        sys = prepare(structure(load_fixture(suite, name)), score_function="beta2016")
        tree = KinematicTree.from_system(sys)
        c0 = tree.coordinates(jnp.zeros(tree.n_dofs, jnp.float32))
        np.testing.assert_allclose(np.asarray(c0), np.asarray(sys.coordinates), atol=2e-5)

    # Exact phi, psi, omega, and sidechain chi rotation + rigid-body jump invariance
    sys = prepare(structure(load_fixture("lkball", "mixed")), score_function="beta2016")
    tree = KinematicTree.from_system(sys)
    assert sys.topology is not None
    db = database()["residues"]

    def atom_of(r: int, aname: str) -> int:
        assert sys.topology is not None
        return int(sys.topology.atom_maps[r][db[sys.topology.residue_types[r]]["atom_names"].index(aname)])

    d0 = jnp.zeros(tree.n_dofs, jnp.float32)
    c0 = tree.coordinates(d0)
    # Test phi on residue 1 (C0-N1-CA1-C1) and psi on residue 1 (N1-CA1-C1-N2)
    phi_q = jnp.array([atom_of(0, "C"), atom_of(1, "N"), atom_of(1, "CA"), atom_of(1, "C")])
    psi_q = jnp.array([atom_of(1, "N"), atom_of(1, "CA"), atom_of(1, "C"), atom_of(2, "N")])
    c_phi = tree.coordinates(d0.at[1].set(0.4))
    c_psi = tree.coordinates(d0.at[tree.n_res + 1].set(-0.3))
    dphi = float((torsion(c_phi[phi_q]) - torsion(c0[phi_q]) + np.pi) % (2 * np.pi) - np.pi)
    dpsi = float((torsion(c_psi[psi_q]) - torsion(c0[psi_q]) + np.pi) % (2 * np.pi) - np.pi)
    np.testing.assert_allclose(dphi, 0.4, atol=1e-4)
    np.testing.assert_allclose(dpsi, -0.3, atol=1e-4)

    # Rigid-body jump on chain 1 preserves all intra-chain distances exactly
    assert tree.n_chains >= 2
    j_off = 7 * tree.n_res + 6
    c_jump = tree.coordinates(d0.at[j_off : j_off + 6].set(jnp.array([0.3, -0.2, 0.5, 1.5, -2.0, 0.7], jnp.float32)))
    chain1_res = [r for r in range(tree.n_res) if int(tree.bb_chain_id[r]) == 1]
    chain1_atoms = np.concatenate([sys.topology.atom_maps[r] for r in chain1_res])
    dmat0 = np.linalg.norm(np.asarray(c0[chain1_atoms])[:, None] - np.asarray(c0[chain1_atoms])[None, :], axis=-1)
    dmat1 = np.linalg.norm(
        np.asarray(c_jump[chain1_atoms])[:, None] - np.asarray(c_jump[chain1_atoms])[None, :], axis=-1
    )
    np.testing.assert_allclose(dmat1, dmat0, atol=2e-4)


def test_restrained_cartesian_kinematic_and_torsion_fast_relax():
    sys = prepare(structure(load_fixture("fast_relax", "beta2016")), score_function="beta2016")
    ca_rest = CoordinateRestraint.ca(sys, weight=10.0)
    opts = MinimizationOptions(max_iter=10, fixed_iterations=True)

    # Restrained Cartesian relax keeps CA RMSD tighter than unrestrained
    r_free = relax(sys, options=opts)
    r_rest = relax(sys, restraints=ca_rest, options=opts)
    rmsd_free = float(jnp.sqrt(jnp.mean(jnp.sum((r_free.coordinates[ca_rest.indices] - ca_rest.targets) ** 2, -1))))
    rmsd_rest = float(jnp.sqrt(jnp.mean(jnp.sum((r_rest.coordinates[ca_rest.indices] - ca_rest.targets) ** 2, -1))))
    assert rmsd_rest < rmsd_free

    stack = PoseStack.from_systems([sys, sys])
    b_res = relax_batch(stack, restraints=RestraintSet((lambda xyz: ca_rest(xyz),)), options=opts)
    np.testing.assert_allclose(float(b_res.energies[0]), r_rest.energy, atol=1e-3, rtol=3e-5)

    # Torsion-space kinematic_relax (including omega, jumps, trajectory) + torsion FastRelax
    e0 = float(sys.scorer(sys.coordinates) + ca_rest(sys.coordinates))
    k_res = kinematic_relax(
        sys,
        move_map=KinematicMoveMap(backbone=True, sidechain=True, omega=True, jumps=True),
        restraints=ca_rest,
        options=MinimizationOptions(max_iter=5, fixed_iterations=True, record_trajectory=True),
    )
    assert k_res.energy < e0
    assert k_res.coordinate_history is not None
    assert k_res.coordinate_history.shape == (k_res.iterations + 1, *sys.coordinates.shape)

    fr = fast_relax(
        sys,
        restraints=ca_rest,
        coordinate_space="torsion",
        options=FastRelaxOptions(
            repeats=1,
            schedule=((0.5, 0.5), (1.0, 1.0)),
            packing=PackingOptions(seed=0),
            minimization=MinimizationOptions(max_iter=5, fixed_iterations=True),
        ),
    )
    assert fr.energy <= fr.initial_energy


def _equations(jaxpr):
    for eqn in jaxpr.eqns:
        yield eqn
        for sub in jax.tree.leaves(eqn.params, is_leaf=lambda leaf: hasattr(leaf, "eqns")):
            if hasattr(sub, "eqns"):
                yield from _equations(sub)


@pytest.mark.parametrize("score_function", ["beta2016", "subset"])
def test_mlx_tracing_keeps_every_block_pair_call_dispatchable(monkeypatch: pytest.MonkeyPatch, score_function: str):
    system = prepare(structure(load_fixture("fast_relax", "beta2016")), score_function=score_function)
    assert system.blocks is not None
    _metal._cached_metal_block_fn.cache_clear()
    monkeypatch.setattr(_metal, "_hpf_mlx_module", lambda: hpf_mlx)
    monkeypatch.setattr(blocks, "metal_available", lambda: True)
    with hpf_mlx.tracing():
        closed = jax.make_jaxpr(jax.vmap(jax.value_and_grad(system.blocks)))(system.coordinates[None])
    equations = list(_equations(closed))
    calls = [eqn for eqn in equations if str(eqn.params.get("name")).startswith("tmol_mlx_bp_")]
    assert {eqn.params["name"].split("_")[3] for eqn in calls} == {"fwd", "bwd"}
    topology = [buffer.dtype for buffer in _metal._pack_metal_topo_buffers(system.blocks.blocks)]
    for eqn in calls:
        assert hpf_mlx._matches_custom(eqn)
        cotangent = [jnp.float32] if "_bwd_" in eqn.params["name"] else []
        expected = [*[jnp.float32] * 4, jnp.int32, jnp.int32, jnp.bool_, *cotangent, *topology]
        assert [var.aval.dtype for var in eqn.invars] == expected
    assert all(eqn.primitive.name != "pure_callback" for eqn in equations)
    _metal._cached_metal_block_fn.cache_clear()


@pytest.mark.skipif(not _metal.mlx_stage_available(), reason="requires MLX on Apple Silicon GPU")
@pytest.mark.parametrize("score_function", ["beta2016", "subset"])
def test_relax_batch_on_mlx_reports_jax_energies_and_gradients(score_function: str):
    systems = [
        prepare(structure(load_fixture(*name)), score_function=score_function)
        for name in (("fast_relax", "beta2016"), ("", "charged_complex"))
    ]
    systems.append(prepare(complete_atoms(cystines()).atoms, score_function=score_function))
    first = systems[0]
    restraints = RestraintSet((CoordinateRestraint.ca(first, weight=10.0), lambda xyz: 0.1 * jnp.sum(xyz[0] ** 2)))
    for stack in (
        PoseStack.from_coordinates(first, jnp.stack([first.coordinates, first.coordinates * 1.01])),
        PoseStack.from_systems(systems),
    ):
        with jax.default_device(None):
            assert _metal.mlx_stage_available()
            options = MinimizationOptions(max_iter=3, fixed_iterations=True)
            result = relax_batch(stack, restraints=restraints, options=options)

        def reference(xyz, stack=stack):
            energies, gradients = stack.value_and_grad(xyz)
            restraint, force = jax.vmap(jax.value_and_grad(restraints))(xyz)
            return energies + restraint, (gradients + force) * stack.atom_mask[..., None]

        reference = jax.jit(reference)
        energies, gradients = reference(result.coordinates)
        np.testing.assert_allclose(result.energies, energies, atol=5e-4, rtol=3e-5)
        # In rare geometries, float32 rounding shifts these gradients by up to 0.04.
        np.testing.assert_allclose(result.gradients, gradients, atol=0.05, rtol=5e-5)
        assert np.all(energies < reference(stack.coordinates)[0])


def test_mlx_stage_cache_separates_static_fields(monkeypatch: pytest.MonkeyPatch):
    compiled = []
    monkeypatch.setattr(_metal, "_MLX_STAGE_CACHE", {})
    monkeypatch.setattr(
        _metal, "_hpf_mlx_module", lambda: SimpleNamespace(compile_stage=lambda fn, _: compiled.append(1) or fn)
    )
    for upper_only in (False, False, True):
        term = DistanceRestraint.from_pairs([(0, 1)], target=1.0, upper_only=upper_only)
        _metal.run_mlx_stage("key", lambda m, x: m(x), term, jnp.zeros((2, 3)))
    assert len(compiled) == 2
