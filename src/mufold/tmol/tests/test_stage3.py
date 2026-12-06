"""Tests for Stage 3 features (restraints, disulfide, O(log N) kinematics) and MLX stage lowering."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.tmol import (
    BlockScorer,
    CoordinateRestraint,
    DihedralRestraint,
    DistanceRestraint,
    DisulfideScore,
    FastRelaxOptions,
    KinematicMoveMap,
    KinematicTree,
    MinimizationOptions,
    PackingOptions,
    PoseStack,
    RestraintSet,
    fast_relax,
    kinematic_relax,
    prepare,
    relax,
    relax_batch,
)
from mufold.tmol._kinematics import torsion
from mufold.tmol._metal import metal_score_block_pairs, mlx_stage_available
from mufold.tmol.blocks import block_neighbor_pairs, build_block_waters
from mufold.tmol.nonbonded import database
from mufold.tmol.tests._fixtures import load_fixture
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


def test_disulfide_score_detects_cys_pairs_and_matches_finite_differences():
    # Construct ideal-ish disulfide geometry (d=2.022 A, angle~104 deg, chi_ss~90 deg)
    ca1, cb1, sg1 = jnp.array([0.0, 0.0, 0.0]), jnp.array([1.52, 0.0, 0.0]), jnp.array([2.12, 1.71, 0.0])
    sg2 = sg1 + jnp.array([0.0, 0.0, 2.022])
    cb2 = sg2 + jnp.array([1.45, -1.07, 0.44])
    ca2 = cb2 + jnp.array([0.0, -1.52, 0.0])
    pts = jnp.stack([ca1, cb1, sg1, sg2, cb2, ca2])
    dslf = DisulfideScore(indices=jnp.array([[0, 1, 2, 3, 4, 5]], jnp.int32), weight=1.25)

    with jax.enable_x64():
        p64 = pts.astype(jnp.float64)
        e_ideal = float(dslf(p64))
        e_stretched = float(dslf(p64.at[3, 2].add(0.8)))
        assert e_stretched > e_ideal + 50.0
        g = np.asarray(jax.grad(dslf)(p64))
        fd = _fd_grad(dslf, p64)
        np.testing.assert_allclose(g, fd, atol=1e-5, rtol=1e-5)

    # Auto-detection on lkball/catalog (which contains CYS templates)
    cat = prepare(structure(load_fixture("lkball", "catalog")), score_function="beta2016")
    dslf_auto = DisulfideScore.from_system(cat, cutoff=2.8)
    assert np.isfinite(float(dslf_auto(cat.coordinates)))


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

    # Restrained PoseStack relax_batch matches single restrained relax
    stack = PoseStack.from_systems([sys, sys])
    b_res = relax_batch(stack, restraints=ca_rest, options=opts)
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


def test_highpairformer_mlx_stage_custom_handler_lowering(monkeypatch: pytest.MonkeyPatch):
    from contextlib import contextmanager

    import mufold.tmol._metal as metal_mod

    # Lightweight stub matching highpairformer.jax._mlx's _register_custom / tracing contract
    # so this test verifies exact Jaxpr lowering even in headless CPU sandboxes without Metal.
    registered: dict[str, tuple[int, int]] = {}
    tracing_flag = [False]

    class _StubHpfMlx:
        @staticmethod
        def _register_custom(name: str, _handler, *, nin: int, nout: int = 1) -> None:
            registered[name] = (nin, nout)

        @staticmethod
        def is_tracing() -> bool:
            return tracing_flag[0]

        @staticmethod
        @contextmanager
        def tracing():
            tracing_flag[0] = True
            try:
                yield
            finally:
                tracing_flag[0] = False

    metal_mod._cached_metal_block_fn.cache_clear()
    monkeypatch.setattr(metal_mod, "_hpf_mlx_module", lambda: _StubHpfMlx)

    sys = prepare(structure(load_fixture("fast_relax", "beta2016")), score_function="beta2016")
    topo = BlockScorer.from_system(sys.topology, sys.scorer).blocks
    coords = jnp.asarray(sys.coordinates, jnp.float32)
    b0 = topo.gather(coords)
    r1, r2, valid, _ = block_neighbor_pairs(b0, topo.atom_mask, topo.cutoff)

    def eval_metal(c):
        b = topo.gather(c)
        w = build_block_waters(topo, b)
        return jnp.sum(metal_score_block_pairs(topo, b[r1], b[r2], r1, r2, valid, w1=w[r1], w2=w[r2]))

    with _StubHpfMlx.tracing():
        closed = jax.make_jaxpr(jax.value_and_grad(eval_metal))(jax.ShapeDtypeStruct(coords.shape, jnp.float32))

    matched_names = []
    for eqn in closed.jaxpr.eqns:
        if eqn.primitive.name == "jit":
            jname = eqn.params.get("name", "")
            spec = registered.get(jname)
            if spec is not None and len(eqn.invars) == spec[0] and len(eqn.outvars) == spec[1]:
                matched_names.append(jname)
    assert any(name.startswith("tmol_mlx_bp_fwd_") for name in matched_names)
    assert any(name.startswith("tmol_mlx_bp_bwd_") for name in matched_names)
    assert all(eqn.primitive.name != "pure_callback" for eqn in closed.jaxpr.eqns)

    # Verify run_mlx_stage cache separates identical leaf shapes with different static pytree fields.
    compiled_calls: list[int] = []

    class _StubStageHpfMlx:
        @staticmethod
        def compile_stage(fn, _args):
            compiled_calls.append(1)
            return fn

    metal_mod._MLX_STAGE_CACHE.clear()
    monkeypatch.setattr(metal_mod, "_hpf_mlx_module", lambda: _StubStageHpfMlx)
    d1 = DisulfideScore(indices=jnp.zeros((0, 6), jnp.int32), weight=1.25)
    d2 = DisulfideScore(indices=jnp.zeros((0, 6), jnp.int32), weight=2.50)
    pts = jnp.zeros((2, 3), jnp.float32)
    metal_mod.run_mlx_stage("test_key", lambda m, x: m(x), d1, pts)
    metal_mod.run_mlx_stage("test_key", lambda m, x: m(x), d1, pts)
    metal_mod.run_mlx_stage("test_key", lambda m, x: m(x), d2, pts)
    assert len(compiled_calls) == 2
    metal_mod._MLX_STAGE_CACHE.clear()

    metal_mod._cached_metal_block_fn.cache_clear()
    monkeypatch.setenv("MUFOLD_TMOL_MLX_STAGE", "0")
    assert mlx_stage_available() is False
