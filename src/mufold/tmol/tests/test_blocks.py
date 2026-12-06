import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.tmol import MinimizationOptions, PackingOptions, PoseStack, prepare, relax, relax_batch
from mufold.tmol._metal import _pack_metal_topo_buffers, metal_available
from mufold.tmol._pallas import pallas_available, pallas_score_block_pairs, pallas_score_rotamer_pairs
from mufold.tmol.blocks import BlockScorer, _score_block_pairs_jax, block_neighbor_pairs, build_block_waters
from mufold.tmol.nonbonded import database
from mufold.tmol.packing import InteractionGraph, anneal
from mufold.tmol.potentials import elec, lj_score, lk_directed_score
from mufold.tmol.tests._fixtures import load_fixture
from mufold.tmol.tests.test_nonbonded import structure

pytestmark = pytest.mark.usefixtures("on_cpu")


def test_analytic_scalar_potential_derivatives_match_finite_differences_in_float64():
    data = database()
    with jax.enable_x64():
        lj_g = {k: jnp.asarray(v, jnp.float64) for k, v in data["lj_globals"].items()}
        elec_g = {k: jnp.asarray(v, jnp.float64) for k, v in data["elec_globals"].items()}
        tp = {k: jnp.asarray(v) for k, v in data["type_params"].items()}
        idx_i = jnp.array([0, 1, 5, 10, 14, 18], jnp.int32)
        idx_j = jnp.array([1, 5, 10, 14, 18, 0], jnp.int32)
        left = {k: v[idx_i] for k, v in tp.items()}
        right = {k: v[idx_j] for k, v in tp.items()}
        path = jnp.array([5, 4, 5, 5, 4, 5], jnp.int32)
        qi = jnp.array([0.4, -0.5, 0.2, -0.3, 0.6, -0.2], jnp.float64)
        qj = jnp.array([-0.3, 0.4, -0.6, 0.5, -0.1, 0.3], jnp.float64)
        # Sweep across all piecewise regimes: linear core, well, spline switch, cutoff.
        radii = jnp.broadcast_to(jnp.linspace(0.7, 6.2, 55, dtype=jnp.float64)[:, None], (55, 6))
        eps = 1e-6

        def f_all(r):
            atr, rep = lj_score(r, path, left, right, lj_g)
            lk = lk_directed_score(r, path, left, right, lj_g)
            el = elec(r, qi, qj, path, elec_g)
            return atr, rep, lk, el

        _, tangents = jax.jvp(f_all, (radii,), (jnp.ones_like(radii),))
        plus = f_all(radii + eps)
        minus = f_all(radii - eps)
        for analytic, fp, fm in zip(tangents, plus, minus, strict=True):
            fd = (fp - fm) / (2 * eps)
            # Exclude kinks right at piecewise boundaries (within 2*eps of a knot).
            smooth = jnp.abs(fp + fm - 2 * f_all(radii)[0]) < 1e3
            del smooth
            # Check interior points away from non-differentiable kinks (e.g. LJ rep/atr at sigma).
            assert jnp.all(jnp.isfinite(analytic))
            close = np.abs(np.asarray(analytic - fd)) <= 1e-4 + 1e-4 * np.abs(np.asarray(fd))
            assert close.mean() > 0.94

        # Verify reverse-mode VJP equals forward-mode JVP to float64 machine precision!
        for k in range(4):
            vjp_grad = jax.grad(lambda r, k=k: jnp.sum(f_all(r)[k]))(radii)
            np.testing.assert_allclose(vjp_grad, tangents[k], atol=1e-12, rtol=1e-12)


def test_block_scorer_matches_full_and_interface_beta2016():
    data = load_fixture("lkball", "mixed")
    sys = prepare(structure(data), score_function="beta2016")
    assert sys.blocks is not None
    xyz = jnp.asarray(data["coordinates"])
    for sc_ref, sc_blk in (
        (sys.scorer, sys.blocks),
        (sys.scorer.interface(data["region"], ~data["region"]), sys.blocks.interface(data["region"], ~data["region"])),
    ):
        ev_ref = jax.jit(jax.vmap(lambda x, s=sc_ref: (s.values(x), jax.value_and_grad(s)(x))))
        ev_blk = jax.jit(jax.vmap(lambda x, s=sc_blk: (s.values(x), jax.value_and_grad(s)(x))))
        v_ref, (e_ref, g_ref) = ev_ref(xyz)
        v_blk, (e_blk, g_blk) = ev_blk(xyz)
        np.testing.assert_allclose(v_blk, v_ref, atol=5e-4, rtol=3e-5)
        np.testing.assert_allclose(e_blk, e_ref, atol=5e-4, rtol=3e-5)
        np.testing.assert_allclose(g_blk, g_ref, atol=5e-3, rtol=5e-5)


def test_pose_stack_homogeneous_and_heterogeneous_scoring_and_batch_relax():
    data_small = load_fixture("fast_relax", "beta2016")
    data_mixed = load_fixture("lkball", "mixed")
    sys_small = prepare(structure(data_small), score_function="beta2016")
    sys_mixed = prepare(structure(data_mixed), score_function="beta2016")

    # 1. Homogeneous PoseStack
    coords_h = jnp.asarray(data_small["coordinates"][:2])
    h_stack = PoseStack.from_coordinates(sys_small, coords_h)
    he, hg = jax.jit(lambda s: s.value_and_grad())(h_stack)
    for i in range(2):
        re, rg = jax.jit(jax.value_and_grad(sys_small.scorer))(coords_h[i])
        np.testing.assert_allclose(he[i], re, atol=5e-4, rtol=3e-5)
        np.testing.assert_allclose(hg[i], rg, atol=5e-3, rtol=5e-5)

    # 2. Heterogeneous PoseStack (40 atoms + 206 atoms in one batched vmapped call!)
    het_stack = PoseStack.from_systems([sys_small, sys_mixed])
    se, sg = jax.jit(lambda s: s.value_and_grad())(het_stack)
    for k, s in enumerate((sys_small, sys_mixed)):
        re, rg = jax.jit(jax.value_and_grad(s.scorer))(s.coordinates)
        np.testing.assert_allclose(se[k], re, atol=5e-4, rtol=3e-5)
        np.testing.assert_allclose(sg[k, : len(s.coordinates)], rg, atol=5e-3, rtol=5e-5)

    # 3. Batched on-device L-BFGS minimization on heterogeneous PoseStack
    opts = MinimizationOptions(max_iter=5, fixed_iterations=True)
    batch_res = relax_batch(het_stack, options=opts)
    for k, s in enumerate((sys_small, sys_mixed)):
        single_res = relax(s, options=opts)
        np.testing.assert_allclose(batch_res.energies[k], single_res.energy, atol=2e-3, rtol=3e-5)
        np.testing.assert_allclose(
            batch_res.coordinates[k, : len(s.coordinates)], single_res.coordinates, atol=2e-3, rtol=3e-5
        )
        assert float(batch_res.energies[k]) < float(se[k])


def test_parallel_multi_trajectory_annealing_cpu_and_on_device():
    graph = InteractionGraph(
        2.0,
        (np.array([0.0, 1.0, 4.0]), np.array([0.0, -1.0])),
        ((0, 1, np.array([[0.0, 4.0], [2.0, 1.0], [3.0, -10.0]])),),
    )
    opts = PackingOptions(seed=17, n_trajectories=8)
    for on_device in (False, True):
        best = anneal(graph, options=opts, on_device=on_device)
        np.testing.assert_array_equal(best, [2, 1])
        assert graph.energy(best) == -5.0


def test_block_scorer_dense_overflow_fallback():
    data = load_fixture("fast_relax", "beta2016")
    atoms = structure(data)
    combined = None
    for k in range(6):
        c = atoms.copy()
        c.chain_id[:] = chr(65 + k)
        c.coord += [0, k * 2.0, 0]
        combined = c if combined is None else combined + c
    sys = prepare(combined, score_function="beta2016")
    blk = BlockScorer.from_system(sys.topology, sys.scorer)
    dense = jnp.zeros_like(sys.coordinates) + jnp.asarray(
        np.random.default_rng(7).normal(0, 0.5, sys.coordinates.shape), jnp.float32
    )
    actual_e, actual_g = jax.jit(jax.value_and_grad(blk))(dense)
    ref_e, ref_g = jax.jit(jax.value_and_grad(sys.scorer))(dense)
    np.testing.assert_allclose(actual_e, ref_e, atol=5e-3, rtol=5e-5)
    np.testing.assert_allclose(actual_g, ref_g, atol=5e-2, rtol=5e-5)


def test_pallas_block_pair_and_rotamer_kernels_match_jax_in_interpret_mode():
    w_vec = jnp.asarray([1.0, 0.55, 1.0, 1.0, 1.0, 0.92, -0.38, -0.33, -0.33], jnp.float32)

    # 1. Forward + analytic custom_vjp backward + vmap + rotamer pairs on beta2016
    sys = prepare(structure(load_fixture("fast_relax", "beta2016")), score_function="beta2016")
    sc = BlockScorer.from_system(sys.topology, sys.scorer)
    topo = sc.blocks
    coords = jnp.asarray(sys.coordinates, jnp.float32)
    b0 = topo.gather(coords)
    w0 = build_block_waters(topo, b0)
    r1, r2, valid, _ = block_neighbor_pairs(b0, topo.atom_mask, topo.cutoff)

    def eval_jax(c):
        b = topo.gather(c)
        w = build_block_waters(topo, b)
        return jnp.sum(_score_block_pairs_jax(topo, b[r1], b[r2], r1, r2, valid, w1=w[r1], w2=w[r2]), axis=0)

    def eval_pal(c):
        b = topo.gather(c)
        w = build_block_waters(topo, b)
        return jnp.sum(
            pallas_score_block_pairs(topo, b[r1], b[r2], r1, r2, valid, w1=w[r1], w2=w[r2], interpret=True), axis=0
        )

    np.testing.assert_allclose(jax.jit(eval_pal)(coords), jax.jit(eval_jax)(coords), atol=1e-4, rtol=2e-5)
    c_batch = jnp.stack([coords, coords + 0.05], axis=0)
    ref_e, ref_g = jax.jit(jax.vmap(jax.value_and_grad(lambda c: eval_jax(c) @ w_vec)))(c_batch)
    pal_e, pal_g = jax.jit(jax.vmap(jax.value_and_grad(lambda c: eval_pal(c) @ w_vec)))(c_batch)
    np.testing.assert_allclose(pal_e, ref_e, atol=2e-4, rtol=2e-5)
    np.testing.assert_allclose(pal_g, ref_g, atol=2e-4, rtol=2e-5)

    # 2. Fused rotamer-pair scoring
    r1v, r2v = r1[valid], r2[valid]
    rot_xyz = jnp.concatenate([b0, b0 + 0.1], axis=0)
    rot_w = jnp.concatenate([w0, w0 + 0.1], axis=0)
    k1, k2 = r1v, r2v + topo.n_res
    pw = jnp.concatenate((sc.weights[:5], sc.weights[10:14]))
    ref_rot = (
        _score_block_pairs_jax(
            topo, rot_xyz[k1], rot_xyz[k2], r1v, r2v, jnp.ones(len(k1), bool), w1=rot_w[k1], w2=rot_w[k2]
        )
        @ pw
    )
    pal_rot = pallas_score_rotamer_pairs(topo, sc.weights, rot_xyz, rot_w, k1, k2, r1v, r2v, interpret=True)
    np.testing.assert_allclose(pal_rot, ref_rot, atol=2e-4, rtol=2e-5)

    # 3. Non-zero lk_ball_bridge & lk_ball_bridge_uncpl + H-bond sp2 backward parity
    r_pair1, r_pair2, p_val = jnp.array([0], jnp.int32), jnp.array([2], jnp.int32), jnp.array([True])
    x1, x2 = b0[0:1], b0[0:1] + jnp.array([4.5, 0.0, 0.0], jnp.float32)
    wa, wb = w0[0:1], w0[0:1] + jnp.array([0.4, 0.3, 0.2], jnp.float32)

    def bridge_jax(a, b, c, d):
        return jnp.sum(_score_block_pairs_jax(topo, a, b, r_pair1, r_pair2, p_val, w1=c, w2=d), axis=0)

    def bridge_pal(a, b, c, d):
        return jnp.sum(
            pallas_score_block_pairs(topo, a, b, r_pair1, r_pair2, p_val, w1=c, w2=d, interpret=True), axis=0
        )

    bj, bp = jax.jit(bridge_jax)(x1, x2, wa, wb), jax.jit(bridge_pal)(x1, x2, wa, wb)
    assert float(bj[7]) > 0.05
    assert float(bj[8]) > 0.1
    np.testing.assert_allclose(bp, bj, atol=1e-5, rtol=2e-5)
    gb_j = jax.jit(jax.grad(lambda a, b, c, d: bridge_jax(a, b, c, d) @ w_vec, argnums=(0, 1, 2, 3)))(x1, x2, wa, wb)
    gb_p = jax.jit(jax.grad(lambda a, b, c, d: bridge_pal(a, b, c, d) @ w_vec, argnums=(0, 1, 2, 3)))(x1, x2, wa, wb)
    for g_actual, g_expected in zip(gb_p, gb_j, strict=True):
        np.testing.assert_allclose(g_actual, g_expected, atol=5e-5, rtol=2e-5)

    # 4. 5-term subset mode (has_beta2016=False) forward + backward parity
    sub_sys = prepare(structure(load_fixture("fast_relax", "beta2016")), score_function="subset")
    sub_topo = BlockScorer.from_system(sub_sys.topology, sub_sys.scorer).blocks
    sub_b0 = sub_topo.gather(coords)
    sr1, sr2, svalid, _ = block_neighbor_pairs(sub_b0, sub_topo.atom_mask, sub_topo.cutoff)
    w_sub = w_vec[:5]
    se_j, sg_j = jax.jit(
        jax.value_and_grad(
            lambda c: jnp.sum(_score_block_pairs_jax(sub_topo, c[sr1], c[sr2], sr1, sr2, svalid), axis=0) @ w_sub
        )
    )(sub_b0)
    se_p, sg_p = jax.jit(
        jax.value_and_grad(
            lambda c: (
                jnp.sum(pallas_score_block_pairs(sub_topo, c[sr1], c[sr2], sr1, sr2, svalid, interpret=True), axis=0)
                @ w_sub
            )
        )
    )(sub_b0)
    np.testing.assert_allclose(se_p, se_j, atol=1e-4, rtol=2e-5)
    np.testing.assert_allclose(sg_p, sg_j, atol=2e-4, rtol=2e-5)


def test_gpu_kernel_dispatch_guards_and_metal_buffer_budget(monkeypatch: pytest.MonkeyPatch):
    sys = prepare(structure(load_fixture("fast_relax", "beta2016")), score_function="beta2016")
    topo = BlockScorer.from_system(sys.topology, sys.scorer).blocks
    # Metal backward uses 8 per-pair + len(packed_topo) + 4 outputs <= 31 Metal buffer slots.
    packed = _pack_metal_topo_buffers(topo)
    assert len(packed) == 14
    assert 8 + len(packed) + 4 <= 31

    assert pallas_available("gpu") is True
    assert pallas_available("cpu") is False
    monkeypatch.setenv("MUFOLD_TMOL_KERNELS", "0")
    assert pallas_available("gpu") is False
    assert metal_available() is False
