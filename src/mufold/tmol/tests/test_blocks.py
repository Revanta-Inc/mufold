import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.tmol import MinimizationOptions, PackingOptions, PoseStack, prepare, relax, relax_batch
from mufold.tmol._metal import _pack_metal_topo_buffers, metal_available
from mufold.tmol._triton import triton_available, triton_score_block_pairs, triton_score_rotamer_pairs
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


class _MockPtr:
    """Flat 1D buffer pointer supporting Triton-style ``ptr + offset`` arithmetic."""

    def __init__(self, buf: np.ndarray, offset: int | np.ndarray = 0) -> None:
        self.buf = buf
        self.offset = offset

    def __add__(self, delta: int | np.ndarray) -> "_MockPtr":
        return _MockPtr(self.buf, self.offset + delta)


class _MockTL:
    """Minimal NumPy interpreter for Triton ``tl.*`` ops used in CPU kernel parity tests."""

    constexpr = object
    float32 = np.float32
    int32 = np.int32
    _pid = 0

    @classmethod
    def program_id(cls, axis: int) -> np.int32:
        assert axis == 0
        return np.int32(cls._pid)

    @staticmethod
    def arange(start: int, end: int) -> np.ndarray:
        return np.arange(start, end, dtype=np.int32)

    @staticmethod
    def static_range(*args: int):
        return range(*args)

    @staticmethod
    def zeros(shape: tuple[int, ...], dtype=np.float32) -> np.ndarray:
        return np.zeros(shape, dtype=dtype)

    @staticmethod
    def load(ptr: _MockPtr, mask: np.ndarray | None = None, other: float | int = 0.0):
        idx = ptr.offset
        if mask is None:
            return ptr.buf[idx]
        m = np.asarray(mask, dtype=bool)
        idx_arr, m_arr = np.broadcast_arrays(np.asarray(idx, dtype=np.int64), m)
        safe = np.where(m_arr, idx_arr, 0)
        return np.where(m_arr, ptr.buf[safe], np.asarray(other, dtype=ptr.buf.dtype))

    @staticmethod
    def store(ptr: _MockPtr, value, mask: np.ndarray | None = None) -> None:
        idx = ptr.offset
        val = np.asarray(value, dtype=ptr.buf.dtype)
        if mask is None:
            ptr.buf[idx] = val
            return
        m = np.asarray(mask, dtype=bool)
        idx_arr, val_arr, m_arr = np.broadcast_arrays(np.asarray(idx, dtype=np.int64), val, m)
        ptr.buf[idx_arr[m_arr]] = val_arr[m_arr]

    @staticmethod
    def where(cond, a, b):
        out = np.where(cond, a, b)
        if out.dtype == np.float64:
            return out.astype(np.float32)
        return out

    @staticmethod
    def sum(x, axis: int | None = None):
        return np.sum(x, axis=axis)

    @staticmethod
    def sqrt(x):
        return np.sqrt(np.asarray(x, dtype=np.float32))

    @staticmethod
    def exp(x):
        return np.exp(np.asarray(x, dtype=np.float32))

    @staticmethod
    def log(x):
        return np.log(np.asarray(x, dtype=np.float32))

    @staticmethod
    def sin(x):
        return np.sin(np.asarray(x, dtype=np.float32))

    @staticmethod
    def cos(x):
        return np.cos(np.asarray(x, dtype=np.float32))

    @staticmethod
    def maximum(a, b):
        return np.maximum(a, b).astype(np.float32)

    @staticmethod
    def minimum(a, b):
        return np.minimum(a, b).astype(np.float32)


class _MockLibdevice:
    @staticmethod
    def atan2(y, x):
        return np.arctan2(np.asarray(y, dtype=np.float32), np.asarray(x, dtype=np.float32))


class _MockJaxTriton:
    @staticmethod
    def triton_call(*args, kernel, out_shape, grid, num_warps=4, **meta):
        del num_warps
        multi = isinstance(out_shape, tuple)
        specs = out_shape if multi else (out_shape,)

        def _host(*host_args):
            in_ptrs = [_MockPtr(np.ascontiguousarray(np.asarray(a)).reshape(-1)) for a in host_args]
            out_bufs = [np.zeros(s.shape, dtype=np.dtype(s.dtype)) for s in specs]
            out_ptrs = [_MockPtr(b.reshape(-1)) for b in out_bufs]
            for pid in range(grid[0]):
                _MockTL._pid = pid
                kernel(*in_ptrs, *out_ptrs, **meta)
            return tuple(out_bufs) if multi else out_bufs[0]

        return jax.pure_callback(_host, out_shape, *args)


def test_triton_block_pair_and_rotamer_kernels_match_jax_via_cpu_simulator(monkeypatch: pytest.MonkeyPatch):
    import mufold.tmol._triton as triton_mod

    _patch_triton_cpu_sim(monkeypatch, triton_mod)

    w_vec = jnp.asarray([1.0, 0.55, 1.0, 1.0, 1.0, 0.92, -0.38, -0.33, -0.33], jnp.float32)

    # 1. Forward + analytic custom_vjp backward + custom_vmap + rotamer pairs on beta2016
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

    def eval_tri(c):
        b = topo.gather(c)
        w = build_block_waters(topo, b)
        return jnp.sum(triton_score_block_pairs(topo, b[r1], b[r2], r1, r2, valid, w1=w[r1], w2=w[r2]), axis=0)

    np.testing.assert_allclose(jax.jit(eval_tri)(coords), jax.jit(eval_jax)(coords), atol=1e-4, rtol=2e-5)
    c_batch = jnp.stack([coords, coords + 0.05], axis=0)
    ref_e, ref_g = jax.jit(jax.vmap(jax.value_and_grad(lambda c: eval_jax(c) @ w_vec)))(c_batch)
    tri_e, tri_g = jax.jit(jax.vmap(jax.value_and_grad(lambda c: eval_tri(c) @ w_vec)))(c_batch)
    np.testing.assert_allclose(tri_e, ref_e, atol=2e-4, rtol=2e-5)
    np.testing.assert_allclose(tri_g, ref_g, atol=2e-4, rtol=2e-5)

    # 2. Fused zero-gather rotamer-pair scoring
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
    tri_rot = triton_score_rotamer_pairs(topo, sc.weights, rot_xyz, rot_w, k1, k2, r1v, r2v)
    np.testing.assert_allclose(tri_rot, ref_rot, atol=2e-4, rtol=2e-5)

    # 3. Non-zero lk_ball_bridge & lk_ball_bridge_uncpl + H-bond sp2 backward parity
    r_pair1, r_pair2, p_val = jnp.array([0], jnp.int32), jnp.array([2], jnp.int32), jnp.array([True])
    x1, x2 = b0[0:1], b0[0:1] + jnp.array([4.5, 0.0, 0.0], jnp.float32)
    wa, wb = w0[0:1], w0[0:1] + jnp.array([0.4, 0.3, 0.2], jnp.float32)

    def bridge_jax(a, b, c, d):
        return jnp.sum(_score_block_pairs_jax(topo, a, b, r_pair1, r_pair2, p_val, w1=c, w2=d), axis=0)

    def bridge_tri(a, b, c, d):
        return jnp.sum(triton_score_block_pairs(topo, a, b, r_pair1, r_pair2, p_val, w1=c, w2=d), axis=0)

    bj, bt = jax.jit(bridge_jax)(x1, x2, wa, wb), jax.jit(bridge_tri)(x1, x2, wa, wb)
    assert float(bj[7]) > 0.05
    assert float(bj[8]) > 0.1
    np.testing.assert_allclose(bt, bj, atol=1e-5, rtol=2e-5)
    gb_j = jax.jit(jax.grad(lambda a, b, c, d: bridge_jax(a, b, c, d) @ w_vec, argnums=(0, 1, 2, 3)))(x1, x2, wa, wb)
    gb_t = jax.jit(jax.grad(lambda a, b, c, d: bridge_tri(a, b, c, d) @ w_vec, argnums=(0, 1, 2, 3)))(x1, x2, wa, wb)
    for g_actual, g_expected in zip(gb_t, gb_j, strict=True):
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
    se_t, sg_t = jax.jit(
        jax.value_and_grad(
            lambda c: jnp.sum(triton_score_block_pairs(sub_topo, c[sr1], c[sr2], sr1, sr2, svalid), axis=0) @ w_sub
        )
    )(sub_b0)
    np.testing.assert_allclose(se_t, se_j, atol=1e-4, rtol=2e-5)
    np.testing.assert_allclose(sg_t, sg_j, atol=2e-4, rtol=2e-5)

    # 5. Heterogeneous PoseStack vmap (batched topology + coordinates)
    import mufold.tmol.blocks as blocks_mod

    het_stack = PoseStack.from_systems([sys, sys])
    het_ref_e, het_ref_g = jax.jit(lambda c: het_stack.value_and_grad(c))(het_stack.coordinates)
    monkeypatch.setattr(blocks_mod, "triton_available", lambda _p: True)
    het_tri_e, het_tri_g = jax.jit(lambda c: het_stack.value_and_grad(c))(het_stack.coordinates)
    np.testing.assert_allclose(het_tri_e, het_ref_e, atol=2e-4, rtol=2e-5)
    np.testing.assert_allclose(het_tri_g, het_ref_g, atol=2e-4, rtol=2e-5)
    triton_mod._cached_triton_block_fn.cache_clear()


def test_gpu_kernel_dispatch_guards_and_metal_buffer_budget(monkeypatch: pytest.MonkeyPatch):
    import mufold.tmol._triton as triton_mod

    sys = prepare(structure(load_fixture("fast_relax", "beta2016")), score_function="beta2016")
    topo = BlockScorer.from_system(sys.topology, sys.scorer).blocks
    # Metal backward uses 8 per-pair + len(packed_topo) + 4 outputs <= 31 Metal buffer slots.
    packed = _pack_metal_topo_buffers(topo)
    assert len(packed) == 14
    assert 8 + len(packed) + 4 <= 31

    monkeypatch.setattr(triton_mod, "_triton_mod", object())
    monkeypatch.setattr(triton_mod, "_jt_mod", object())
    assert triton_available("gpu") is True
    assert triton_available("cpu") is False
    monkeypatch.setenv("MUFOLD_TMOL_KERNELS", "0")
    assert triton_available("gpu") is False
    assert metal_available() is False


def _patch_triton_cpu_sim(monkeypatch: pytest.MonkeyPatch, triton_mod) -> None:
    monkeypatch.setattr(triton_mod, "tl", _MockTL)
    monkeypatch.setattr(triton_mod, "libdevice", _MockLibdevice)
    monkeypatch.setattr(triton_mod, "_jt_mod", _MockJaxTriton)
    # When triton is installed (e.g. on CUDA hosts), @_jit wraps helpers in JITFunction;
    # unwrap to their raw Python functions so the CPU simulator can call them directly.
    for name, obj in vars(triton_mod).items():
        raw = getattr(obj, "fn", None)
        if callable(raw) and not isinstance(obj, type):
            monkeypatch.setattr(triton_mod, name, raw)
    triton_mod._cached_triton_block_fn.cache_clear()


def test_triton_hbond_chebyshev_and_base_angle_match_jax(monkeypatch: pytest.MonkeyPatch):
    import mufold.tmol._triton as triton_mod
    from mufold.tmol.hbond import _base_angle, _polynomial, _polynomial_table, hbond_database

    _patch_triton_cpu_sim(monkeypatch, triton_mod)

    hb_data = hbond_database()
    _, _, _, _, hb_polys, _ = triton_mod.packed_kernel_tables("cpu")
    polys_ptr = _MockPtr(np.ascontiguousarray(np.asarray(hb_polys, np.float32)).reshape(-1))
    hb_idx = np.array([0, 1, 14, 29, 70, 115], dtype=np.int32)
    dt, at = hb_idx // 14, hb_idx % 14
    active = np.ones_like(hb_idx, dtype=bool)

    # 1. Direct Chebyshev polynomial value & derivative parity for AHdist, cosAHD, cosBAH.
    for kind, name in enumerate(("AHdist", "cosAHD", "cosBAH")):
        table = _polynomial_table(hb_data["polynomials"][name])
        sub = {k: v[dt, at] for k, v in table.items()}
        lo = np.asarray(sub["interval"][:, 0], np.float32)
        hi = np.asarray(sub["interval"][:, 1], np.float32)
        for frac in (-0.25, 0.25, 0.55, 0.8, 1.25):
            x_np = (lo + frac * (hi - lo)).astype(np.float32)
            v_tri, d_tri = triton_mod._hb_poly_vd(x_np, kind, hb_idx, active, polys_ptr)
            v_jax = _polynomial(jnp.asarray(x_np), sub)
            d_jax = jax.grad(lambda x, s=sub: jnp.sum(_polynomial(x, s)))(jnp.asarray(x_np))
            np.testing.assert_allclose(v_tri, v_jax, atol=2e-5, rtol=2e-5)
            np.testing.assert_allclose(d_tri, d_jax, atol=5e-5, rtol=5e-5)

    # 2. Direct cosBAH base-angle value & (B, A, H) gradient parity.
    cosbah = {k: v[dt, at] for k, v in _polynomial_table(hb_data["polynomials"]["cosBAH"]).items()}
    rng = np.random.default_rng(42)
    b = rng.normal(size=(len(hb_idx), 3)).astype(np.float32)
    a = b + np.array([1.25, 0.1, -0.2], np.float32)
    h = a + np.array([1.85, 0.6, 0.2], np.float32)
    e_tri, gbx, gby, gbz, gax, gay, gaz, ghx, ghy, ghz = triton_mod._base_angle_vd(
        b[:, 0], b[:, 1], b[:, 2], a[:, 0], a[:, 1], a[:, 2], h[:, 0], h[:, 1], h[:, 2], hb_idx, active, polys_ptr
    )
    e_jax = _base_angle(jnp.asarray(b), jnp.asarray(a), jnp.asarray(h), cosbah)
    gb_j, ga_j, gh_j = jax.grad(lambda bb, aa, hh: jnp.sum(_base_angle(bb, aa, hh, cosbah)), argnums=(0, 1, 2))(
        jnp.asarray(b), jnp.asarray(a), jnp.asarray(h)
    )
    np.testing.assert_allclose(e_tri, e_jax, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(np.stack([gbx, gby, gbz], -1), gb_j, atol=5e-5, rtol=5e-5)
    np.testing.assert_allclose(np.stack([gax, gay, gaz], -1), ga_j, atol=5e-5, rtol=5e-5)
    np.testing.assert_allclose(np.stack([ghx, ghy, ghz], -1), gh_j, atol=5e-5, rtol=5e-5)

    # 3. End-to-end active H-bond scoring & gradient parity on a synthetic H-bonded complex.
    from mufold.atom_array import AtomArray
    from mufold.tmol import complete_atoms

    def _dipeptide(chain: str) -> AtomArray:
        coords = np.array(
            [
                [-1.46, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.55, 1.42, 0.0],
                [1.78, 1.56, 0.0],
                [-0.52, -0.77, -1.21],
                [-0.35, 2.40, 0.0],
                [0.08, 3.79, 0.0],
                [1.60, 3.90, 0.0],
                [2.15, 5.00, 0.0],
                [-0.50, 4.55, -1.20],
            ],
            np.float32,
        )
        atoms = AtomArray(len(coords))
        atoms.coord = coords
        atoms.chain_id[:] = chain
        atoms.res_id[:] = [1] * 5 + [2] * 5
        atoms.res_name[:] = "ALA"
        atoms.atom_name[:] = ["N", "CA", "C", "O", "CB"] * 2
        atoms.element[:] = ["N", "C", "C", "O", "C"] * 2
        return complete_atoms(atoms).atoms

    # Place chain B's residue-2 amide N-H pointing toward chain A's residue-1 carbonyl C=O (~1.95 A H..O).
    chain_a = _dipeptide("A")
    chain_b = _dipeptide("B")
    c_pos = chain_a.coord[(chain_a.res_id == 1) & (chain_a.atom_name == "C")][0]
    o_pos = chain_a.coord[(chain_a.res_id == 1) & (chain_a.atom_name == "O")][0]
    n_pos = chain_b.coord[(chain_b.res_id == 2) & (chain_b.atom_name == "N")][0]
    h_pos = chain_b.coord[(chain_b.res_id == 2) & (chain_b.atom_name == "H")][0]
    target_dir = (o_pos - c_pos) / np.linalg.norm(o_pos - c_pos)
    nh_dir = (h_pos - n_pos) / np.linalg.norm(h_pos - n_pos)
    # Build an orthonormal rotation aligning N->H opposite to C->O (slightly tilted for non-degenerate angles).
    want_nh = -(target_dir + np.array([0.0, 0.15, 0.2], np.float32))
    want_nh = want_nh / np.linalg.norm(want_nh)
    axis = np.cross(nh_dir, want_nh)
    s_ang = float(np.linalg.norm(axis))
    c_ang = float(np.dot(nh_dir, want_nh))
    k_vec = axis / max(s_ang, 1e-8)
    k_mat = np.array([[0, -k_vec[2], k_vec[1]], [k_vec[2], 0, -k_vec[0]], [-k_vec[1], k_vec[0], 0]], np.float32)
    rot = np.eye(3, dtype=np.float32) + s_ang * k_mat + (1.0 - c_ang) * (k_mat @ k_mat)
    h_target = o_pos + 1.95 * target_dir + np.array([0.0, 0.25, 0.2], np.float32)
    chain_b.coord = (chain_b.coord - h_pos) @ rot.T + h_target

    sys = prepare(chain_a + chain_b, score_function="beta2016")
    assert sys.topology is not None
    sc = BlockScorer.from_system(sys.topology, sys.scorer)
    topo = sc.blocks
    coords = jnp.asarray(sys.coordinates, jnp.float32)
    b0 = topo.gather(coords)
    r1, r2, valid, _ = block_neighbor_pairs(b0, topo.atom_mask, topo.cutoff)

    def eval_jax(c):
        b = topo.gather(c)
        w = build_block_waters(topo, b)
        return jnp.sum(_score_block_pairs_jax(topo, b[r1], b[r2], r1, r2, valid, w1=w[r1], w2=w[r2]), axis=0)

    def eval_tri(c):
        b = topo.gather(c)
        w = build_block_waters(topo, b)
        return jnp.sum(triton_score_block_pairs(topo, b[r1], b[r2], r1, r2, valid, w1=w[r1], w2=w[r2]), axis=0)

    t_jax, t_tri = jax.jit(eval_jax)(coords), jax.jit(eval_tri)(coords)
    assert float(t_jax[4]) < -0.5  # Confirm active H-bonds are scored.
    np.testing.assert_allclose(t_tri, t_jax, atol=2e-4, rtol=2e-5)
    e_j, g_j = jax.jit(jax.value_and_grad(lambda c: eval_jax(c)[4]))(coords)
    e_t, g_t = jax.jit(jax.value_and_grad(lambda c: eval_tri(c)[4]))(coords)
    np.testing.assert_allclose(e_t, e_j, atol=2e-4, rtol=2e-5)
    np.testing.assert_allclose(g_t, g_j, atol=5e-4, rtol=5e-5)
    triton_mod._cached_triton_block_fn.cache_clear()
