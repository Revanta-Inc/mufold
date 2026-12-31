from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.alphabet import AMINO_ACIDS
from mufold.design import (
    BinderTargetContact,
    BOResult,
    Constraint,
    NoGrad,
    PLDDTLoss,
    StraightThrough,
    TelemetryBatch,
    WithinBinderContact,
    bayesian_optimize,
    stop_on_convergence,
)
from mufold.design.bo.basis import (
    asinh_warp,
    build_aa_basis,
    invert_asinh_warp,
    matern52_and_deriv_d2,
    matern52_from_sqdist,
    sample_matern52_rff,
)
from mufold.design.bo.gibbs import build_contact_graph_and_layout, solve_potts_batch
from mufold.design.bo.grad import SoftSimplexContinuation
from mufold.design.bo.portfolio import Portfolio, hypervolume_2d, pareto_front_indices
from mufold.design.bo.telemetry import StructureTelemetryAdapter
from mufold.design.bo.woodbury import (
    build_phi_base,
    compute_d2_tables,
    compute_g0_base,
    sylvester_nll_and_grad,
)
from mufold.design.evaluation import EvaluationOptions
from mufold.design.losses import BatchLoss
from mufold.models.mpnn import design as mpnn_design
from mufold.models.mpnn.model import MPNN
from mufold.tests._design import ONE_SAMPLE, ConfidentAdapter, TinyAdapter, fast_bo_config, inputs, patch_fast_bo_solver

CYS = AMINO_ACIDS.index("C")
FORBID_CYS = np.zeros(20, dtype=bool)
FORBID_CYS[CYS] = True


@pytest.fixture(autouse=True)
def _fast_bo_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_fast_bo_solver(monkeypatch)


def _mock_mpnn_term(monkeypatch: pytest.MonkeyPatch) -> mpnn_design.InverseFoldingSequenceRecovery:
    monkeypatch.setattr(mpnn_design, "_encode", lambda *args: ())
    monkeypatch.setattr(
        mpnn_design,
        "decode_parallel",
        lambda params, encoded, sequence, *args: jax.nn.log_softmax(
            jnp.arange(sequence.shape[-1], dtype=jnp.float32)[None, :].repeat(sequence.shape[0], axis=0), axis=-1
        ),
    )
    return mpnn_design.InverseFoldingSequenceRecovery(
        MPNN("protein_mpnn", {}), temp=0.0, num_samples=2, jacobi_iterations=2
    )


class _QuadAdapter:
    """Smooth quadratic test objective in ``phi1`` coordinates with optional delayed gradient flip."""

    def __init__(
        self,
        phi1: np.ndarray,
        u_star: np.ndarray,
        *,
        sign: float = 1.0,
        flip_after: int | None = None,
        scale: float = 1.0,
        log_evals: list[np.ndarray] | None = None,
    ) -> None:
        self.phi1 = phi1.astype(np.float64)
        self.u_star = u_star.astype(np.float64)
        self.sign = sign
        self.flip_after = flip_after
        self.scale = scale
        self.log_evals = log_evals
        self.calls = 0

    def __call__(self, x: jax.Array, *, key: jax.Array, compute_grad: bool | None = None) -> TelemetryBatch:
        del key
        x_np = np.asarray(x, dtype=np.float64)
        if self.log_evals is not None:
            self.log_evals.append(x_np.copy())
        L = x_np.shape[1]
        diff = np.einsum("bla,ar->blr", x_np, self.phi1) - self.u_star[None, :, :]
        per_res = self.scale * 0.5 * np.sum(diff * diff, axis=-1)
        tot = np.mean(per_res, axis=-1)
        cur_sign = -self.sign if (self.flip_after is not None and self.calls >= self.flip_after) else self.sign
        self.calls += 1
        g = (
            (cur_sign * self.scale * np.einsum("blr,ar->bla", diff, self.phi1) / L).astype(np.float32)
            if compute_grad
            else None
        )
        return TelemetryBatch(total=tot, per_residue=per_res, grad=g)


def _build_woodbury_inputs(seqs: np.ndarray, r_raw: np.ndarray, crn_raw: np.ndarray, L_pad: int, T_max: int):
    T, L = seqs.shape
    basis = build_aa_basis(r_epistasis=3)
    free_pad = np.zeros(L_pad, dtype=bool)
    free_pad[:L] = True
    valid_pad = np.zeros(T_max, dtype=bool)
    valid_pad[:T] = True
    layout = build_contact_graph_and_layout(None, L=L, L_pad=L_pad, free_mask=free_pad, d_max=3, D_adj=6, C_max=7)
    seqs_p = np.zeros((T_max, L_pad), dtype=np.int32)
    seqs_p[:T, :L] = seqs
    r_p = np.zeros((L_pad, T_max), dtype=np.float32)
    r_p[:L, :T] = r_raw
    crn_p = np.zeros((T_max, T_max), dtype=np.float32)
    crn_p[:T, :T] = crn_raw
    phi1_j, phie_j = jnp.asarray(basis.phi1), jnp.asarray(basis.phie)
    free_j, valid_j = jnp.asarray(free_pad), jnp.asarray(valid_pad)
    Phi = build_phi_base(
        jnp.asarray(seqs_p),
        phi1_j,
        phie_j,
        jnp.asarray(layout.neighbors),
        jnp.asarray(layout.nb_weights),
        free_j,
        valid_j,
    )
    G0 = compute_g0_base(Phi, valid_j, free_j)
    d2_g, _, _ = compute_d2_tables(jnp.asarray(seqs_p), phi1_j, jnp.asarray(basis.dist_aa), free_j, valid_j)
    return basis, (Phi, G0, jnp.asarray(r_p), d2_g, jnp.asarray(crn_p), valid_j, free_j, basis.r1, 3, basis.re)


def test_aa_basis_sinkhorn_centering_unit_norm_and_letter_mask():
    basis = build_aa_basis()
    np.testing.assert_allclose(basis.pi0.sum(), 1.0, atol=1e-6)
    np.testing.assert_allclose(basis.pi0 @ basis.phi1, 0.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(basis.phi1, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(basis.phie, axis=1), 1.0, atol=1e-5)

    masked = build_aa_basis(letter_mask=FORBID_CYS)
    assert not masked.allowed_mask[CYS]
    assert masked.pi0[CYS] == 0.0
    np.testing.assert_array_equal(masked.phi1[CYS], 0.0)
    np.testing.assert_array_equal(masked.phie[CYS], 0.0)
    allowed = np.flatnonzero(masked.allowed_mask)
    np.testing.assert_allclose(np.linalg.norm(masked.phi1[allowed], axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(masked.pi0 @ masked.phi1, 0.0, atol=1e-5)


def test_asinh_warp_roundtrip_and_matern52_derivatives():
    y = np.array([-3.0, -1.0, 0.0, 0.5, 2.5, 10.0, 50.0])
    w, q50, scale = asinh_warp(y, kappa=1.5)
    np.testing.assert_allclose(invert_asinh_warp(w, q50, scale, kappa=1.5), y, rtol=1e-6, atol=1e-6)

    d2 = jnp.array([0.0, 1e-8, 0.25, 2.5])
    val, dk = matern52_and_deriv_d2(d2)
    ad_grad = jax.vmap(jax.grad(matern52_from_sqdist))(d2)
    assert bool(jnp.all(jnp.isfinite(val)) & jnp.all(jnp.isfinite(ad_grad)))
    np.testing.assert_allclose(ad_grad, dk, rtol=1e-5, atol=1e-6)

    rng = np.random.default_rng(123)
    w_rff, _ = sample_matern52_rff(rng, dim=1, n_features=60_000, lengthscale=1.5)
    emp_k = float(np.mean(np.cos(w_rff[0] * 1.0)))
    exact_k = float(matern52_from_sqdist(jnp.asarray((1.0 / 1.5) ** 2, dtype=jnp.float32)))
    np.testing.assert_allclose(emp_k, exact_k, atol=0.015)


def test_sylvester_padding_invariance_and_clustered_extreme_theta_finite():
    from mufold.design.bo.woodbury import SFP_THETA_INIT, woodbury_posterior_and_matheron

    rng = np.random.default_rng(7)
    L, T = 8, 6
    seqs = rng.integers(0, 20, size=(T, L), dtype=np.int32)
    r_raw = rng.standard_normal((L, T)).astype(np.float32)
    crn_raw = np.eye(T, dtype=np.float32)
    crn_raw[0, 1] = crn_raw[1, 0] = 1.0
    theta = jnp.array([0.1, -0.4, -0.5, 0.2, 0.3, -0.6, -1.1, -0.9], dtype=jnp.float32)

    _, args_std = _build_woodbury_inputs(seqs, r_raw, crn_raw, L_pad=16, T_max=32)
    _, args_big = _build_woodbury_inputs(seqs, r_raw, crn_raw, L_pad=20, T_max=16)
    loss_std, g_std = sylvester_nll_and_grad(theta, *args_std)
    loss_big, g_big = sylvester_nll_and_grad(theta, *args_big)
    np.testing.assert_allclose(loss_std, loss_big, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(g_std, g_big, rtol=1e-5, atol=1e-5)

    # Clustered trust-region data with extreme log-hyperparameters stays finite (reuses L_pad=16, T_max=32 cache).
    rng2 = np.random.default_rng(101)
    L2, T2 = 16, 16
    anc = rng2.integers(0, 20, size=(L2,), dtype=np.int32)
    seqs2 = np.tile(anc, (T2, 1))
    for t in range(1, T2):
        pos = rng2.choice(L2, size=3, replace=False)
        seqs2[t, pos] = rng2.integers(0, 20, size=3)
    basis2, (Phi, G0, R, d2_g, crn, valid_m, free_m, r1, d_max, re) = _build_woodbury_inputs(
        seqs2, rng2.standard_normal((L2, T2)).astype(np.float32), np.eye(T2, dtype=np.float32), L_pad=16, T_max=32
    )
    assert float(jnp.max(jnp.abs(jnp.diag(d2_g)))) == 0.0
    for th in (SFP_THETA_INIT, jnp.array([2.0, 1.0, 1.0, 1.0, 0.0, -3.0, -6.0, -6.0], jnp.float32)):
        v, g = sylvester_nll_and_grad(th, Phi, G0, R, d2_g, crn, valid_m, free_m, r1, d_max, re)
        assert bool(jnp.isfinite(v))
        assert bool(jnp.all(jnp.isfinite(g)))
        w_m, ag_m, w_s, ag_s = woodbury_posterior_and_matheron(
            th,
            Phi,
            G0,
            R,
            d2_g,
            crn,
            valid_m,
            free_m,
            jnp.zeros((4, 16, 32), jnp.float32),
            jnp.zeros((4, 16, Phi.shape[2]), jnp.float32),
            r1=basis2.r1,
            d_max=3,
            re=basis2.re,
        )
        assert all(bool(jnp.all(jnp.isfinite(arr))) for arr in (w_m, ag_m, w_s, ag_s))


def test_gibbs_respects_masks_trust_ball_scale_invariance_and_global_delta():
    from mufold.design.bo.gibbs import GlobalTerms, _eval_global_energy_exact, _linearized_global_delta

    # 1) Linearized global delta matches exact global energy change.
    rng = np.random.default_rng(5)
    L, L_pad, T_max = 12, 16, 32
    x = jnp.asarray(rng.integers(0, 20, size=(L_pad,), dtype=jnp.int32))
    valid_mask = jnp.arange(T_max) < 5
    g = GlobalTerms(
        d2_table=jnp.asarray(rng.uniform(0.0, 0.05, size=(L_pad, 20, T_max)), dtype=jnp.float32),
        alpha_g=jnp.asarray(rng.standard_normal((3, T_max)) * 0.2, dtype=jnp.float32),
        inv_ell2=jnp.asarray([0.5, 1.0, 1.5], dtype=jnp.float32),
    )
    e0, D2_v = _eval_global_energy_exact(x, g, valid_mask)
    sites = jnp.asarray([0, 3, 6], dtype=jnp.int32)
    dE = np.asarray(_linearized_global_delta(sites, x, D2_v, g, valid_mask))
    for m, s in enumerate([0, 3, 6]):
        for a in (0, 7, 19):
            e_new, _ = _eval_global_energy_exact(x.at[s].set(a), g, valid_mask)
            np.testing.assert_allclose(dE[m, a], float(e_new - e0), rtol=0.1, atol=0.05)

    # 2) Masks, trust ball, scale invariance, and all-fixed mask (using _Runner's cached shapes).
    basis = build_aa_basis(letter_mask=FORBID_CYS, r_epistasis=3)
    free_pad = np.zeros(L_pad, dtype=bool)
    free_pad[:L] = True
    free_pad[0] = free_pad[5] = False
    layout = build_contact_graph_and_layout(None, L=L, L_pad=L_pad, free_mask=free_pad, d_max=3, D_adj=6, C_max=7)

    anchor = np.zeros((4, L_pad), dtype=np.int32)
    anchor[:, :L] = np.array([2, 0, 1, 3, 5, 7, 8, 9, 10, 11, 12, 13], dtype=np.int32)
    H_base = np.zeros((4, L_pad, 20), dtype=np.float32)
    H_base[:, :L, CYS] = -100.0
    H_base[:, :L, 17] = -5.0
    J_base = np.zeros((4, L_pad, 6, 20, 20), dtype=np.float32)
    rho = 4.5

    def solve_scaled(scale: float, free_m: np.ndarray):
        xs = solve_potts_batch(
            jnp.asarray(anchor),
            jnp.asarray(H_base * scale),
            jnp.asarray(J_base * scale),
            jnp.zeros((L_pad, 20, T_max), dtype=jnp.float32),
            jnp.zeros((4, 1, T_max), dtype=jnp.float32),
            jnp.ones((1,), dtype=jnp.float32),
            jnp.asarray(layout.adj_idx),
            jnp.asarray(layout.adj_mask),
            jnp.asarray(layout.color_sites),
            jnp.asarray(layout.color_mask),
            jnp.asarray(basis.dist_aa),
            jnp.asarray(free_m.astype(np.float32)),
            jnp.asarray(free_m),
            jnp.asarray(basis.allowed_mask),
            jnp.zeros((T_max,), dtype=jnp.bool_),
            jnp.full((4,), rho, dtype=jnp.float32),
            jax.random.key(0),
            n_restarts=2,
            n_sweeps=3,
        )
        seq = np.asarray(xs[0, 0])
        return seq, float(np.sum(H_base[0, np.arange(L_pad), seq]))

    seq_lo, e_lo = solve_scaled(1e-3, free_pad)
    seq_hi, e_hi = solve_scaled(1e3, free_pad)
    for seq in (seq_lo, seq_hi):
        assert seq[0] == anchor[0, 0]
        assert seq[5] == anchor[0, 5]
        assert CYS not in seq[:L]
        assert float(np.sum(basis.dist_aa[seq[:L], anchor[0, :L]][free_pad[:L]])) <= rho + 1e-4
    np.testing.assert_allclose(e_lo, e_hi, rtol=1e-3, atol=1e-3)
    assert e_lo < -5.0

    # All-fixed mask preserves anchor verbatim.
    seq_fixed, _ = solve_scaled(1.0, np.zeros(L_pad, dtype=bool))
    np.testing.assert_array_equal(seq_fixed, anchor[0])


def test_structure_telemetry_and_pareto_bo_with_mpnn(monkeypatch):
    mpnn_term = _mock_mpnn_term(monkeypatch)
    terms = PLDDTLoss() + BinderTargetContact() + WithinBinderContact() + 0.5 * mpnn_term
    loss = TinyAdapter(terms, evaluation=EvaluationOptions(num_samples=2, batch_size=None))
    x, keys = inputs(batch=2)

    ref_vals, ref_aux = loss(x, key=keys)
    (_, _), ref_grad = loss.value_and_grad(x, key=keys)

    telem_g = StructureTelemetryAdapter(loss, with_grad=True)(x, key=keys)
    np.testing.assert_allclose(telem_g.total, np.asarray(ref_vals), rtol=1e-5, atol=1e-5)
    assert telem_g.grad is not None
    np.testing.assert_allclose(telem_g.grad, np.asarray(ref_grad), rtol=1e-5, atol=1e-5)
    assert telem_g.per_residue is not None
    assert telem_g.per_residue.shape == (2, loss.design_length)
    assert telem_g.fold_per_residue is not None
    assert telem_g.contacts is not None
    assert telem_g.contacts.shape == (2, loss.design_length, loss.design_length)
    assert jax.tree.structure(telem_g.aux) == jax.tree.structure(ref_aux)

    traj: list[dict[str, Any]] = []
    res = bayesian_optimize(
        StraightThrough(loss),
        n_steps=4,
        batch_size=4,
        key=jax.random.key(11),
        use_gradients=True,
        config=fast_bo_config(),
        trajectory_fn=lambda m, _, out=traj: out.append(m),
    )
    assert isinstance(res, BOResult)
    assert res.mode == "pareto"
    assert len(res.pareto_front) >= 1
    assert res.best_one_hot.shape == (loss.design_length, 20)
    assert len(res.best_sequence) == loss.design_length
    ifaces = [pt.objectives[1] for pt in res.pareto_front]
    assert ifaces == sorted(ifaces)
    assert "pareto_hv" in traj[-1]

    sfp_res = bayesian_optimize(
        loss, n_steps=2, batch_size=4, key=jax.random.key(1), pareto=False, config=fast_bo_config()
    )
    assert sfp_res.mode == "structured"
    assert np.isfinite(sfp_res.best_loss)


def test_bayesian_optimize_improves_structured_and_blackbox_objectives_without_gradients():
    L = 10
    basis = build_aa_basis(letter_mask=FORBID_CYS)
    target = np.arange(L, dtype=np.int32) % 20
    target = np.where(target == CYS, 0, target)
    dist2 = jnp.asarray(basis.dist_aa[target] ** 2, dtype=jnp.float32)

    class ZeroGradBatchLoss(BatchLoss):
        def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
            del key
            per_res = (x * dist2[None]).sum(-1)
            return per_res.mean(-1), {"mse": per_res.mean(-1)}

        def value_and_grad(self, x: jax.Array, *, key: jax.Array) -> tuple:
            raise AssertionError("pure BO must never call value_and_grad")

    init_soft = jnp.full((4, L, 20), 0.05)
    seen_batches: list[np.ndarray] = []
    fixed = np.zeros(L, dtype=bool)
    fixed[0] = True
    init_fixed = init_soft.at[:, 0].set(jax.nn.one_hot(jnp.asarray(target[0]), 20))

    res_pm = bayesian_optimize(
        ZeroGradBatchLoss(),
        init_fixed,
        n_steps=8,
        key=jax.random.key(42),
        fixed_mask=fixed,
        letter_mask=FORBID_CYS,
        use_gradients=False,
        config=fast_bo_config(),
        trajectory_fn=lambda metrics, evaluated: seen_batches.append(np.asarray(evaluated)),
    )
    assert res_pm.mode == "scalar"
    assert res_pm.best_loss < 0.7 * res_pm.history_best[0]
    assert len(res_pm.trajectory) == res_pm.n_steps_completed + 1
    for evaluated in seen_batches:
        assert (evaluated[..., CYS] == 0).all()
        np.testing.assert_array_equal(evaluated[:, 0].argmax(-1), np.full(4, target[0]))
    assert res_pm.best_tokens[0] == target[0]
    assert CYS not in res_pm.best_tokens

    def structured_eval(x: jax.Array, *, key: jax.Array) -> TelemetryBatch:
        del key
        per_res = np.asarray((x * dist2[None]).sum(-1), dtype=np.float64)
        contacts = np.zeros((x.shape[0], L, L), dtype=np.float32)
        for i in range(L - 1):
            contacts[:, i, i + 1] = contacts[:, i + 1, i] = 0.8
        return TelemetryBatch(total=per_res.mean(-1), per_residue=per_res, contacts=contacts)

    res_sfp = bayesian_optimize(
        structured_eval,
        length=L,
        batch_size=4,
        n_steps=8,
        key=jax.random.key(7),
        letter_mask=FORBID_CYS,
        use_gradients=False,
        config=fast_bo_config(),
    )
    assert res_sfp.mode == "structured"
    assert res_sfp.best_loss < 0.5 * res_sfp.history_best[0]
    assert CYS not in res_sfp.best_tokens


def test_bayesian_optimize_validation_early_stop_and_nonfinite():
    def simple(x: jax.Array, *, key: jax.Array):
        del key
        return ((x - 0.05) ** 2).sum((-2, -1)), {}

    res = bayesian_optimize(
        simple,
        length=6,
        batch_size=4,
        n_steps=10,
        key=jax.random.key(0),
        config=fast_bo_config(),
        stop_fn=lambda m, _: m["step"] == 2,
        trajectory_fn=lambda m, _: m,
    )
    assert res.n_steps_completed == 2
    assert res.trajectory[-1]["stopped_early"] is True

    def nan_loss(x: jax.Array, *, key: jax.Array):
        del key
        return jnp.full((x.shape[0],), jnp.nan), {}

    with pytest.raises(FloatingPointError, match="nonfinite"):
        bayesian_optimize(nan_loss, length=4, batch_size=4, n_steps=2, key=jax.random.key(0), config=fast_bo_config())

    with pytest.raises(ValueError, match="n_steps"):
        bayesian_optimize(simple, length=4, n_steps=-1, key=jax.random.key(0))
    with pytest.raises(ValueError, match="letter_mask"):
        bayesian_optimize(simple, length=4, n_steps=1, key=jax.random.key(0), letter_mask=np.ones(20, dtype=bool))

    # Fixed scaffold positions (e.g. conserved VHH framework cysteines) may hold letters forbidden at free sites.
    held = jnp.full((4, 4, 20), 0.05).at[:, 0].set(jax.nn.one_hot(CYS, 20))
    for use_g, steps in ((False, 1), (True, 6)):
        seen_vhh: list[np.ndarray] = []
        r_vhh = bayesian_optimize(
            simple,
            held,
            n_steps=steps,
            key=jax.random.key(0),
            fixed_mask=np.array([True, False, False, False]),
            letter_mask=FORBID_CYS,
            use_gradients=use_g,
            config=fast_bo_config(),
            trajectory_fn=lambda _, ev, out=seen_vhh: out.append(np.asarray(ev)),
        )
        assert r_vhh.best_tokens[0] == CYS
        assert CYS not in r_vhh.best_tokens[1:]
        for ev in seen_vhh:
            np.testing.assert_allclose(ev[:, 0, CYS], 1.0, atol=1e-6)
            assert float(np.max(ev[:, 1:, CYS])) <= 1e-6


def test_pareto_portfolio_scaling_anchors_geometry_and_tracker():
    from mufold.design.bo.portfolio import (
        IncumbentTracker,
        compute_objective_scales,
        normalize_objectives,
        sample_pareto_slot_weights,
    )

    # Frontier, 2D hypervolume, scale invariance, and undocked-monomer immunity.
    objs = np.array([[-10.0, 9.0], [-1.0, 1.0], [2.0, -2.0], [3.0, 3.0]], dtype=np.float64)
    front = pareto_front_indices(objs)
    np.testing.assert_array_equal(front, np.array([0, 1, 2], dtype=np.int32))
    assert hypervolume_2d(objs[front], np.array([5.0, 10.0])) == pytest.approx(72.0, rel=1e-6)

    basis = build_aa_basis()
    seqs = np.arange(4 * 8, dtype=np.int32).reshape(4, 8) % 20
    free_L = np.ones(8, dtype=bool)
    p1 = Portfolio(L=8, free_mask=free_L, dist_aa=basis.dist_aa, K_max=3)
    p2 = Portfolio(L=8, free_mask=free_L, dist_aa=basis.dist_aa, K_max=3)
    a1 = p1.select_anchors(seqs, objs, pareto=True)
    a2 = p2.select_anchors(seqs, objs * np.array([[1.0, 100.0]]), pareto=True)
    for x1, x2 in zip(a1, a2, strict=True):
        np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(a1[0], seqs[1])

    # Small-scale invariance down to 1e-4 & constant-objective Pareto weighting.
    lo1, s1, ref1 = compute_objective_scales(objs)
    lo2, s2, ref2 = compute_objective_scales(objs * 1e-4)
    np.testing.assert_allclose(normalize_objectives(objs, lo1, ref1), normalize_objectives(objs * 1e-4, lo2, ref2))
    w1 = sample_pareto_slot_weights(B=4, scales=s1, step=2, rng=np.random.default_rng(9))
    w2 = sample_pareto_slot_weights(B=4, scales=s2, step=2, rng=np.random.default_rng(9))
    np.testing.assert_allclose(w1, w2)
    w_eq = sample_pareto_slot_weights(B=4, scales=np.array([2.5, 2.5]), step=2, rng=np.random.default_rng(9))
    np.testing.assert_allclose(w_eq[0], [1.0, 1.0])
    for scales in (np.array([0.0, 1.0]), np.array([1e-12, 1.0]), np.array([0.0, 0.25])):
        w_const = sample_pareto_slot_weights(B=4, scales=scales, step=1, rng=np.random.default_rng(0))
        np.testing.assert_allclose(w_const[:, 0], 0.0)
        np.testing.assert_allclose(w_const[:, 1], 1.0)

    # Extreme trust-region geometry stays viable at tiny (n_free, A).
    lm = np.ones(20, dtype=bool)
    lm[:2] = False
    basis2 = build_aa_basis(letter_mask=lm, r_epistasis=1)
    p_bin = Portfolio(L=2, free_mask=np.ones(2, dtype=bool), dist_aa=basis2.dist_aa)
    assert p_bin.rho_min >= 1.05 * float(np.min(basis2.dist_aa[basis2.dist_aa > 1e-6]))
    assert p_bin.rho_max >= p_bin.rho_init >= p_bin.rho_min
    p4 = Portfolio(L=4, free_mask=np.ones(4, dtype=bool), dist_aa=basis.dist_aa)
    d_med = float(np.median(basis.dist_aa[basis.dist_aa > 1e-6]))
    assert p4.rho_min >= d_med - 1e-6
    assert p4.sep_dist > d_med / 4.0
    p6 = Portfolio(L=6, free_mask=np.ones(6, dtype=bool), dist_aa=basis.dist_aa, K_max=2)
    assert p6.rho_min < p6.rho_init < p6.rho_max < 1.4 * 6

    # IncumbentTracker.select_final_winner outlier gate and no double-counting (including duplicate tournament rows).
    seq0 = np.array([[0, 1, 2, 3]], dtype=np.int32)
    for y_ver, expected in ((13.0, 13.0), (11.0, 10.5)):
        tracker = IncumbentTracker(L=4)
        tracker.record(seq0, np.array([10.0]))
        tracker.record(seq0, np.array([y_ver]))
        _, score = tracker.select_final_winner(seq0, np.array([y_ver]), sigma_obs_raw=1.0)
        assert score == pytest.approx(expected)
    dup = IncumbentTracker(L=4)
    dup.record(seq0, np.array([10.0]))
    dup.record(np.repeat(seq0, 2, axis=0), np.array([11.0, 12.0]))
    _, dup_score = dup.select_final_winner(np.repeat(seq0, 2, axis=0), np.array([11.0, 12.0]), sigma_obs_raw=2.0)
    assert dup_score == pytest.approx(11.0)


def test_scalar_gp_joint_is_psd_and_consistent_with_interior_fixed_sites():
    from mufold.design.bo.scalar_gp import GramBlocks, draw_scalar_gp, fit_and_sample_scalar_gp, scalar_gp_joint

    rng = np.random.default_rng(17)
    L, L_pad, T, T_max = 10, 16, 12, 32
    basis = build_aa_basis(r_epistasis=3)
    free_pad = np.zeros(L_pad, dtype=bool)
    free_pad[:L] = True
    free_pad[4] = False
    seqs_pad = np.zeros((T_max, L_pad), dtype=np.int32)
    seqs_pad[:T, :L] = rng.integers(0, 20, size=(T, L), dtype=np.int32)
    seqs_pad[:T, 4] = 3
    y_raw = rng.standard_normal(T).astype(np.float64)
    valid = np.zeros(T_max, dtype=bool)
    valid[:T] = True
    crn = np.eye(T_max, dtype=np.float32)
    d2_g, k1_g, _ = compute_d2_tables(
        jnp.asarray(seqs_pad),
        jnp.asarray(basis.phi1),
        jnp.asarray(basis.dist_aa),
        jnp.asarray(free_pad),
        jnp.asarray(valid),
    )
    gp = fit_and_sample_scalar_gp(
        theta_init=jnp.array([0.0, 0.0, 0.0, 0.3, -3.0, -3.5], dtype=jnp.float32),
        seqs_pad=jnp.asarray(seqs_pad),
        y_raw_valid=y_raw,
        T=T,
        L_pad=L_pad,
        basis=basis,
        k1_global=k1_g,
        d2_global=d2_g,
        crn_mat=jnp.asarray(crn),
        free_mask=jnp.asarray(free_pad),
        valid_mask=jnp.asarray(valid),
        B=4,
        rng=rng,
        lml_steps=2,
    )
    free_idx = np.flatnonzero(free_pad)
    U_t = basis.phi1[seqs_pad[:T]][:, free_idx, :].reshape(T, -1)
    U_new = basis.phi1[rng.integers(0, 20, size=(5, L))][:, free_idx, :].reshape(5, -1)
    gram = GramBlocks.build(U_t, np.concatenate([U_t, U_new]), len(free_idx))
    mean, cov = scalar_gp_joint(gp, gram)
    assert np.all(np.isfinite(mean))
    assert np.linalg.eigvalsh(cov).min() > -1e-9
    assert np.diag(cov)[T:].min() > np.diag(cov)[:T].max()
    draws = draw_scalar_gp(gp, gram, 2000, rng)
    np.testing.assert_allclose(np.median(draws, axis=0), invert_asinh_warp(mean, gp.q50, gp.scale), atol=0.15)


def test_telemetry_adapter_rewrap_single_eval_and_edge_cases():
    from mufold.design import DistogramIPTMProxy
    from mufold.design.bo.telemetry import adapt_objective

    base_loss = TinyAdapter(PLDDTLoss() + DistogramIPTMProxy(), evaluation=ONE_SAMPLE)
    pre = StructureTelemetryAdapter(base_loss, with_grad=False)
    upgraded = adapt_objective(pre, with_grad=True)
    assert isinstance(upgraded, StructureTelemetryAdapter)
    assert upgraded.with_grad is True

    x, keys = inputs(batch=2)
    telem = pre(x, key=keys)
    assert telem.interface_total is not None
    assert float(np.max(np.abs(telem.interface_total))) > 0.0

    # Plain callable with with_grad=True traces value_and_grad once in Phase 1 and runs forward-only in Phase 2.
    calls = 0

    def plain_fn(seq: jax.Array, *, key: jax.Array):
        nonlocal calls
        del key
        calls += 1
        return (seq[:, :, 0]).mean(-1), {}

    res_plain = bayesian_optimize(
        plain_fn, length=4, batch_size=4, n_steps=6, key=jax.random.key(0), use_gradients=True, config=fast_bo_config()
    )
    assert np.isfinite(res_plain.best_loss)
    assert calls <= 5

    # Monomer with pareto=True resolves cleanly to "structured".
    mono_loss = TinyAdapter(PLDDTLoss() + WithinBinderContact(), evaluation=ONE_SAMPLE)
    res_mono = bayesian_optimize(
        mono_loss,
        n_steps=1,
        batch_size=4,
        key=jax.random.key(2),
        pareto=True,
        use_gradients=True,
        config=fast_bo_config(soft_max_frac=0.0),
    )
    assert res_mono.mode == "structured"
    assert np.isfinite(res_mono.best_loss)

    # Edge cases: B=1 with 1-allowed letter_mask, and n_steps=0.
    one_allowed = np.ones(20, dtype=bool)
    one_allowed[0] = False
    r_one = bayesian_optimize(
        plain_fn,
        length=5,
        batch_size=1,
        n_steps=1,
        key=jax.random.key(1),
        letter_mask=one_allowed,
        config=fast_bo_config(),
    )
    assert np.isfinite(r_one.best_loss)
    assert set(r_one.best_tokens.tolist()) == {0}

    r_zero = bayesian_optimize(
        plain_fn, length=5, batch_size=4, n_steps=0, key=jax.random.key(2), config=fast_bo_config()
    )
    assert np.isfinite(r_zero.best_loss)


def test_soft_to_hard_bo_improves_respects_masks_and_handles_nonfinite_grad():
    rng = np.random.default_rng(23)
    L, B = 12, 4
    basis = build_aa_basis(r_epistasis=3)
    target = rng.integers(0, 19, size=(L,), dtype=np.int32)
    u_star = basis.phi1[target].astype(np.float64)

    letter_mask = np.zeros(20, dtype=bool)
    letter_mask[19] = True
    fixed_mask = np.zeros(L, dtype=bool)
    fixed_mask[0] = fixed_mask[5] = True

    init_toks = rng.integers(0, 19, size=(B, L), dtype=np.int32)
    init_toks[:, 0] = 3
    init_toks[:, 5] = 7
    x0 = jax.nn.one_hot(jnp.asarray(init_toks, dtype=jnp.int32), 20, dtype=jnp.float32)

    evals_pos: list[np.ndarray] = []
    traj_pos: list[dict[str, Any]] = []
    cfg_s2h = fast_bo_config(soft_max_frac=0.40)
    res_s2h = bayesian_optimize(
        _QuadAdapter(basis.phi1, u_star, log_evals=evals_pos),
        x=x0,
        n_steps=10,
        key=jax.random.key(31),
        fixed_mask=fixed_mask,
        letter_mask=letter_mask,
        use_gradients=True,
        config=cfg_s2h,
        trajectory_fn=lambda m, _: traj_pos.append(m),
    )
    res_pure = bayesian_optimize(
        _QuadAdapter(basis.phi1, u_star),
        x=x0,
        n_steps=10,
        key=jax.random.key(31),
        fixed_mask=fixed_mask,
        letter_mask=letter_mask,
        use_gradients=False,
        config=cfg_s2h,
    )
    assert res_s2h.n_evals == 11 * B
    for ev in evals_pos:
        assert np.all(ev >= -1e-6)
        np.testing.assert_allclose(ev.sum(axis=-1), 1.0, atol=1e-4)
        assert float(np.max(ev[:, :, 19])) <= 1e-6
        np.testing.assert_allclose(ev[:, 0, 3], 1.0, atol=1e-6)
        np.testing.assert_allclose(ev[:, 5, 7], 1.0, atol=1e-6)

    phases = [m["phase"] for m in traj_pos]
    n_soft = phases.count("soft")
    assert 1 <= n_soft <= 5
    assert phases == ["soft"] * n_soft + ["discrete"] * (11 - n_soft)
    peaks = np.stack([ev.max(-1).min(-1) for ev in evals_pos])
    assert (peaks[0, :3] < 0.99).all()
    np.testing.assert_allclose(peaks[:n_soft, 3], 1.0)
    np.testing.assert_allclose(peaks[n_soft:], 1.0)
    assert float(np.max(np.abs(np.asarray(res_s2h.best_one_hot) - np.round(np.asarray(res_s2h.best_one_hot))))) == 0.0
    assert res_s2h.best_loss <= res_pure.best_loss
    assert float(np.mean(res_s2h.history_best)) < float(np.mean(res_pure.history_best))

    class NanGradBatchLoss(BatchLoss):
        def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
            del key
            return jnp.zeros((x.shape[0],), dtype=jnp.float32), {}

        def value_and_grad(self, x: jax.Array, *, key: jax.Array) -> tuple:
            del key
            return (jnp.zeros((x.shape[0],), dtype=jnp.float32), {}), jnp.full_like(x, jnp.nan)

    with pytest.raises(FloatingPointError, match="nonfinite gradient"):
        bayesian_optimize(
            NanGradBatchLoss(),
            length=4,
            batch_size=4,
            n_steps=6,
            key=jax.random.key(0),
            use_gradients=True,
            config=fast_bo_config(),
        )


def test_soft_phase_aborts_on_flipped_grad_and_recovers_via_discrete_bo():
    rng = np.random.default_rng(77)
    L, B = 10, 4
    basis = build_aa_basis(r_epistasis=3)
    target = rng.integers(0, 20, size=(L,), dtype=np.int32)
    u_star = basis.phi1[target].astype(np.float64)
    x0 = jax.nn.one_hot(jnp.asarray(rng.integers(0, 20, size=(B, L)), dtype=jnp.int32), 20, dtype=jnp.float32)

    traj_flip: list[dict[str, Any]] = []
    res_flip = bayesian_optimize(
        _QuadAdapter(basis.phi1, u_star, sign=1.0, flip_after=1),
        x=x0,
        n_steps=12,
        key=jax.random.key(9),
        use_gradients=True,
        config=fast_bo_config(soft_max_frac=0.60),
        trajectory_fn=lambda m, _: traj_flip.append(m),
    )
    assert sum(1 for m in traj_flip if m.get("phase") == "soft") <= 5
    assert traj_flip[-1]["phase"] == "discrete"
    assert res_flip.best_loss < float(res_flip.history_best[0]) - 0.15


def test_soft_continuation_scale_invariance_decoy_exit_and_alphabet_invariance():
    L, B = 10, 4
    basis = build_aa_basis(r_epistasis=3)
    rng_base = np.random.default_rng(71)
    init_seqs = rng_base.integers(0, 20, size=(B, L), dtype=np.int32)
    u_star = basis.phi1[rng_base.integers(0, 20, size=(L,))].astype(np.float64)
    phi1 = basis.phi1.astype(np.float64)
    free = np.ones(L, dtype=bool)
    final_states = []
    for c in (1e-2, 1.0, 1e2):
        rng_c = np.random.default_rng(99)
        cont = SoftSimplexContinuation(init_seqs, None, free, basis, n_soft_steps=8, rng=rng_c)
        for t in range(8):
            ev, _ = cont.build_batch(t, template_pad=init_seqs[0], has_seen_fn=lambda _: False, rng=rng_c)
            d = np.einsum("bla,ar->blr", ev.astype(np.float64), phi1) - u_star[None]
            ys = c * 0.5 * np.mean(np.sum(d * d, axis=-1), axis=-1)
            gs = c * np.einsum("blr,ar->bla", d, phi1) / L
            if not cont.update(t, ys[: cont.K], gs[: cont.K], y_disc=float(ys[cont.K])):
                break
        final_states.append(cont.state.copy())
    np.testing.assert_allclose(final_states[0], final_states[1], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(final_states[2], final_states[1], rtol=1e-5, atol=1e-5)

    rng_d = np.random.default_rng(11)
    cont_d = SoftSimplexContinuation(init_seqs, None, free, basis, n_soft_steps=16, rng=rng_d)
    decoy_steps = 0
    for t in range(16):
        decoy_steps += 1
        ev, _ = cont_d.build_batch(t, template_pad=init_seqs[0], has_seen_fn=lambda _: False, rng=rng_d)
        ev64 = ev.astype(np.float64)
        d = np.einsum("bla,ar->blr", ev64, phi1) - u_star[None]
        p_clip = np.clip(ev64, 1e-6, 1.0)
        ent = -np.sum(p_clip * np.log(p_clip), axis=-1)
        ys = np.mean(0.5 * np.sum(d * d, axis=-1) - 3.0 * ent, axis=-1)
        gs = (np.einsum("blr,ar->bla", d, phi1) + 3.0 * (np.log(p_clip) + 1.0)) / L
        if not cont_d.update(t, ys[: cont_d.K], gs[: cont_d.K], y_disc=float(ys[cont_d.K])):
            break
    assert decoy_steps < 12

    # Uniform soft x breaks symmetry across tracks k > 0 instead of running identical duplicates.
    cont_u = SoftSimplexContinuation(
        init_seqs, np.full((B, L, 20), 0.05), free, basis, n_soft_steps=6, rng=np.random.default_rng(5)
    )
    assert not np.allclose(cont_u.state[0], cont_u.state[1])

    for n_allow in (2, 20):
        rng_a = np.random.default_rng(13 + n_allow)
        lm = np.ones(20, dtype=bool)
        lm[:n_allow] = False
        b_a = build_aa_basis(letter_mask=lm, r_epistasis=min(3, max(n_allow - 1, 1)))
        seqs_a = rng_a.integers(0, n_allow, size=(B, L), dtype=np.int32)
        w = rng_a.standard_normal((L, 20))
        cont_a = SoftSimplexContinuation(seqs_a, None, free, b_a, n_soft_steps=12, rng=rng_a)
        assert float(np.min(cont_a.track_entropies())) > 0.5
        for t in range(12):
            ev, _ = cont_a.build_batch(t, template_pad=seqs_a[0], has_seen_fn=lambda _: False, rng=rng_a)
            ys = np.sum(ev[: cont_a.K] * w[None], axis=(1, 2))
            gs = np.broadcast_to(w[None], (cont_a.K, L, 20))
            keep = cont_a.update(t, ys, gs, y_disc=float(np.sum(ev[cont_a.K] * w)))
            ents = cont_a.track_entropies()
            for k in range(cont_a.K):
                h_tgt = float(cont_a.init_entropy[k]) * max(0.0, 1.0 - (t + 1) / float(cont_a._track_horizon(k)))
                assert ents[k] <= h_tgt + 1e-2
            if not keep:
                break
        assert float(np.min(cont_a.track_entropies())) <= 0.25
        best_opt = float(np.sum(np.min(w[:, :n_allow], axis=-1)))
        hb = cont_a.build_handoff_batch(seqs_a[0], has_seen_fn=lambda _: False, rng=rng_a)
        hb_best = min(float(np.sum(w[np.arange(L), row])) for row in hb)
        assert min(cont_a.best_disc_overall, hb_best) <= best_opt + 1e-6


def test_imbalanced_pareto_objective_conservation_and_soft_handoff():
    rng = np.random.default_rng(83)
    L, B = 10, 4
    basis = build_aa_basis(r_epistasis=3)
    t_fold = rng.integers(0, 20, size=(L,), dtype=np.int32)
    f_ad = _QuadAdapter(basis.phi1, basis.phi1[t_fold], scale=4.0)
    i_ad = _QuadAdapter(basis.phi1, basis.phi1[(t_fold + 7) % 20], scale=0.1)

    def imbalanced(x: jax.Array, *, key: jax.Array, compute_grad: bool | None = None) -> TelemetryBatch:
        fb, ib = f_ad(x, key=key, compute_grad=compute_grad), i_ad(x, key=key, compute_grad=compute_grad)
        assert fb.per_residue is not None
        assert ib.per_residue is not None
        return TelemetryBatch(
            total=fb.total + ib.total,
            per_residue=fb.per_residue + ib.per_residue,
            fold_per_residue=fb.per_residue,
            interface_per_residue=ib.per_residue,
            fold_total=fb.total,
            interface_total=ib.total,
            grad=None if (fb.grad is None or ib.grad is None) else fb.grad + ib.grad,
        )

    phases: list[str] = []
    res = bayesian_optimize(
        imbalanced,
        length=L,
        batch_size=B,
        n_steps=10,
        key=jax.random.key(17),
        use_gradients=True,
        config=fast_bo_config(),
        trajectory_fn=lambda m, _: phases.append(m["phase"]),
    )
    assert res.mode == "pareto"
    assert phases[:2] == ["soft", "soft"]
    assert phases[-1] == "discrete"
    assert len(res.pareto_front) >= 1
    for pt in res.pareto_front:
        assert pt.objectives[0] + pt.objectives[1] == pytest.approx(pt.total, rel=1e-4, abs=1e-4)
    assert min(pt.objectives[1] for pt in res.pareto_front) < 0.08


def test_multistate_cross_species_and_off_target_pareto():
    from mufold.design.bo.telemetry import adapt_objective

    human = TinyAdapter(PLDDTLoss() + WithinBinderContact() + BinderTargetContact(), evaluation=ONE_SAMPLE)
    cyno = TinyAdapter(PLDDTLoss() + BinderTargetContact(), evaluation=ONE_SAMPLE)
    x, keys = inputs(batch=2)
    t_cross = adapt_objective(human + cyno)(x, key=keys)
    assert t_cross.fold_total is not None
    assert t_cross.interface_total is not None
    assert t_cross.interface_total.shape == (2, 2)
    np.testing.assert_allclose(t_cross.fold_total + t_cross.interface_total.sum(1), t_cross.total, rtol=1e-5)

    off_target = TinyAdapter(BinderTargetContact(), evaluation=ONE_SAMPLE)
    neg_res = bayesian_optimize(
        human - 0.5 * off_target, n_steps=2, batch_size=4, key=jax.random.key(23), config=fast_bo_config()
    )
    assert neg_res.mode == "pareto"
    assert len(neg_res.pareto_front) >= 1
    for pt in neg_res.pareto_front:
        assert len(pt.objectives) == 3
        assert sum(pt.objectives) == pytest.approx(pt.total, rel=1e-4, abs=1e-4)


def test_subclassed_output_loss_overrides_per_residue():
    class ShiftedBinderContact(BinderTargetContact):
        def __call__(self, sequence, output, *, key):
            val, aux = super().__call__(sequence, output, key=key)
            return val + 100.0, aux

    shifted_loss = TinyAdapter(ShiftedBinderContact(), evaluation=ONE_SAMPLE)
    x, keys = inputs(batch=2)
    telem = StructureTelemetryAdapter(shifted_loss, with_grad=False)(x, key=keys)
    ref_vals, _ = shifted_loss(x, key=keys)
    np.testing.assert_allclose(telem.total, np.asarray(ref_vals), rtol=1e-5, atol=1e-5)
    assert float(np.min(telem.total)) > 90.0
    assert telem.interface_total is not None
    assert telem.fold_total is None
    np.testing.assert_allclose(telem.interface_total, np.asarray(ref_vals), rtol=1e-5, atol=1e-5)


def test_per_channel_scalar_pareto_modes():
    from mufold.design import IPSAE, BinderPTMLoss, IPTMLoss

    pure_scalar_pareto = ConfidentAdapter(BinderPTMLoss() + IPSAE(), evaluation=ONE_SAMPLE)
    res_sp = bayesian_optimize(
        pure_scalar_pareto, n_steps=2, batch_size=4, key=jax.random.key(41), use_gradients=True, config=fast_bo_config()
    )
    assert res_sp.mode == "pareto"
    assert len(res_sp.pareto_front) >= 1
    assert np.isfinite(res_sp.best_loss)

    mixed = ConfidentAdapter(PLDDTLoss() + IPTMLoss(), evaluation=ONE_SAMPLE)
    res_mix = bayesian_optimize(
        mixed, n_steps=2, batch_size=4, key=jax.random.key(43), use_gradients=False, config=fast_bo_config()
    )
    assert res_mix.mode == "pareto"
    assert np.isfinite(res_mix.best_loss)


def test_builtin_output_loss_channel_coverage_pair_restraints_distogram_ce_and_scalar_grad():
    from mufold.design import (
        BigramExcess,
        DistogramCE,
        OutputLoss,
        PairContacts,
        PairDistanceRange,
    )
    from mufold.design._structure_core import _CompositeOutputLoss
    from mufold.design.bo.telemetry import _TelemetryLeaf, _TelemetryOutputLoss
    from mufold.models.proton_potts.loss import AcidOnLoss

    def _all_subclasses(cls: type[OutputLoss]) -> set[type[OutputLoss]]:
        out: set[type[OutputLoss]] = set()
        for sub in cls.__subclasses__():
            out.add(sub)
            out.update(_all_subclasses(sub))
        return out

    builtin_missing = []
    for sub in _all_subclasses(OutputLoss):
        mod = sub.__module__
        if not mod.startswith("mufold.") or ".tests." in mod or sub.__name__.startswith("_"):
            continue
        if issubclass(sub, (_CompositeOutputLoss, _TelemetryLeaf)) or sub is _TelemetryOutputLoss:
            continue
        if sub.channel not in ("fold", "interface", "dynamic", "constraint"):
            builtin_missing.append(f"{mod}.{sub.__name__} (channel={sub.channel!r})")
    assert not builtin_missing, f"Built-in OutputLoss classes missing explicit channel: {builtin_missing}"
    assert AcidOnLoss.channel == "interface"

    x, keys = inputs(batch=2)
    intra_pc = ConfidentAdapter(PairContacts(pairs=[[0, 2]], cutoff=10.0), evaluation=ONE_SAMPLE)
    cross_pc = ConfidentAdapter(PairContacts(pairs=[[0, 1]], cutoff=10.0), evaluation=ONE_SAMPLE)
    mixed_pr = ConfidentAdapter(
        PairDistanceRange(pairs=[[0, 2], [2, 3]], min_distance=0.0, max_distance=10.0), evaluation=ONE_SAMPLE
    )

    t_intra = StructureTelemetryAdapter(intra_pc, with_grad=True)(x, key=keys)
    assert t_intra.fold_per_residue is not None
    assert t_intra.fold_total is not None
    assert t_intra.interface_total is None
    np.testing.assert_allclose(t_intra.fold_total, t_intra.total, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(t_intra.fold_per_residue.mean(-1), t_intra.fold_total, rtol=1e-5, atol=1e-5)

    t_cross = StructureTelemetryAdapter(cross_pc, with_grad=True)(x, key=keys)
    assert t_cross.interface_per_residue is not None
    assert t_cross.interface_total is not None
    assert t_cross.fold_total is None
    np.testing.assert_allclose(t_cross.interface_total, t_cross.total, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(t_cross.interface_per_residue.mean(-1), t_cross.interface_total, rtol=1e-5, atol=1e-5)

    # A PairContacts whose batch loss cancels to zero still keeps its topology-assigned channel.
    zero_pc = ConfidentAdapter(
        PairContacts(pairs=[[0, 1]], cutoff=10.0) - PairContacts(pairs=[[0, 1]], cutoff=10.0), evaluation=ONE_SAMPLE
    )
    t_zero = StructureTelemetryAdapter(zero_pc, with_grad=False)(x, key=keys)
    assert t_zero.interface_total is not None
    assert t_zero.fold_total is None
    np.testing.assert_allclose(t_zero.interface_total, 0.0, atol=1e-6)

    t_mix = StructureTelemetryAdapter(mixed_pr, with_grad=True)(x, key=keys)
    assert t_mix.fold_per_residue is not None
    assert t_mix.interface_per_residue is not None
    assert t_mix.fold_total is not None
    assert t_mix.interface_total is not None
    np.testing.assert_allclose(t_mix.fold_total + t_mix.interface_total, t_mix.total, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(t_mix.fold_per_residue.mean(-1), t_mix.fold_total, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(t_mix.interface_per_residue.mean(-1), t_mix.interface_total, rtol=1e-5, atol=1e-5)

    ce_target = jnp.full((2, 2, 4), 0.25, dtype=jnp.float32)
    t_ce = StructureTelemetryAdapter(TinyAdapter(DistogramCE(target=ce_target), evaluation=ONE_SAMPLE), with_grad=True)(
        x, key=keys
    )
    assert t_ce.fold_per_residue is not None
    assert t_ce.grad is not None
    assert float(np.max(np.abs(t_ce.grad))) > 1e-6
    np.testing.assert_allclose(t_ce.fold_per_residue.mean(-1), t_ce.total, rtol=1e-5, atol=1e-5)

    t_para = StructureTelemetryAdapter(
        TinyAdapter(BinderTargetContact(paratope_idx=(0,)), evaluation=ONE_SAMPLE), with_grad=False
    )(x, key=keys)
    assert t_para.interface_per_residue is not None
    np.testing.assert_allclose(t_para.interface_per_residue.mean(-1), t_para.total, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(t_para.interface_per_residue[:, 1], 0.0, atol=1e-6)

    class CustomScalarLoss(OutputLoss):
        def __call__(self, sequence, output, *, key):
            del output, key
            v = jnp.square(sequence[:, 0]).mean()
            return v, {"custom": v}

    for term in (BigramExcess(), CustomScalarLoss()):
        tb = StructureTelemetryAdapter(TinyAdapter(term, evaluation=ONE_SAMPLE), with_grad=True)(x, key=keys)
        assert tb.grad is not None
        assert float(np.max(np.abs(tb.grad))) > 1e-6


def test_pooled_distogram_telemetry():
    from mufold.design import PooledDistogramLoss
    from mufold.design.bo.telemetry import adapt_objective, infer_design_length

    base = ConfidentAdapter(PLDDTLoss() + BinderTargetContact(), evaluation=ONE_SAMPLE)
    x, keys = inputs(batch=2)
    for pool_mode in ("distribution", "loss"):
        pooled = PooledDistogramLoss(
            (base, base),
            names=("m0", "m1"),
            output_loss=WithinBinderContact() + BinderTargetContact(),
            member_loss=PLDDTLoss(),
            mode=pool_mode,
        )
        assert infer_design_length(pooled) == base.design_length
        ad = adapt_objective(pooled, with_grad=True)
        assert isinstance(ad, StructureTelemetryAdapter)
        telem = ad(x, key=keys)
        ref_vals, ref_aux = pooled(x, key=keys)
        np.testing.assert_allclose(telem.total, np.asarray(ref_vals), rtol=1e-5, atol=1e-5)
        assert jax.tree.structure(telem.aux) == jax.tree.structure(ref_aux)
        assert telem.contacts is not None
        assert telem.contacts.shape == (2, 2, 2)
        assert telem.fold_per_residue is not None
        assert telem.interface_per_residue is not None
        assert telem.grad is not None
        assert float(np.max(np.abs(telem.grad))) > 1e-6


def test_gibbs_large_l_coloring_and_fixed_mc():
    """Chromatic coloring scales to L=256 without bucket starvation and keeps fixed M_c across densities."""
    layout = build_contact_graph_and_layout(
        None, L=256, L_pad=256, free_mask=np.ones(256, dtype=bool), d_max=6, D_adj=12, C_max=16
    )
    assert int(np.sum(layout.color_mask)) == 256
    site_color: dict[int, int] = {}
    for c in range(layout.color_sites.shape[0]):
        for m in range(layout.color_sites.shape[1]):
            if layout.color_mask[c, m]:
                site_color[int(layout.color_sites[c, m])] = c
    for i, ci in site_color.items():
        for k in range(layout.adj_idx.shape[1]):
            if layout.adj_mask[i, k]:
                assert site_color[int(layout.adj_idx[i, k])] != ci

    L, L_pad = 30, 32
    free_pad = np.zeros(L_pad, dtype=bool)
    free_pad[:L] = True
    c_dense = np.random.default_rng(3).uniform(0.0, 1.0, size=(L, L)).astype(np.float32)
    c_dense = 0.5 * (c_dense + c_dense.T)
    np.fill_diagonal(c_dense, 0.0)
    lay_empty = build_contact_graph_and_layout(None, L=L, L_pad=L_pad, free_mask=free_pad)
    lay_dense = build_contact_graph_and_layout(c_dense, L=L, L_pad=L_pad, free_mask=free_pad)
    assert lay_empty.color_sites.shape == lay_dense.color_sites.shape


def test_no_grad_mixes_differentiable_and_forward_only_models():
    from mufold.design import BinderTargetIPTM
    from mufold.design.bo.telemetry import adapt_objective, infer_design_length
    from mufold.design.optimizers import batch_value_and_grad

    grad_model = ConfidentAdapter(PLDDTLoss() + BinderTargetContact(), evaluation=ONE_SAMPLE)
    other_struct = ConfidentAdapter(PLDDTLoss() + BinderTargetContact(), evaluation=ONE_SAMPLE)
    off_struct = ConfidentAdapter(-1.0 * BinderTargetIPTM(), evaluation=ONE_SAMPLE)

    class NumpyBatchLoss(BatchLoss):
        """Non-JAX scorer: calling np.asarray(x) crashes if JAX ever traces or differentiates it."""

        def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple[jax.Array, dict[str, Any]]:
            del key
            vals = np.asarray(x, dtype=np.float64)[..., 0].mean(-1)
            return jnp.asarray(vals, dtype=jnp.float32), {"np_val": vals}

        def value_and_grad(self, x: jax.Array, *, key: jax.Array) -> tuple:
            raise AssertionError("NoGrad must never call value_and_grad")

    class GradBatchLoss(BatchLoss):
        def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple[jax.Array, dict[str, Any]]:
            del key
            vals = (x[..., 1] ** 2).mean(-1)
            return vals, {"g_val": vals}

    x, keys = inputs(batch=2)
    k0 = jax.vmap(lambda k: jax.random.fold_in(k, 0))(keys)
    k1 = jax.vmap(lambda k: jax.random.fold_in(k, 1))(keys)

    # 1) Structure co-design: grad_model + NoGrad(other_struct) keeps 2 interface channels and only grad_model's grad.
    mixed_struct = grad_model + 0.5 * NoGrad(other_struct)
    assert infer_design_length(NoGrad(grad_model)) == grad_model.design_length
    telem = adapt_objective(mixed_struct, with_grad=True)(x, key=keys)
    (v0, _), g0 = batch_value_and_grad(grad_model, x, k0)
    v1, _ = other_struct(x, key=k1)
    assert telem.grad is not None
    assert telem.interface_total is not None
    assert telem.interface_total.shape == (2, 2)
    np.testing.assert_allclose(telem.total, np.asarray(v0) + 0.5 * np.asarray(v1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(telem.grad, np.asarray(g0), rtol=1e-5, atol=1e-5)

    # Also works with batch_value_and_grad (for APGM) without differentiating the NoGrad term.
    (apgm_v, _), apgm_g = batch_value_and_grad(mixed_struct, x, keys)
    np.testing.assert_allclose(np.asarray(apgm_v), np.asarray(v0) + 0.5 * np.asarray(v1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(apgm_g), np.asarray(g0), rtol=1e-5, atol=1e-5)

    # 2) Non-JAX BatchLoss mixed with either a StructureDesignLoss or plain BatchLoss under use_gradients=True.
    np_loss = NumpyBatchLoss()
    for base in (grad_model, GradBatchLoss()):
        combo = base + NoGrad(np_loss)
        tb = adapt_objective(combo, with_grad=True)(x, key=keys)
        (bv, _), bg = batch_value_and_grad(base, x, k0)
        nv, _ = np_loss(x, key=k1)
        assert tb.grad is not None
        np.testing.assert_allclose(tb.total, np.asarray(bv) + np.asarray(nv), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(tb.grad, np.asarray(bg), rtol=1e-5, atol=1e-5)

    res_mix = bayesian_optimize(
        grad_model + NoGrad(np_loss),
        n_steps=6,
        batch_size=4,
        key=jax.random.key(5),
        use_gradients=True,
        config=fast_bo_config(),
    )
    assert np.isfinite(res_mix.best_loss)
    for pt in res_mix.pareto_front:
        assert sum(pt.objectives) == pytest.approx(pt.total, rel=1e-4, abs=1e-4)

    # Re-adapting an all-NoGrad combination stays forward-only, and Constraint over a combo with NoGrad skips JIT.
    all_ng = adapt_objective(NoGrad(grad_model) + NoGrad(other_struct), with_grad=False)
    assert adapt_objective(all_ng, with_grad=True).with_grad is False
    con_mix = adapt_objective(Constraint(GradBatchLoss() + NoGrad(np_loss), upper=1.0), with_grad=False)(x, key=keys)
    assert con_mix.constraint_values is not None

    # 3) Constraint(NoGrad(...)) and NoGrad(Constraint(...)) report raw constraints with zero constraint backprop.
    for con_term in (
        Constraint(NoGrad(off_struct), upper=-2.0),
        NoGrad(Constraint(off_struct, upper=-2.0)),
        Constraint(NoGrad(np_loss), upper=0.0),
        NoGrad(Constraint(np_loss, upper=0.0)),
    ):
        ad_c = adapt_objective(grad_model + con_term, with_grad=True)
        tc = ad_c(x, key=keys, penalty_weights=jnp.ones(2))
        assert tc.constraint_values is not None
        assert tc.constraint_upper is not None
        assert tc.penalty is not None
        assert tc.grad is not None
        np.testing.assert_allclose(tc.grad, np.asarray(g0), rtol=1e-5, atol=1e-5)

    # 4) Standalone NoGrad with use_gradients=True skips the soft gradient phase cleanly.
    phases: list[str] = []
    res_ng = bayesian_optimize(
        NoGrad(np_loss),
        length=4,
        batch_size=4,
        n_steps=6,
        key=jax.random.key(7),
        use_gradients=True,
        config=fast_bo_config(),
        trajectory_fn=lambda m, _: phases.append(m["phase"]),
    )
    assert np.isfinite(res_ng.best_loss)
    assert phases == ["discrete"] * len(phases)


def test_stop_on_convergence_stops_saturated_run_and_never_stops_before_feasible():
    basis = build_aa_basis()
    L = 4
    dist2 = jnp.asarray(basis.dist_aa[np.array([0, 1, 2, 3])] ** 2, dtype=jnp.float32)

    class EasyLoss(BatchLoss):
        def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple[jax.Array, dict[str, Any]]:
            del key
            return (x * dist2[None]).sum(-1).mean(-1), {}

    # Stateless function: reusing it across two runs stops both early once saturated.
    for seed in (0, 1):
        res = bayesian_optimize(
            EasyLoss(),
            length=L,
            batch_size=4,
            n_steps=40,
            key=jax.random.key(seed),
            stop_fn=stop_on_convergence,
            trajectory_fn=lambda m, _: m,
            config=fast_bo_config(),
        )
        assert res.n_steps_completed < 35
        assert res.best_loss < 0.05
        assert res.trajectory[-1]["stopped_early"] is True
        assert res.trajectory[-1]["converged"] is True
        assert res.trajectory[-1]["expected_improvement"] <= 1e-3

    # Never declares convergence while no feasible design has been found.
    infeas = bayesian_optimize(
        EasyLoss() + Constraint(EasyLoss(), upper=-1.0),
        length=L,
        batch_size=4,
        n_steps=8,
        key=jax.random.key(2),
        stop_fn=stop_on_convergence,
        trajectory_fn=lambda m, _: m,
        config=fast_bo_config(),
    )
    assert infeas.n_steps_completed == 8
    assert infeas.feasible is False
    assert infeas.trajectory[-1]["converged"] is False


def test_structure_telemetry_n_grad_skips_backward_on_tail_slots():
    bwd_calls = 0

    @jax.custom_vjp
    def tracked(z: jax.Array) -> jax.Array:
        return z

    def _fwd(z: jax.Array):
        return z, None

    def _bwd(_, g: jax.Array):
        def _bump():
            nonlocal bwd_calls
            bwd_calls += 1

        jax.debug.callback(_bump)
        return (g,)

    tracked.defvjp(_fwd, _bwd)

    class TrackedPLDDT(PLDDTLoss):
        def __call__(self, sequence, output, *, key):
            val, aux, _ = self.per_residue_score(sequence, output, key=key)
            return tracked(val), aux

    loss = ConfidentAdapter(
        TrackedPLDDT() + BinderTargetContact(), evaluation=EvaluationOptions(num_samples=1, batch_size=1)
    )
    x, keys = inputs(batch=4)
    ad = StructureTelemetryAdapter(loss, with_grad=True)

    full = ad(x, key=keys)
    assert bwd_calls == 4

    bwd_calls = 0
    partial = ad(x, key=keys, n_grad=3)
    assert bwd_calls == 3
    np.testing.assert_allclose(partial.total, full.total, rtol=1e-5, atol=1e-5)
    assert partial.grad is not None
    assert full.grad is not None
    np.testing.assert_allclose(partial.grad[:3], full.grad[:3], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(partial.grad[3:], 0.0)
    assert jax.tree.structure(partial.aux) == jax.tree.structure(full.aux)
