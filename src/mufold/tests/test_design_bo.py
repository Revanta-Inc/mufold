from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.alphabet import AMINO_ACIDS
from mufold.design import (
    BinderTargetContact,
    BOConfig,
    BOResult,
    OutputCapabilities,
    OutputRequirements,
    PLDDTLoss,
    StraightThrough,
    TelemetryBatch,
    WithinBinderContact,
    bayesian_optimize,
)
from mufold.design.bo import optimizer as bo_optimizer
from mufold.design.bo.basis import (
    asinh_warp,
    build_aa_basis,
    inv_asinh_deriv,
    invert_asinh_warp,
    matern52_and_deriv_d2,
    matern52_from_sqdist,
)
from mufold.design.bo.gibbs import build_contact_graph_and_layout, solve_potts_batch
from mufold.design.bo.grad import fit_and_sample_grad_field, preprocess_struct_grad
from mufold.design.bo.mpnn import fit_and_sample_mpnn_field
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
from mufold.tests._design import TinyAdapter, inputs

CYS = AMINO_ACIDS.index("C")
FORBID_CYS = np.zeros(20, dtype=bool)
FORBID_CYS[CYS] = True


@pytest.fixture(autouse=True)
def _fast_bo_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use compact surrogate/Gibbs sizes so BO tests run quickly on CPU."""
    for name, val in (
        ("_D_MAX", 4),
        ("_R_EPISTASIS", 3),
        ("_LML_STEPS", 8),
        ("_LML_INIT_STEPS", 12),
        ("_N_RFF", 16),
        ("_N_RESTARTS", 2),
        ("_N_GIBBS_SWEEPS", 3),
        ("_N_MC_SAMPLES", 32),
        ("_N_SCOUTS", 128),
        ("_N_HV_PROBES", 128),
    ):
        monkeypatch.setattr(bo_optimizer, name, val)


def _fast_config(**overrides: Any) -> BOConfig:
    defaults: dict[str, Any] = {"T_max": 64}
    defaults.update(overrides)
    return BOConfig(**defaults)


class _TinyPaeAdapter(TinyAdapter):
    @property
    def capabilities(self):
        return OutputCapabilities(
            OutputRequirements(
                distogram=True, backbone=True, coordinates=True, plddt_token=True, pae=True, pae_logits=True
            )
        )

    def output(self, state, coordinates, *, requirements):
        out = super().output(state, coordinates, requirements=requirements)
        _, s = state
        pae_logits = (s[:, None, None] + s[None, :, None]) * jnp.linspace(-0.5, 0.5, 8)
        pae_bins = jnp.linspace(0.5, 31.5, 8)
        pae = (jax.nn.softmax(pae_logits, axis=-1) * pae_bins).sum(-1)
        return replace(out, pae=pae, pae_logits=pae_logits, pae_bins=pae_bins)


class _TinyBoundsAdapter(TinyAdapter):
    def output(self, state, coordinates, *, requirements):
        out = super().output(state, coordinates, requirements=requirements)
        return replace(out, distogram_boundaries=jnp.array([4.0, 10.0, 22.0]))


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


def test_aa_basis_sinkhorn_centering_unit_norm_and_letter_mask():
    basis = build_aa_basis()
    np.testing.assert_allclose(basis.pi0.sum(), 1.0, atol=1e-6)
    np.testing.assert_allclose(basis.pi0 @ basis.phi1, 0.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(basis.phi1, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(basis.phie, axis=1), 1.0, atol=1e-5)
    # Rarity debiased: C and W have identical prior variance to A/L/I.
    np.testing.assert_allclose(np.diag(basis.k_aa), 1.0, atol=1e-5)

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

    z = np.array([-1.5, -0.2, 0.3, 2.0])
    eps = 1e-6
    fd = (invert_asinh_warp(z + eps, q50, scale, 1.5) - invert_asinh_warp(z - eps, q50, scale, 1.5)) / (2 * eps)
    np.testing.assert_allclose(inv_asinh_deriv(z, scale, 1.5), fd, rtol=1e-5)

    d2 = jnp.array([0.0, 1e-8, 0.25, 2.5])
    val, dk = matern52_and_deriv_d2(d2)
    ad_grad = jax.vmap(jax.grad(matern52_from_sqdist))(d2)
    assert bool(jnp.all(jnp.isfinite(val)) & jnp.all(jnp.isfinite(ad_grad)))
    np.testing.assert_allclose(ad_grad, dk, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("use_het", [False, True])
def test_sylvester_analytical_gradient_matches_jax_grad_and_padding_invariance(use_het):
    rng = np.random.default_rng(7)
    L, T = 8, 6
    basis = build_aa_basis(r_epistasis=3)
    seqs = rng.integers(0, 20, size=(T, L), dtype=np.int32)
    r_raw = rng.standard_normal((L, T)).astype(np.float32)
    mm_raw = rng.uniform(1.0, 2.0, size=(T,)).astype(np.float32)
    het_raw = rng.uniform(0.6, 1.8, size=(L,)).astype(np.float32) if use_het else None
    crn_raw = np.eye(T, dtype=np.float32)
    crn_raw[0, 1] = crn_raw[1, 0] = 1.0
    theta = jnp.array([0.1, -0.4, -0.5, 0.2, 0.3, -0.6, -1.1, -0.9], dtype=jnp.float32)

    def eval_at_pad(L_pad: int, T_max: int):
        free_pad = np.zeros(L_pad, dtype=bool)
        free_pad[:L] = True
        site_pad = free_pad.copy()
        valid_pad = np.zeros(T_max, dtype=bool)
        valid_pad[:T] = True
        layout = build_contact_graph_and_layout(None, L=L, L_pad=L_pad, free_mask=free_pad, d_max=3, D_adj=8, C_max=8)
        seqs_p = np.zeros((T_max, L_pad), dtype=np.int32)
        seqs_p[:T, :L] = seqs
        r_p = np.zeros((L_pad, T_max), dtype=np.float32)
        r_p[:L, :T] = r_raw
        mm_p = np.ones(T_max, dtype=np.float32)
        mm_p[:T] = mm_raw
        crn_p = np.zeros((T_max, T_max), dtype=np.float32)
        crn_p[:T, :T] = crn_raw
        het_j = None
        het_inv_j = None
        if het_raw is not None:
            het_p = np.ones(L_pad, dtype=np.float32)
            het_p[:L] = het_raw
            het_j = jnp.asarray(het_p)
            het_inv_j = 1.0 / het_j

        phi1_j = jnp.asarray(basis.phi1)
        phie_j = jnp.asarray(basis.phie)
        Phi_base = build_phi_base(
            jnp.asarray(seqs_p),
            phi1_j,
            phie_j,
            jnp.asarray(layout.neighbors),
            jnp.asarray(layout.nb_weights),
            jnp.asarray(free_pad),
            jnp.asarray(valid_pad),
        )
        G0 = compute_g0_base(Phi_base, jnp.asarray(mm_p), jnp.asarray(valid_pad), jnp.asarray(site_pad), het_inv_j)
        d2_g, _ = compute_d2_tables(
            jnp.asarray(seqs_p), phi1_j, jnp.asarray(basis.dist_aa), jnp.asarray(free_pad), jnp.asarray(valid_pad)
        )
        args = (
            Phi_base,
            G0,
            jnp.asarray(r_p),
            d2_g,
            jnp.asarray(crn_p),
            jnp.asarray(mm_p),
            jnp.asarray(valid_pad),
            jnp.asarray(site_pad),
            basis.r1,
            3,
            basis.re,
        )
        loss, g_ana = sylvester_nll_and_grad(theta, *args, site_het=het_j)
        g_ad = jax.grad(lambda th: sylvester_nll_and_grad(th, *args, site_het=het_j)[0])(theta)
        return loss, g_ana, g_ad

    loss_small, g_ana_small, g_ad_small = eval_at_pad(L_pad=12, T_max=10)
    loss_large, g_ana_large, _ = eval_at_pad(L_pad=20, T_max=16)

    np.testing.assert_allclose(g_ana_small, g_ad_small, rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(loss_small, loss_large, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(g_ana_small, g_ana_large, rtol=1e-5, atol=1e-5)


def test_gibbs_respects_fixed_mask_letter_mask_trust_ball_and_scale_invariance():
    L, L_pad, T_max = 12, 16, 16
    basis = build_aa_basis(letter_mask=FORBID_CYS, r_epistasis=3)
    free_pad = np.zeros(L_pad, dtype=bool)
    free_pad[:L] = True
    free_pad[0] = False
    free_pad[5] = False
    layout = build_contact_graph_and_layout(None, L=L, L_pad=L_pad, free_mask=free_pad, d_max=4, D_adj=8, C_max=8)

    anchor = np.zeros((1, L_pad), dtype=np.int32)
    anchor[0, :L] = np.array([2, 0, 1, 3, 5, 7, 8, 9, 10, 11, 12, 13], dtype=np.int32)

    # Strong preference for Cys (forbidden!) and a valid alternative (A=0 or W=17).
    H_base = np.zeros((1, L_pad, 20), dtype=np.float32)
    H_base[0, :L, CYS] = -100.0
    H_base[0, :L, 17] = -5.0
    J_base = np.zeros((1, L_pad, 8, 20, 20), dtype=np.float32)
    rho = 4.5

    def solve_scaled(scale: float):
        xs, es = solve_potts_batch(
            jnp.asarray(anchor),
            jnp.asarray(H_base * scale),
            jnp.asarray(J_base * scale),
            jnp.zeros((L_pad, 20, T_max), dtype=jnp.float32),
            jnp.zeros((1, 1, T_max), dtype=jnp.float32),
            jnp.ones((1,), dtype=jnp.float32),
            jnp.zeros((1, 1, L_pad, 20, 4), dtype=jnp.float32),
            jnp.zeros((1, 1, 4), dtype=jnp.float32),
            jnp.zeros((1, 1, 4), dtype=jnp.float32),
            jnp.asarray(layout.adj_idx),
            jnp.asarray(layout.adj_mask),
            jnp.asarray(layout.color_sites),
            jnp.asarray(layout.color_mask),
            jnp.asarray(basis.dist_aa),
            jnp.asarray(free_pad.astype(np.float32)),
            jnp.asarray(free_pad),
            jnp.asarray(basis.allowed_mask),
            jnp.zeros((T_max,), dtype=jnp.bool_),
            jnp.asarray([rho], dtype=jnp.float32),
            jax.random.key(0),
            n_restarts=2,
            n_sweeps=4,
        )
        return np.asarray(xs[0]), float(es[0]) / scale

    seq_lo, e_lo = solve_scaled(1e-3)
    seq_hi, e_hi = solve_scaled(1e3)
    for seq in (seq_lo, seq_hi):
        assert seq[0] == anchor[0, 0]
        assert seq[5] == anchor[0, 5]
        assert CYS not in seq[:L]
        realized = float(np.sum(basis.dist_aa[seq[:L], anchor[0, :L]][free_pad[:L]]))
        assert realized <= rho + 1e-4
    # Scale invariance: identical objective value (relative to scale) across 6 orders of magnitude.
    np.testing.assert_allclose(e_lo, e_hi, rtol=1e-3, atol=1e-3)
    assert e_lo < -5.0


def test_mpnn_field_uses_dense_log_softmax_to_rank_zero_hard_residues():
    rng = np.random.default_rng(11)
    T, L, L_pad = 12, 8, 16
    basis = build_aa_basis()
    free_L = np.ones(L, dtype=bool)
    seqs = rng.integers(0, 20, size=(T, L), dtype=np.int32)

    # Hard target puts mass only on AA 0, while dense log_softmax distinguishes AA 1 (-0.5) vs CYS (-8.0).
    targets = np.zeros((T, L, 20), dtype=np.float32)
    targets[:, :, 0] = 1.0
    logp = np.full((T, L, 20), -4.0, dtype=np.float32)
    logp[:, :, 0] = -0.1
    logp[:, :, 1] = -0.5
    logp[:, :, CYS] = -8.0
    y_tot = -np.mean(targets[np.arange(T)[:, None], np.arange(L)[None, :], seqs], axis=1)

    res = fit_and_sample_mpnn_field(
        seqs_hist=seqs,
        mpnn_targets_hist=targets,
        mpnn_logp_hist=logp,
        y_tot_hist=y_tot,
        basin_anchors=[seqs[0]],
        slot_to_basin=[0, 0],
        w_if=1.0,
        basis=basis,
        free_mask_L=free_L,
        L_pad=L_pad,
        rng=rng,
    )
    assert res.betas[0] >= 0.2
    assert res.beta_logps[0] >= 0.12
    # Slot 0 posterior mean ranks AA 0 best, AA 1 better than CYS (lower energy is better).
    h0 = res.H_if_slots[0, :L]
    assert float(h0[:, 0].mean()) < float(h0[:, 1].mean()) < float(h0[:, CYS].mean())


def test_structure_telemetry_adapter_matches_loss_and_runs_bo(monkeypatch):
    mpnn_term = _mock_mpnn_term(monkeypatch)
    terms = PLDDTLoss() + BinderTargetContact() + WithinBinderContact() + 0.5 * mpnn_term
    loss = TinyAdapter(terms, evaluation=EvaluationOptions(num_samples=2, batch_size=None))
    x, keys = inputs(batch=2)

    ref_vals, ref_aux = loss(x, key=keys)
    adapter = StructureTelemetryAdapter(loss)
    telem = adapter(x, key=keys)
    np.testing.assert_allclose(telem.total, np.asarray(ref_vals), rtol=1e-5, atol=1e-5)
    assert telem.per_residue is not None
    assert telem.per_residue.shape == (2, loss.design_length)
    assert telem.contacts is not None
    assert telem.contacts.shape == (2, loss.design_length, loss.design_length)
    assert telem.mpnn_target is not None
    assert telem.mpnn_log_probs is not None
    assert telem.mpnn_weight == pytest.approx(0.5)
    assert jax.tree.structure(telem.aux) == jax.tree.structure(ref_aux)

    # StraightThrough wrapping a binder StructureDesignLoss auto-selects Pareto with full telemetry.
    st_res = bayesian_optimize(
        StraightThrough(loss),
        n_steps=4,
        batch_size=4,
        key=jax.random.key(0),
        config=_fast_config(),
    )
    assert isinstance(st_res, BOResult)
    assert st_res.mode == "pareto"
    assert len(st_res.pareto_front) >= 1
    assert st_res.best_one_hot.shape == (loss.design_length, 20)
    assert len(st_res.best_sequence) == loss.design_length

    # Explicit 1-channel structured mode (pareto=False) on the same StructureDesignLoss.
    sfp_res = bayesian_optimize(
        loss,
        n_steps=4,
        batch_size=4,
        key=jax.random.key(1),
        pareto=False,
        config=_fast_config(),
    )
    assert sfp_res.mode == "structured"
    assert np.isfinite(sfp_res.best_loss)


def test_bayesian_optimize_improves_structured_and_blackbox_objectives_without_gradients():
    L = 10
    basis = build_aa_basis(letter_mask=FORBID_CYS)
    target = np.arange(L, dtype=np.int32) % 20
    target = np.where(target == CYS, 0, target)
    dist2 = jnp.asarray(basis.dist_aa[target] ** 2, dtype=jnp.float32)  # [L, 20] smooth biophysical distance^2

    class ZeroGradBatchLoss(BatchLoss):
        def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
            per_res = (x * dist2[None]).sum(-1)
            return per_res.mean(-1), {"mse": per_res.mean(-1)}

        def value_and_grad(self, x: jax.Array, *, key: jax.Array) -> tuple:
            raise AssertionError("pure BO must never call value_and_grad")

    # 1) Pure black-box scalar BatchLoss -> auto selects PM-GP mode and lowers loss cleanly.
    init_soft = jnp.full((4, L, 20), 0.05)
    seen_batches: list[np.ndarray] = []
    fixed = np.zeros(L, dtype=bool)
    fixed[0] = True
    init_fixed = init_soft.at[:, 0].set(jax.nn.one_hot(jnp.asarray(target[0]), 20))

    res_pm = bayesian_optimize(
        ZeroGradBatchLoss(),
        init_fixed,
        n_steps=10,
        key=jax.random.key(42),
        fixed_mask=fixed,
        letter_mask=FORBID_CYS,
        config=_fast_config(),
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

    # 2) Structured per-residue telemetry -> auto selects SFP mode and converges rapidly.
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
        n_steps=10,
        key=jax.random.key(7),
        letter_mask=FORBID_CYS,
        config=_fast_config(),
    )
    assert res_sfp.mode == "structured"
    assert res_sfp.best_loss < 0.5 * res_sfp.history_best[0]
    assert CYS not in res_sfp.best_tokens


def test_bayesian_optimize_validation_early_stop_and_nonfinite():
    def simple(x: jax.Array, *, key: jax.Array):
        del key
        return ((x - 0.05) ** 2).sum((-2, -1)), {}

    # Early stop respects stop_fn.
    res = bayesian_optimize(
        simple,
        length=6,
        batch_size=2,
        n_steps=10,
        key=jax.random.key(0),
        config=_fast_config(),
        stop_fn=lambda m, _: m["step"] == 2,
        trajectory_fn=lambda m, _: m,
    )
    assert res.n_steps_completed == 2
    assert res.trajectory[-1]["stopped_early"] is True

    # Nonfinite loss raises FloatingPointError.
    def nan_loss(x: jax.Array, *, key: jax.Array):
        del key
        return jnp.full((x.shape[0],), jnp.nan), {}

    with pytest.raises(FloatingPointError, match="nonfinite"):
        bayesian_optimize(nan_loss, length=4, batch_size=2, n_steps=2, key=jax.random.key(0), config=_fast_config())

    # Validation checks mirror batched_simplex_APGM.
    with pytest.raises(ValueError, match="n_steps"):
        bayesian_optimize(simple, length=4, n_steps=-1, key=jax.random.key(0))
    with pytest.raises(ValueError, match="letter_mask"):
        bayesian_optimize(simple, length=4, n_steps=1, key=jax.random.key(0), letter_mask=np.ones(20, dtype=bool))
    # Fixed scaffold positions (e.g. conserved VHH framework cysteines) may hold letters forbidden at free sites.
    held = jnp.full((2, 4, 20), 0.05).at[:, 0].set(jax.nn.one_hot(CYS, 20))
    for use_g in (False, True):
        seen_vhh: list[np.ndarray] = []
        r_vhh = bayesian_optimize(
            simple,
            held,
            n_steps=3,
            key=jax.random.key(0),
            fixed_mask=np.array([True, False, False, False]),
            letter_mask=FORBID_CYS,
            use_gradients=use_g,
            config=_fast_config(verify_final=False),
            trajectory_fn=lambda _, ev, out=seen_vhh: out.append(np.asarray(ev)),
        )
        assert r_vhh.best_tokens[0] == CYS
        assert CYS not in r_vhh.best_tokens[1:]
        for ev in seen_vhh:
            np.testing.assert_allclose(ev[:, 0, CYS], 1.0, atol=1e-6)
            assert float(np.max(ev[:, 1:, CYS])) <= 1e-6


def test_structure_telemetry_adapter_with_grad_matches_value_and_grad_and_strips_mpnn(monkeypatch):
    mpnn_term = _mock_mpnn_term(monkeypatch)
    struct_terms = PLDDTLoss() + BinderTargetContact() + WithinBinderContact()
    full_terms = struct_terms + 0.5 * mpnn_term
    loss_full = TinyAdapter(full_terms, evaluation=EvaluationOptions(num_samples=2, batch_size=None))
    loss_struct = TinyAdapter(struct_terms, evaluation=EvaluationOptions(num_samples=2, batch_size=None))
    x, keys = inputs(batch=2)

    (ref_vals, _), ref_grad = loss_full.value_and_grad(x, key=keys)
    (_, _), struct_grad = loss_struct.value_and_grad(x, key=keys)

    adapter = StructureTelemetryAdapter(loss_full, with_grad=True)
    telem = adapter(x, key=keys)
    assert telem.grad is not None
    np.testing.assert_allclose(telem.total, np.asarray(ref_vals), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(telem.grad, np.asarray(ref_grad), rtol=1e-5, atol=1e-5)

    # Stripping the exact MPNN gradient recovers the pure structural tangent gradient with zero double-counting.
    basis = build_aa_basis()
    free_L = np.ones(loss_full.design_length, dtype=bool)
    stripped = preprocess_struct_grad(
        telem.grad, basis, free_L, mpnn_target=telem.mpnn_target, mpnn_weight=telem.mpnn_weight
    )
    expected = preprocess_struct_grad(np.asarray(struct_grad), basis, free_L)
    np.testing.assert_allclose(stripped, expected, rtol=1e-5, atol=1e-5)

    # End-to-end Grad-Pareto BO on TinyAdapter.
    res_g = bayesian_optimize(
        StraightThrough(loss_full),
        n_steps=4,
        batch_size=4,
        key=jax.random.key(0),
        use_gradients=True,
        config=_fast_config(),
    )
    assert res_g.mode == "pareto"
    assert np.isfinite(res_g.best_loss)


def test_grad_field_self_calibration_aligned_vs_misaligned():
    rng = np.random.default_rng(19)
    T, L, L_pad = 24, 10, 16
    basis = build_aa_basis()
    free_L = np.ones(L, dtype=bool)
    seqs = rng.integers(0, 20, size=(T, L), dtype=np.int32)

    # True linear + mild noise objective in total-loss units.
    true_w = rng.standard_normal((L, 20)).astype(np.float32) * (1.0 / L)
    y_true = np.sum(true_w[np.arange(L)[None, :], seqs], axis=1).astype(np.float64) + 0.02 * rng.standard_normal(T)

    # 1) Aligned gradients -> high beta and strong positive LOO correlation.
    g_good = np.broadcast_to(true_w[None, :, :], (T, L, 20)).copy() + 0.05 * (1.0 / L) * rng.standard_normal((T, L, 20))
    g_good = preprocess_struct_grad(g_good, basis, free_L)
    res_good = fit_and_sample_grad_field(
        seqs_hist=seqs,
        grads_hist=g_good,
        y_struct_hist=y_true,
        basin_anchors=[seqs[int(np.argmin(y_true))]],
        slot_to_basin=[0, 0],
        basis=basis,
        free_mask_L=free_L,
        L_pad=L_pad,
        loss_is_mean=True,
        rng=rng,
    )
    assert res_good.r_loos[0] > 0.7
    assert res_good.betas[0] > 0.5

    # 2) Anti-correlated gradients -> LOO Empirical Bayes shrinks beta toward 0.
    g_bad = preprocess_struct_grad(-g_good, basis, free_L)
    res_bad = fit_and_sample_grad_field(
        seqs_hist=seqs,
        grads_hist=g_bad,
        y_struct_hist=y_true,
        basin_anchors=[seqs[int(np.argmin(y_true))]],
        slot_to_basin=[0, 0],
        basis=basis,
        free_mask_L=free_L,
        L_pad=L_pad,
        loss_is_mean=True,
        rng=rng,
    )
    assert res_bad.r_loos[0] < -0.5
    assert res_bad.betas[0] < 0.1


def test_grad_sfp_bo_converges_self_calibrates_and_checks_nonfinite_grad():
    L = 12
    basis = build_aa_basis(letter_mask=FORBID_CYS)
    target = np.arange(L, dtype=np.int32) % 20
    target = np.where(target == CYS, 0, target)
    dist2 = jnp.asarray(basis.dist_aa[target] ** 2, dtype=jnp.float32)

    class SmoothBatchLoss(BatchLoss):
        def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
            del key
            per_res = (x * dist2[None]).sum(-1)
            return per_res.mean(-1), {}

    class AdversarialGradBatchLoss(BatchLoss):
        def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
            del key
            per_res = (x * dist2[None]).sum(-1)
            return per_res.mean(-1), {}

        def value_and_grad(self, x: jax.Array, *, key: jax.Array) -> tuple:
            (vals, aux), grad = super().value_and_grad(x, key=key)
            return (vals, aux), -grad  # flipped gradient!

    class NanGradBatchLoss(BatchLoss):
        def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
            del key
            return jnp.zeros((x.shape[0],), dtype=jnp.float32), {}

        def value_and_grad(self, x: jax.Array, *, key: jax.Array) -> tuple:
            del key
            return (jnp.zeros((x.shape[0],), dtype=jnp.float32), {}), jnp.full_like(x, jnp.nan)

    # 1) Clean gradient -> rapid convergence and high learned beta.
    betas_good: list[float] = []
    res_good = bayesian_optimize(
        SmoothBatchLoss(),
        length=L,
        batch_size=4,
        n_steps=8,
        key=jax.random.key(3),
        letter_mask=FORBID_CYS,
        use_gradients=True,
        config=_fast_config(),
        trajectory_fn=lambda m, _: betas_good.append(m["grad_beta"]) if "grad_beta" in m else None,
    )
    assert res_good.best_loss < 0.25 * res_good.history_best[0]
    assert CYS not in res_good.best_tokens
    assert betas_good
    assert betas_good[-1] > 0.3

    # 2) Flipped gradient -> self-calibration shrinks beta and still improves true loss.
    betas_bad: list[float] = []
    res_bad = bayesian_optimize(
        AdversarialGradBatchLoss(),
        length=L,
        batch_size=4,
        n_steps=10,
        key=jax.random.key(5),
        letter_mask=FORBID_CYS,
        use_gradients=True,
        config=_fast_config(),
        trajectory_fn=lambda m, _: betas_bad.append(m["grad_beta"]) if "grad_beta" in m else None,
    )
    assert betas_bad
    assert betas_bad[-1] < 0.15
    assert res_bad.best_loss < 0.85 * res_bad.history_best[0]

    # 3) Nonfinite gradient raises FloatingPointError.
    with pytest.raises(FloatingPointError, match="nonfinite gradient"):
        bayesian_optimize(
            NanGradBatchLoss(),
            length=4,
            batch_size=2,
            n_steps=2,
            key=jax.random.key(0),
            use_gradients=True,
            config=_fast_config(),
        )


def test_pareto_frontier_hypervolume_scale_invariance_and_monomer_immunity():
    # (Fold, Interface): point 0 = undocked monomer (-10, 9), point 1 = knee (-1, 1),
    # point 2 = loosely docked (2, -2), point 3 = dominated (3, 3).
    objs = np.array([[-10.0, 9.0], [-1.0, 1.0], [2.0, -2.0], [3.0, 3.0]], dtype=np.float64)
    front = pareto_front_indices(objs)
    np.testing.assert_array_equal(front, np.array([0, 1, 2], dtype=np.int32))

    # Exact 2D hypervolume below ref = (5, 10):
    # rect0: (5 - (-10))*(10 - 9) = 15, rect1: (5 - (-1))*(9 - 1) = 48, rect2: (5 - 2)*(1 - (-2)) = 9 -> total 72.
    hv = hypervolume_2d(objs[front], np.array([5.0, 10.0]))
    assert hv == pytest.approx(72.0, rel=1e-6)

    # Scale invariance: multiplying Interface by 100x preserves exact frontier and basin anchors.
    basis = build_aa_basis()
    seqs = np.arange(4 * 8, dtype=np.int32).reshape(4, 8) % 20
    free_L = np.ones(8, dtype=bool)
    p1 = Portfolio(L=8, L_pad=8, free_mask=free_L, dist_aa=basis.dist_aa, K_max=3)
    p2 = Portfolio(L=8, L_pad=8, free_mask=free_L, dist_aa=basis.dist_aa, K_max=3)
    f1, _, _ = p1.sync_pareto_from_history(seqs, objs, step=0)
    f2, _, _ = p2.sync_pareto_from_history(seqs, objs * np.array([[1.0, 100.0]]), step=0)
    np.testing.assert_array_equal(f1, f2)
    # Basin 0 = knee (point 1), Basin 1 = interface extreme (point 2) -- undocked monomer (point 0) cannot evict it!
    np.testing.assert_array_equal(p1.basins[0].anchor, seqs[1])
    np.testing.assert_array_equal(p1.basins[1].anchor, seqs[2])
    np.testing.assert_array_equal(p2.basins[0].anchor, seqs[1])
    np.testing.assert_array_equal(p2.basins[1].anchor, seqs[2])


def test_pareto_channel_weighted_gradients_and_end_to_end_bo(monkeypatch):
    mpnn_term = _mock_mpnn_term(monkeypatch)
    fold_terms = PLDDTLoss() + WithinBinderContact()
    iface_terms = BinderTargetContact()
    full_terms = fold_terms + iface_terms + 0.5 * mpnn_term

    loss_full = TinyAdapter(full_terms, evaluation=EvaluationOptions(num_samples=2, batch_size=None))
    x, keys = inputs(batch=2)

    ref_full_vals, _ = loss_full(x, key=keys)
    (_, _), ref_g_full = loss_full.value_and_grad(x, key=keys)

    adapter = StructureTelemetryAdapter(loss_full, with_grad=True)
    telem = adapter(x, key=keys)
    assert telem.grad is not None
    np.testing.assert_allclose(telem.total, np.asarray(ref_full_vals), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(telem.grad, np.asarray(ref_g_full), rtol=1e-5, atol=1e-5)

    # Pure Pareto BO (zero gradients) and Grad-Pareto BO (per-slot Fold/Interface gradients).
    for use_g in (False, True):
        traj: list[dict[str, Any]] = []
        res = bayesian_optimize(
            loss_full,
            n_steps=4,
            batch_size=4,
            key=jax.random.key(11 if use_g else 7),
            pareto=True,
            use_gradients=use_g,
            config=_fast_config(),
            trajectory_fn=lambda m, _, out=traj: out.append(m),
        )
        assert res.mode == "pareto"
        assert len(res.pareto_front) >= 1
        # Frontier is sorted by ascending Interface objective and strictly non-dominated.
        ifaces = [pt.objectives[1] for pt in res.pareto_front]
        assert ifaces == sorted(ifaces)
        assert "pareto_hv" in traj[-1]
        if use_g:
            assert "grad_beta" in traj[-1]


def test_matern52_rff_matches_exact_kernel():
    from mufold.design.bo.basis import sample_matern52_rff

    rng = np.random.default_rng(123)
    ell = 1.5
    r = 1.0
    w, _ = sample_matern52_rff(rng, dim=1, n_features=80_000, lengthscale=ell)
    emp_k = float(np.mean(np.cos(w[0] * r)))
    exact_k = float(matern52_from_sqdist(jnp.asarray((r / ell) ** 2, dtype=jnp.float32)))
    np.testing.assert_allclose(emp_k, exact_k, atol=0.015)


def test_gibbs_batched_global_delta_and_all_fixed_mask_is_finite():
    from mufold.design.bo.gibbs import (
        GlobalTerms,
        _eval_global_energy_exact,
        _linearized_global_delta,
    )

    rng = np.random.default_rng(5)
    L, L_pad, T_max, G, F = 8, 16, 8, 3, 6
    x = jnp.asarray(rng.integers(0, 20, size=(L_pad,), dtype=jnp.int32))
    valid_mask = jnp.arange(T_max) < 5
    g = GlobalTerms(
        d2_table=jnp.asarray(rng.uniform(0.0, 0.05, size=(L_pad, 20, T_max)), dtype=jnp.float32),
        alpha_g=jnp.asarray(rng.standard_normal((G, T_max)) * 0.2, dtype=jnp.float32),
        inv_ell2=jnp.asarray([0.5, 1.0, 1.5], dtype=jnp.float32),
        rff_w_aa=jnp.asarray(rng.standard_normal((G, L_pad, 20, F)) * 0.05, dtype=jnp.float32),
        rff_b=jnp.asarray(rng.uniform(0.0, 2.0 * np.pi, size=(G, F)), dtype=jnp.float32),
        rff_coef=jnp.asarray(rng.standard_normal((G, F)) * 0.1, dtype=jnp.float32),
    )
    e0, D2_v, rff_p = _eval_global_energy_exact(x, g, valid_mask)
    sites = jnp.asarray([0, 3, 6], dtype=jnp.int32)
    dE = np.asarray(_linearized_global_delta(sites, x, D2_v, rff_p, g, valid_mask))
    for m, s in enumerate([0, 3, 6]):
        for a in (0, 7, 19):
            e_new, _, _ = _eval_global_energy_exact(x.at[s].set(a), g, valid_mask)
            np.testing.assert_allclose(dE[m, a], float(e_new - e0), rtol=0.1, atol=0.05)

    # All-fixed free_mask must produce finite energies and preserve anchor verbatim.
    basis = build_aa_basis(r_epistasis=3)
    free_none = np.zeros(L_pad, dtype=bool)
    layout = build_contact_graph_and_layout(None, L=L, L_pad=L_pad, free_mask=free_none, d_max=4, D_adj=8, C_max=8)
    anchor = jnp.asarray(rng.integers(0, 20, size=(1, L_pad), dtype=np.int32))
    xs, es = solve_potts_batch(
        anchor,
        jnp.zeros((1, L_pad, 20), dtype=jnp.float32),
        jnp.zeros((1, L_pad, 8, 20, 20), dtype=jnp.float32),
        jnp.zeros((L_pad, 20, T_max), dtype=jnp.float32),
        jnp.zeros((1, 1, T_max), dtype=jnp.float32),
        jnp.ones((1,), dtype=jnp.float32),
        jnp.zeros((1, 1, L_pad, 20, F), dtype=jnp.float32),
        jnp.zeros((1, 1, F), dtype=jnp.float32),
        jnp.zeros((1, 1, F), dtype=jnp.float32),
        jnp.asarray(layout.adj_idx),
        jnp.asarray(layout.adj_mask),
        jnp.asarray(layout.color_sites),
        jnp.asarray(layout.color_mask),
        jnp.asarray(basis.dist_aa),
        jnp.zeros((L_pad,), dtype=jnp.float32),
        jnp.asarray(free_none),
        jnp.asarray(basis.allowed_mask),
        jnp.zeros((T_max,), dtype=jnp.bool_),
        jnp.asarray([4.0], dtype=jnp.float32),
        jax.random.key(0),
        n_restarts=2,
        n_sweeps=3,
    )
    assert bool(jnp.all(jnp.isfinite(es)))
    np.testing.assert_array_equal(np.asarray(xs[0]), np.asarray(anchor[0]))


def test_scalar_gp_joint_is_psd_and_consistent_with_interior_fixed_sites():
    from mufold.design.bo.scalar_gp import GramBlocks, draw_scalar_gp, fit_and_sample_scalar_gp, scalar_gp_joint

    rng = np.random.default_rng(17)
    L, L_pad, T, T_max = 10, 16, 12, 16
    basis = build_aa_basis(r_epistasis=3)
    free_pad = np.zeros(L_pad, dtype=bool)
    free_pad[:L] = True
    free_pad[4] = False  # interior fixed site
    seqs_pad = np.zeros((T_max, L_pad), dtype=np.int32)
    seqs_pad[:T, :L] = rng.integers(0, 20, size=(T, L), dtype=np.int32)
    seqs_pad[:T, 4] = 3
    y_raw = rng.standard_normal(T).astype(np.float64)
    valid = np.zeros(T_max, dtype=bool)
    valid[:T] = True
    crn = np.eye(T_max, dtype=np.float32)
    d2_g, _ = compute_d2_tables(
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
        d2_global=d2_g,
        crn_mat=jnp.asarray(crn),
        free_mask=jnp.asarray(free_pad),
        valid_mask=jnp.asarray(valid),
        B=2,
        n_rff=8,
        rng=rng,
        lml_steps=2,
    )
    assert np.all(np.isfinite(gp.pred_mean_train_raw))
    assert np.all(gp.pred_std_train_raw > 0.0)
    free_idx = np.flatnonzero(free_pad)
    U_t = basis.phi1[seqs_pad[:T]][:, free_idx, :].reshape(T, -1)
    U_new = basis.phi1[rng.integers(0, 20, size=(5, L))][:, free_idx, :].reshape(5, -1)
    gram = GramBlocks.build(U_t, np.concatenate([U_t, U_new]), len(free_idx))
    mean, cov = scalar_gp_joint(gp, gram, crn[:T, :T])
    # The host posterior agrees with the one that ranks incumbents, and is a covariance at unseen sequences too.
    np.testing.assert_allclose(invert_asinh_warp(mean[:T], gp.q50, gp.scale), gp.pred_mean_train_raw, atol=1e-3)
    assert np.linalg.eigvalsh(cov).min() > -1e-9
    assert np.diag(cov)[T:].min() > np.diag(cov)[:T].max()
    draws = draw_scalar_gp(gp, gram, crn[:T, :T], 4000, rng)
    np.testing.assert_allclose(np.median(draws, axis=0), invert_asinh_warp(mean, gp.q50, gp.scale), atol=0.15)


def test_pareto_small_scale_invariance_and_incumbent_tracker_no_double_count():
    from mufold.design.bo.portfolio import IncumbentTracker, compute_objective_scales, normalize_objectives

    # Scale invariance down to 1e-4 magnitude (previously clipped at 0.15).
    objs = np.array([[-1.0, 2.0], [0.0, 0.5], [1.0, -1.0], [2.0, 3.0]], dtype=np.float64)
    lo1, _, ref1 = compute_objective_scales(objs)
    lo2, _, ref2 = compute_objective_scales(objs * 1e-4)
    np.testing.assert_allclose(normalize_objectives(objs, lo1, ref1), normalize_objectives(objs * 1e-4, lo2, ref2))

    # IncumbentTracker.select_final_winner must not double-count the tournament observation.
    tracker = IncumbentTracker(L=4, L_pad=4)
    seq0 = np.array([[0, 1, 2, 3]], dtype=np.int32)
    tracker.record(seq0, np.array([10.0]), start_idx=0, sigma_obs=1.0, iqr_y=2.0, enable_layer2=False)
    # Record tournament observation yv = 13.0 (> 10.0 + 2 * 1.0 -> outlier gate returns yv=13.0, not 12.0!).
    tracker.record(seq0, np.array([13.0]), start_idx=1, sigma_obs=1.0, iqr_y=2.0, enable_layer2=False)
    _, score_out = tracker.select_final_winner(seq0, np.array([13.0]), sigma_obs_raw=1.0)
    assert score_out == pytest.approx(13.0)

    # Non-outlier observation yv = 11.0 averages (10.0 + 11.0) / 2 = 10.5 (not (10 + 11 + 11) / 3).
    tracker2 = IncumbentTracker(L=4, L_pad=4)
    tracker2.record(seq0, np.array([10.0]), start_idx=0, sigma_obs=1.0, iqr_y=2.0, enable_layer2=False)
    tracker2.record(seq0, np.array([11.0]), start_idx=1, sigma_obs=1.0, iqr_y=2.0, enable_layer2=False)
    _, score_ok = tracker2.select_final_winner(seq0, np.array([11.0]), sigma_obs_raw=1.0)
    assert score_ok == pytest.approx(10.5)


def test_telemetry_adapter_rewrap_single_eval_pooled_fallback_and_edge_cases():
    from mufold.design import DistogramIPTMProxy, PooledDistogramLoss
    from mufold.design.bo.telemetry import PooledTelemetryAdapter, adapt_objective

    # 1) adapt_objective re-wraps pre-wrapped adapters when with_grad differs.
    base_loss = TinyAdapter(
        PLDDTLoss() + DistogramIPTMProxy(), evaluation=EvaluationOptions(num_samples=1, batch_size=None)
    )
    pre = StructureTelemetryAdapter(base_loss, with_grad=False)
    upgraded = adapt_objective(pre, with_grad=True)
    assert isinstance(upgraded, StructureTelemetryAdapter)
    assert upgraded.with_grad is True

    # Scalar interface loss (DistogramIPTMProxy) populates interface_total even without per-residue interface terms.
    x, keys = inputs(batch=2)
    telem = pre(x, key=keys)
    assert telem.interface_total is not None
    assert float(np.max(np.abs(telem.interface_total))) > 0.0

    # 2) PooledDistogramLoss adapts via PooledTelemetryAdapter (not ScalarLossAdapter).
    pooled = PooledDistogramLoss((base_loss, base_loss), names=("m0", "m1"), output_loss=WithinBinderContact())
    adapted_pooled = adapt_objective(pooled, with_grad=False)
    assert isinstance(adapted_pooled, PooledTelemetryAdapter)

    # 3) Plain callable with with_grad=True is not double-evaluated on subsequent steps.
    calls = 0

    def plain_fn(seq: jax.Array, *, key: jax.Array):
        nonlocal calls
        del key
        calls += 1
        return (seq[:, :, 0]).mean(-1), {}

    res_plain = bayesian_optimize(
        plain_fn,
        length=4,
        batch_size=2,
        n_steps=2,
        key=jax.random.key(0),
        use_gradients=True,
        config=_fast_config(),
    )
    assert np.isfinite(res_plain.best_loss)
    # Step 0 JIT traces value_and_grad once without a redundant probe (= 1); Step 1 reuses compiled JIT (= 0);
    # Step 2 (final step) runs forward-only without backprop (= +1 Python call for plain callable).
    assert calls == 2

    # 4) Monomer with pareto=True, use_gradients=True resolves cleanly to "structured" without NaN or grad pollution.
    mono_loss = TinyAdapter(PLDDTLoss() + WithinBinderContact(), evaluation=EvaluationOptions(num_samples=1))
    res_mono = bayesian_optimize(
        mono_loss,
        n_steps=3,
        batch_size=4,
        key=jax.random.key(2),
        pareto=True,
        use_gradients=True,
        config=_fast_config(),
    )
    assert res_mono.mode == "structured"
    assert np.isfinite(res_mono.best_loss)

    # 5) Edge cases: B=1, B=6, n_steps=0, 1-allowed letter_mask.
    one_allowed = np.ones(20, dtype=bool)
    one_allowed[0] = False
    for B_case, steps_case in ((1, 2), (6, 2), (2, 0)):
        r = bayesian_optimize(
            plain_fn,
            length=5,
            batch_size=B_case,
            n_steps=steps_case,
            key=jax.random.key(B_case),
            letter_mask=one_allowed if B_case == 1 else None,
            config=_fast_config(),
        )
        assert np.isfinite(r.best_loss)
        if B_case == 1:
            assert set(r.best_tokens.tolist()) == {0}


def test_hermite_grad_calibration_exact_on_quadratic_and_rejects_flipped():
    from mufold.design.bo.grad import fit_and_sample_grad_field, preprocess_struct_grad

    rng = np.random.default_rng(7)
    L, L_pad, T = 12, 16, 20
    basis = build_aa_basis(r_epistasis=3)
    free_mask = np.ones(L, dtype=bool)
    u_star = basis.phi1[rng.integers(0, 20, size=(L,))].astype(np.float64)

    # Pure quadratic in phi1 coordinates: f(x) = 0.5 * sum_i ||phi1[x_i] - u_star[i]||^2
    seqs = rng.integers(0, 20, size=(T, L), dtype=np.int32)
    ys = np.zeros(T, dtype=np.float64)
    grads = np.zeros((T, L, 20), dtype=np.float32)
    phi1 = basis.phi1.astype(np.float64)
    for t in range(T):
        u_t = phi1[seqs[t]]  # [L, r1]
        diff = u_t - u_star
        ys[t] = 0.5 * float(np.sum(diff * diff))
        # Exact continuous gradient w.r.t. one-hot x[i, a] via phi1[a] . (u_t[i] - u_star[i]).
        grads[t] = (diff @ phi1.T).astype(np.float32)

    grads_clean = preprocess_struct_grad(grads, basis, free_mask)
    anchor = np.zeros(L_pad, dtype=np.int32)
    anchor[:L] = seqs[int(np.argmin(ys))]

    res_pos = fit_and_sample_grad_field(
        seqs_hist=seqs,
        grads_hist=grads_clean,
        y_struct_hist=ys,
        basin_anchors=[anchor],
        slot_to_basin=[0, 0, 0, 0],
        basis=basis,
        free_mask_L=free_mask,
        L_pad=L_pad,
        loss_is_mean=False,
        rng=rng,
    )
    # Pairwise Hermite directional integral is exact on any quadratic -> r_loo ~ 1.0, strong positive beta.
    assert res_pos.r_loos[0] > 0.99
    assert res_pos.betas[0] > 0.70

    # Flipped gradients (-g) must be rejected cleanly with r_loo < -0.95 and beta == 0.0.
    res_neg = fit_and_sample_grad_field(
        seqs_hist=seqs,
        grads_hist=-grads_clean,
        y_struct_hist=ys,
        basin_anchors=[anchor],
        slot_to_basin=[0, 0, 0, 0],
        basis=basis,
        free_mask_L=free_mask,
        L_pad=L_pad,
        loss_is_mean=False,
        rng=rng,
    )
    assert res_neg.r_loos[0] < -0.95
    assert res_neg.betas[0] == pytest.approx(0.0)


def test_sparse_grad_every_skips_backward_and_fixed_mc_prevents_shape_drift():
    # 1) Fixed M_c across drastically different contact densities (eliminates solve_potts_batch recompiles).
    L, L_pad = 30, 32
    free_pad = np.zeros(L_pad, dtype=bool)
    free_pad[:L] = True
    rng = np.random.default_rng(3)
    c_sparse = np.zeros((L, L), dtype=np.float32)
    c_dense = rng.uniform(0.0, 1.0, size=(L, L)).astype(np.float32)
    c_dense = 0.5 * (c_dense + c_dense.T)
    np.fill_diagonal(c_dense, 0.0)
    lay_empty = build_contact_graph_and_layout(None, L=L, L_pad=L_pad, free_mask=free_pad)
    lay_sparse = build_contact_graph_and_layout(c_sparse, L=L, L_pad=L_pad, free_mask=free_pad)
    lay_dense = build_contact_graph_and_layout(c_dense, L=L, L_pad=L_pad, free_mask=free_pad)
    assert lay_empty.color_sites.shape == lay_sparse.color_sites.shape == lay_dense.color_sites.shape

    # 2) grad_every=3 computes gradients ONLY on steps 0, 1, 3, 6 (4/9 steps), skipping forward-only & final steps.
    grad_flags: list[bool] = []

    class CountingGradAdapter:
        def __call__(self, x: jax.Array, *, key: jax.Array, compute_grad: bool | None = None) -> TelemetryBatch:
            del key
            want = bool(compute_grad)
            grad_flags.append(want)
            x_np = np.asarray(x, dtype=np.float64)
            # Linear + quadratic objective with exact gradient.
            w = np.linspace(-1.0, 1.0, 20, dtype=np.float64)[None, None, :]
            tot = np.mean(np.sum(x_np * w, axis=-1), axis=-1)
            g = np.broadcast_to(w / x_np.shape[1], x_np.shape).astype(np.float32) if want else None
            return TelemetryBatch(total=tot, grad=g)

    res = bayesian_optimize(
        CountingGradAdapter(),
        length=8,
        batch_size=4,
        n_steps=8,
        key=jax.random.key(9),
        use_gradients=True,
        config=_fast_config(grad_every=3, soft_max_frac=0.0, verify_final=False),
    )
    assert np.isfinite(res.best_loss)
    # Steps 0..8 -> grad on {0, 1, 3, 6}, forward-only on {2, 4, 5, 7, 8}
    assert grad_flags == [True, True, False, True, False, False, True, False, False]


def test_latent_mirror_tracker_accelerates_clean_grad_and_disables_on_flipped():
    # Smooth convex target over L=16 sites: Grad-BO with LatentMirrorTracker beats pure BO,
    # while flipped (-grad) is automatically rejected without degrading below random/pure BO.
    rng = np.random.default_rng(19)
    L = 16
    basis = build_aa_basis(r_epistasis=3)
    target = rng.integers(0, 20, size=(L,), dtype=np.int32)
    u_star = basis.phi1[target].astype(np.float64)
    phi1 = basis.phi1.astype(np.float64)

    def make_adapter(sign: float):
        class QuadAdapter:
            def __call__(self, x: jax.Array, *, key: jax.Array, compute_grad: bool | None = None) -> TelemetryBatch:
                del key
                x_np = np.asarray(x, dtype=np.float64)
                u = np.einsum("bla,ar->blr", x_np, phi1)
                diff = u - u_star[None, :, :]
                per_res = 0.5 * np.sum(diff * diff, axis=-1)
                tot = np.mean(per_res, axis=-1)
                g = None
                if compute_grad:
                    g = (sign * np.einsum("blr,ar->bla", diff, phi1) / L).astype(np.float32)
                return TelemetryBatch(total=tot, per_residue=per_res, grad=g)

        return QuadAdapter()

    x0 = jax.nn.one_hot(jnp.asarray(rng.integers(0, 20, size=(4, L)), dtype=jnp.int32), 20, dtype=jnp.float32)
    cfg_g = _fast_config(grad_every=2, verify_final=False)
    res_pure = bayesian_optimize(
        make_adapter(1.0), x=x0, n_steps=10, key=jax.random.key(5), use_gradients=False, config=cfg_g
    )
    res_grad = bayesian_optimize(
        make_adapter(1.0), x=x0, n_steps=10, key=jax.random.key(5), use_gradients=True, config=cfg_g
    )
    traj_flip: list[dict[str, Any]] = []
    res_flip = bayesian_optimize(
        make_adapter(-1.0),
        x=x0,
        n_steps=10,
        key=jax.random.key(5),
        use_gradients=True,
        config=cfg_g,
        trajectory_fn=lambda m, _: traj_flip.append(m),
    )
    assert res_grad.best_loss < res_pure.best_loss
    # Flipped gradient must have beta == 0 after step 1 and still improve substantially over initial loss.
    betas_flip = [m["grad_beta"] for m in traj_flip if "grad_beta" in m]
    assert betas_flip
    assert all(b == pytest.approx(0.0) for b in betas_flip[-3:])
    assert res_flip.best_loss < float(res_flip.history_best[0]) - 0.15


def test_soft_to_hard_bo_improves_respects_masks_and_aborts_on_flipped_grad():
    rng = np.random.default_rng(23)
    L, B = 14, 4
    basis = build_aa_basis(r_epistasis=3)
    target = rng.integers(0, 19, size=(L,), dtype=np.int32)
    u_star = basis.phi1[target].astype(np.float64)
    phi1 = basis.phi1.astype(np.float64)

    letter_mask = np.zeros(20, dtype=bool)
    letter_mask[19] = True  # forbid AA 19
    fixed_mask = np.zeros(L, dtype=bool)
    fixed_mask[0] = True
    fixed_mask[5] = True

    def make_adapter(sign: float, log_evals: list[np.ndarray]):
        class SoftQuadAdapter:
            def __call__(self, x: jax.Array, *, key: jax.Array, compute_grad: bool | None = None) -> TelemetryBatch:
                del key
                x_np = np.asarray(x, dtype=np.float64)
                log_evals.append(x_np.copy())
                u = np.einsum("bla,ar->blr", x_np, phi1)
                diff = u - u_star[None, :, :]
                per_res = 0.5 * np.sum(diff * diff, axis=-1)
                tot = np.mean(per_res, axis=-1)
                g = (sign * np.einsum("blr,ar->bla", diff, phi1) / L).astype(np.float32) if compute_grad else None
                return TelemetryBatch(total=tot, per_residue=per_res, grad=g)

        return SoftQuadAdapter()

    init_toks = rng.integers(0, 19, size=(B, L), dtype=np.int32)
    init_toks[:, 0] = 3
    init_toks[:, 5] = 7
    x0 = jax.nn.one_hot(jnp.asarray(init_toks, dtype=jnp.int32), 20, dtype=jnp.float32)

    evals_pos: list[np.ndarray] = []
    traj_pos: list[dict[str, Any]] = []
    cfg_s2h = _fast_config(soft_max_frac=0.40, grad_every=3, verify_final=False)
    res_s2h = bayesian_optimize(
        make_adapter(1.0, evals_pos),
        x=x0,
        n_steps=12,
        key=jax.random.key(31),
        fixed_mask=fixed_mask,
        letter_mask=letter_mask,
        use_gradients=True,
        config=cfg_s2h,
        trajectory_fn=lambda m, _: traj_pos.append(m),
    )
    res_pure = bayesian_optimize(
        make_adapter(1.0, []),
        x=x0,
        n_steps=12,
        key=jax.random.key(31),
        fixed_mask=fixed_mask,
        letter_mask=letter_mask,
        use_gradients=False,
        config=cfg_s2h,
    )
    assert res_s2h.n_evals == 13 * B
    # Every evaluated batch (soft and hard) must obey simplex, letter_mask, and fixed_mask!
    for ev in evals_pos:
        assert np.all(ev >= -1e-6)
        np.testing.assert_allclose(ev.sum(axis=-1), 1.0, atol=1e-4)
        assert float(np.max(ev[:, :, 19])) <= 1e-6
        np.testing.assert_allclose(ev[:, 0, 3], 1.0, atol=1e-6)
        np.testing.assert_allclose(ev[:, 5, 7], 1.0, atol=1e-6)
    # Phase 1 runs soft slots + strictly one-hot Slot B-1; Phase 2 is strictly one-hot; final output is one-hot.
    assert any(m.get("phase") == "soft" for m in traj_pos)
    assert traj_pos[-1].get("phase") == "discrete"
    assert float(np.max(np.abs(np.asarray(res_s2h.best_one_hot) - np.round(np.asarray(res_s2h.best_one_hot))))) == 0.0
    assert res_s2h.best_loss <= res_pure.best_loss
    assert float(np.mean(res_s2h.history_best)) < float(np.mean(res_pure.history_best))

    # Flipped gradients (-g) must auto-abort soft phase early (<= 4 soft steps) and still improve via discrete BO.
    traj_flip: list[dict[str, Any]] = []
    res_flip = bayesian_optimize(
        make_adapter(-1.0, []),
        x=x0,
        n_steps=12,
        key=jax.random.key(31),
        fixed_mask=fixed_mask,
        letter_mask=letter_mask,
        use_gradients=True,
        config=cfg_s2h,
        trajectory_fn=lambda m, _: traj_flip.append(m),
    )
    n_soft_flip = sum(1 for m in traj_flip if m.get("phase") == "soft")
    assert n_soft_flip <= 4
    assert res_flip.best_loss < float(res_flip.history_best[0]) - 0.15


def test_adaptive_sharpening_and_adaptive_voi_grad_every():
    # Default BOConfig(use_gradients=True) uses adaptive sharpening/handoff and
    # grad_every=None (adaptive VoI backward scheduling).
    rng = np.random.default_rng(41)
    L, B = 12, 4
    basis = build_aa_basis(r_epistasis=3)
    target = rng.integers(0, 20, size=(L,), dtype=np.int32)
    u_star = basis.phi1[target].astype(np.float64)
    phi1 = basis.phi1.astype(np.float64)

    def run_adaptive(sign: float) -> tuple[Any, list[bool], list[dict[str, Any]]]:
        flags: list[bool] = []
        traj: list[dict[str, Any]] = []

        class AdaptObj:
            def __call__(self, x: jax.Array, *, key: jax.Array, compute_grad: bool | None = None) -> TelemetryBatch:
                del key
                want = bool(compute_grad)
                flags.append(want)
                x_np = np.asarray(x, dtype=np.float64)
                u = np.einsum("bla,ar->blr", x_np, phi1)
                diff = u - u_star[None, :, :]
                per_res = 0.5 * np.sum(diff * diff, axis=-1)
                tot = np.mean(per_res, axis=-1)
                g = (sign * np.einsum("blr,ar->bla", diff, phi1) / L).astype(np.float32) if want else None
                return TelemetryBatch(total=tot, per_residue=per_res, grad=g)

        x0 = jax.nn.one_hot(jnp.asarray(rng.integers(0, 20, size=(B, L)), dtype=jnp.int32), 20, dtype=jnp.float32)
        cfg = _fast_config(grad_every=None, verify_final=False)
        res = bayesian_optimize(
            AdaptObj(),
            x=x0,
            n_steps=18,
            key=jax.random.key(55),
            use_gradients=True,
            config=cfg,
            trajectory_fn=lambda m, _: traj.append(m),
        )
        return res, flags, traj

    res_pos, flags_pos, traj_pos = run_adaptive(1.0)
    res_neg, flags_neg, traj_neg = run_adaptive(-1.0)
    # Clean grads: enters soft phase, hands off cleanly to discrete phase, skips redundant grads in Phase 2,
    # and drives loss very close to 0.
    assert any(m.get("phase") == "soft" for m in traj_pos)
    assert traj_pos[-1].get("phase") == "discrete"
    assert sum(flags_pos) < len(flags_pos)
    assert res_pos.best_loss < 0.15

    # Flipped grads: aborts soft phase early AND adaptive VoI throttles Phase-2 grads aggressively!
    assert sum(1 for m in traj_neg if m.get("phase") == "soft") <= 4
    assert sum(flags_neg) <= 8
    assert res_neg.best_loss < float(res_neg.history_best[0]) - 0.15


def test_scale_invariance_hermite_and_soft_to_hard_bo():
    from mufold.design.bo.grad import fit_and_sample_grad_field, preprocess_struct_grad

    rng = np.random.default_rng(71)
    L, L_pad, T = 10, 16, 16
    basis = build_aa_basis(r_epistasis=3)
    free_mask = np.ones(L, dtype=bool)
    u_star = basis.phi1[rng.integers(0, 20, size=(L,))].astype(np.float64)
    phi1 = basis.phi1.astype(np.float64)
    seqs = rng.integers(0, 20, size=(T, L), dtype=np.int32)
    diff = phi1[seqs] - u_star[None, :, :]
    ys = 0.5 * np.sum(diff * diff, axis=(1, 2))
    grads = np.einsum("tlr,ar->tla", diff, phi1).astype(np.float32)

    # 1) Exact Hermite calibration must remain invariant down to 1e-4x scale (no c^4 underflow).
    for c in (1e-4, 1.0, 1e2):
        g_clean = preprocess_struct_grad((c * grads).astype(np.float32), basis, free_mask)
        anchor = np.zeros(L_pad, dtype=np.int32)
        anchor[:L] = seqs[int(np.argmin(ys))]
        res = fit_and_sample_grad_field(
            seqs_hist=seqs,
            grads_hist=g_clean,
            y_struct_hist=c * ys,
            basin_anchors=[anchor],
            slot_to_basin=[0, 0, 0, 0],
            basis=basis,
            free_mask_L=free_mask,
            L_pad=L_pad,
            loss_is_mean=False,
            rng=np.random.default_rng(0),
        )
        assert res.r_loos[0] > 0.99
        assert res.betas[0] > 0.70

    # 2) End-to-end Soft-to-Hard BO reaches matched normalized loss across 1e-2x, 1x, and 1e2x scales.
    x0 = jax.nn.one_hot(jnp.asarray(seqs[:4], dtype=jnp.int32), 20, dtype=jnp.float32)
    norm_losses: list[float] = []

    class ScaledQuad:
        def __init__(self, scale: float) -> None:
            self.scale = scale

        def __call__(self, x: jax.Array, *, key: jax.Array, compute_grad: bool | None = None) -> TelemetryBatch:
            del key
            x_np = np.asarray(x, dtype=np.float64)
            d = np.einsum("bla,ar->blr", x_np, phi1) - u_star[None, :, :]
            per_res = self.scale * 0.5 * np.sum(d * d, axis=-1)
            tot = np.mean(per_res, axis=-1)
            g = (self.scale * np.einsum("blr,ar->bla", d, phi1) / L).astype(np.float32) if compute_grad else None
            return TelemetryBatch(total=tot, per_residue=per_res, grad=g)

    for c in (1e-2, 1.0, 1e2):
        r = bayesian_optimize(
            ScaledQuad(c),
            x=x0,
            n_steps=14,
            key=jax.random.key(13),
            use_gradients=True,
            config=_fast_config(grad_every=None, verify_final=False),
        )
        norm_losses.append(r.best_loss / c)
    assert max(norm_losses) < 0.20
    assert max(norm_losses) / max(min(norm_losses), 1e-6) < 2.0


def test_soft_phase_aborts_after_step0_dip_and_exits_soft_interior_decoy():
    rng = np.random.default_rng(77)
    L, B = 10, 4
    basis = build_aa_basis(r_epistasis=3)
    target = rng.integers(0, 20, size=(L,), dtype=np.int32)
    u_star = basis.phi1[target].astype(np.float64)
    phi1 = basis.phi1.astype(np.float64)
    x0 = jax.nn.one_hot(jnp.asarray(rng.integers(0, 20, size=(B, L)), dtype=jnp.int32), 20, dtype=jnp.float32)

    # 1) Step 0 dips, then gradients flip permanently -> sliding-window Hermite must abort early (no latch!).
    class DelayedFlipAdapter:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, x: jax.Array, *, key: jax.Array, compute_grad: bool | None = None) -> TelemetryBatch:
            del key
            x_np = np.asarray(x, dtype=np.float64)
            d = np.einsum("bla,ar->blr", x_np, phi1) - u_star[None, :, :]
            per_res = 0.5 * np.sum(d * d, axis=-1)
            tot = np.mean(per_res, axis=-1)
            sign = 1.0 if self.calls == 0 else -1.0
            self.calls += 1
            g = (sign * np.einsum("blr,ar->bla", d, phi1) / L).astype(np.float32) if compute_grad else None
            return TelemetryBatch(total=tot, per_residue=per_res, grad=g)

    traj_flip: list[dict[str, Any]] = []
    bayesian_optimize(
        DelayedFlipAdapter(),
        x=x0,
        n_steps=20,
        key=jax.random.key(9),
        use_gradients=True,
        config=_fast_config(soft_max_frac=0.60, grad_every=None, verify_final=False),
        trajectory_fn=lambda m, _: traj_flip.append(m),
    )
    assert sum(1 for m in traj_flip if m.get("phase") == "soft") <= 5

    # 2) Soft-interior decoy: soft interior gets a huge bonus (-4.0 * entropy) while vertices are flat + noisy.
    class SoftDecoyAdapter:
        def __call__(self, x: jax.Array, *, key: jax.Array, compute_grad: bool | None = None) -> TelemetryBatch:
            del key
            x_np = np.asarray(x, dtype=np.float64)
            d = np.einsum("bla,ar->blr", x_np, phi1) - u_star[None, :, :]
            per_res = 0.5 * np.sum(d * d, axis=-1)
            p_clip = np.clip(x_np, 1e-6, 1.0)
            ent = -np.sum(p_clip * np.log(p_clip), axis=-1)  # 0 at vertices, ~3.0 in interior
            per_res_tot = per_res - 3.0 * ent
            tot = np.mean(per_res_tot, axis=-1)
            g = None
            if compute_grad:
                g_quad = np.einsum("blr,ar->bla", d, phi1) / L
                g_ent = (3.0 * (np.log(p_clip) + 1.0)) / L
                g = (g_quad + g_ent).astype(np.float32)
            return TelemetryBatch(total=tot, per_residue=per_res_tot, grad=g)

    traj_decoy: list[dict[str, Any]] = []
    bayesian_optimize(
        SoftDecoyAdapter(),
        x=x0,
        n_steps=24,
        key=jax.random.key(11),
        use_gradients=True,
        config=_fast_config(soft_max_frac=0.60, grad_every=None, verify_final=False),
        trajectory_fn=lambda m, _: traj_decoy.append(m),
    )
    # Must exit soft decoy well before the 0.60 * 24 = 14 soft-step cap.
    assert sum(1 for m in traj_decoy if m.get("phase") == "soft") < 12


def test_pareto_mpnn_consistency_without_mpnn_field_and_imbalanced_grad(monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(83)
    L, B = 10, 4
    basis = build_aa_basis(r_epistasis=3)
    phi1 = basis.phi1.astype(np.float64)
    t_fold = rng.integers(0, 20, size=(L,), dtype=np.int32)
    t_iface = (t_fold + 7) % 20
    u_f = phi1[t_fold]
    u_i = phi1[t_iface]

    class ImbalancedParetoAdapter:
        def __call__(self, x: jax.Array, *, key: jax.Array, compute_grad: bool | None = None) -> TelemetryBatch:
            del key
            x_np = np.asarray(x, dtype=np.float64)
            u = np.einsum("bla,ar->blr", x_np, phi1)
            df, di = u - u_f[None], u - u_i[None]
            fold_pr = 2.0 * np.sum(df * df, axis=-1)  # 40x heavier than interface!
            iface_pr = 0.05 * np.sum(di * di, axis=-1)
            mpnn_t = np.full((x_np.shape[0], L, 20), 0.05, dtype=np.float32)
            mpnn_t[:, np.arange(L), t_fold] = 0.8
            mpnn_w = 0.5
            y_if = -mpnn_w * np.mean(np.sum(x_np * mpnn_t, axis=-1), axis=-1)
            fold_tot = np.mean(fold_pr, axis=-1)
            iface_tot = np.mean(iface_pr, axis=-1)
            tot = fold_tot + iface_tot + y_if
            g = None
            if compute_grad:
                g = (
                    (4.0 * np.einsum("blr,ar->bla", df, phi1) + 0.1 * np.einsum("blr,ar->bla", di, phi1)) / L
                    - (mpnn_w / L) * mpnn_t
                ).astype(np.float32)
            return TelemetryBatch(
                total=tot,
                per_residue=fold_pr + iface_pr - mpnn_w * np.sum(x_np * mpnn_t, axis=-1),
                fold_per_residue=fold_pr,
                interface_per_residue=iface_pr,
                fold_total=fold_tot,
                interface_total=iface_tot,
                mpnn_target=mpnn_t,
                mpnn_weight=mpnn_w,
                grad=g,
            )

    # 1) _USE_MPNN_FIELD=False must still keep objs[0] + objs[1] == total (no silent MPNN drop!).
    monkeypatch.setattr(bo_optimizer, "_USE_MPNN_FIELD", False)
    res = bayesian_optimize(
        ImbalancedParetoAdapter(),
        length=L,
        batch_size=B,
        n_steps=8,
        key=jax.random.key(17),
        pareto=True,
        use_gradients=True,
        config=_fast_config(soft_max_frac=0.0, verify_final=False),
    )
    monkeypatch.setattr(bo_optimizer, "_USE_MPNN_FIELD", True)
    assert res.mode == "pareto"
    assert len(res.pareto_front) >= 1
    for pt in res.pareto_front:
        assert pt.objectives[0] + pt.objectives[1] == pytest.approx(pt.total, rel=1e-4, abs=1e-4)
    # 2) Unsplit total gradient (98% Fold) must not prevent Pareto Interface Slot 1 from reducing Interface!
    best_iface = min(pt.objectives[1] for pt in res.pareto_front)
    assert best_iface < 0.08
    # 3) A custom evaluator shows its channels only at step 0, and keeps the soft phase that it started with.
    phases: list[str] = []
    res = bayesian_optimize(
        ImbalancedParetoAdapter(),
        length=L,
        batch_size=B,
        n_steps=14,
        key=jax.random.key(17),
        use_gradients=True,
        config=_fast_config(verify_final=False),
        trajectory_fn=lambda m, _: phases.append(m["phase"]),
    )
    assert res.mode == "pareto"
    assert phases[:2] == ["soft", "soft"]
    assert phases[-1] == "discrete"


def test_small_batch_b2_and_small_l_free_trust_radii():
    basis = build_aa_basis(r_epistasis=3)
    # Small L_free trust radii stay strictly within the sequence chemical diameter.
    p_small = Portfolio(L=6, L_pad=8, free_mask=np.ones(6, dtype=bool), dist_aa=basis.dist_aa, K_max=2)
    assert p_small.rho_min < p_small.rho_init < p_small.rho_max < 1.4 * 6

    # B=2 retains multi-basin + scout diversity and converges cleanly on a smooth objective.
    rng = np.random.default_rng(91)
    L = 10
    target = rng.integers(0, 20, size=(L,), dtype=np.int32)
    dist2 = jnp.asarray(basis.dist_aa[target] ** 2, dtype=jnp.float32)

    def obj(x: jax.Array, *, key: jax.Array) -> TelemetryBatch:
        del key
        per_res = np.asarray((x * dist2[None]).sum(-1), dtype=np.float64)
        return TelemetryBatch(total=per_res.mean(-1), per_residue=per_res)

    res_b2 = bayesian_optimize(
        obj,
        length=L,
        batch_size=2,
        n_steps=16,
        key=jax.random.key(5),
        config=_fast_config(verify_final=False),
    )
    assert res_b2.best_loss < 0.65 * res_b2.history_best[0]


def test_multistate_cross_species_and_off_target_pareto():
    # 1) Cross-species Combination: human_loss + cyno_loss auto-selects 3D Pareto (Fold, Human_Iface, Cyno_Iface).
    human = TinyAdapter(
        PLDDTLoss() + WithinBinderContact() + BinderTargetContact(),
        evaluation=EvaluationOptions(num_samples=1, batch_size=None),
    )
    cyno = TinyAdapter(
        PLDDTLoss() + BinderTargetContact(),
        evaluation=EvaluationOptions(num_samples=1, batch_size=None),
    )
    cross_res = bayesian_optimize(
        human + cyno,
        n_steps=4,
        batch_size=4,
        key=jax.random.key(19),
        use_gradients=True,
        config=_fast_config(soft_max_frac=0.0, verify_final=False),
    )
    assert cross_res.mode == "pareto"
    assert len(cross_res.pareto_front) >= 1
    for pt in cross_res.pareto_front:
        assert len(pt.objectives) == 3
        assert sum(pt.objectives) == pytest.approx(pt.total, rel=1e-4, abs=1e-4)

    # 2) On-target + Off-target negative design: on_target - 0.5 * off_target auto-selects 3D Pareto.
    off_target = TinyAdapter(
        BinderTargetContact(),
        evaluation=EvaluationOptions(num_samples=1, batch_size=None),
    )
    neg_res = bayesian_optimize(
        human - 0.5 * off_target,
        n_steps=4,
        batch_size=4,
        key=jax.random.key(23),
        use_gradients=False,
        config=_fast_config(verify_final=False),
    )
    assert neg_res.mode == "pareto"
    assert len(neg_res.pareto_front) >= 1
    for pt in neg_res.pareto_front:
        assert len(pt.objectives) == 3
        assert sum(pt.objectives) == pytest.approx(pt.total, rel=1e-4, abs=1e-4)


def test_review_fix_step0_binder_grad_and_monomer_split_grad():
    from mufold.design.bo.grad import propose_grad_step0

    # 1) propose_grad_step0 never selects an empty/zero-gradient row even when its loss is lowest.
    rng = np.random.default_rng(7)
    L, B = 8, 4
    basis = build_aa_basis(r_epistasis=3)
    free = np.ones(L, dtype=bool)
    seqs = np.full((B, L), 5, dtype=np.int32)
    grads = np.zeros((B, L, 20), dtype=np.float32)
    grads[3] = 0.0
    grads[3, 4, 12] = -2.0  # only row 3 has a real gradient favoring aa 12 at site 4
    grads[3, 6, 9] = -1.5
    ys = np.array([0.1, 0.2, 0.3, 10.0], dtype=np.float64)  # row 0 has lowest loss, but zero grad!
    prop = propose_grad_step0(
        grads_step0=grads, seqs_step0=seqs, ys_step0=ys, basis=basis, free_mask_L=free, B=B, rng=rng
    )
    assert prop is not None
    # Must NOT fall back to mutating sites 0 and 1 to alanine (0).
    assert not (prop[0, 0] == 0 and prop[0, 1] == 0)
    assert prop[0, 4] == 12

    # 1b) With slot_srcs, each slot applies grads_step0[src] (never grads_step0[slot]) onto seqs_step0[src].
    grads_split = np.zeros((B, L, 20), dtype=np.float32)
    grads_split[0, 2, 7] = -3.0  # slot 0's own grad favors aa 7 at site 2
    grads_split[2, 5, 11] = -3.0  # src 2's grad favors aa 11 at site 5
    prop_src = propose_grad_step0(
        grads_step0=grads_split,
        seqs_step0=seqs,
        ys_step0=ys,
        basis=basis,
        free_mask_L=free,
        B=B,
        rng=rng,
        slot_srcs=[2, 2, 2, 2],
    )
    assert prop_src is not None
    assert prop_src[0, 5] == 11
    assert prop_src[0, 2] == 5

    # 2) StructureDesignLoss binder with default pareto=True, use_gradients=True runs the adaptive soft phase from
    #    step 0, on three soft designs and one discrete one, and hands over to strictly one-hot designs.
    traj_b: list[dict[str, Any]] = []
    seen_b: list[np.ndarray] = []
    res_b = bayesian_optimize(
        TinyAdapter(
            PLDDTLoss() + BinderTargetContact(),
            evaluation=EvaluationOptions(num_samples=1, batch_size=None),
        ),
        n_steps=20,
        batch_size=4,
        key=jax.random.key(3),
        use_gradients=True,
        config=_fast_config(verify_final=False),
        trajectory_fn=lambda m, ev: (traj_b.append(m), seen_b.append(np.asarray(ev))),
    )
    assert res_b.mode == "pareto"
    phases = [m["phase"] for m in traj_b]
    n_soft = phases.count("soft")
    assert 3 <= n_soft <= 9
    assert phases == ["soft"] * n_soft + ["discrete"] * (21 - n_soft)
    peaks = np.stack([ev.max(-1).min(-1) for ev in seen_b])  # [step, slot], one for a one-hot design
    assert (peaks[0, :3] < 0.99).all()
    np.testing.assert_allclose(peaks[:n_soft, 3], 1.0)
    np.testing.assert_allclose(peaks[n_soft:], 1.0)

    # 3) Monomer with grad_channel_split=True, soft_max_frac=0.0 resolves statically to "structured" before step 0,
    #    so step 0 never runs channel-split gradients (which would zero half the slots on a monomer).
    mono_loss = TinyAdapter(
        PLDDTLoss() + WithinBinderContact(),
        evaluation=EvaluationOptions(num_samples=1, batch_size=None),
    )
    res_m = bayesian_optimize(
        mono_loss,
        n_steps=2,
        batch_size=4,
        key=jax.random.key(5),
        use_gradients=True,
        config=_fast_config(soft_max_frac=0.0, verify_final=False),
    )
    assert res_m.mode == "structured"
    assert np.isfinite(res_m.best_loss)


def test_review_fix_constant_objective_pareto_scaling_and_interface_only():
    from mufold.design.bo.portfolio import compute_objective_scales, sample_pareto_slot_weights

    # Constant objective 0 (scale == 0 or tiny 1e-12) must NOT crush objective 1's weight via geometric mean.
    for scales in (np.array([0.0, 1.0]), np.array([1e-12, 1.0]), np.array([0.0, 0.25])):
        w, _ = sample_pareto_slot_weights(B=4, scales=scales, step=1, rng=np.random.default_rng(0))
        np.testing.assert_allclose(w[:, 0], 0.0)
        np.testing.assert_allclose(w[:, 1], 1.0)

    # Two varying objectives preserve exact scale invariance across 6 decades.
    objs = np.array([[0.0, 2.0], [1.0, 1.0], [2.0, 0.0], [0.5, 1.5]], dtype=np.float64)
    _, s1, _ = compute_objective_scales(objs)
    _, s2, _ = compute_objective_scales(objs * 1e-4)
    w1, _ = sample_pareto_slot_weights(B=4, scales=s1, step=2, rng=np.random.default_rng(9))
    w2, _ = sample_pareto_slot_weights(B=4, scales=s2, step=2, rng=np.random.default_rng(9))
    np.testing.assert_allclose(w1, w2)
    # Equal-scale active channels keep unit average weight (matching additive scalar/grad fields).
    w_eq, _ = sample_pareto_slot_weights(B=4, scales=np.array([2.5, 2.5]), step=2, rng=np.random.default_rng(9))
    np.testing.assert_allclose(w_eq[0], [1.0, 1.0])

    # Interface-only StructureDesignLoss (no fold term) runs cleanly in "structured" mode.
    iface_only = TinyAdapter(
        BinderTargetContact(),
        evaluation=EvaluationOptions(num_samples=1, batch_size=None),
    )
    res_if = bayesian_optimize(
        iface_only,
        n_steps=4,
        batch_size=4,
        key=jax.random.key(11),
        use_gradients=True,
        config=_fast_config(verify_final=False),
    )
    assert res_if.mode == "structured"
    assert np.isfinite(res_if.best_loss)


def test_review_fix_off_target_iptm_hinge_and_subclassed_output_loss():
    from mufold.design import OffTargetIPTM

    # 1) OffTargetIPTM(ceiling=0.99) is a constraint on its raw ipTM, so the Pareto axes are (Fold, On-target) alone.
    on_target = TinyAdapter(
        PLDDTLoss() + BinderTargetContact(),
        evaluation=EvaluationOptions(num_samples=1, batch_size=None),
    )
    off_target = _TinyPaeAdapter(
        OffTargetIPTM(ceiling=0.99),
        evaluation=EvaluationOptions(num_samples=1, batch_size=None),
    )
    # Verify OffTargetIPTM really evaluates to 0.0 on step 0.
    x0, k0 = inputs(batch=2)
    off_vals, _ = off_target(x0, key=k0)
    np.testing.assert_allclose(np.asarray(off_vals), 0.0)

    res_off = bayesian_optimize(
        on_target + off_target,
        n_steps=3,
        batch_size=4,
        key=jax.random.key(13),
        use_gradients=False,
        config=_fast_config(verify_final=False),
    )
    assert res_off.mode == "pareto"
    assert len(res_off.pareto_front) >= 1
    assert all(len(pt.objectives) == 2 for pt in res_off.pareto_front)
    assert res_off.constraint_names == ("OffTargetIPTM",)
    assert res_off.feasible
    assert 0.0 < res_off.constraint_values[0] < res_off.constraint_upper[0] == pytest.approx(0.99)

    # 2) Subclass of BinderTargetContact overriding ONLY __call__ must NOT be silently replaced by parent's
    #    per_residue_score.
    class ShiftedBinderContact(BinderTargetContact):
        def __call__(self, sequence, output, *, key):
            val, aux = super().__call__(sequence, output, key=key)
            return val + 100.0, aux

    shifted_loss = TinyAdapter(
        ShiftedBinderContact(),
        evaluation=EvaluationOptions(num_samples=1, batch_size=None),
    )
    adapter = StructureTelemetryAdapter(shifted_loss, with_grad=False)
    x, keys = inputs(batch=2)
    telem = adapter(x, key=keys)
    ref_vals, _ = shifted_loss(x, key=keys)
    np.testing.assert_allclose(telem.total, np.asarray(ref_vals), rtol=1e-5, atol=1e-5)
    assert float(np.min(telem.total)) > 90.0
    assert telem.interface_total is not None
    np.testing.assert_allclose(telem.interface_total, np.asarray(ref_vals), rtol=1e-5, atol=1e-5)


def test_review_fix_tmax_cap_compaction_and_pareto_layer2_verify():
    from mufold.design.bo.optimizer import _Runner

    # 1) T_max acts as a hard cap: 6 steps * 4 evals + 4 init = 28 evals > T_max=16 completes all steps cleanly.
    binder = TinyAdapter(
        PLDDTLoss() + BinderTargetContact(),
        evaluation=EvaluationOptions(num_samples=1, batch_size=None),
    )
    res_cap = bayesian_optimize(
        binder,
        n_steps=6,
        batch_size=4,
        key=jax.random.key(31),
        use_gradients=False,
        config=_fast_config(T_max=16, verify_final=False),
    )
    assert res_cap.n_steps_completed == 6
    assert res_cap.n_evals == 28
    assert np.isfinite(res_cap.best_loss)

    # 2) Layer-2 verify places pending_verify_seq into the Pareto proposed batch without deduplicating it away.
    cfg = _fast_config(use_gradients=False, verify_final=False)
    runner = _Runner(
        binder,
        x=None,
        n_steps=4,
        key=jax.random.key(37),
        pareto=True,
        length=binder.design_length,
        batch_size=4,
        fixed_mask=None,
        letter_mask=None,
        cfg=cfg,
    )
    assert runner.active_mode == "pareto"
    # Run one manual step-0 record so portfolio + layout + surrogate can propose.
    evaluated = jax.nn.one_hot(jnp.asarray(runner.cur_seqs_pad[:, : runner.L], jnp.int32), 20, dtype=jnp.float32)
    b0 = runner.evaluator(evaluated, key=runner.cur_eval_keys)
    tot = np.asarray(b0.total, dtype=np.float64)
    runner.seqs_hist_pad[:4] = runner.cur_seqs_pad
    runner.y_tot_hist[:4] = tot
    runner.objs_hist[:4, 0] = np.asarray(b0.fold_total, dtype=np.float64)
    runner.objs_hist[:4, 1] = np.asarray(b0.interface_total, dtype=np.float64)
    runner.T = 4
    runner.tracker.record(runner.cur_seqs_pad, tot, start_idx=0, sigma_obs=0.1, iqr_y=0.5, enable_layer2=False)
    runner.portfolio.sync_pareto_from_history(runner.seqs_hist_pad[:4], runner.objs_hist[:4, :2], step=0)
    # Mark slot 0's already-seen sequence as pending Layer-2 re-verification.
    verify_target = runner.cur_seqs_pad[0].copy()
    runner.tracker.pending_verify_seq = verify_target.copy()
    runner.layout = build_contact_graph_and_layout(
        None,
        L=runner.L,
        L_pad=runner.L_pad,
        free_mask=runner.free_mask_pad,
        d_max=runner._d_max,
        D_adj=runner._D_adj,
        C_max=runner._C_max,
    )
    runner.layout_j = (
        jnp.asarray(runner.layout.adj_idx, jnp.int32),
        jnp.asarray(runner.layout.adj_mask, jnp.bool_),
        jnp.asarray(runner.layout.color_sites, jnp.int32),
        jnp.asarray(runner.layout.color_mask, jnp.bool_),
    )
    runner.valid_mask_j = jnp.arange(runner.T_max) < 4
    from mufold.design.bo.optimizer import _StepSurrogate

    surr = _StepSurrogate(
        h_all=jnp.zeros((4, runner.L_pad, 20), jnp.float32),
        j_adj_all=jnp.zeros((4, runner.L_pad, runner._D_adj, 20, 20), jnp.float32),
        alpha_g_all=jnp.zeros((4, 1, runner.T_max), jnp.float32),
        inv_ell2_all=jnp.ones((1,), jnp.float32),
        rff_w_all=jnp.zeros((4, 1, runner.L_pad, 20, runner._n_rff), jnp.float32),
        rff_b_all=jnp.zeros((4, 1, runner._n_rff), jnp.float32),
        rff_c_all=jnp.zeros((4, 1, runner._n_rff), jnp.float32),
        pred_tot_raw_tr=tot,
        pred_std_raw_tr=np.full(4, 0.1),
        sigma_obs_tot=0.1,
        h_ch_mean=[np.zeros((runner.L_pad, 20), dtype=np.float32), np.zeros((runner.L_pad, 20), dtype=np.float32)],
    )
    proposed, slot_basins = runner._propose_batch(surr, runner._judge(), step=2)
    np.testing.assert_array_equal(proposed[2, : runner.L], verify_target[: runner.L])
    assert slot_basins[2] == 0
    others = {tuple(proposed[s, : runner.L]) for s in (0, 1, 3)}
    assert len(others) == 3
    assert tuple(verify_target[: runner.L]) not in others


def test_per_channel_scalar_pareto_and_knee_selector_scale_invariance():
    from mufold.design import IPSAE, BinderPTMLoss, IPTMLoss

    # 1) Pure-scalar Pareto (BinderPTMLoss + IPSAE): has_per_residue=False, still resolves to "pareto"
    #    and runs independent per-channel scalar GPs cleanly.
    pure_scalar_pareto = _TinyPaeAdapter(
        BinderPTMLoss() + IPSAE(),
        evaluation=EvaluationOptions(num_samples=1, batch_size=None),
    )
    res_sp = bayesian_optimize(
        pure_scalar_pareto,
        n_steps=4,
        batch_size=4,
        key=jax.random.key(41),
        use_gradients=True,
        config=_fast_config(verify_final=False),
    )
    assert res_sp.mode == "pareto"
    assert len(res_sp.pareto_front) >= 1
    assert np.isfinite(res_sp.best_loss)

    # 2) Mixed Pareto (per-residue PLDDTLoss + scalar IPTMLoss): independent channel residual GP.
    mixed = _TinyPaeAdapter(
        PLDDTLoss() + IPTMLoss(),
        evaluation=EvaluationOptions(num_samples=1, batch_size=None),
    )
    res_mix = bayesian_optimize(
        mixed,
        n_steps=4,
        batch_size=4,
        key=jax.random.key(43),
        use_gradients=False,
        config=_fast_config(verify_final=False),
    )
    assert res_mix.mode == "pareto"
    assert np.isfinite(res_mix.best_loss)

    # 3) Per-channel scalar Pareto + pareto_select="knee" is invariant to rescaling channel 1 by 100x. Re-verification
    #    and the tournament rank by the weighted total, which is not, so both are off.
    L, B = 8, 4
    basis = build_aa_basis(r_epistasis=3)
    rng = np.random.default_rng(71)
    t0 = rng.integers(0, 20, size=(L,), dtype=np.int32)
    t1 = (t0 + 5) % 20
    phi1 = basis.phi1.astype(np.float64)
    u0, u1 = phi1[t0], phi1[t1]
    x_init = jax.nn.one_hot(jnp.asarray(rng.integers(0, 20, size=(B, L)), dtype=jnp.int32), 20, dtype=jnp.float32)

    def make_scalar_pareto(c1_scale: float):
        def eval_fn(x: jax.Array, *, key: jax.Array) -> TelemetryBatch:
            del key
            u = np.einsum("bla,ar->blr", np.asarray(x, dtype=np.float64), phi1)
            f0 = 0.5 * np.mean(np.sum((u - u0[None]) ** 2, axis=-1), axis=-1)
            f1 = c1_scale * 0.5 * np.mean(np.sum((u - u1[None]) ** 2, axis=-1), axis=-1)
            return TelemetryBatch(total=f0 + f1, fold_total=f0, interface_total=f1)

        return eval_fn

    res_1x = bayesian_optimize(
        make_scalar_pareto(1.0),
        x=x_init,
        n_steps=6,
        key=jax.random.key(55),
        use_gradients=False,
        config=_fast_config(pareto_select="knee", verify_final=False),
    )
    res_100x = bayesian_optimize(
        make_scalar_pareto(100.0),
        x=x_init,
        n_steps=6,
        key=jax.random.key(55),
        use_gradients=False,
        config=_fast_config(pareto_select="knee", verify_final=False),
    )
    assert res_1x.mode == "pareto"
    assert res_100x.mode == "pareto"
    np.testing.assert_array_equal(res_1x.best_tokens, res_100x.best_tokens)


def test_builtin_output_loss_channel_coverage_pair_restraints_distogram_ce_and_scalar_grad():
    from mufold.design import (
        BigramExcess,
        DistogramCE,
        OutputLoss,
        PairContacts,
        PairDistanceRange,
        UnigramExcess,
    )
    from mufold.design._structure_core import _CompositeOutputLoss
    from mufold.design.bo.telemetry import _TelemetryOutputLoss
    from mufold.models.proton_potts.loss import AcidOnLoss

    # 1) Every concrete built-in OutputLoss subclass declares an explicit non-"scalar" channel.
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
        if issubclass(sub, _CompositeOutputLoss) or sub is _TelemetryOutputLoss:
            continue
        if sub.channel not in ("fold", "interface", "mpnn", "dynamic", "constraint"):
            builtin_missing.append(f"{mod}.{sub.__name__} (channel={sub.channel!r})")
    assert not builtin_missing, f"Built-in OutputLoss classes missing explicit channel: {builtin_missing}"
    assert AcidOnLoss.channel == "interface"

    # 2) PairContacts & PairDistanceRange split intra-binder -> fold, binder-target -> interface, and mixed -> both.
    # binder_rows = [2, 0], target_rows = [1, 3]
    x, keys = inputs(batch=2)
    intra_pc = _TinyBoundsAdapter(
        PairContacts(pairs=[[0, 2]], cutoff=10.0), evaluation=EvaluationOptions(num_samples=1, batch_size=None)
    )
    cross_pc = _TinyBoundsAdapter(
        PairContacts(pairs=[[0, 1]], cutoff=10.0), evaluation=EvaluationOptions(num_samples=1, batch_size=None)
    )
    mixed_pr = _TinyBoundsAdapter(
        PairDistanceRange(pairs=[[0, 2], [2, 3]], min_distance=0.0, max_distance=10.0),
        evaluation=EvaluationOptions(num_samples=1, batch_size=None),
    )

    t_intra = StructureTelemetryAdapter(intra_pc, with_grad=True)(x, key=keys)
    assert t_intra.fold_per_residue is not None
    assert t_intra.fold_total is not None
    assert t_intra.interface_total is not None
    np.testing.assert_allclose(t_intra.fold_total, t_intra.total, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(t_intra.interface_total, 0.0, atol=1e-6)
    np.testing.assert_allclose(t_intra.fold_per_residue.mean(-1), t_intra.fold_total, rtol=1e-5, atol=1e-5)

    t_cross = StructureTelemetryAdapter(cross_pc, with_grad=True)(x, key=keys)
    assert t_cross.interface_per_residue is not None
    assert t_cross.fold_total is not None
    assert t_cross.interface_total is not None
    np.testing.assert_allclose(t_cross.interface_total, t_cross.total, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(t_cross.fold_total, 0.0, atol=1e-6)
    np.testing.assert_allclose(t_cross.interface_per_residue.mean(-1), t_cross.interface_total, rtol=1e-5, atol=1e-5)

    t_mix = StructureTelemetryAdapter(mixed_pr, with_grad=True)(x, key=keys)
    assert t_mix.fold_per_residue is not None
    assert t_mix.interface_per_residue is not None
    assert t_mix.fold_total is not None
    assert t_mix.interface_total is not None
    np.testing.assert_allclose(t_mix.fold_total + t_mix.interface_total, t_mix.total, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(t_mix.fold_per_residue.mean(-1), t_mix.fold_total, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(t_mix.interface_per_residue.mean(-1), t_mix.interface_total, rtol=1e-5, atol=1e-5)

    res_mix_pr = bayesian_optimize(
        mixed_pr,
        n_steps=2,
        batch_size=4,
        key=jax.random.key(61),
        use_gradients=True,
        config=_fast_config(verify_final=False),
    )
    assert res_mix_pr.mode == "pareto"

    # 3) DistogramCE and paratope-scoped BinderTargetContact satisfy mean(per_residue) == loss.
    ce_target = jnp.full((2, 2, 4), 0.25, dtype=jnp.float32)
    ce_loss = TinyAdapter(DistogramCE(target=ce_target), evaluation=EvaluationOptions(num_samples=1, batch_size=None))
    t_ce = StructureTelemetryAdapter(ce_loss, with_grad=True)(x, key=keys)
    assert t_ce.fold_per_residue is not None
    np.testing.assert_allclose(t_ce.fold_per_residue.mean(-1), t_ce.total, rtol=1e-5, atol=1e-5)

    para_loss = TinyAdapter(
        BinderTargetContact(paratope_idx=(0,)), evaluation=EvaluationOptions(num_samples=1, batch_size=None)
    )
    t_para = StructureTelemetryAdapter(para_loss, with_grad=False)(x, key=keys)
    assert t_para.interface_per_residue is not None
    np.testing.assert_allclose(t_para.interface_per_residue.mean(-1), t_para.total, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(t_para.interface_per_residue[:, 1], 0.0, atol=1e-6)

    # 4) Gradients are nonzero for UnigramExcess, BigramExcess, DistogramCE, and custom scalar losses.
    class CustomScalarLoss(OutputLoss):
        def __call__(self, sequence, output, *, key):
            del output, key
            v = jnp.square(sequence[:, 0]).mean()
            return v, {"custom": v}

    for term in (UnigramExcess(), BigramExcess(), DistogramCE(target=ce_target), CustomScalarLoss()):
        ad = StructureTelemetryAdapter(
            TinyAdapter(term, evaluation=EvaluationOptions(num_samples=1, batch_size=None)), with_grad=True
        )
        tb = ad(x, key=keys)
        assert tb.grad is not None
        assert float(np.max(np.abs(tb.grad))) > 1e-6


def test_pooled_distogram_and_confidence_scored_telemetry():
    from mufold.design import ConfidenceScoredDesignLoss, PooledDistogramLoss, StructureDesignLoss
    from mufold.design.bo.telemetry import PooledTelemetryAdapter, adapt_objective, infer_design_length

    base = _TinyBoundsAdapter(
        PLDDTLoss() + BinderTargetContact(), evaluation=EvaluationOptions(num_samples=1, batch_size=None)
    )

    # 1) ConfidenceScoredDesignLoss inherits StructureDesignLoss.evaluate_one -> StructureTelemetryAdapter.
    assert ConfidenceScoredDesignLoss.evaluate_one is StructureDesignLoss.evaluate_one

    # 2) PooledDistogramLoss: distribution & loss modes + member_loss + exact aux + Pareto BO + channel grads.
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
        assert isinstance(ad, PooledTelemetryAdapter)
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

        res_p = bayesian_optimize(
            pooled,
            n_steps=3,
            batch_size=4,
            key=jax.random.key(67),
            use_gradients=True,
            config=_fast_config(verify_final=False),
        )
        assert res_p.mode == "pareto"
        assert len(res_p.pareto_front) >= 1
        assert np.isfinite(res_p.best_loss)


def test_woodbury_clustered_extreme_theta_finite():
    """Clustered trust-region data with extreme log-hyperparameters stays finite and keeps exact zero diagonal."""
    from mufold.design.bo.woodbury import SFP_THETA_INIT, woodbury_posterior_and_matheron

    basis = build_aa_basis(r_epistasis=3)
    rng = np.random.default_rng(101)
    L, T = 48, 64
    anc = rng.integers(0, 20, size=(L,), dtype=np.int32)
    seqs = np.tile(anc, (T, 1))
    for t in range(1, T):
        pos = rng.choice(L, size=3, replace=False)
        seqs[t, pos] = rng.integers(0, 20, size=3)
    free_mask = jnp.ones(L, jnp.bool_)
    valid_mask = jnp.ones(T, jnp.bool_)
    seqs_j = jnp.asarray(seqs, jnp.int32)
    phi1_j = jnp.asarray(basis.phi1, jnp.float32)
    phie_j = jnp.asarray(basis.phie, jnp.float32)
    dist_j = jnp.asarray(basis.dist_aa, jnp.float32)
    layout = build_contact_graph_and_layout(
        None, L=L, L_pad=L, free_mask=np.ones(L, bool), d_max=3, gamma_c_sq=0.0, D_adj=6, C_max=8
    )
    Phi = build_phi_base(
        seqs_j,
        phi1_j,
        phie_j,
        jnp.asarray(layout.neighbors, jnp.int32),
        jnp.asarray(layout.nb_weights, jnp.float32),
        free_mask,
        valid_mask,
    )
    mm = jnp.ones(T, jnp.float32)
    G0 = compute_g0_base(Phi, mm, valid_mask, free_mask)
    d2_g, _ = compute_d2_tables(seqs_j, phi1_j, dist_j, free_mask, valid_mask)
    assert float(jnp.max(jnp.abs(jnp.diag(d2_g)))) == 0.0
    R = jnp.asarray(rng.standard_normal((L, T)), jnp.float32)
    crn = jnp.eye(T, dtype=jnp.float32)
    for th in (
        SFP_THETA_INIT,
        jnp.array([2.0, 1.0, 1.0, 1.0, 0.0, -3.0, -6.0, -6.0], jnp.float32),
    ):
        v, g = sylvester_nll_and_grad(th, Phi, G0, R, d2_g, crn, mm, valid_mask, free_mask, basis.r1, 3, basis.re)
        assert bool(jnp.isfinite(v))
        assert bool(jnp.all(jnp.isfinite(g)))
        w_m, ag_m, w_s, ag_s = woodbury_posterior_and_matheron(
            th,
            Phi,
            G0,
            R,
            d2_g,
            crn,
            mm,
            valid_mask,
            free_mask,
            jnp.zeros((4, L, T), jnp.float32),
            jnp.zeros((4, L, Phi.shape[2]), jnp.float32),
            r1=basis.r1,
            d_max=3,
            re=basis.re,
        )
        assert all(bool(jnp.all(jnp.isfinite(arr))) for arr in (w_m, ag_m, w_s, ag_s))


def test_grad_field_uk_mode_aligns_secondary_basins():
    """Under uk_mode=True, secondary basin slots anchor on Basin 0's prior field matching the residualized GP."""
    basis = build_aa_basis(r_epistasis=3)
    rng = np.random.default_rng(77)
    L, T = 10, 12
    anc0 = np.zeros(L, dtype=np.int32)
    anc1 = np.full(L, 10, dtype=np.int32)
    seqs = np.tile(anc0, (T, 1))
    for t in range(1, T):
        seqs[t, t % L] = (t % 19) + 1
    # Linear field matching Basin 0 with positive gradient calibration.
    w_true = rng.standard_normal((L, 20))
    y = np.sum(w_true[np.arange(L)[None], seqs], axis=1)
    grads = np.broadcast_to(w_true[None], (T, L, 20)).astype(np.float32).copy()
    # Corrupt Basin 1 far away by placing an opposite-sign outlier near anc1.
    seqs_b = np.vstack([seqs, anc1[None]])
    y_b = np.append(y, float(np.sum(w_true[np.arange(L), anc1])) + 50.0)
    grads_b = np.concatenate([grads, (-w_true[None]).astype(np.float32)], axis=0)
    res_uk = fit_and_sample_grad_field(
        seqs_hist=seqs_b,
        grads_hist=grads_b,
        y_struct_hist=y_b,
        basin_anchors=[anc0, anc1],
        slot_to_basin=[0, 1, 0, 1],
        basis=basis,
        free_mask_L=np.ones(L, dtype=bool),
        L_pad=L,
        loss_is_mean=False,
        rng=np.random.default_rng(0),
        ts_scale=0.0,
        uk_mode=True,
    )
    assert res_uk.primary_fit.beta > 0.1
    # Every slot (including secondary basin slots 1 and 3) aligns with Basin 0's prior field (up to scalar beta TS).
    h0 = res_uk.H_grad_slots[0]
    n0 = float(np.linalg.norm(h0))
    assert n0 > 1e-3
    for b in range(4):
        hb = res_uk.H_grad_slots[b]
        nb = float(np.linalg.norm(hb))
        assert nb > 0.5 * n0
        np.testing.assert_allclose(hb / nb, h0 / n0, rtol=1e-5, atol=1e-5)


def test_portfolio_extreme_geometry_allows_mutations():
    """Trust-region radii and separation distance stay viable at tiny (n_free, A)."""
    # Binary alphabet (A=2, n_free=2): dist_aa off-diagonal is 2.0.
    lm = np.ones(20, dtype=bool)
    lm[:2] = False
    basis2 = build_aa_basis(letter_mask=lm, r_epistasis=1)
    p2 = Portfolio(L=2, L_pad=2, free_mask=np.ones(2, dtype=bool), dist_aa=basis2.dist_aa)
    nz2 = basis2.dist_aa[basis2.dist_aa > 1e-6]
    assert p2.rho_min >= 1.05 * float(np.min(nz2))
    assert p2.rho_max >= p2.rho_init >= p2.rho_min

    # Small sequence (n_free=4, A=20): 1 typical mutation does not exceed sep_dist or rho_min.
    basis20 = build_aa_basis(r_epistasis=3)
    p4 = Portfolio(L=4, L_pad=4, free_mask=np.ones(4, dtype=bool), dist_aa=basis20.dist_aa)
    d_med = float(np.median(basis20.dist_aa[basis20.dist_aa > 1e-6]))
    assert p4.rho_min >= d_med - 1e-6
    assert p4.sep_dist > d_med / 4.0


def test_gibbs_large_l_coloring_and_mpnn_epistemic_shrinkage():
    """Chromatic coloring scales to L=256 without bucket starvation, and MPNN epistemic std shrinks with T."""
    layout = build_contact_graph_and_layout(
        None, L=256, L_pad=256, free_mask=np.ones(256, dtype=bool), d_max=6, D_adj=12, C_max=16
    )
    assert int(np.sum(layout.color_mask)) == 256
    # Verify no two adjacent sites share a color when C_max > D_adj.
    site_color: dict[int, int] = {}
    for c in range(layout.color_sites.shape[0]):
        for m in range(layout.color_sites.shape[1]):
            if layout.color_mask[c, m]:
                site_color[int(layout.color_sites[c, m])] = c
    for i, ci in site_color.items():
        for k in range(layout.adj_idx.shape[1]):
            if layout.adj_mask[i, k]:
                assert site_color[int(layout.adj_idx[i, k])] != ci

    # Epistemic std of MPNN field shrinks as ~1/sqrt(T) under equal-weight noisy samples.
    basis = build_aa_basis(r_epistasis=3)
    L = 8
    stds = []
    for T in (6, 48):
        rng = np.random.default_rng(19)
        seqs = rng.integers(0, 20, size=(T, L), dtype=np.int32)
        targets = np.clip(0.5 + 0.15 * rng.standard_normal((T, L, 20)), 0.0, 1.0).astype(np.float32)
        y_tot = np.zeros(T, dtype=np.float64)
        res = fit_and_sample_mpnn_field(
            seqs_hist=seqs,
            mpnn_targets_hist=targets,
            y_tot_hist=y_tot,
            basin_anchors=[seqs[0]],
            slot_to_basin=[0, 0],
            w_if=1.0,
            basis=basis,
            free_mask_L=np.ones(L, dtype=bool),
            L_pad=L,
            rng=rng,
            ell_b=10.0,
        )
        stds.append(float(np.mean(res.pred_std_train)))
    assert stds[1] < 0.6 * stds[0]


def test_b1_sequential_bo_and_log_hvi_nd_bound():
    """B=1 sequential BO gets Thompson diversity via B_gen, and M>=3 miss fallback stays strictly < log(1/Z)."""
    from mufold.design.bo.acquisition import _log_hvi_nd

    rng = np.random.default_rng(5)
    L = 8
    w = rng.standard_normal((L, 20))
    res = bayesian_optimize(
        lambda x, key: (jnp.mean(jnp.sum(x * jnp.asarray(w, jnp.float32)[None], axis=-1), axis=-1), None),
        length=L,
        batch_size=1,
        n_steps=6,
        key=jax.random.key(9),
        use_gradients=False,
        config=_fast_config(verify_final=False),
    )
    assert res.n_evals == 7
    assert res.best_loss <= float(res.history_best[0])

    # M=3 candidate missing every probe (even with large margin > 1) must score strictly below log(1 / n_probes).
    n_probes = 16
    cands = np.full((2, 1, 3), -2.0)  # margin = 1 - (-2) = 3.0 > 1
    front = np.full((2, 1, 3), np.inf)
    covered = np.zeros((2, 1, n_probes), dtype=bool)
    open_p = np.ones((2, n_probes), dtype=bool)
    vals = _log_hvi_nd(cands, front, covered, open_p)
    assert np.all(vals < -np.log(float(n_probes)))


def test_entropy_targeted_mirror_descent_alphabet_invariant():
    """Entropy-targeted mirror descent anneals H(P)/log(A) cleanly to ~0 for both A=2 and A=20."""
    from mufold.design.bo.grad import SoftSimplexContinuation

    for n_allow in (2, 20):
        rng = np.random.default_rng(13 + n_allow)
        lm = np.ones(20, dtype=bool)
        lm[:n_allow] = False
        basis = build_aa_basis(letter_mask=lm, r_epistasis=min(3, max(n_allow - 1, 1)))
        L, B = 10, 4
        init_seqs = rng.integers(0, n_allow, size=(B, L), dtype=np.int32)
        w = rng.standard_normal((L, 20))
        cont = SoftSimplexContinuation(
            init_seqs, None, np.ones(L, dtype=bool), basis, n_soft_slots=B - 1, n_soft_steps=12, rng=rng
        )
        assert float(np.min(cont.track_entropies())) > 0.5
        for t in range(12):
            ev, _ = cont.build_batch(t, template_pad=init_seqs[0], has_seen_fn=lambda _: False, rng=rng)
            ys = np.sum(ev[: cont.K] * w[None], axis=(1, 2))
            gs = np.broadcast_to(w[None], (cont.K, L, 20))
            keep = cont.update(t, ys, gs, y_disc=float(np.sum(ev[cont.K] * w)))
            # Every track's entropy strictly obeys its monotone target ceiling after the mirror step.
            ents = cont.track_entropies()
            for k in range(cont.K):
                h_tgt = float(cont.init_entropy[k]) * max(0.0, 1.0 - (t + 1) / float(cont._track_horizon(k)))
                assert ents[k] <= h_tgt + 1e-2
            if not keep:
                break
        assert float(np.min(cont.track_entropies())) <= 0.25
        # Discrete handoff achieves the exact global optimum on linear objective w.
        best_opt = float(np.sum(np.min(w[:, :n_allow], axis=-1)))
        hb = cont.build_handoff_batch(init_seqs[0], has_seen_fn=lambda _: False, rng=rng)
        hb_best = min(float(np.sum(w[np.arange(L), row])) for row in hb)
        assert min(cont.best_disc_overall, hb_best) <= best_opt + 1e-6
