# Agent Guidelines & Gotchas

## Testing & Runtime Environment
- **Avoid OpenBLAS multi-thread futex thrashing:** Always run CPU pytest and BO benchmarks with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` (and `JAX_PLATFORMS=cpu` for unit tests). Without this, NumPy `eigh` + SciPy `L-BFGS-B` on high-core hosts can stall 20×+ slower.
- **Parallelize BO test files:** Run `test_design_bo.py`, `test_design_bo_constraints.py`, and `test_design_constraints.py` as separate parallel pytest processes (~50–120s total vs ~3.5m sequential).
- **GPU execution & CUDA `ptxas`:** Use `XLA_PYTHON_CLIENT_PREALLOCATE=false` on GPU, and ensure the matching `nvidia/cu*/bin` directory (from the active venv's `site-packages`) precedes system `ptxas` on `PATH` when JAX/cuEquivariance targets newer CUDA toolkits.

## Numerical & XLA Invariants (`mufold.design.bo`)
- **CUDA TF32 breaks Woodbury-Schur Cholesky:** Default TF32 matmuls on GPU cause catastrophic cancellation in `P_sum = diag(sum inv_d) - V_flat.T @ V_flat`, producing negative eigenvalues and `NaN` NLL/gradients on clustered trust-region data. Always keep `precision=jax.lax.Precision.HIGHEST` on matmuls/einsums in `woodbury.py` and `scalar_gp.py:_scalar_k1`, exact zero diagonals in `compute_d2_tables`, and padding-invariant (`site_mask` / `valid_mask` masked) diagonal-relative jitter on `A_all` and `M`.
- **Float32 `L-BFGS-B` line-search stability:** Keep bounded `maxfun = maxiter + 6`, `maxls = 6`, `ftol = 1e-4`, `gtol = 1e-3`, and a large finite sentinel (`_BAD = 1e30`) for non-finite NLL/grad evaluations in `scalar_gp.py:fit_lml_lbfgs` so float32 gradient noise never causes line-search thrashing.
- **Keep XLA static shapes invariant across steps:**
  - Pad global GP terms (`G`) in `_pack_global_terms(..., min_terms=G_cap)` to a fixed mode-dependent count and keep all constraint GPs in the trailing slice (zeroing weight for constant constraints) so `solve_potts_batch` never recompiles mid-run.
  - Always call `_run_potts(..., all_restarts=True)` (including final tournament polish) so `solve_potts_batch` compiles once.
  - Keep `GraphLayout` chromatic bucket size `M_c` a pure static function of `(L_pad, C_max)` with slack (`ceil(1.5 * L_pad / C_max)`) so graph rebuilds never recompile and large `L` avoids same-color conflicts.
- **Universal Kriging multi-basin alignment:** When `use_uk` is active, training targets are globally residualized against Basin 0's linear gradient field `p0`; pass `uk_mode=True` to `fit_and_sample_grad_field` so secondary-basin Potts slots add back `p0` rather than a mismatched secondary-basin gradient.
- **Pre-center per-residue channels before `asinh_warp`:** Subtract per-site raw means before warping and mask Sylvester LML/Woodbury to varying sites; otherwise static site-to-site offsets or fixed sites (`n_free << L`) crush within-site signal below the `s_loc` floor.
- **Epistemic variance in `FieldPosterior` (grad / MPNN):** Use `alpha` (not `sqrt(alpha)`) when weighting `(obs - mean)` so weighted-mean uncertainty scales as `Var / t_eff` and shrinks with `T`.
- **Scale-free geometry & temperatures:**
  - Express trust-region radii (`rho_min`, `rho_init`, `rho_max`) and `sep_dist` in units of the positive pairwise step scale (`d_min_pos`, `d_step = median(dist_aa[dist_aa > 0])`) with `rho_min >= 1.05 * d_min_pos` so tiny `(n_free, A)` never freezes Potts-Gibbs.
  - Use RMS (not median) over free sites for Gibbs `Delta_E` and exact data-derived `hi_init` for Lagrangian bisection so localized objectives (`< 50%` active sites) do not collapse temperature to zero.
  - Keep `SoftSimplexContinuation` stall aborts gated on `min(soft_stall)` across all tracks (not `median` or a narrow `lead_idx` slice) so noisy steps on one track do not prematurely abort other descending tracks.

## Test Contracts to Preserve
- `test_design_bo.py` and `test_design_bo_constraints.py` monkeypatch module constants on `mufold.design.bo.optimizer` (`_D_MAX`, `_N_RFF`, `_N_RESTARTS`, `_N_GIBBS_SWEEPS`, `_N_MC_SAMPLES`, `_N_SCOUTS`, `_N_HV_PROBES`, `_LML_STEPS`, `_LML_INIT_STEPS`, `_USE_MPNN_FIELD`, `_ENABLE_LAYER2_VERIFY`) for fast test execution, and directly test `hypervolume_improvement`, `Portfolio.roles`, and `IncumbentTracker(L=..., L_pad=...)`.
- When validating optimizer changes on expensive structure-prediction benchmarks (e.g. Boltz2), always evaluate on **fresh unseen seeds** and avoid tuning parameters to a single target, length, batch size, or step budget.
