# Structural Accuracy Benchmark

Evaluates `mufold` folding accuracy across **24 PDB biological assemblies** (14 Anchor, 10 Challenging; monomers, multimers, antibody–antigen, protein–ligand, and protein–nucleic complexes).
Frozen truth `.bcif` structures and `.a3m` MSAs are pinned in [`manifest.json`](manifest.json) and fetched from `v1/accuracy/` into `~/.cache/mufold/accuracy/v1/`.

## Current Results

RTX PRO 6000 Blackwell, 24 targets × 5 seeds × 5 samples (`bf16` with `kernel="highpairformer"`, `fp32` with `kernel="auto"`, `cuda_rt`). `bioemu2` runs the 16 protein-only targets; `protenix2` has no public upstream weights. Tier scores are all-sample means; `Lig <2 Å` is top-1 across the 6 ligand targets.

| Model | Prec | Anchor lDDT (`mu` / `up`) | Anchor TM (`mu` / `up`) | Anchor DockQ (`mu` / `up`) | Challenging TM (`mu` / `up`) | Lig <2 Å | `mu` vs `up` | `bf16` vs `fp32` |
|---|---|---:|---:|---:|---:|---:|---|---|
| `boltz2` | `fp32` | 0.968 / 0.968 | 0.969 / 0.968 | 0.815 / 0.808 | 0.816 / 0.816 | 5/6 | **PASS (14/14)** | — |
| `boltz2` | `bf16` | 0.967 / 0.968 | 0.967 / 0.968 | 0.807 / 0.808 | 0.820 / 0.817 | 5/6 | **PASS (14/14)** | **PASS (14/14)** |
| `esmfold2:fast` | `fp32` | 0.965 / 0.965 | 0.961 / 0.960 | 0.797 / 0.798 | 0.722 / 0.728 | 6/6 | **PASS (14/14)** | — |
| `esmfold2:fast` | `bf16` | 0.965 / 0.965 | 0.963 / 0.960 | 0.805 / 0.798 | 0.720 / 0.723 | 6/6 | **PASS (14/14)** | **PASS (14/14)** |
| `esmfold2` | `fp32` | 0.957 / 0.958 | 0.958 / 0.955 | 0.762 / 0.743 | 0.789 / 0.785 | 6/6 | **FAIL (13/14)** (An. `1vfb` +0.055) | — |
| `esmfold2` | `bf16` | 0.963 / 0.957 | 0.962 / 0.955 | 0.794 / 0.744 | 0.785 / 0.788 | 6/6 | **FAIL (13/14)** (An. `4hhb` +0.207, `1dqj` +0.051) | **FAIL (13/14)** (An. `4hhb` +0.220, `1vfb` −0.053) |
| `opendde2` | `fp32` | 0.966 / 0.965 | 0.966 / 0.964 | 0.871 / 0.866 | 0.867 / 0.868 | 6/6 | **PASS (14/14)** | — |
| `opendde2` | `bf16` | 0.965 / 0.965 | 0.965 / 0.965 | 0.872 / 0.864 | 0.867 / 0.873 | 6/6 | **PASS (14/14)** | **PASS (14/14)** |
| `protenix2` | `fp32` | 0.963 / — | 0.946 / — | 0.794 / — | 0.825 / — | 6/6 | — | — |
| `protenix2` | `bf16` | 0.963 / — | 0.946 / — | 0.792 / — | 0.825 / — | 6/6 | — | **PASS (14/14)** |
| `mol1` | `fp32` | 0.972 / 0.972 | 0.977 / 0.982 | 0.883 / 0.905 | 0.818 / 0.821 | 6/6 | **PASS (14/14)** | — |
| `mol1` | `bf16` | 0.972 / 0.972 | 0.973 / 0.981 | 0.865 / 0.903 | 0.815 / 0.823 | 6/6 | **FAIL (12/14)** (An. DockQ −0.038, `1vfb`) | **FAIL (13/14)** (An. `1vfb` −0.060) |
| `promera` | `fp32` | 0.961 / 0.958 | 0.956 / 0.950 | 0.714 / 0.684 | 0.818 / 0.815 | 6/6 | **FAIL (13/14)** (An. `1dqj` +0.126) | — |
| `promera` | `bf16` | 0.962 / 0.953 | 0.955 / 0.948 | 0.719 / 0.673 | 0.820 / 0.811 | 6/6 | **FAIL (12/14)** (An. pTM −0.022; `1dqj` +0.179) | **PASS (14/14)** |
| `bioemu2` | `fp32` | 0.871 / 0.871 | 0.875 / 0.875 | 0.549 / 0.542 | 0.758 / 0.759 | — | **PASS (10/10)** | — |
| `bioemu2` | `bf16` | 0.865 / 0.871 | 0.873 / 0.875 | 0.549 / 0.542 | 0.758 / 0.759 | — | **PASS (10/10)** | **PASS (10/10)** |

## Plots

Vega-Lite specs (`.vl.json`) and rendered `.svg` charts live in [`plots/`](plots/):

![mufold vs Upstream TM-Score Parity](plots/01_parity_scatter.svg)

![bf16 vs fp32 Stability and Steric Clashes](plots/04_bf16_vs_fp32_clashes.svg)

![Per-Target TM-Score Deltas](plots/02_delta_heatmap.svg)

![Per-Sample TM-Score Distributions](plots/03_sample_distributions.svg)

## TESK2 WT Equilibrium Ensemble (`n=200`)

BioEmu2 equilibrium sampling (`seed=20261210`, `batch_size=16`, `sampling_steps=200`) on human TESK2 WT (`Q96S53`, 372 aa), scored against AFDB (`closed` = plug RMSD `< 4.0 Å`).

| Trunk / Sampler | Closed (<4.0 Å) | 95% CI | Mean Plug RMSD | Median Plug RMSD | Core RMSD | Max Clashes | Wall (s) | Paired vs `fp32/fp32` |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `fp32` / `fp32` (`auto`) | 98.00% | `[96.0%, 99.5%]` | 2.253 Å | 2.063 Å | 1.308 Å | 3 | 417.1 | Baseline |
| `fp32` / `bf16` (`highpairformer`) | 97.50% | `[95.0%, 99.5%]` | 2.299 Å | 2.152 Å | 1.338 Å | 0 | 147.3 | **PASS (5/5)** (med `\|Δ\|=0.076 Å`) |
| `bf16` / `bf16` (`highpairformer`) | 100.00% | `[100.0%, 100.0%]` | 2.248 Å | 2.209 Å | 1.364 Å | 0 | 138.9 | **FAIL (4/5)** (med `\|Δ\|=0.261 Å` > `0.25 Å`) |

## Pass/Fail Thresholds

`report.py` runs 7 checks per tier (`14` total; `10` on `bioemu2`) on matched `(target, seed)` pairs and exits `1` on any failure.

| Check | Anchor | Challenging |
|---|---|---|
| `Finite coords & clashes` | `0` errors, finite, clashes `< 50` | `0` errors, finite, clashes `< 50` |
| `All-sample lDDT-CA` | `Δ >= -0.010` | `Δ >= -0.025` |
| `All-sample TM-score` | `Δ >= -0.015` | `Δ >= -0.030` |
| `All-sample DockQ` | `Δ >= -0.025` | `Δ >= -0.050` |
| `Ligand < 2.0 Å` (top-1) | `0` regressions | `<= 1` regression |
| `Confidence` (top-1 `pTM`) | `ΔpTM >= -0.015` | `Δ(pTM − TM) <= +0.050` |
| `Per-target \|d\|` (`lddt`, `tm`, `dockq`) | `0` targets `> (0.05, 0.05, 0.10)` | `<= 1` target `> (0.05, 0.05, 0.10)` |

Ensemble checks (`ensemble.py report`): finite & clashes `< 50`, core RMSD `<= 2.5 Å`, plus `|Δ closed| <= 5 pp`, crossings `<= 5%`, and median paired `|Δ plug| <= 0.25 Å` (paired) or `|Δ closed| <= 10 pp` and `|Δ mean plug| <= 1.0 Å` (unpaired).

## Usage

```sh
# 1. Run mufold on smoke (5 targets) or full (24 targets)
uv run python -m benchmarks.accuracy.run --suite full --models boltz2 --precision bf16 --kernel highpairformer --seeds 42,43,44,45,46 --resume --out /tmp/acc_bf16.jsonl

# 2. Compare candidate vs baseline JSONL
uv run python -m benchmarks.accuracy.report --baseline /tmp/acc_fp32.jsonl --candidate /tmp/acc_bf16.jsonl --out /tmp/accuracy_report.md

# 3. Run and compare TESK2 WT n=200 equilibrium ensemble
uv run python -m benchmarks.accuracy.ensemble run --precision fp32 --sampler-precision bf16 --kernel highpairformer --out /tmp/tesk2_bf16.json
uv run python -m benchmarks.accuracy.ensemble report --baseline /tmp/tesk2_fp32.json --candidate /tmp/tesk2_bf16.json

# 4. Export frozen inputs, run an upstream PyTorch model, and score
uv run python -m benchmarks.accuracy.export_inputs --suite full --out-dir /tmp/up_in
/path/to/venv/bin/python -m benchmarks.accuracy.upstream.run_upstream --model boltz2 --precision bf16 --inputs-dir /tmp/up_in --out-dir /tmp/up_preds
uv run python -m benchmarks.accuracy.score --preds-dir /tmp/up_preds --model boltz2 --precision bf16 --out /tmp/upstream_boltz2_bf16.jsonl
```
