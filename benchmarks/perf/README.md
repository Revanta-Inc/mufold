# Performance Benchmark

Measures warm inference, binder-design gradient, and steering-step latency on NVIDIA CUDA (`--profile gpu`) and Apple Silicon (`--profile apple`, `--profile auto` detects hardware).
Frozen MSAs are pinned in [`manifest.json`](manifest.json) under `v1/perf/` (`~/.cache/mufold/perf/v1/msas/`).

## Targets

- **Inference & steering**: `ubq76` (76 tok), `tryp227` (227 tok, +`ZN`), `hb746` (746 tok, α2β2 + 4 `HEM`; GPU default).
- **Design gradients**: `ubq76_b12` (88 tok; Apple default), `tryp227_b12` (238 tok; GPU default) across `design_trunk`, `design_confidence`, `design_diffusion`, and `steering_step`.

## Current Results

### NVIDIA RTX PRO 6000 Blackwell (`cuda_rt`, `bf16`, `highpairformer`) vs `colabfold-cuda`

Archived in [`mufold_cuda_rt_rtx6000.json`](mufold_cuda_rt_rtx6000.json) and [`mufold_vs_colabfold_rtx6000.md`](mufold_vs_colabfold_rtx6000.md) against [`colabfold_cuda_rtx6000.json`](colabfold_cuda_rtx6000.json).

| Model | Cases | `ubq76` (s) | `tryp227` (s) | `hb746` (s) | Geomean vs `colabfold-cuda` | Min / Max |
|---|---:|---:|---:|---:|---:|---:|
| `boltz2` (`3r_200s_5n`, msa) | 3 | 0.645 | 1.389 | 7.358 | 0.83x | 0.81x / 0.85x |
| `opendde2` (`9r_200s_5n`, msa) | 3 | 1.284 | 4.694 | 26.550 | 0.87x | 0.61x / **1.26x** |
| `esmfold2` (`20r_200s_1n/5n`, msa) | 6 | 1.128 / 1.165 | 1.931 / 2.103 | 11.250 / 11.539 | 0.73x | 0.39x / 0.97x |
| `esmfold2:fast` (`3r_200s_1n/5n`, seq) | 6 | 0.856 / 0.890 | 0.999 / 1.167 | 3.072 / 3.353 | 0.49x | 0.22x / 0.86x |
| **Overall** | **18** | — | — | — | **0.68x** | **0.22x / 1.26x** |

### Apple M1 Max (64 GiB, `highpairformer[mlx]`, `bf16`, `--profile apple`)

Warm compiled `value_and_grad` step latency (`ubq76_b12` = 88 tok; `ubq76` = 76 tok):

| Model | `design_trunk` | `design_confidence` | `design_diffusion` | `steering_step` | Peak Mem |
|---|---:|---:|---:|---:|---:|
| `promera` | 0.934s | 1.010s | 1.227s | 1.474s | 2.1–3.1 GiB |
| `boltz2` | 1.173s | 1.383s | 1.541s | 5.272s | 3.0–5.7 GiB |
| `esmfold2:fast` | 1.618s | 1.702s | 1.805s | 0.863s | 14.1–14.9 GiB |
| `opendde2` | 6.931s | 8.183s | 10.403s | 9.374s | 5.1–7.6 GiB |

## Usage

```sh
# 1. GPU inference suite vs colabfold-cuda
uv run python -m benchmarks.perf.run --suite inference --profile gpu --models boltz2,opendde2,esmfold2,esmfold2:fast --precision bf16 --kernel highpairformer --warmup 1 --runs 3 --resume --out /tmp/mufold_perf.json --baseline benchmarks/perf/colabfold_cuda_rtx6000.json

# 2. Apple Silicon inference + gradients
uv run python -m benchmarks.perf.run --suite all --profile apple --models boltz2,esmfold2:fast --precision bf16 --kernel highpairformer --local-only --out /tmp/mufold_perf_apple.json

# 3. Standalone design & steering gradients
uv run python -m benchmarks.perf.gradients --profile auto --models boltz2,opendde2,esmfold2:fast,esmfold2,promera,bioemu2 --cases all --precision bf16 --kernel highpairformer --resume --out /tmp/mufold_grad_perf.json

# 4. Compare two perf JSONs (exits 1 if any case slows down > 5%)
uv run python -m benchmarks.perf.report --candidate /tmp/mufold_perf_new.json --baseline /tmp/mufold_perf_prev.json --max-regression-pct 5.0 --out /tmp/mufold_perf_diff.md

# 5. Unit tests
uv run pytest benchmarks/perf/tests -q
```
