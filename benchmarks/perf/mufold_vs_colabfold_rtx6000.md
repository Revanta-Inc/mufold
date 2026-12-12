# MuFold Performance Report

- **Candidate**: device=`CUDA sm_120 (188 SMs, 95 GiB)`, backend=`cpu`, hpf=`cuda_rt`, profile=`gpu`, precision=`bf16`, kernel=`highpairformer`, git=`unknown`
- **Baseline**: `colabfold_cuda_rtx6000.json` (detected: `colabfold-cuda`, precision arm=`default`; matched 18/18 cases)

## Headline Comparison

| Model | Target | Config | mufold med (s) | Baseline med (s) | Speedup (base/cand) | LM / Trunk / Diff / Conf | pTM | pLDDT |
|---|---|---|---:|---:|---:|---|---:|---:|
| `boltz2` | `ubq76` | `matched_3r_200s_5n` (msa) | 0.645 | 0.522 | 0.81x | - / 0.138 / 0.469 / 0.033 | 0.9189 | 94.24 |
| `boltz2` | `tryp227` | `matched_3r_200s_5n` (msa) | 1.389 | 1.158 | 0.83x | - / 0.438 / 0.900 / 0.045 | 0.9728 | 96.97 |
| `boltz2` | `hb746` | `matched_3r_200s_5n` (msa) | 7.358 | 6.251 | 0.85x | - / 4.351 / 2.615 / 0.351 | 0.8879 | 94.66 |
| `opendde2` | `ubq76` | `matched_9r_200s_5n` (msa) | 1.284 | 0.790 | 0.61x | - / 0.452 / 0.767 / 0.029 | 0.9350 | 93.19 |
| `opendde2` | `tryp227` | `matched_9r_200s_5n` (msa) | 4.694 | 3.947 | 0.84x | - / 2.159 / 2.317 / 0.098 | 0.9590 | 92.69 |
| `opendde2` | `hb746` | `matched_9r_200s_5n` (msa) | 26.550 | 33.574 | 1.26x | - / 18.839 / 6.453 / 0.827 | 0.8885 | 90.73 |
| `esmfold2` | `ubq76` | `matched_20r_200s_1n` (msa) | 1.128 | 0.444 | 0.39x | 0.517 / 0.317 / 0.274 / 0.010 | 0.9015 | 90.43 |
| `esmfold2` | `tryp227` | `matched_20r_200s_1n` (msa) | 1.931 | 1.216 | 0.63x | 0.537 / 1.034 / 0.329 / 0.014 | 0.9391 | 90.35 |
| `esmfold2` | `hb746` | `matched_20r_200s_1n` (msa) | 11.250 | 9.750 | 0.87x | 0.594 / 9.133 / 1.374 / 0.097 | 0.8809 | 91.11 |
| `esmfold2` | `ubq76` | `matched_20r_200s_5n` (msa) | 1.165 | 0.951 (est 5n) | 0.82x | 0.516 / 0.317 / 0.303 / 0.019 | 0.9024 | 90.53 |
| `esmfold2` | `tryp227` | `matched_20r_200s_5n` (msa) | 2.103 | 1.918 (est 5n) | 0.91x | 0.537 / 1.038 / 0.471 / 0.035 | 0.9405 | 90.52 |
| `esmfold2` | `hb746` | `matched_20r_200s_5n` (msa) | 11.539 | 11.220 (est 5n) | 0.97x | 0.593 / 9.169 / 1.418 / 0.249 | 0.8820 | 91.11 |
| `esmfold2:fast` | `ubq76` | `default_3r_200s_1n` (seq) | 0.856 | 0.189 | 0.22x | 0.519 / 0.048 / 0.273 / 0.009 | 0.8961 | 89.46 |
| `esmfold2:fast` | `tryp227` | `default_3r_200s_1n` (seq) | 0.999 | 0.300 | 0.30x | 0.536 / 0.109 / 0.327 / 0.013 | 0.9445 | 91.24 |
| `esmfold2:fast` | `hb746` | `default_3r_200s_1n` (seq) | 3.072 | 1.249 | 0.41x | 0.596 / 0.975 / 1.363 / 0.095 | 0.9066 | 90.31 |
| `esmfold2:fast` | `ubq76` | `default_3r_200s_5n` (seq) | 0.890 | 0.697 (est 5n) | 0.78x | 0.517 / 0.047 / 0.301 / 0.018 | 0.8971 | 89.55 |
| `esmfold2:fast` | `tryp227` | `default_3r_200s_5n` (seq) | 1.167 | 1.000 (est 5n) | 0.86x | 0.538 / 0.107 / 0.469 / 0.034 | 0.9483 | 91.36 |
| `esmfold2:fast` | `hb746` | `default_3r_200s_5n` (seq) | 3.353 | 2.728 (est 5n) | 0.81x | 0.596 / 0.975 / 1.430 / 0.247 | 0.9062 | 90.33 |

## Speedup Summary (Geometric Mean)

| Model | Matched | Geomean Speedup | Min Speedup | Max Speedup |
|---|---:|---:|---:|---:|
| `boltz2` | 3 | 0.83x | 0.81x | 0.85x |
| `opendde2` | 3 | 0.87x | 0.61x | 1.26x |
| `esmfold2` | 6 | 0.73x | 0.39x | 0.97x |
| `esmfold2:fast` | 6 | 0.49x | 0.22x | 0.86x |
| **Overall** | **18** | **0.68x** | **0.22x** | **1.26x** |
