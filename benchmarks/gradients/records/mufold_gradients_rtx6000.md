# Gradient Verification Report (`mufold_gradients_rtx6000`)

- **Overall gate status**: **FAIL**
- **Records**: 24 `(model, tier)` results across 8 model(s)
- **Target**: `1brs` (binder_length=12, seed=42)
- **Runtime**: device=`NVIDIA RTX PRO 6000 Blackwell Server Edition`, jax=`gpu`, hpf=`cuda`, git=`unknown`

## Model x Tier Summary

| Model | Tier 1 (FD) | Tier 2 (Parity) | Tier 3 (Descent) | Overall |
|---|---|---|---|---|
| `boltz2` | **FAIL** | PASS | PASS | **FAIL** |
| `opendde2` | **FAIL** | **FAIL** | PASS | **FAIL** |
| `mol1` | **FAIL** | **FAIL** | PASS | **FAIL** |
| `promera` | **FAIL** | **FAIL** | PASS | **FAIL** |
| `bioemu2` | **FAIL** | **FAIL** | PASS | **FAIL** |
| `esmfold2:fast` | PASS | **FAIL** | PASS | **FAIL** |
| `esmfold2` | **FAIL** | PASS | PASS | **FAIL** |
| `protenix2` | **FAIL** | **FAIL** | PASS | **FAIL** |

## Tier 1: Directional Finite-Difference Ground Truth (`fp32 / xla / highest`)

| Model | Path | Max Rel Err | Dir Cos | `grad(jit)` Cos | Wall (s) | Status |
|---|---|---:|---:|---:|---:|---|
| `boltz2` | trunk | 0.0015 | 1.00000 | 1.00000 | 92.5 | PASS |
| `boltz2` | confidence | 6.03e-04 | 1.00000 | 1.00000 | 47.3 | PASS |
| `boltz2` | diffusion | 0.2657 | 0.99757 | 1.00000 | 83.5 | **FAIL** |
| `opendde2` | trunk | 0.0040 | 1.00000 | 1.00000 | 206.8 | PASS |
| `opendde2` | confidence | 0.0398 | 1.00000 | 1.00000 | 133.3 | PASS |
| `opendde2` | diffusion | 0.0800 | 0.99758 | 1.00000 | 173.2 | **FAIL** |
| `mol1` | trunk | 0.0020 | 1.00000 | 1.00000 | 194.1 | PASS |
| `mol1` | confidence | 0.0130 | 0.99997 | 1.00000 | 148.2 | PASS |
| `mol1` | diffusion | 1.0000 | 0.00000 | 1.00000 | 92.0 | **FAIL** |
| `promera` | trunk | 4.57e-04 | 1.00000 | 1.00000 | 34.0 | PASS |
| `promera` | confidence | 7.57e-04 | 1.00000 | 1.00000 | 41.6 | PASS |
| `promera` | diffusion | 0.0545 | 0.99995 | 1.00000 | 64.8 | **FAIL** |
| `bioemu2` | trunk | 0.0012 | 1.00000 | 1.00000 | 66.2 | PASS |
| `bioemu2` | confidence | - | - | - | - | SKIP (adapter does not support confidence path) |
| `bioemu2` | diffusion | 0.0348 | 0.99999 | 1.00000 | 99.9 | **FAIL** |
| `esmfold2:fast` | trunk | 0.0134 | 0.99998 | 1.00000 | 78.0 | PASS |
| `esmfold2:fast` | confidence | 0.0143 | 0.99999 | 1.00000 | 26.2 | PASS |
| `esmfold2:fast` | diffusion | 7.43e-04 | 1.00000 | 1.00000 | 56.9 | PASS |
| `esmfold2` | trunk | 0.0017 | 1.00000 | 1.00000 | 43.5 | PASS |
| `esmfold2` | confidence | 0.0158 | 1.00000 | 1.00000 | 22.5 | PASS |
| `esmfold2` | diffusion | 0.2203 | 0.99759 | 1.00000 | 30.5 | **FAIL** |
| `protenix2` | trunk | 0.0025 | 1.00000 | 1.00000 | 171.6 | PASS |
| `protenix2` | confidence | 0.0649 | 0.99978 | 1.00000 | 116.4 | **FAIL** |
| `protenix2` | diffusion | 0.0765 | 0.99999 | 1.00000 | 110.1 | **FAIL** |

## Tier 2: Backend & Precision Gradient Parity

| Model | Path | Comparison | Cosine | Norm Ratio | Rel L2 | Max Abs | Finite | Wall (s) | Status |
|---|---|---|---:|---:|---:|---:|---|---:|---|
| `boltz2` | trunk | `bf16_hpf_vs_bf16_xla` | 0.99986 | 0.9800 | 0.0258 | 0.0405 | True | 39.0 | PASS |
| `boltz2` | trunk | `bf16_hpf_vs_fp32_xla` | 0.99995 | 0.9916 | 0.0131 | 0.0194 | True | 13.5 | PASS |
| `boltz2` | confidence | `bf16_hpf_vs_bf16_xla` | 0.99981 | 0.9730 | 0.0333 | 0.0136 | True | 24.6 | PASS |
| `boltz2` | confidence | `bf16_hpf_vs_fp32_xla` | 0.99984 | 0.9699 | 0.0349 | 0.0144 | True | 13.8 | PASS |
| `boltz2` | diffusion | `bf16_hpf_vs_bf16_xla` | 0.99583 | 1.0260 | 0.0960 | 0.2292 | True | 54.3 | PASS |
| `boltz2` | diffusion | `bf16_hpf_vs_fp32_xla` | 0.99498 | 1.0114 | 0.1014 | 0.2437 | True | 21.4 | PASS |
| `opendde2` | trunk | `bf16_hpf_vs_bf16_xla` | 0.99968 | 1.0101 | 0.0274 | 0.0044 | True | 72.7 | PASS |
| `opendde2` | trunk | `bf16_hpf_vs_fp32_xla` | 0.99934 | 0.9737 | 0.0446 | 0.0094 | True | 30.9 | PASS |
| `opendde2` | confidence | `bf16_hpf_vs_bf16_xla` | 0.99980 | 1.0028 | 0.0202 | 0.0017 | True | 38.1 | PASS |
| `opendde2` | confidence | `bf16_hpf_vs_fp32_xla` | 0.99916 | 0.9865 | 0.0430 | 0.0056 | True | 27.4 | PASS |
| `opendde2` | diffusion | `bf16_hpf_vs_bf16_xla` | 0.98748 | 0.9918 | 0.1578 | 0.1199 | True | 123.6 | **FAIL** |
| `opendde2` | diffusion | `bf16_hpf_vs_fp32_xla` | 0.99368 | 0.9769 | 0.1135 | 0.1217 | True | 56.7 | PASS |
| `mol1` | trunk | `bf16_hpf_vs_bf16_xla` | 0.99796 | 1.0041 | 0.0642 | 0.0686 | True | 70.4 | PASS |
| `mol1` | trunk | `bf16_hpf_vs_fp32_xla` | 0.99636 | 1.0003 | 0.0853 | 0.1113 | True | 28.8 | PASS |
| `mol1` | confidence | `bf16_hpf_vs_bf16_xla` | 0.99954 | 0.9426 | 0.0644 | 0.0103 | True | 45.7 | **FAIL** |
| `mol1` | confidence | `bf16_hpf_vs_fp32_xla` | 0.99650 | 0.8766 | 0.1461 | 0.0355 | True | 29.2 | PASS |
| `mol1` | diffusion | `bf16_hpf_vs_bf16_xla` | 0.99906 | 1.0152 | 0.0462 | 0.0192 | True | 60.3 | PASS |
| `mol1` | diffusion | `bf16_hpf_vs_fp32_xla` | 0.99717 | 0.9825 | 0.0766 | 0.0265 | True | 47.7 | PASS |
| `promera` | trunk | `bf16_hpf_vs_bf16_xla` | 0.99894 | 1.0245 | 0.0526 | 0.0140 | True | 15.2 | PASS |
| `promera` | trunk | `bf16_hpf_vs_fp32_xla` | 0.99949 | 1.0125 | 0.0345 | 0.0096 | True | 9.5 | PASS |
| `promera` | confidence | `bf16_hpf_vs_bf16_xla` | 0.99995 | 1.0092 | 0.0138 | 0.0133 | True | 19.7 | PASS |
| `promera` | confidence | `bf16_hpf_vs_fp32_xla` | 0.99990 | 0.9854 | 0.0204 | 0.0200 | True | 13.6 | PASS |
| `promera` | diffusion | `bf16_hpf_vs_bf16_xla` | 0.90396 | 1.2257 | 0.5352 | 3.6936 | True | 37.8 | **FAIL** |
| `promera` | diffusion | `bf16_hpf_vs_fp32_xla` | 0.70146 | 1.2224 | 0.8828 | 7.3006 | True | 22.4 | **FAIL** |
| `bioemu2` | trunk | `bf16_hpf_vs_bf16_xla` | 0.96007 | 0.8773 | 0.2917 | 0.0876 | True | 28.8 | **FAIL** |
| `bioemu2` | trunk | `bf16_hpf_vs_fp32_xla` | 0.96671 | 0.8838 | 0.2690 | 0.0884 | True | 9.2 | **FAIL** |
| `bioemu2` | confidence | - | - | - | - | - | - | - | SKIP |
| `bioemu2` | diffusion | `bf16_hpf_vs_bf16_xla` | 0.53326 | 1.5051 | 1.2884 | 8.1184 | True | 41.4 | **FAIL** |
| `bioemu2` | diffusion | `bf16_hpf_vs_fp32_xla` | 0.81032 | 1.0093 | 0.6189 | 3.8834 | True | 17.6 | **FAIL** |
| `esmfold2:fast` | trunk | `bf16_hpf_vs_bf16_xla` | 0.99992 | 0.9481 | 0.0533 | 0.0278 | True | 36.6 | **FAIL** |
| `esmfold2:fast` | trunk | `bf16_hpf_vs_fp32_xla` | 0.99975 | 0.9459 | 0.0584 | 0.0311 | True | 11.3 | PASS |
| `esmfold2:fast` | confidence | `bf16_hpf_vs_bf16_xla` | 0.99987 | 1.0354 | 0.0391 | 0.0046 | True | 17.4 | PASS |
| `esmfold2:fast` | confidence | `bf16_hpf_vs_fp32_xla` | 0.99986 | 1.0358 | 0.0396 | 0.0045 | True | 10.2 | PASS |
| `esmfold2:fast` | diffusion | `bf16_hpf_vs_bf16_xla` | 0.99991 | 1.0301 | 0.0330 | 0.0339 | True | 41.5 | PASS |
| `esmfold2:fast` | diffusion | `bf16_hpf_vs_fp32_xla` | 0.99727 | 0.9319 | 0.0986 | 0.2584 | True | 19.4 | PASS |
| `esmfold2` | trunk | `bf16_hpf_vs_bf16_xla` | 0.99831 | 1.0236 | 0.0634 | 0.0161 | True | 19.6 | PASS |
| `esmfold2` | trunk | `bf16_hpf_vs_fp32_xla` | 0.99912 | 1.0096 | 0.0433 | 0.0125 | True | 13.9 | PASS |
| `esmfold2` | confidence | `bf16_hpf_vs_bf16_xla` | 0.99929 | 1.0375 | 0.0537 | 0.0101 | True | 15.1 | PASS |
| `esmfold2` | confidence | `bf16_hpf_vs_fp32_xla` | 0.99975 | 1.0304 | 0.0380 | 0.0074 | True | 14.2 | PASS |
| `esmfold2` | diffusion | `bf16_hpf_vs_bf16_xla` | 0.99542 | 0.9880 | 0.0959 | 0.2255 | True | 24.4 | PASS |
| `esmfold2` | diffusion | `bf16_hpf_vs_fp32_xla` | 0.99667 | 0.9842 | 0.0825 | 0.2224 | True | 25.7 | PASS |
| `protenix2` | trunk | `bf16_hpf_vs_bf16_xla` | 0.99025 | 0.9778 | 0.1399 | 0.0774 | True | 64.7 | **FAIL** |
| `protenix2` | trunk | `bf16_hpf_vs_fp32_xla` | 0.96202 | 0.6861 | 0.3882 | 0.2080 | True | 27.1 | **FAIL** |
| `protenix2` | confidence | `bf16_hpf_vs_bf16_xla` | 0.99859 | 0.9897 | 0.0537 | 0.0013 | True | 35.4 | PASS |
| `protenix2` | confidence | `bf16_hpf_vs_fp32_xla` | 0.99872 | 0.9971 | 0.0505 | 8.95e-04 | True | 23.8 | PASS |
| `protenix2` | diffusion | `bf16_hpf_vs_bf16_xla` | 0.99652 | 1.0707 | 0.1115 | 0.2485 | True | 71.7 | **FAIL** |
| `protenix2` | diffusion | `bf16_hpf_vs_fp32_xla` | 0.98556 | 1.0591 | 0.1846 | 0.3944 | True | 42.1 | PASS |

## Tier 3: Short Optimization Smoke (`simplex_APGM`)

| Model | Mode | Steps | Loss Init -> Final (Delta) | Simplex Valid | Wall (s) | Status |
|---|---|---:|---|---|---:|---|
| `boltz2` | `fp32_xla` | 5 | 3.3137 -> 2.7921 (-0.5216) | True | 6.8 | PASS |
| `boltz2` | `bf16_highpairformer` | 5 | 3.3134 -> 2.7923 (-0.5210) | True | 5.6 | PASS |
| `opendde2` | `fp32_xla` | 5 | 4.1844 -> 3.6947 (-0.4897) | True | 17.3 | PASS |
| `opendde2` | `bf16_highpairformer` | 5 | 4.1827 -> 3.7081 (-0.4746) | True | 10.7 | PASS |
| `mol1` | `fp32_xla` | 5 | 2.8642 -> 2.1514 (-0.7128) | True | 14.9 | PASS |
| `mol1` | `bf16_highpairformer` | 5 | 2.8834 -> 2.1207 (-0.7627) | True | 9.4 | PASS |
| `promera` | `fp32_xla` | 5 | 3.5882 -> 3.0143 (-0.5739) | True | 4.6 | PASS |
| `promera` | `bf16_highpairformer` | 5 | 3.5875 -> 3.1536 (-0.4339) | True | 4.1 | PASS |
| `bioemu2` | `fp32_xla` | 5 | 4.0567 -> 3.8317 (-0.2250) | True | 5.5 | PASS |
| `bioemu2` | `bf16_highpairformer` | 5 | 4.0367 -> 3.6288 (-0.4080) | True | 3.2 | PASS |
| `esmfold2:fast` | `fp32_xla` | 5 | 3.6320 -> 3.5377 (-0.0942) | True | 9.4 | PASS |
| `esmfold2:fast` | `bf16_highpairformer` | 5 | 3.6325 -> 3.5380 (-0.0946) | True | 5.1 | PASS |
| `esmfold2` | `fp32_xla` | 5 | 3.5925 -> 3.4441 (-0.1484) | True | 10.5 | PASS |
| `esmfold2` | `bf16_highpairformer` | 5 | 3.5932 -> 3.3806 (-0.2126) | True | 6.5 | PASS |
| `protenix2` | `fp32_xla` | 5 | 3.4888 -> 3.2548 (-0.2340) | True | 12.2 | PASS |
| `protenix2` | `bf16_highpairformer` | 5 | 3.4940 -> 3.2064 (-0.2876) | True | 8.4 | PASS |

## Gate Failures

- `boltz2` Tier 1 `fd/diffusion`: max_rel_err=0.2657, dir_cos=0.99757, grad_jit_cos=1.00000
- `opendde2` Tier 1 `fd/diffusion`: max_rel_err=0.0800, dir_cos=0.99758, grad_jit_cos=1.00000
- `opendde2` Tier 2 `parity/diffusion/bf16_hpf_vs_bf16_xla`: cos=0.98748, norm_ratio=0.9918, rel_l2=0.1578, finite=True
- `mol1` Tier 1 `fd/diffusion`: max_rel_err=1.0000, dir_cos=0.00000, grad_jit_cos=1.00000
- `mol1` Tier 2 `parity/confidence/bf16_hpf_vs_bf16_xla`: cos=0.99954, norm_ratio=0.9426, rel_l2=0.0644, finite=True
- `promera` Tier 1 `fd/diffusion`: max_rel_err=0.0545, dir_cos=0.99995, grad_jit_cos=1.00000
- `promera` Tier 2 `parity/diffusion/bf16_hpf_vs_bf16_xla`: cos=0.90396, norm_ratio=1.2257, rel_l2=0.5352, finite=True
- `promera` Tier 2 `parity/diffusion/bf16_hpf_vs_fp32_xla`: cos=0.70146, norm_ratio=1.2224, rel_l2=0.8828, finite=True
- `bioemu2` Tier 1 `fd/diffusion`: max_rel_err=0.0348, dir_cos=0.99999, grad_jit_cos=1.00000
- `bioemu2` Tier 2 `parity/trunk/bf16_hpf_vs_bf16_xla`: cos=0.96007, norm_ratio=0.8773, rel_l2=0.2917, finite=True
- `bioemu2` Tier 2 `parity/trunk/bf16_hpf_vs_fp32_xla`: cos=0.96671, norm_ratio=0.8838, rel_l2=0.2690, finite=True
- `bioemu2` Tier 2 `parity/diffusion/bf16_hpf_vs_bf16_xla`: cos=0.53326, norm_ratio=1.5051, rel_l2=1.2884, finite=True
- `bioemu2` Tier 2 `parity/diffusion/bf16_hpf_vs_fp32_xla`: cos=0.81032, norm_ratio=1.0093, rel_l2=0.6189, finite=True
- `esmfold2:fast` Tier 2 `parity/trunk/bf16_hpf_vs_bf16_xla`: cos=0.99992, norm_ratio=0.9481, rel_l2=0.0533, finite=True
- `esmfold2` Tier 1 `fd/diffusion`: max_rel_err=0.2203, dir_cos=0.99759, grad_jit_cos=1.00000
- `protenix2` Tier 1 `fd/confidence`: max_rel_err=0.0649, dir_cos=0.99978, grad_jit_cos=1.00000
- `protenix2` Tier 1 `fd/diffusion`: max_rel_err=0.0765, dir_cos=0.99999, grad_jit_cos=1.00000
- `protenix2` Tier 2 `parity/trunk/bf16_hpf_vs_bf16_xla`: cos=0.99025, norm_ratio=0.9778, rel_l2=0.1399, finite=True
- `protenix2` Tier 2 `parity/trunk/bf16_hpf_vs_fp32_xla`: cos=0.96202, norm_ratio=0.6861, rel_l2=0.3882, finite=True
- `protenix2` Tier 2 `parity/diffusion/bf16_hpf_vs_bf16_xla`: cos=0.99652, norm_ratio=1.0707, rel_l2=0.1115, finite=True
