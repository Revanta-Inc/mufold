# Gradient Verification Benchmark

Verifies analytical gradients across all 8 `mufold` models (`boltz2`, `esmfold2:fast`, `esmfold2`, `opendde2`, `protenix2`, `mol1`, `promera`, `bioemu2`) on `1brs` (110-aa target + 12-aa mutable binder) from the frozen accuracy cache.

## Checks & Thresholds

| Tier | Name | Comparison | Pass Threshold |
|---|---|---|---|
| **1** | `fd` | Central directional FD (`fp32`, `xla`, `highest`) across `trunk`, `confidence`, `diffusion`; `value_and_grad` vs `grad(jit)` | Rel. error `<= 0.02` (or `cos >= 0.999` & `rel_l2 <= 0.02`), finite non-zero, `grad(jit)` `cos >= 0.9999` |
| **2** | `parity` | `bf16 (highpairformer)` vs `bf16 (xla)` and vs `fp32 (xla, highest)` | vs `bf16`: `cos >= 0.995`, norm `0.95–1.05`; vs `fp32`: `cos >= 0.99` (`0.95` diff), norm `0.85–1.15` |
| **3** | `descent` | 5-step `simplex_APGM` optimization (`fp32 xla` and `bf16 highpairformer`) | `loss_final < loss_init`, finite, valid simplex |

`bioemu2` skips `confidence` (no confidence head). Latest RTX PRO 6000 results: [`records/mufold_gradients_rtx6000.md`](records/mufold_gradients_rtx6000.md) (8/8 pass Tier 3 descent; 8/8 pass Tier 1 trunk FD).

## Usage

```sh
# Run all 3 tiers offline
MUFOLD_ACCURACY_CACHE=~/.cache/mufold/accuracy/v1 \
uv run python -m benchmarks.gradients.run --models all --tiers 1,2,3 --target 1brs --binder-length 12 --seed 42 --local-only --resume --out /tmp/grad_verify.jsonl

# Render Markdown report (exits 1 if any check fails)
uv run python -m benchmarks.gradients.report --records /tmp/grad_verify.jsonl --out /tmp/grad_verify.md

# Unit tests
uv run pytest benchmarks/gradients/tests -q
```
