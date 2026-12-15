# Precision & Data Types

`mufold` runs in `precision="bf16"` by default on GPU and Apple Silicon (and `precision="fp32"` on XLA CPU). Under `bf16`, heavy quadratic and cubic matmuls run in reduced precision while residual streams, normalizations, single-token tracks, atom geometry, and output heads stay in FP32 to preserve structural accuracy.

Three layers determine the dtype of any tensor or kernel: the **backend**, the **execution mode** (normal forward, large-N forward, or autodiff), and any **model-specific boundaries**.

## 1. Backends & Kernel Compute Dtypes

Under `precision="bf16"`, `autocast(bfloat16)` routes matmuls to reduced-precision kernels while LayerNorm, softmax, rotary embeddings, and coordinate geometry (Kabsch alignment, distance matrices, sampling schedules) remain in FP32.

| Backend | Default `precision` | Supported | Pair Trunk (TriMul / TriAttn / SwiGLU) | Diffusion Transformer | OPM / PWA | LN / Softmax / Geometry |
|---|---|---|---|---|---|---|
| **CUDA RT** (forward) | `bf16` | `bf16`, `fp32` | FP8 TriMul¹ · BF16/FP16 TriAttn · BF16 SwiGLU | BF16 (`DtBf16Weights`) | BF16 fused | FP32 |
| **CUDA RT** (backward / AD) | `bf16` | `bf16`, `fp32` | BF16 TriMul / TriAttn / SwiGLU (autodiff kernels) | BF16 | BF16 | FP32 |
| **XLA GPU** | `bf16` | `bf16`, `fp32` | BF16 (cuDNN / XLA, FP32 acc) | BF16 (cuDNN / XLA) | BF16 | FP32 |
| **MLX (Apple)** | `bf16` | `bf16`, `fp32` | BF16 (Metal kernels, FP32 acc) | BF16 | BF16 | FP32 |
| **XLA CPU** | `fp32` | `fp32` | FP32 | FP32 | FP32 | FP32 |

- **¹ FP8 TriMul** runs only inside `PairBlockPlan` during CUDA RT forward inference on Hopper/Blackwell GPUs; all other paths run BF16/FP32. TriAttn always runs in FP16/BF16 (never FP8).
- Under **`precision="fp32"`**, `autocast(None)` keeps all weights and activations in FP32; CUDA RT FP32 GEMMs use 3×-BF16 emulation rather than TF32.

## 2. Execution Modes (under `precision="bf16"`)

The `bf16_pair_carry(n, remat=...)` predicate controls when $O(N^2)$ pair tensors narrow from FP32 to BF16. Thresholds scale from `MUFOLD_BF16_PAIR_ABOVE` (default `2048`).

| Mode | Trigger | Model Weights | Single Carry `s` | Pair Carry `z` | Trunk Stack Weights | Confidence Pair Logits (PAE / PDE) | Fast Inference (`cuda_rt`) |
|---|---|---|---|---|---|---|---|
| **Forward (normal)** | `N <= 2048`, `remat=False` | BF16 (except `fp32_weights` / `_fp32_subtrees`) | **FP32** | **FP32** | BF16 | **FP32** (if kept; streamed by default) | On (`PairBlockPlan`, `DtBf16Weights`, CUDA graphs) |
| **Forward (large-N)** | `N > 2048` | Same | **FP32** | **BF16** | BF16 | **BF16** (if kept; streamed by default) | On (recomputes `relpos` >1×, `z_init` >2×; skips bias hoist >1.5×) |
| **Backward / Steering / Design** | `remat=True` / `jax.grad` | **FP32** master params | **FP32** | **BF16** | Hoisted BF16 (`cast_stacked_bf16`) | **FP32** | Off (`fast_inference=False` inside AD) |

In forward on GPU backends, a pair residual whose input is not needed while its branch runs (ESMFold2's Parcae carry around the LM encoder, its confidence trunk input) waits in host memory (`highpairformer.jax.host_residual`, decided by `nn/host_stash.py`) when the pairs the step would keep live, its weights and the triangle update's workspace (`highpairformer.jax.trimul_workspace_bytes`) exceed the device's total memory. The decision depends only on shapes and device capacity; the copy is exact, so results are bit-identical.

## 3. Model Stages (under default `precision="bf16"`)

Every folding model shares the same global rules above:
- **One-shot $O(N)$ boundaries** (`InputEmbedder`, `RelativePositionEncoding`, `DiffusionConditioning`, `DistogramHead`, and confidence output projections) keep `fp32_weights` and run under `autocast(None)`.
- **Pairformer single tracks** (`s`, single attention, single transition) stay **FP32** in all models.
- **Pair carries** (`z`, MSA/template pair state) stay **FP32** for `N <= 2048` forward and narrow to **BF16** (`→ bf16`) at `N > 2048` or `remat=True`.
- **Confidence heads** stream PAE/PDE expectations in FP32 by default (`keep_confidence_logits=False`). When logits are kept, they are stored in FP32 for `N <= 2048` or AD, and BF16 for `N > 2048` forward.

| Model | Input / Conditioning | Trunk (`s`, `z`) | Diffusion (Token) | Diffusion (Atom) | Distogram / Confidence / Heads |
|---|---|---|---|---|---|
| **Boltz-2** | **FP32** (`InputEmbedder`, `PairwiseCond`) | `s` **FP32** · `z` **FP32** (`→ bf16`) · template `a_proj` **FP32** | BF16 (`DtBf16Weights`; `fp32_attention` on non-`cuda_dt`) | `AtomEncoder` / projections **FP32** · `AtomTransformer` BF16 | Disto & Affinity **FP32** · Conf `z` **FP32** (`→ bf16`) |
| **Protenix-2 / Mol-1** | **FP32** (`InputEmbedder`, `DiffCond`) | `s` **FP32** · `z` **FP32** (`→ bf16`) | BF16 (`DtBf16Weights` / `AttentionPairBias`) | **FP32** (`AtomAttentionEncoder` / `Decoder`) | Disto **FP32** · Conf LN/Linear **FP32** (`z` `→ bf16`) |
| **Promera** | **FP32** (`DiffCond`, `SingleCond`) | `s` **FP32** · `z` **FP32** (`→ bf16`) | BF16 (`DtBf16Weights`; `fp32_attention` on non-`cuda_dt`) | Encoder/Decoder projections **FP32** · `AtomTransformer` BF16 | Disto & Conf **FP32** |
| **ESMFold2** (`release` / `fast`) | ESM-C BF16 · `Embedder` **FP32** · Parcae init **FP32** (`→ bf16`) | `z` **FP32** (`→ bf16`) · MSA OPM BF16/FP32 | BF16 (SWA3D RoPE; FP32 under `fp32` / AD) | BF16 (output linear **FP32**) | Heads LN/Linear **FP32** · Conf trunk **FP32** (`→ bf16`) |
| **BioEmu-2** | **FP32** (`InputEmbedder`, `rel_pos`, `token_bonds`) | `s` **FP32** · `z` **FP32** (`→ bf16`) | BF16 (`DualStream` / `PairwiseCond`) | **FP32** (`atoms.py`) | Disto **FP32** |
| **OpenDDE-2** | **FP32** (`InputEmbedder`, `DiffCond`) | `s` **FP32** · `z` **FP32** (`→ bf16`) | BF16 (`DtBf16Weights` / `AttentionPairBias`) | **FP32** (`AtomAttentionEncoder` / `Decoder`) | Disto **FP32** · Conf LN/Linear **FP32** (`z` `→ bf16`) |
| **AlphaFold-2** | **FP32** (Evoformer inputs) | `m`, `z` BF16 compute / **FP32** carry | — (IPA Structure Module **FP32**) | — | Disto / pLDDT / PAE **FP32** |
