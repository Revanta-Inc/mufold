# MuFold Benchmarks (`mufold-bench`)

Workspace package providing executable structural accuracy, conformational ensemble, analytical gradient, and runtime performance benchmarks via the `mufold bench` CLI plugin.
Published benchmark tables live as Zstandard-compressed Parquet files on Cloudflare R2 (`v1/benchmarks/` on `mufold.revanta.bio`) rather than inside git.

Repo-only upstream PyTorch reference runners live under `benchmarks/upstream/` and are excluded from the `mufold-bench` wheel.

## Installation

`mufold-bench` is a `uv` workspace member and registers the `bench` subcommand on `mufold` via the `mufold.cli` entry-point group:

```sh
# Inside the repo
uv sync --all-packages --extra cli
# or install alongside the standalone CLI
uv tool install 'mufold[cli]' --with 'git+https://github.com/Revanta-Inc/mufold.git#subdirectory=benchmarks'
```

## Published R2 Layout (`https://mufold.revanta.bio/v1/benchmarks/`)

Each suite publishes a single tidy Parquet table per release; runs from different hardware profiles (e.g., NVIDIA RTX PRO 6000 and Apple Silicon) merge into the same Parquet table and deduplicate on each table's primary key.

```text
v1/benchmarks/
├── index.json                             # release & baseline catalog (rows, devices, URLs)
├── baselines/
│   └── accuracy_upstream.parquet          # frozen upstream PyTorch accuracy reference scores
└── releases/
    └── <release>/
        ├── accuracy.parquet               # 24 PDB targets × seeds × samples (all models/precisions)
        ├── ensemble.parquet               # BioEmu2 TESK2 WT equilibrium ensemble (n=200 per arm)
        ├── gradients_fd.parquet           # Tier 1 directional finite-difference gradient checks
        ├── gradients_parity.parquet       # Tier 2 bf16/highpairformer vs xla/fp32 gradient parity
        ├── gradients_descent.parquet      # Tier 3 simplex_APGM 5-step optimization checks
        ├── perf_inference.parquet         # warm inference latency across models & hardware
        ├── perf_gradients.parquet         # warm compiled value_and_grad binder-design latency
        └── perf_large_n.parquet           # single-sequence max-length scaling sweep
```

## CLI Usage

Report gates fail when expected results are missing, crashed or non-finite. Narrow what is expected with `--suite`/`--targets` (accuracy), `--models`/`--tiers` (gradients) or `--model` (perf). A file holding several runs needs filters that select one.

```sh
# Inspect published releases and baselines
mufold bench list
mufold bench pull r2:releases/<release>/perf_inference

# 1. Structural accuracy (24 PDB targets) -> Parquet
mufold bench accuracy --suite full --models boltz2 --precision bf16 --kernel highpairformer --seeds 42,43,44,45,46 --resume --out /tmp/accuracy.parquet
mufold bench report accuracy --candidate /tmp/accuracy.parquet --baseline r2:baselines/accuracy_upstream --model boltz2 --precision bf16

# 2. BioEmu2 TESK2 WT equilibrium ensemble -> Parquet
mufold bench ensemble run --precision fp32 --sampler-precision bf16 --kernel highpairformer --out /tmp/ensemble.parquet
mufold bench report ensemble --baseline r2:releases/<release>/ensemble --baseline-precision fp32 --baseline-sampler-precision fp32 --candidate /tmp/ensemble.parquet --precision fp32 --sampler-precision bf16

# 3. 3-tier gradient verification -> gradients_{fd,parity,descent}.parquet
mufold bench gradients --models all --tiers 1,2,3 --target 1brs --binder-length 12 --seed 42 --resume --out-dir /tmp/grad_out
mufold bench report gradients --source /tmp/grad_out

# 4. Warm inference & binder-design gradient performance -> perf_{inference,gradients}.parquet
mufold bench perf --suite all --profile auto --precision bf16 --kernel highpairformer --resume --out-dir /tmp/perf_out
mufold bench report perf --candidate /tmp/perf_out/perf_inference.parquet --baseline r2:releases/<release>/perf_inference --profile gpu --max-regression-pct 5.0

# 5. Large-N memory scaling sweep -> perf_large_n.parquet
mufold bench large-n --models boltz2,opendde2,esmfold2,esmfold2:fast --out /tmp/perf_large_n.parquet

# 6. Merge/upsert local Parquet files into R2 and update index.json
mufold bench publish --release <release> /tmp/perf_out/perf_inference.parquet /tmp/perf_out/perf_gradients.parquet

# 7. Repo-only upstream PyTorch reference scripts (run in each upstream venv)
uv run --package mufold-bench python benchmarks/upstream/export_inputs.py --out-dir /tmp/upstream_inputs
python benchmarks/upstream/run_upstream.py --list-models
```
