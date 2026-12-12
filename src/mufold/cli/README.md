# mufold.cli

Command-line interface for MuFold.

## Quick start

```bash
mufold predict AAAAAAAA
```

Folds the sequence with `boltz2` (the default model) in single-sequence mode
(pass `--msa` to fetch and cache an MSA), and writes the predicted BinaryCIF
structure alongside its PAE confidence archive into a new run folder named
`r-<lowercase ULID>`:

```text
r-01j9x5q7y2k8m4p6v9w0z3b5c7/
  run.yaml
  result.yaml
  a0001.bcif
  a0001_pae.npz
```

Also runnable as `python -m mufold.cli ...` (or `uv run --no-sync mufold ...`).

## Command interface

### `mufold predict`

```text
mufold predict SEQUENCE [SEQUENCE ...] [OPTIONS]
```

**Positional arguments**

| Argument | Description |
| --- | --- |
| `SEQUENCE` | One or more protein inputs: raw amino-acid sequences (case-insensitive, stripped of whitespace), `uniprot:<accession>[:<range>]`, or `pdb:<id>[:<chains>][:<range>]`. Ranges are 1-based inclusive into the canonical sequence (e.g. `1-76`, `25-`, `-120`, `1-50,80-150`). Pass multiple arguments to predict a complex. |

**Options**

| Option | Default | Description |
| --- | --- | --- |
| `-m, --model SPEC` | `boltz2` | Model spec (`<name>` or `<name>:<variant>`). See [Models](#models) below. |
| `-o, --out DIR` | `mufold` | Parent directory where the run folder is created. |
| `--name NAME` | `r-<lowercase ULID>` | Run folder name created inside `--out` (and entry prefix in BinaryCIF headers). |
| `--weights SOURCE` | `$MUFOLD_WEIGHTS` | Override the checkpoint path or URL for the selected model. |
| `--msa` | off | Fetch MSAs from the ColabFold MMseqs2 server (cached on disk). Disabled by default. |
| `--msa-server URL` | `$MMSEQS_SERVICE_HOST_URL` | Override the MMseqs2 server URL (defaults to `https://api.colabfold.com`). |
| `--recycling-steps N` | model preset | Additional trunk passes (`0` runs one pass). |
| `--sampling-steps N` | model preset | Diffusion denoising steps. |
| `--num-samples N` | `1` | Number of structure samples to generate (ranked best-first). |
| `--seed INT` | `0` | Integer random seed passed as `key` to `predict`. |
| `--precision MODE` | `auto` | Projection precision: `auto`, `bf16`, `fp16`, or `fp32`. |
| `--kernel BACKEND` | `auto` | Triangle kernel backend: `auto`, `highpairformer`, or `xla`. |
| `--no-progress` | off | Disable interactive progress bars (also disabled automatically when `stderr` is not a TTY). |
| `-q, --quiet` | off | Suppress progress bars and summary tables; emit errors only. |
| `--remote` | off | Run on the Mu API instead of this machine (see [Remote runs](#remote-runs)). |
| `--api-url URL` | `$MU_API_URL` | Mu API URL for `--remote` (defaults to `https://mu.revanta.bio`). |

**Examples**

```bash
# Fold a single sequence with defaults (Boltz-2, single-sequence)
mufold predict MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLE

# Enable ColabFold MSA search (cached on disk) and write into out/poly_ala/
mufold predict AAAAAAAA --msa -o out --name poly_ala

# Fold a two-chain complex with OpenDDE v2 (co), MSA enabled, and 3 ranked samples
mufold predict MKTAYIAKQRQISFVKSHFSRQ GSLVQKTR -m opendde2:co --msa --num-samples 3 -o out --name complex

# Fold canonical sequences fetched from PDB and UniProt with 1-based ranges
mufold predict pdb:1UBQ:A:1-70 uniprot:P0CG48:1-76 --msa

# Fast single-sequence prediction with ESMFold2 Fast
mufold predict AAAAAAAA -m esmfold2:fast

# Run on the Mu API (after `mufold login`)
mufold predict MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLE --remote
```

#### Remote runs

With `--remote`, `mufold predict` writes the same `run.yaml` and sends it to
the Mu fold jobs API, which checks the model against its own catalog.
`result.yaml` holds the job document exactly as the API returns it, including
the URLs of the organization's files, and is rewritten whenever the job
changes. The finished samples are downloaded next to it under the names a
local run uses (`a0001.bcif`, `a0001_pae.npz`, ...).

- Rerunning the same input with `--name <run folder>` within 24 hours picks
  up the job the first run started, instead of starting a new one, unless
  that job failed or was canceled.
- Ctrl-C cancels the job, even while it is being created.
- A failed or canceled job writes `result.yaml`, then exits with an error.
  Any error after the job is created prints the address of its page,
  `<API URL>/fold/jobs/<job ID>`.
- The access token is sent only to the API and its organizations' file hosts
  (`*.files.<domain>` for the API at `mu.<domain>`); files elsewhere are
  downloaded without it.
- With `--msa`, `run.yaml` refers to the MSAs by organization file ID. They
  are kept in the organization's files under `mufold/msa/`, named by the same
  keys and folders as the local MSA cache, where `<uu>` and `<pp>` are a key's
  first two characters. `<uu>/<unpaired key>.a3m` is a chain's unpaired MSA.
  A paired search over the complex is uploaded to
  `<pp>/<paired key>/<search>/<unpaired key>.a3m` and then listed by the
  manifest `<pp>/<paired key>.json`, which maps each chain's unpaired key to
  its paired MSA's file ID; paired MSAs are only used through a manifest, so
  the rows of different searches are never paired. The CLI looks there first. It searches
  only for MSAs that are missing, with the same server and disk cache as a
  local run, and uploads them. MSAs that anyone in the organization searched
  before are reused.
- The CLI asks the API which kinds of MSA (unpaired, paired) the model takes,
  and refuses `--msa` before searching for a model that takes none, or when
  the API is not at `mu.<domain>`, where the files' hosts are known.
- `--weights`, `--precision`, and `--kernel` only apply to local runs.
- Progress is shown like a local run's, with Job and Download rows in place
  of Weights and Compile. The MSA row covers looking the MSAs up in the
  organization's files, searching, and uploading. The CLI follows the job's
  event stream, so the Predict rows show the job's stages as it runs.

```text
mufold predict · boltz2 · 2 chains · 132 residues · r-01m9f3fxc4y45cd3q6jdkenkrc
Job job-01m9f3fym7drcg10bn66mepq4c on mu.revanta.xyz
  MSA              ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 4 found         0:00:01
  Job              ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ running         0:00:01
  Predict          ━━━━━━━━━━━╺━━━━━━━━━━━━━━━━━━━━━━ 1/3 · diffusion 0:00:00
    ├─ trunk       ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 4/4 passes      0:00:00
    ├─ diffusion   ━━━━━━━━━━━━━━━━━━━━━━━╺━━━━━━━━━━ 137/200 steps   0:00:00
    └─ confidence  ────────────────────────────────── pending
  Download         ────────────────────────────────── pending
```

### `mufold login`, `logout`, `whoami`

```text
mufold login [--api-url URL] [--no-browser]
mufold logout [--api-url URL]
mufold whoami [--api-url URL]
```

`mufold login` prints a link and an eight-letter code, and opens the link in a
browser when one is available locally (not over SSH). Approve the login there
after checking the code matches the terminal. The session is stored per API URL
in `$XDG_CONFIG_HOME/mufold/credentials.json` (default
`~/.config/mufold/credentials.json`, mode `0600`). Access tokens refresh
automatically; parallel `mufold` processes share a lock so a refresh never
invalidates another process's session. Sessions end after 30 days without use
and at most 90 days after login.

`mufold logout` revokes the session on the server and removes it locally.
`mufold whoami` prints the signed-in account and organization.

For CI and other unattended use, set `MU_TOKEN` to an API token instead of
logging in. It takes precedence over a stored session and is never written to
disk.

## Models

`--model` selects a model family and optional weight variant using
`<name>` or `<name>:<variant>`:

| `--model` | Family | Checkpoint | Supports MSA |
| --- | --- | --- | --- |
| `boltz2` *(default)* | Boltz-2 | `boltz2_conf` | yes |
| `opendde` | OpenDDE v1 | `opendde-v1` | yes |
| `opendde:abag` | OpenDDE v1 (Ab/Ag) | `opendde-v1-abag` | yes |
| `opendde2` | OpenDDE v2 | `opendde-v2` | yes |
| `opendde2:co` | OpenDDE v2 (co) | `opendde-v2-co` | yes |
| `mol1` | Mol-1 | `mol-1-base` | yes |
| `promera` | Promera | `promera` | yes |
| `esmfold2` | ESMFold2.1 | `esmfold2` (`esmfold2_1`, + `esmc-6b-bf16`) | yes |
| `esmfold2:fast` | ESMFold2 Fast2.1 | `esmfold2_fast` (`esmfold2_1_fast`, + `esmc-6b-bf16`) | no |
| `esmfold2:experimental` | ESMFold2 Experimental | `esmfold2_experimental` (+ `esmc-6b-bf16`) | yes |
| `esmfold2:experimental-fast` | ESMFold2 Experimental Fast | `esmfold2_experimental_fast` (+ `esmc-6b-bf16`) | no |
| `esmfold2:experimental-cutoff2025` | ESMFold2 Experimental (2025) | `esmfold2_experimental_cutoff2025` (+ `esmc-6b-bf16`) | yes |
| `esmfold2:experimental-fast-cutoff2025` | ESMFold2 Experimental Fast (2025) | `esmfold2_experimental_fast_cutoff2025` (+ `esmc-6b-bf16`) | no |

*(Protenix-v2 requires an authorized private checkpoint and is available via the Python API `mufold.models.protenix2`.)*

## Outputs

Every `mufold predict` invocation writes into a run folder `<out>/<name>/`,
where `<name>` defaults to `r-<lowercase ULID>` and can be overridden with
`--name`. When `mufold predict` creates `<out>` itself, it puts a
`.gitignore` with `*` in it, so runs inside a repository stay out of git; an
existing `<out>` is left as it is. `run.yaml` and `result.yaml` refer to files
by URLs relative to the run folder, such as `a0001.cif`, so the folder can
be moved. Generated assemblies are numbered sequentially in confidence ranking
order using an `a{04d}` prefix starting at `a0001`:

```text
<out>/<name>/
  run.yaml
  result.yaml
  a0001.bcif
  a0001_pae.npz
  a0002.bcif
  a0002_pae.npz
  msa/              (with --msa)
    0_unpaired.a3m
    0_paired.a3m
  ...
```

The folder contains:

1. **`run.yaml`** — The run's fold API `PredictionJobInput`
   (`mufold.cli.schema.PredictionJobInput`): `kind`, `model`,
   `assembly.components`, `options`, `output`, and `metadata`, which records
   the `uniprot:` / `pdb:` source of each component as `source.<index>`. With
   `--msa`, the fetched alignments are written to `msa/` and referenced by
   relative URLs (`msa/0_unpaired.a3m`) where the API uses uploaded file IDs.
2. **`result.yaml`** — The run's fold API `PredictionJob`
   (`mufold.cli.schema.PredictionJob`): `id` (the run folder name), `status`
   (`running`, `succeeded`, `failed`, or `canceled`), `model`, UTC timestamps,
   `resolved_chains`, `resolved_options`, and `result.samples` in rank order,
   with scores and the relative URLs of each structure and confidence file:

   ```yaml
   - rank: 0
     ranking_score: 0.86   # the model's own, which orders the samples
     plddt: 91.2
     ptm: 0.88
     iptm: 0.81
     min_ipsae: 0.66       # the lower direction; exactly two polymer chains only
     chains:
       A: {plddt: 92.1, ptm: 0.90}
       B: {plddt: 88.0, ptm: 0.85}
     chain_pairs:          # [aligned chain][scored chain]
       A: {B: {ipsae: 0.74, iptm: 0.81, min_pae: 1.9}}
       B: {A: {ipsae: 0.66, iptm: 0.79, min_pae: 2.1}}
   ```

   ipSAE (Dunbrack 2025) is computed from the PAE for every model that predicts
   one, between protein and nucleic-acid chains, with a 10 Å PAE cutoff. A
   model's scores it doesn't produce are left out.
3. **`a{04d}.bcif`** — BinaryCIF structure written via `mufold.cif.write_bcif`.
   Atom B-factors store atom-level pLDDT on a `0–100` scale.
4. **`a{04d}_pae.npz`** — Compressed NumPy `.npz` archive written via
   `mufold.output.write_confidence` (`allow_pickle=False`). Contains `pae`
   (`float32`, `[N_tokens, N_tokens]`, in Ångströms) together with `plddt_token`,
   `plddt_atom`, `pde` (when produced by the model), and token/chain mappings
   (`atom_token`, `token_chain_id`, `token_res_id`, `token_mol_type`).

After writing files, the CLI prints a compact `rich` summary to `stderr`
listing the model, wall time, run folder, and each sample's ranking score,
pLDDT, pTM, ipTM, min ipSAE and output file paths; columns no sample has are
left out. With three or more chains, it adds the top sample's ipSAE between
every two chains.

## Progress bars (`rich`)

Progress is rendered to `stderr` using `rich.progress.Progress` so `stdout`
stays clean for scripts and pipelines. Every run tracks four top-level phases,
with the inference phase explicitly tracking **`trunk`**, **`diffusion`**, and
**`confidence`**:

```text
mufold predict · boltz2 · 76 tokens

  Weights     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.3 GiB / 1.3 GiB  118 MiB/s   0:12
  MSA         ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ complete (412 seqs)            0:09
  Compile     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 3/3                            0:18
  Predict     ━━━━━━━━━━━━━━━━━━━━━╺━━━━━━━━━━━━━━━━━━ 1/3 · diffusion                0:06
    ├─ trunk        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 4/4 passes                     0:03
    ├─ diffusion    ━━━━━━━━━━━━━━━━━━╺━━━━━━━━━━━━━━━ 112/200 steps                  0:03
    └─ confidence   ────────────────────────────────── pending
```

### Phase semantics and concurrency

MuFold overlaps I/O and compilation rather than running everything serially; the
`rich` multi-task display reflects that directly:

1. **Weights** (`TensorFerry`)
   - Starts immediately via `load_model()` (`tensorferry.Pending`).
   - Polls `tensorferry.track_downloads()` (and `Pending.progress` for local
     reads) to drive a determinate byte bar with transferred size, speed, and
     ETA.
   - Displays `cached` when weights are already present on disk or in
     `TENSORFERRY_CACHE`.
2. **MSA** (`mufold.msa_server.fetch_msas`)
   - Runs concurrently with weight loading when MSA search is enabled.
   - Cached on disk under `$MUFOLD_MSA_CACHE` (default
     `$XDG_CACHE_HOME/mufold/msa`, or `~/.cache/mufold/msa`), keyed by server
     URL, query sequences, and pairing mode. Cache hits complete immediately
     and report `cached`.
   - On cache misses, reports server states (`submitting` → `pending` /
     `running` → `downloading` → `complete`) and final sequence count.
   - Shown as `skipped` by default (unless `--msa` is passed). Passing `--msa`
     with a single-sequence-only model (such as `esmfold2:fast`) raises an error.
3. **Compile** (`mufold.nn.stages.compile_stages`)
   - Begins as soon as MSA + featurization produce input shapes, compiling
     against `Pending.shape` **while weights finish downloading**.
   - Advances deterministically per compiled stage (`trunk`, `diffusion`,
     `confidence`, plus `esm-c` for ESMFold2 or `expand` for OpenDDE).
   - Shows `cached` on warm `StageCache` hits. On Apple Silicon MLX, where
     HighPairformer's JIT compiles stages lazily on first call, the row counts
     the stages as their shapes are prepared.
4. **Predict (`[trunk, diffusion, confidence]`)**
   - Driven by a lightweight `ContextVar` progress context (`mufold.progress`,
     modeled on `tensorferry.progress`) so library calls stay clean and incur
     zero overhead when no observer is active.
   - Top-level `Predict` bar tracks completion across the three stages (`0/3` →
     `3/3`), while nested rows track each stage:
     - **`trunk`**: per-recycle progress (`0/R` → `R/R`) emitted from
       `mufold.nn.recycling.recycle`.
     - **`diffusion`**: per-step progress (`0/T` → `T/T`) emitted from
       `mufold.sampling.integrate`.
     - **`confidence`**: per-sample scoring progress (`0/S` → `S/S`).
   - Uses `jax.debug.callback` across XLA (CPU/CUDA) and Apple Silicon MLX so
     per-pass and per-step progress updates live on every backend.

### Non-interactive output and cancellation

- When `stderr` is not a TTY or `--no-progress` is set, live `rich` bars are
  replaced with concise single-line phase logs.
- Pressing `Ctrl-C` cancels any in-flight `Pending` TensorFerry download
  (`pending.cancel()`), restores the terminal cleanly, and exits with code
  `130`.
- Exit codes: `0` success, `1` runtime/network/model error, `2` invalid CLI
  arguments, `130` interrupted.

## Environment variables

| Variable | Effect |
| --- | --- |
| `MU_TOKEN` | API token used instead of the `mufold login` session (for CI). |
| `MU_API_URL` | Mu API URL for `login`, `logout`, `whoami`, and `predict --remote` (default `https://mu.revanta.bio`). |
| `MUFOLD_WEIGHTS` | Checkpoint root directory or URL (default `https://mufold.revanta.bio/v1/weights/`). |
| `TENSORFERRY_CACHE` | Set to `1` or a directory path to cache downloaded checkpoints on disk. |
| `MUFOLD_MSA_CACHE` | Directory for cached ColabFold MSAs (default `$XDG_CACHE_HOME/mufold/msa` or `~/.cache/mufold/msa`; set to `0` to disable). |
| `MMSEQS_SERVICE_HOST_URL` | Default ColabFold MMseqs2 API endpoint. |
| `HIGHPAIRFORMER_MLX` | Set to `0` on Apple Silicon to force CPU JAX instead of MLX. |
| `NO_COLOR` | Disables ANSI colors in `rich` output. |
