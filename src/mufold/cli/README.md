# mufold.cli

Command-line interface for MuFold.

## Quick start

```bash
mufold predict AAAAAAAA
```

Folds the sequence with Boltz-2, without an MSA (pass `--msa` to search one),
and writes the run to a new folder:

```text
mufold/r-01j9x5q7y2k8m4p6v9w0z3b5c7/
  run.yaml
  result.yaml
  a0001.bcif
  a0001_pae.npz
```

Also runnable as `python -m mufold.cli`.

## `mufold predict`

```text
mufold predict SEQUENCE [SEQUENCE ...] [OPTIONS]
```

Each `SEQUENCE` is a component: a protein (`<seq>`, `protein:<seq>`,
`uniprot:<accession>[:<range>]`, or `pdb:<id>[:<chains>][:<range>]`),
`dna:<seq>`, `rna:<seq>`, `smiles:<smiles>`, or `ccd:<code[,code...]>`.
Ranges are 1-based and inclusive (`1-76`, `25-`, `1-50,80-150`). Several arguments
fold as a complex.

| Option | Default | Description |
| --- | --- | --- |
| `-m, --model SPEC` | `boltz2` | Model; see [Models](#models). |
| `-o, --out DIR` | `mufold` | Folder for the run folders. |
| `--name NAME` | `r-<lowercase ULID>` | Run folder name. |
| `--weights SOURCE` | `$MUFOLD_WEIGHTS` | Checkpoint path or URL. |
| `--msa` | off | Search MSAs on the ColabFold MMseqs2 server, cached on disk. |
| `--msa-server URL` | `$MMSEQS_SERVICE_HOST_URL` | MMseqs2 server (default `https://api.colabfold.com`). |
| `--recycling-steps N` | model preset | Extra trunk passes (`0` runs one). |
| `--sampling-steps N` | model preset | Diffusion steps. |
| `--samples N` | `1` | Samples to generate, ranked best first. |
| `--seed INT` | `0` | Random seed. |
| `--precision MODE` | `auto` | `auto`, `bf16` or `fp32`. |
| `--kernel BACKEND` | `auto` | Triangle kernels: `auto`, `highpairformer` or `xla`. |
| `--no-progress` | off | One-line logs instead of progress bars (the default off a terminal). |
| `-q, --quiet` | off | Print errors only. |
| `--remote` | off | Run on the Mu API; see [Remote runs](#remote-runs). |
| `--api-url URL` | `$MU_API_URL` | Mu API (default `https://mu.revanta.bio`). |

```bash
# A complex with OpenDDE v2 (co), MSAs and 3 samples
mufold predict MKTAYIAKQRQISFVKSHFSRQ GSLVQKTR -m opendde2:co --msa --samples 3

# Sequences from PDB and UniProt
mufold predict pdb:1UBQ:A:1-70 uniprot:P0CG48:1-76 --msa

# On the Mu API, after `mufold login`
mufold predict MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLE --remote
```

### Remote runs

With `--remote`, the same `run.yaml` runs as a job on the Mu API. `result.yaml`
is the job as the API returns it, and the finished files are downloaded under
the names a local run uses.

- Ctrl-C cancels the job. After an error, the CLI prints the address of the
  job's page.
- Rerunning with `--name <run folder>` within 24 hours picks up the same job,
  unless it failed or was canceled.
- With `--msa`, MSAs are kept in the organization's files, so MSAs anyone in the
  organization searched before are reused.
- `--weights`, `--precision` and `--kernel` apply to local runs only.

## `mufold login`, `logout`, `whoami`

```text
mufold login [--api-url URL] [--no-browser]
mufold logout [--api-url URL]
mufold whoami [--api-url URL]
```

`mufold login` shows a link and a code to approve in the browser. The session
is kept in `$XDG_CONFIG_HOME/mufold/credentials.json` (by default under
`~/.config`) and lasts up to 90 days, or 30 days without use. `logout` ends it;
`whoami` shows the account and organization. For CI, set `MU_TOKEN` to an API
token instead.

## Models

| `--model` | Model | MSA |
| --- | --- | --- |
| `boltz2` *(default)* | Boltz-2 | yes |
| `bioemu2` | BioEmu-2 protein ensembles, without confidence scores | yes |
| `opendde` | OpenDDE v1 | yes |
| `opendde:abag` | OpenDDE v1 (Ab/Ag) | yes |
| `opendde2` | OpenDDE v2 | yes |
| `opendde2:co` | OpenDDE v2 (co) | yes |
| `mol1` | Mol-1 | yes |
| `promera` | Promera | yes |
| `promera2` | Promera-2 (score_a52k) | yes |
| `promera2:score-a52k` | Promera-2 Score A52k | yes |
| `promera2:score-a40k` | Promera-2 Score A40k | yes |
| `promera2:score-b40k` | Promera-2 Score B40k | yes |
| `promera2:score-c40k` | Promera-2 Score C40k | yes |
| `promera2:design-50k` | Promera-2 Design 50k | yes |
| `promera2:design-54k` | Promera-2 Design 54k | yes |
| `esmfold2` | ESMFold2.1 | yes |
| `esmfold2:fast` | ESMFold2.1 Fast | no |
| `esmfold2:experimental` | ESMFold2 Experimental | yes |
| `esmfold2:experimental-fast` | ESMFold2 Experimental Fast | no |
| `esmfold2:experimental-cutoff2025` | ESMFold2 Experimental (2025) | yes |
| `esmfold2:experimental-fast-cutoff2025` | ESMFold2 Experimental Fast (2025) | no |

Protenix-v2 needs a private checkpoint and is only available from Python, in
`mufold.models.protenix2`.

## Outputs

Each run writes a folder `<out>/<name>/`:

```text
run.yaml        the job input, as the Mu API takes it
result.yaml     the job, with each sample's scores
a0001.bcif      structures, best first; B-factors hold pLDDT (0 when the model has no pLDDT head)
a0001_pae.npz   whichever confidence arrays the model outputs (PAE, pLDDT, PDE)
msa/            MSAs, with --msa
```

`run.yaml` and `result.yaml` refer to files relative to the run folder, so the
folder can be moved. A new `--out` folder gets a `.gitignore` that keeps it out
of git.

Each sample in `result.yaml` has the scores its model gives:

```yaml
rank: 0               # best sample
plddt: 91.2
ptm: 0.88
iptm: 0.81
min_ipsae: 0.66       # the lower direction; two polymer chains only
chains:
  A: {plddt: 92.1, ptm: 0.90}
  B: {plddt: 88.0, ptm: 0.85}
chain_pairs:
  - {aligned: A, scored: B, ipsae: 0.74, iptm: 0.81, min_pae: 1.9}
  - {aligned: B, scored: A, ipsae: 0.66, iptm: 0.79, min_pae: 2.1}
```

ipSAE (Dunbrack 2025) is computed from the PAE with a 10 Å cutoff. The summary
printed at the end lists these scores per sample, and with three or more chains
the top sample's ipSAE between every two chains.

## Progress

Progress goes to `stderr`, so `stdout` stays clean. Weights download, MSAs are
searched and stages compile at the same time:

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

Remote runs show Job and Download rows instead of Weights and Compile.

Exit codes: `0` success, `1` error, `2` invalid arguments, `130` interrupted
(Ctrl-C).

## Environment variables

| Variable | Effect |
| --- | --- |
| `MU_TOKEN` | API token to use instead of a `mufold login` session. |
| `MU_API_URL` | Mu API (default `https://mu.revanta.bio`). |
| `MUFOLD_WEIGHTS` | Checkpoint folder or URL (default `https://mufold.revanta.bio/v1/weights/`). |
| `TENSORFERRY_CACHE` | `1` or a folder, to cache downloaded checkpoints on disk. |
| `MUFOLD_MSA_CACHE` | MSA cache folder (default `$XDG_CACHE_HOME/mufold/msa`); `0` turns it off. |
| `MMSEQS_SERVICE_HOST_URL` | Default MMseqs2 server. |
| `HIGHPAIRFORMER_MLX` | `0` runs on the CPU instead of MLX on Apple Silicon. |
| `NO_COLOR` | Turns off colors. |
