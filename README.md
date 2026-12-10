# mufold

Biomolecular structure prediction, co-folding, protein design, affinity scoring, and biophysical relaxation normally live in separate PyTorch repositories with incompatible inputs, outputs, and dependency trees. mufold ports sixteen of those models to [JAX](https://docs.jax.dev) behind one input and output contract. Every port has been verified numerically against its upstream reference. At runtime, mufold loads the released safetensors weights directly with no PyTorch dependency.

Because the ports share the same JAX layers, one installation runs on NVIDIA CUDA 13 GPUs (with cuEquivariance triangle kernels), Apple Silicon GPUs (via MLX and [highpairformer](https://pypi.org/project/highpairformer/)), and CPU. Checkpoints stream on demand through [tensorferry](https://github.com/Revanta-Inc/tensorferry) while XLA compiles, with local disk caching enabled by default. Differentiable folding ports expose standard JAX gradients for pair-state steering and sequence design.

![mufold architecture](docs/architecture.svg)

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Models & deep dives](#models--deep-dives)
- [Co-folding, affinity & batch sweeps](#co-folding-affinity--batch-sweeps)
- [Pair-state distance steering](#pair-state-distance-steering)
- [De novo protein design](#de-novo-protein-design)
- [All-atom scoring & FastRelax](#all-atom-scoring--fastrelax)
- [Performance & hardware notes](#performance--hardware-notes)
- [Weights, caching & offline use](#weights-caching--offline-use)
- [Attributions](#attributions)
- [License & upstream models](#license--upstream-models)

## Install

mufold requires **Python 3.12+** and installs cleanly with [uv](https://docs.astral.sh/uv/). On Apple Silicon Macs, start with the `mlx` extra to run folding, steering, and design natively on the Apple GPU:

```bash
# Install the `mufold` CLI globally
uv tool install "mufold[mlx,cli]"

# Or add the Python library to a project
uv add "mufold[mlx]"
```

Pick the extra for your architecture (use `uv tool install "mufold[<extra>,cli]"` for the CLI, or `uv add "mufold[<extra>]"` for the Python library):

- **Apple Silicon (`mlx`)**: `uv tool install "mufold[mlx,cli]"` — runs staged folding, ensembles, steering, and design on Metal (`bf16` default; `precision="fp16"` or `"fp32"` supported; stages compile lazily on first call). On 16 GB Macs, start with Boltz-2 (~1.4 GB) rather than ESMFold2 (~13 GB with ESM-C 6B). `mufold.tmol`, `mpnn`, `proton_potts`, `esm2`, and `esmc` run on CPU JAX; set `HIGHPAIRFORMER_MLX=0` to force CPU JAX everywhere.
- **NVIDIA GPU, Linux `x86_64` (`cuda13`)**: `uv tool install "mufold[cuda13,cli]"` — bundles current JAX with `highpairformer[cuda]` (cuEquivariance fused triangle kernels and Triton; CUDA 13 / PTX 9.x required, and ARM64 NVIDIA hosts fall back to XLA).
- **CPU only**: `uv tool install "mufold[cli]"` (or `uv add mufold` for the Python library).

## Quick start

### Protein folding from the command line

`mufold predict` folds inline canonical protein sequences as well as `pdb:` and `uniprot:` references with optional 1-based canonical ranges (pass multiple arguments for complexes). Use the Python API below for ligands, DNA/RNA, templates, local `.a3m` MSAs, mmCIF output, or batch bucketing.

To fold human ubiquitin (76 residues) from the terminal, pass its sequence or a PDB/UniProt reference directly. On first run, checkpoints stream in parallel with stage compilation and are cached in `~/.cache/tensorferry`:

```bash
# Fold ubiquitin with Boltz-2 (default, single-sequence mode)
mufold predict MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG

# Or fetch directly from PDB / UniProt (with optional 1-based canonical residue ranges)
mufold predict pdb:1UBQ:A
mufold predict uniprot:P0CG48:1-76 --msa

# Fast single-sequence folding with ESMFold2.1 Fast (~13 GB weights including ESM-C 6B)
mufold predict pdb:1UBQ:A -m esmfold2:fast

# Fold a multi-chain complex (mix raw sequences, PDB chains/ranges, and UniProt entries freely)
mufold predict pdb:4HHB:A:1-80 pdb:4HHB:B:10-90 -m opendde2:co --msa --num-samples 3 -o out --name complex
```

> **Data privacy:** `--msa` (and `fetch_msas` in Python) sends protein sequences to `https://api.colabfold.com`. For proprietary sequences, point `--msa-server` or `MMSEQS_SERVICE_HOST_URL` at an internal MMseqs2 server, or pass local `.a3m` files in Python.

Each CLI run writes a self-contained folder (`r-<ulid>/` by default, or `<out>/<name>/`):

```text
out/complex/
  run.yaml               # Validated run inputs and cached MSA paths
  result.yaml            # Status, UTC timestamps, chain summary, and ranked metrics
  a0001.bcif ... a0003.bcif          # Ranked structures (BinaryCIF; B-factors hold 0-100 pLDDT)
  a0001_pae.npz ... a0003_pae.npz    # PAE, PDE, token/atom pLDDT ([0, 1]), and token-to-chain mappings
```

Supported `--model` specs cover `boltz2` (default), `opendde`, `opendde:abag`, `opendde2`, `opendde2:co`, `mol1`, `promera`, `esmfold2`, `esmfold2:fast`, and the experimental ESMFold2 variants (`mufold predict --help`). See the [CLI reference](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/cli/README.md) for all flags and output schemas.

### Co-folding in Python

Every folding port accepts the same `Job` description (`Protein`, `DNA`, `RNA`, `Ligand`, `Bond`, `Modification`, `Template`) and returns ranked predictions with uniform confidence metrics. Calling `load_model()` on any model package returns a `Pending` handle immediately, so checkpoints stream in the background while MSAs fetch and XLA compiles. Every prediction, generation, sampling, and design entry point accepts that `Pending` handle directly (or call `.result()` if you need to inspect the loaded module):

```python
from pathlib import Path
from mufold import Job, Ligand, Protein, fetch_msas
from mufold.models import boltz2
from mufold.output import write_prediction

model = boltz2.load_model()  # streams weights in the background

job = Job(
    name="ubiquitin_aspirin",
    sequences=[
        Protein(
            "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
            ids="A",
            # Or pass a local alignment string instead of calling fetch_msas:
            # unpaired_msa=Path("ubiquitin.a3m").read_text(),
        ),
        Ligand(smiles="CC(=O)Oc1ccccc1C(=O)O", ids="B"),
    ],
)
job = fetch_msas(job, cache=True)  # optional: fetch from ColabFold MMseqs2 and cache locally

result = boltz2.predict(model, job, num_samples=5, key=0)
best = result.samples()[result.best]
print(best.ptm, best.iptm, best.ranking_score, best.chain_plddt)

write_prediction(result, "out/ubiquitin_aspirin", name="ubiquitin_aspirin")
```

`result.ranking` orders sample indices best-first, so `result.samples()[result.best]` gives the top-ranked `Sample` with its Biotite `AtomArray` in `best.atoms` and per-chain pLDDT (`[0, 1]`) in `best.chain_plddt`. `write_prediction` writes `manifest.json` plus ranked `sample_<rank>.cif`, `.json`, and `.npz` files; pass `binary=True` for `.bcif` instead. You can also construct entries directly from UniProt or RCSB PDB with 1-based canonical ranges: `Protein.from_uniprot("P0CG48", residues="1-76")`, `Protein.from_pdb("1UBQ", chain="A", residues="1-70")`, or `Job.from_pdb("4HHB", chains=("A", "B"))`.

To run the same complex through another co-folding model, swap `boltz2` for `opendde`, `mol1`, or `promera`. `esmfold2` follows the same contract but takes an explicit `esmc=` backbone so multiple variants can share one ESM-C 6B instance (see the [ESMFold2 guide](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/esmfold2/README.md)). `alphafold2` is protein-only and requires `profile="colabfold"` when passing `num_samples`. `bioemu2` samples protein-only conformational ensembles without confidence scores.

Shared prediction options across diffusion folding ports:

- `recycling_steps`: additional trunk passes (`0` runs a single pass; omit to use the model's preset, 10 for ESMFold2).
- `sampling_steps`: diffusion denoising steps.
- `num_samples`: number of structures to sample and rank.
- `key`: integer seed (`key=0`) or explicit `jax.random.key(...)`.
- `precision`: `"bf16"` (GPU/MLX only), `"fp16"` (MLX only), `"fp32"`, or `None` for the backend/model default.
- `kernel`: `"auto"`, `"highpairformer"` (CUDA/cuEquivariance on Linux `x86_64`, MLX on Apple Silicon), or `"xla"`. Set `HIGHPAIRFORMER_CUDA=0` or `HIGHPAIRFORMER_CUEQ=0` to disable individual GPU backends.
- `pad_to=PadTo(...)`: pad inputs to fixed bucket sizes to reuse compiled executables across sweeps.

## Models & deep dives

Each model package has its own README with full capability matrices, checkpoint variants, and model-specific APIs (templates, constraints, conditioning, and trajectories).

### Structure prediction & co-folding

| Model & guide | Molecules & highlights | Weight license | Upstream |
| --- | --- | --- | --- |
| [`mufold.models.boltz2`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/boltz2/README.md) | Proteins, DNA/RNA, ligands, covalent bonds, templates, binding affinity, B-factors, pocket/contact constraints, FK potentials, steering, design (~1.4 GB) | MIT | [jwohlwend/boltz](https://github.com/jwohlwend/boltz) |
| [`mufold.models.esmfold2`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/esmfold2/README.md) | Proteins, DNA/RNA, ligands, covalent bonds on frozen ESM-C 6B; release, no-MSA Fast, and experimental checkpoints; steering, design (~13 GB w/ ESM-C 6B) | MIT | [Biohub/esm](https://github.com/Biohub/esm) |
| [`mufold.models.opendde`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/opendde/README.md) | Proteins, DNA/RNA, ligands, templates, RNA MSAs, Ab/Ag & v2 co-folding checkpoints, distance constraints, TFG guidance, steering, design | Apache-2.0 (v1) / OpenDDE-v2 Community (v2) | [aurekaresearch/OpenDDE](https://github.com/aurekaresearch/OpenDDE) |
| [`mufold.models.mol1`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/mol1/README.md) | Proteins, DNA/RNA, ligands, templates, RNA MSAs, PairMixer architecture, steering, design | Apache-2.0 | [molence/Mol-1](https://github.com/molence/Mol-1) |
| [`mufold.models.promera`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/promera/README.md) | Proteins, DNA/RNA, ligands, RNA MSAs, taxonomy/epitope/distance conditioning, steering, design | MIT | [bjing2016/promera](https://github.com/bjing2016/promera) |
| [`mufold.models.alphafold2`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/alphafold2/README.md) | Protein monomers & Multimer v3 (cyclic supported), templates, DeepMind & ColabFold execution profiles | CC-BY-4.0 | [google-deepmind/alphafold](https://github.com/google-deepmind/alphafold) |
| [`mufold.models.protenix2`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/protenix2/README.md) | Proteins, DNA/RNA, ligands, templates, RNA MSAs, steering, design *(not hosted publicly; requires authorized private checkpoint)* | Proprietary / restricted | [bytedance/Protenix](https://github.com/bytedance/Protenix) |

### Conformational ensembles & generative design

| Model & guide | Capabilities | Weight license | Upstream |
| --- | --- | --- | --- |
| [`mufold.models.bioemu2`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/bioemu2/README.md) | All-atom protein equilibrium ensembles (`bioemu2-preview`, no confidence head), MD lag-time propagation (`propagate`, `simulate_trajectory`), potentials, design | MIT | [microsoft/bioemu2](https://github.com/microsoft/bioemu2) |
| [`mufold.models.rfd4`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/rfd4/README.md) | All-atom sequence/structure flow matching, motif & non-protein conditioning, inverse folding, partial diffusion, side-chain packing, trajectory search | BSD-3-Clause | [RosettaCommons/RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina) |
| [`mufold.models.genie3`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/genie3/README.md) | Unconditional and motif-conditioned Cα backbone diffusion and trajectory search | Apache-2.0 | [aqlaboratory/genie3](https://github.com/aqlaboratory/genie3) |

### Inverse folding, protein language models & affinity

| Model & guide | Capabilities | Weight license | Upstream |
| --- | --- | --- | --- |
| [`mufold.models.mpnn`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/mpnn/README.md) | Fixed-backbone sequence sampling (`protein_mpnn`, `soluble_mpnn`, `ligand_mpnn`, `ca_protein_mpnn`), side-chain packing, and `InverseFoldingSequenceRecovery` | MIT | [dauparas/LigandMPNN](https://github.com/dauparas/LigandMPNN) |
| [`mufold.models.proton_potts`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/proton_potts/README.md) | pH-aware 30-state EV6 inverse folding, protonation-state scoring, pH binder redesign (`PottsMPNNPHEngine`), differentiable `AcidOnLoss` | MIT / BSD-3-Clause | [christian-creator/ProtonPottsMPNN](https://github.com/christian-creator/ProtonPottsMPNN) |
| `mufold.models.esmc` | ESM-C 300M / 600M / 6B encoders (BF16), MLM/classification heads, sparse autoencoders (SAEs), differentiable `EsmcDesigner` | MIT | [Biohub/esm](https://github.com/Biohub/esm) |
| `mufold.models.esm2` | ESM-2 8M / 35M / 650M protein language models, differentiable in sequence | MIT | [facebookresearch/esm](https://github.com/facebookresearch/esm) |
| [`mufold.models.nesso1`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/nesso1/README.md) | Protein–ligand distogram and binding affinity prediction (built on ESM-2), differentiable in protein sequence (`affinity_of_sequence`) | Apache-2.0 | [recursionpharma/nesso](https://huggingface.co/recursionpharma/nesso) |

### Biophysical scoring & relaxation

| Module & guide | Capabilities | Parameter license | Upstream |
| --- | --- | --- | --- |
| [`mufold.tmol`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/tmol/README.md) | Differentiable 20-term `beta2016` scoring, hydrogen/oxygen completion, rotamer packing, and Cartesian FastRelax for canonical proteins (pure JAX/NumPy/SciPy) | Apache-2.0 | [RosettaCommons/tmol](https://github.com/RosettaCommons/tmol) |

## Co-folding, affinity & batch sweeps

### Binding affinity and custom ligands

Boltz-2 scores binding affinity for a single-copy, single-residue ligand (up to 128 heavy atoms; highest accuracy ≤56 heavy atoms) when you load the affinity head alongside the structure checkpoint. For SDF/MOL2 inputs with explicit stereochemistry or protonation states, build ligands via `mufold.Component.from_mol(rdkit_mol)`:

```python
from mufold.models import boltz2

model = boltz2.load_model()
aff_model = boltz2.load_model(affinity=True)

result = boltz2.predict(model, job, affinity="B", affinity_model=aff_model, key=0)
print(result.affinity)  # affinity_pred_value (log10 IC50 uM), affinity_probability_binary
```

Passing `affinity="B"` requires `affinity_model=aff_model`. See the [Boltz-2 guide](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/boltz2/README.md) for pocket and contact constraints, covalent `Bond` syntax, and templates, or the [Nesso-1 guide](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/nesso1/README.md) for sequence-differentiable affinity scoring. Note that `mufold.Template` expects an explicit `residue_map` when PDB residue numbers do not match `1..L`, whereas Boltz-2's native `Template` aligns sequences with BLOSUM62.

### Batch screening without recompiling (`PadTo`)

XLA compiles one executable per input tensor shape. When screening a library of complexes of varying lengths, fit a shared `PadTo` bucket once so every target reuses the same compiled executable. Set `JAX_COMPILATION_CACHE_DIR` to persist those executables across processes:

```python
from mufold import PadTo
from mufold.models import boltz2

model = boltz2.load_model()
bucket = PadTo.fit(jobs, featurize=boltz2.features_for_job)

results = [boltz2.predict(model, job, pad_to=bucket, key=0) for job in jobs]
```

## Pair-state distance steering

When you have experimental distance restraints from crosslinking MS, NMR, or mutagenesis, `steered_predict` guides a folding model without changing its weights. Start with `features_for_job` so `resolve_pairs` can map 1-based `(chain, residue)` positions onto the model's token axis, which expands when ligands or multiple copies are present. `steered_predict` then optimizes a regularized perturbation to the recycled pair state against your objective, releases it, and runs the normal sampler and confidence head:

```python
import jax
from mufold import Job, Protein
from mufold.design import PairContacts
from mufold.models import promera
from mufold.steering import SteeringConfig

job = Job("contacts", [Protein("ACAGKLEAGKLEAGKLEAGKLEAGKLEACA", ids="A")])
prepared = promera.features_for_job(job)

objective = PairContacts(
    prepared.resolve_pairs([(("A", 2), ("A", 29)), (("A", 8), ("A", 21))]),
    cutoff=6.0,
    contact=[True, False],
)
prediction, report = promera.steered_predict(
    promera.load_model(),
    prepared,
    objective=objective,
    key=jax.random.key(0),
    config=SteeringConfig(),
)
print(report.probabilities_after, report.sampled_pair_satisfied)
```

`report.probabilities_after` reports each pair's released distogram probability for the requested event (`contact=True` for within 6 Å, `False` for farther), and `report.sampled_pair_satisfied` checks whether the sampled coordinates actually met each cutoff.

Three practical details matter for real XL-MS and NMR restraints:

- **Distance definition & ceilings:** Protein pairs measure **Cβ–Cβ** (Cα for Gly) distances. Distogram cutoffs cap at each model's maximum finite bin: ~22 Å on Boltz-2, Promera, and Protenix-v2, versus 25+ Å on OpenDDE (prefer OpenDDE for 25–30 Å crosslinks). Use `PairDistanceRange` for interval or upper-bound restraints.
- **Compute budget:** Default `SteeringConfig()` runs up to 60 forward+backward trunk passes; reduce `steps` (e.g., `SteeringConfig(steps=10)`) for fast laptop exploration.
- **Confidence caveat:** Steering can inflate pLDDT even for incompatible restraints, so inspect per-pair satisfaction and never use steered confidence to pick between competing target hypotheses.

Supported on Boltz-2, ESMFold2, Promera, OpenDDE, Protenix-v2, and Mol-1.

## De novo protein design

### Differentiable binder design (Mosaic recipe)

To design a binder against a fixed target, hold the folding model's weights fixed and optimize a batch of continuous amino-acid distributions on the simplex. Contact-only hallucination often collapses when rounded to discrete amino acids. Combining hotspot-targeted `BinderTargetContact`, `WithinBinderContact`, and `InverseFoldingSequenceRecovery` (with SolubleMPNN, ProteinMPNN, or LigandMPNN) in [Mosaic](https://github.com/escalante-bio/mosaic)'s **2 : 1 : 5** weighting produces sequences that hold up on native refolding (see [Performance & hardware notes](#performance--hardware-notes)):

```python
import jax
import numpy as np
from mufold import Job, Protein, fetch_msas
from mufold.design import AMINO_ACIDS, BinderTargetContact, WithinBinderContact, optimize_then_sharpen
from mufold.models import boltz2, mpnn, opendde
from mufold.models.boltz2.design import BoltzDesignLoss
from mufold.models.mpnn.design import InverseFoldingSequenceRecovery

target = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
job = fetch_msas(Job("ubq_binder", [Protein(target, ids="A"), Protein("A" * 40, ids="B")]), cache=True)
prepared = boltz2.features_for_job(job)
binder_rows = np.flatnonzero(prepared.token_chain_id == "B")

objective = (
    2.0 * BinderTargetContact(epitope_idx=[7, 43, 69])  # target hotspot residues (0-based on target)
    + 1.0 * WithinBinderContact()
    + 5.0 * InverseFoldingSequenceRecovery(mpnn.load_model("soluble_mpnn"))
)
loss = BoltzDesignLoss(boltz2.load_model(), prepared.features, binder_rows, output_loss=objective)

key = jax.random.key(0)
init = jax.nn.softmax(jax.random.normal(key, (4, len(binder_rows), 20)), axis=-1)
no_cys = np.array([aa == "C" for aa in AMINO_ACIDS])  # exclude cysteines

design = optimize_then_sharpen(loss, init, key=key, letter_mask=no_cys)
sequences = ["".join(AMINO_ACIDS[i] for i in row) for row in np.asarray(design.final.argmax(-1))]

# Independently refold the top candidate with a different model and fresh seed
refold = opendde.predict(
    opendde.load_model("opendde-v2-co"),
    Job("check", [Protein(target, ids="A"), Protein(sequences[0], ids="B")]),
    key=42,
)
best = refold.samples()[refold.best]
print(best.iptm, best.chain_plddt)
```

`optimize_then_sharpen` runs 75 soft APGM steps followed by up to 50 sharpening steps across all 4 designs. Expect roughly 1 minute of compilation plus 5 minutes of optimization on a GPU; avoid running this loop on CPU. Always rebuild native features and refold rounded candidates independently, because continuous mixtures can outscore concrete sequences.

Additional design building blocks in `mufold.design`:

- **Multi-model & negative design:** Combine Boltz-2, OpenDDE, Promera, ESMFold2, Mol-1, Protenix-v2, or BioEmu2 adapters via `PooledDistogramLoss` to suppress single-model hallucination exploits. Add `OffTargetIPTM(ceiling=...)` against an off-target complex for specificity. *(OpenDDE, Promera, ESMFold2, and BioEmu2 wrap prepared inputs in a port-specific `*DesignFeatures` helper; see each model's README.)*
- **Confidence & geometry terms:** Compose `PLDDTLoss`, `IPTMLoss`, `BinderTargetIPTM`, `IPSAE`, `BinderTargetPAE`, `WithinBinderPAE`, `pTMEnergy`, `ConfidenceScoredDesignLoss`, `HelixLoss`, `StrandLoss`, and `DistogramRadiusOfGyration`.
- **Standalone differentiable signals:** Optimize directly against binding affinity in [`mufold.models.nesso1`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/nesso1/README.md) (`affinity_of_sequence`), ESM-C sparse autoencoder features in `mufold.models.esmc` (`EsmcDesigner`), or pH-switch electrostatics in [`mufold.models.proton_potts`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/proton_potts/README.md) (`AcidOnLoss`).

### Generative design & trajectory search (RFD4, MPNN, BioEmu2)

For backbone-first binder generation, `mufold.models.rfd4` generates conditioned all-atom complexes and composes directly with `mufold.models.mpnn` and `mufold.design.beam_search` in the same process:

```python
import jax
from mufold.design.conditions import BinderDesign, Range, Span
from mufold.models import mpnn, rfd4
from mufold.models.mpnn.alphabet import RESTYPE_ALPHABET

condition = BinderDesign(target_atoms, binder_length=Range(50, 70), interface=(Span("A", 8, 44),))
sample = rfd4.generate(rfd4.load_model(scan=True), condition, key=jax.random.key(0))
atoms = rfd4.to_atom_array(sample)  # generated binder is chain A; target follows on chain B

inp = mpnn.from_atom_array(atoms, mpnn.DesignSettings(design_chains=("A",), temperature=0.1))
redesigned = mpnn.sample(mpnn.load_model("soluble_mpnn"), inp, key=jax.random.key(1), num_sequences=8)
print(redesigned.strings(RESTYPE_ALPHABET))
```

For deeper workflows, see the model guides:

- [RFD4 guide](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/rfd4/README.md) — `rfd4.trajectory`, `beam_search`, `Refolded`, inverse folding, and partial diffusion.
- [MPNN guide](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/mpnn/README.md) — LigandMPNN context and side-chain packing.
- [Genie 3 guide](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/genie3/README.md) — Cα backbone diffusion and trajectory search.
- [BioEmu2 guide](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/bioemu2/README.md) — equilibrium ensembles and MD lag-time propagation.

## All-atom scoring & FastRelax

`mufold.tmol` implements Rosetta/Tmol's 20-term `beta2016` force field, rotamer packing (`pack_rotamers`), and Cartesian FastRelax (`fast_relax`) in pure JAX, NumPy, and SciPy with no C++ build step. It supports canonical, disulfide-free proteins only; ligands, ions, metals, disulfides, non-canonical residues, and missing side-chain heavy atoms raise before scoring.

Because structure predictors output heavy atoms only, `complete_atoms` first places missing hydrogens and terminal oxygens and returns a differentiable coordinate map (`completed.builder`). For proteins with neutral histidines, such as His68 in ubiquitin, pass `residue_types` or a `tmol_residue_type` annotation to select `"HIS"` or `"HIS_D"` explicitly so protonation states are never guessed:

```python
import equinox as eqx
import jax
import jax.numpy as jnp
from biotite.structure import get_residue_starts
from mufold.tmol import complete_atoms, fast_relax, prepare

# Extract chain A heavy atoms from a prediction (e.g., best.atoms from a fold)
heavy_atoms = best.atoms[best.atoms.chain_id == "A"]
res_types = ["HIS" if r == "HIS" else None for r in heavy_atoms.res_name[get_residue_starts(heavy_atoms)]]
completed = complete_atoms(heavy_atoms, residue_types=res_types)
system = prepare(completed.atoms, score_function="beta2016")

# Cartesian FastRelax (side-chain repacking + ramped minimization)
relaxed = fast_relax(system)
print(f"beta2016: {relaxed.initial_energy:.2f} -> {relaxed.energy:.2f}")

# Or differentiate beta2016 back to the original heavy-atom coordinates
energy_and_grad = eqx.filter_jit(
    lambda scorer, builder, xyz: jax.value_and_grad(lambda x: scorer(builder(x)))(xyz)
)
energy, grad = energy_and_grad(system.scorer, completed.builder, jnp.asarray(heavy_atoms.coord))
```

`relaxed.energy` and `energy` are in Tmol score units (`grad` is in score units per Ångström). Note that `prepare` defaults to `score_function="subset"` (10 terms); pass `score_function="beta2016"` for the full 20-term force field and `fast_relax`. See the [Tmol guide](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/tmol/README.md) for details on residue templates, `pack_rotamers`, and `relax`.

## Performance & hardware notes

Representative warm GPU runtimes measured on an **NVIDIA RTX PRO 6000 Blackwell** using the `cuda13` extra (`precision="bf16"`, real ColabFold MSAs except single-sequence `esmfold2_fast`, 5 diffusion samples, excluding one-time cold XLA compile):

| Model (default recycles, steps, samples) | Ubiquitin (`N=76`) | Trypsin+Zn (`N=227`) | Hemoglobin (`N=746`) |
| --- | ---: | ---: | ---: |
| `esmfold2_fast` (20, 200, 5) | 0.41 s | 1.27 s | 12.05 s |
| `esmfold2` (20, 200, 5) | 0.53 s | 2.25 s | 22.80 s |
| `promera` (3, 200, 5) | 0.75 s | 1.35 s | 7.25 s |
| `boltz2` (3, 200, 5) | 0.87 s | 1.87 s | 13.01 s |
| `opendde` (9, 200, 5) | 1.00 s | 3.84 s | 33.70 s |
| `opendde2` (9, 200, 5) | 1.09 s | 5.14 s | 45.21 s |
| `mol1` (19, 200, 5) | 1.76 s | 7.25 s | 63.03 s |

Warm runtimes on an **Apple M1 Max (32c, 64 GB)** using the `mlx` extra (`precision="bf16"`, real ColabFold MSAs except single-sequence `esmfold2_fast`, 5 diffusion samples, excluding one-time lazy compile):

| Model (recycles, steps, samples) | Ubiquitin (`N=76`) | Trypsin+Zn (`N=227`) |
| --- | ---: | ---: |
| `esmfold2_fast` (20, 200, 5) | 8.44 s | 38.16 s |
| `promera` (3, 200, 5) | 12.00 s | 32.64 s |
| `boltz2` (3, 200, 5) | 12.27 s | 38.97 s |
| `esmfold2` (20, 200, 5) | 14.14 s | 63.37 s |
| `opendde` (9, 200, 5) | 21.21 s | 114.12 s |
| `opendde2` (9, 200, 5) | 28.40 s | 152.11 s |
| `mol1` (19, 200, 5) | 36.97 s | 181.51 s |

For differentiable binder design, we compared contact-only NLL against the Mosaic 2:1:5 recipe with MPNN recovery on TrkA (101-aa target + 50-aa binder, 75+50 steps, ~318 s on CUDA excluding compile). The Mosaic recipe reached a native Boltz-2 refold **ipTM of 0.719**, binder mean Cα **pLDDT of 67.5**, and **0 interface clashes (<2 Å)**. On the same budget, contact-only NLL reached ipTM 0.386, pLDDT 35.9, and 3 clashes.

## Weights, caching & offline use

Public checkpoints and Tmol scoring tables stream on demand from `https://mufold.revanta.bio/v1/weights/` through [tensorferry](https://github.com/Revanta-Inc/tensorferry). **Local disk caching is enabled by default** in `$XDG_CACHE_HOME/tensorferry` (`~/.cache/tensorferry`) so subsequent runs load locally without re-downloading. In ephemeral containers with limited disk space, set `TENSORFERRY_CACHE_MAX_BYTES` to cap cache size or `TENSORFERRY_CACHE=0` to stream without writing to disk.

| Environment variable | Purpose |
| --- | --- |
| `TENSORFERRY_CACHE` | Local checkpoint cache (enabled by default in `~/.cache/tensorferry`; set to a path to redirect, or `0` to disable). |
| `TENSORFERRY_CACHE_MAX_BYTES` | Optional byte limit for the local tensorferry disk cache. |
| `MUFOLD_WEIGHTS` | Override the checkpoint root with a local directory, HTTP URL, or object-store prefix (`s3://`, `gs://`, `az://`). |
| `MUFOLD_MSA_CACHE` | Directory for cached ColabFold MSAs (enabled by default in the CLI in `~/.cache/mufold/msa`; opt-in in Python via `cache=True` or setting this variable; set to `0` to disable). |
| `MMSEQS_SERVICE_HOST_URL` | Override the ColabFold MMseqs2 API endpoint (default `https://api.colabfold.com`). |
| `JAX_COMPILATION_CACHE_DIR` | Persist compiled XLA executables across processes (pairs with `PadTo` for multi-target sweeps). |
| `HIGHPAIRFORMER_MLX` | Set to `0` on Apple Silicon to disable MLX and run JAX on CPU. |

**Air-gapped clusters & private weights:** To self-host checkpoints without contacting `mufold.revanta.bio`, mirror the weights root into a local directory or private `s3://`/`gs://` bucket and set `MUFOLD_WEIGHTS`. Protenix-v2 weights are not hosted publicly; point `MUFOLD_WEIGHTS` to an authorized private root containing `protenix2/` or pass an explicit path to `protenix2.load_model(...)`.

## Attributions

mufold is heavily inspired by [Mosaic](https://github.com/escalante-bio/mosaic) by [Escalante Bio](https://github.com/escalante-bio), whose pure JAX/Equinox architecture enabled mufold's composable design stack—including its loss algebra, simplex APGM optimization, soft-to-sharpened binder recipes (MIT License; [MOSAIC_LICENSE.txt](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/design/MOSAIC_LICENSE.txt).

## License & upstream models

mufold's source code is licensed under the **Apache License 2.0** ([LICENSE](https://github.com/Revanta-Inc/mufold/blob/main/LICENSE)).

Ported models, parameter tables, design assets, and published checkpoints remain subject to their respective upstream licenses. Check the **Weight license** column in [Models & deep dives](#models--deep-dives) and each module's `NOTICE` and `LICENSE` files before using its assets in commercial or production workflows.
