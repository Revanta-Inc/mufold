# mufold

mufold puts 15 biomolecular ML models and the `tmol` physics engine into one [JAX](https://docs.jax.dev) codebase. Weights load straight from safetensors, stream on demand through [tensorferry](https://github.com/Revanta-Inc/tensorferry) while XLA compiles, and cache to disk automatically.

One install runs on NVIDIA CUDA 13 GPUs (with cuEquivariance triangle kernels), Apple Silicon GPUs (via MLX and [highpairformer](https://pypi.org/project/highpairformer/)), and CPU. The folding models share one `Assembly` input and `Prediction` output format, and expose standard JAX gradients for pair-state steering and sequence design.

![mufold architecture](docs/architecture.svg)

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Models & deep dives](#models--deep-dives)
- [Batch sweeps & custom ligands](#batch-sweeps--custom-ligands)
- [De novo protein design](#de-novo-protein-design)
- [All-atom scoring & FastRelax](#all-atom-scoring--fastrelax)
- [Performance & hardware notes](#performance--hardware-notes)
- [Weights, caching & offline use](#weights-caching--offline-use)
- [Attributions](#attributions)
- [License & upstream models](#license--upstream-models)

## Install

Requires **Python 3.12+** and [uv](https://docs.astral.sh/uv/). On Apple Silicon, use the `mlx` extra to run on the Metal GPU:

```bash
# Install the `mufold` CLI globally
uv tool install "mufold[mlx,cli]"

# Or add the Python library to a project
uv add "mufold[mlx]"
```

Pick the extra for your machine (use `mufold[<extra>,cli]` for the CLI, or `mufold[<extra>]` for the library):

- **Apple Silicon (`mlx`)**: `uv tool install "mufold[mlx,cli]"` — runs folding, ESM-C, ESM2, ensembles, steering, design, and `tmol` Metal stages on MLX (`bf16` default, `precision="fp32"` supported; stages compile lazily on first call). `mpnn` and `proton_potts` run on CPU JAX; set `HIGHPAIRFORMER_MLX=0` to force CPU JAX everywhere. On 16 GB Macs, ESMFold2.1-Fast is tight because ESM-C 6B alone is ~11.8 GiB, so either start with Boltz-2 (~1.4 GB) or use the embed-then-unload pattern in the [ESMFold2 guide](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/esmfold2/README.md).
- **NVIDIA GPU, Linux `x86_64` (`cuda13`)**: `uv tool install "mufold[cuda13,cli]"` — bundles JAX with `highpairformer[cuda]` (cuEquivariance fused triangle kernels and Triton; requires CUDA 13 / PTX 9.x; ARM64 NVIDIA hosts fall back to XLA).
- **CPU only**: `uv tool install "mufold[cli]"` (or `uv add mufold` for the library).

## Quick start

### Folding from the command line

`mufold predict` folds protein sequences (`pdb:`, `uniprot:`, or raw amino acids) as well as `dna:`, `rna:`, `smiles:`, and `ccd:` ligands (pass multiple arguments for complexes). For templates, covalent bonds, local `.a3m` MSAs, mmCIF output, or batch bucketing, use the Python API below. Checkpoints stream in parallel with compilation on first run and cache in `~/.cache/tensorferry`:

```bash
# Fold human ubiquitin (76 residues) with Boltz2 (no MSA needed)
mufold predict MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG

# Or fetch directly from PDB / UniProt (with optional 1-based canonical ranges)
mufold predict pdb:1UBQ:A
mufold predict uniprot:P0CG48:1-76

# Fold a multi-chain complex (mix raw sequences, PDB chains/ranges, UniProt, DNA/RNA, and ligands)
mufold predict pdb:4HHB:A:1-80 pdb:4HHB:B:10-90 ccd:HEM

# Need an MSA-backed co-folder? Drop -m (defaults to boltz2) or pick opendde2:co with --msa
mufold predict pdb:4HHB:A:1-80 pdb:4HHB:B:10-90 -m opendde2:co --msa
```

> **Data privacy:** `--msa` (and `fetch_msas` in Python) sends protein sequences to `https://api.colabfold.com`. For proprietary sequences with MSA-based models, point `--msa-server` or `MMSEQS_SERVICE_HOST_URL` at an internal MMseqs2 server, or pass local `.a3m` files in Python.

Each CLI run writes a folder (`mufold/r-<ulid>/` by default, or `<out>/<name>/`):

```text
mufold/complex/
  run.yaml               # Validated run inputs and cached MSA paths
  result.yaml            # Status, UTC timestamps, chain summary, and ranked metrics
  a0001.bcif ... a0003.bcif          # Ranked structures (BinaryCIF; B-factors hold 0-100 pLDDT)
  a0001_pae.npz ... a0003_pae.npz    # PAE, PDE, token/atom pLDDT ([0, 1]), and token-to-chain mappings
```

Supported `--model` specs include `esmfold2:fast`, `esmfold2`, `boltz2` (the CLI default if `-m` is omitted), `opendde`, `opendde:abag`, `opendde2`, `opendde2:co`, `mol1`, `promera`, `promera2`, and the experimental ESMFold2 variants (`mufold predict --help`). See the [CLI reference](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/cli/README.md) for all flags and output schemas.

### Co-folding in Python

Every folding port takes the same `Assembly` (`Protein`, `DNA`, `RNA`, `Ligand`, `Bond`, `Modification`, `Template`) and returns ranked predictions with the same confidence fields. Calling `load_model()` returns a `Pending` handle right away so checkpoints stream in the background while XLA compiles.

Here is ubiquitin + aspirin folded with Mol-1:

```python
from mufold import Assembly, Ligand, Protein
from mufold.models import mol1
from mufold.output import write_prediction

job = Assembly([
    # or Protein.from_pdb("1UBQ")
    Protein("MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"),
    Ligand(smiles="CC(=O)Oc1ccccc1C(=O)O"),
])

with mol1.load_model() as model:
    result = mol1.predict(model, job)

best = result.samples()[result.best]
print(best.ptm, best.iptm, best.ranking_score, best.chain_plddt)

write_prediction(result, "out/ubiquitin_aspirin")
```

Exiting the `with` block unloads the model weights and frees device memory automatically (omit `with` to keep `model` loaded across repeated calls).

`result.ranking` orders sample indices best-first, so `result.samples()[result.best]` gives the top `Sample` with its `AtomArray` in `best.atoms` (call `best.atoms.to_biotite()` for Biotite interop) and per-chain pLDDT (`[0, 1]`) in `best.chain_plddt`. `write_prediction` writes `manifest.json` plus ranked `sample_<rank>.cif`, `.json`, and `.npz` files (pass `binary=True` for `.bcif`). You can also build inputs straight from UniProt or RCSB PDB: `Protein.from_uniprot("P0CG48", residues="1-76")`, `Protein.from_pdb("1UBQ", chain="A", residues="1-70")`, or `Assembly.from_pdb("4HHB", chains=("A", "B"))`.

To add MSAs, call `fetch_msas(job)` (cached on disk by default; pass `cache=False` to disable, or pass `unpaired_msa=...`). To run the same `Assembly` through another co-folder, swap in `boltz2`, `opendde`, `promera`, `promera2`, `simplefold2`, or `esmfold2` (see the [ESMFold2 guide](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/esmfold2/README.md) for the embed-then-unload pattern on memory-constrained machines). `alphafold2` is protein-only and predicts one structure per call. `bioemu2` samples protein-only conformational ensembles without confidence scores.

Shared prediction options across the diffusion folding ports:

- `recycling_steps`: extra trunk passes (`0` runs a single pass; omit to use the model's preset).
- `sampling_steps`: diffusion denoising steps (default `200`).
- `num_samples`: number of structures to sample and rank.
- `key`: integer seed (`key=0`) or explicit `jax.random.key(...)`.
- `precision`: `"bf16"` (GPU/MLX only), `"fp32"`, or `None` for the backend/model default.
- `kernel`: `"auto"`, `"highpairformer"` (CUDA/cuEquivariance on Linux `x86_64`, MLX on Apple Silicon), or `"xla"`. Set `HIGHPAIRFORMER_CUDA=0` or `HIGHPAIRFORMER_CUEQ=0` to disable individual GPU backends.
- `pad_to=PadTo(...)`: pad inputs to fixed bucket sizes to reuse compiled executables across sweeps.

## Models & deep dives

Each model package has its own README with capability matrices, checkpoint variants, and model-specific APIs.

### Structure prediction & co-folding

| Model & guide | Molecules & highlights | Weight license | Upstream |
| --- | --- | --- | --- |
| [`mufold.models.esmfold2`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/esmfold2/README.md) | Proteins, DNA/RNA, ligands, covalent bonds on frozen ESM-C 6B; release, no-MSA Fast (`esmfold2_fast`), and experimental checkpoints; steering, design (~12.5 GiB w/ ESM-C 6B) | MIT | [Biohub/esm](https://github.com/Biohub/esm) |
| [`mufold.models.boltz2`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/boltz2/README.md) | Proteins, DNA/RNA, ligands, covalent bonds, templates, B-factors, pocket/contact constraints, FK potentials, steering, design (~1.4 GB) | MIT | [jwohlwend/boltz](https://github.com/jwohlwend/boltz) |
| [`mufold.models.opendde`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/opendde/README.md) | Proteins, DNA/RNA, ligands, templates, RNA MSAs, Ab/Ag & v2 co-folding checkpoints, distance constraints, standalone TFG sampler, steering, design | Apache-2.0 (v1) / OpenDDE-v2 Community (v2) | [aurekaresearch/OpenDDE](https://github.com/aurekaresearch/OpenDDE) |
| [`mufold.models.mol1`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/mol1/README.md) | Proteins, DNA/RNA, ligands, templates, RNA MSAs, PairMixer architecture, steering, design | Apache-2.0 | [molence/Mol-1](https://github.com/molence/Mol-1) |
| [`mufold.models.promera`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/promera/README.md) | Proteins, DNA/RNA, ligands, RNA MSAs, taxonomy/epitope/distance conditioning, steering, design | MIT | [bjing2016/promera](https://github.com/bjing2016/promera) |
| [`mufold.models.promera2`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/promera2/README.md) | Proteins, DNA/RNA, ligands, RNA MSAs on frozen ESM-C 6B, 3D RoPE diffusion, PAE-only confidence (no pLDDT/PDE), steering, design | MIT | [DivergenceLabs/promera2](https://github.com/DivergenceLabs/promera2) |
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
| [`mufold.tmol`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/tmol/README.md) | Differentiable 21-term `beta2016` scoring, hydrogen/oxygen completion, rotamer packing, and Cartesian FastRelax for canonical proteins (pure JAX/NumPy/SciPy + MLX Metal stages) | Apache-2.0 | [RosettaCommons/tmol](https://github.com/RosettaCommons/tmol) |

## Batch sweeps & custom ligands

### Batch screening without recompiling (`PadTo`)

XLA compiles one executable per input tensor shape. When screening a library of complexes of varying lengths, fit a shared `PadTo` bucket once so every target reuses the same compiled executable. Set `JAX_COMPILATION_CACHE_DIR` to persist those executables across processes:

```python
from mufold import PadTo
from mufold.models import esmfold2

with esmfold2.load_model("esmfold2_fast") as model:
    bucket = PadTo.fit(jobs, featurize=esmfold2.features_for_job)
    results = [esmfold2.predict(model, job, pad_to=bucket) for job in jobs]
```

### Custom ligands and templates

For SDF/MOL2 inputs with explicit stereochemistry or protonation states, build ligands via `mufold.Component.from_mol(rdkit_mol)`. For sequence-differentiable binding affinity scoring, see [`mufold.models.nesso1`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/nesso1/README.md); for pocket/contact constraints, covalent `Bond` syntax, and templates, see the individual model guides (note that `mufold.Template` expects an explicit `residue_map` when PDB residue numbers do not match `1..L`, whereas Boltz-2's native `Template` aligns sequences with BLOSUM62).

## De novo protein design

### Differentiable binder design (Mosaic recipe)

To design a binder against a fixed target, hold the folding model's weights fixed and optimize a batch of continuous amino-acid distributions on the simplex. Contact-only hallucination often collapses when rounded to discrete amino acids. Combining hotspot-targeted `BinderTargetContact`, `WithinBinderContact`, and `InverseFoldingSequenceRecovery` (with SolubleMPNN, ProteinMPNN, or LigandMPNN) in [Mosaic](https://github.com/escalante-bio/mosaic)'s **2 : 1 : 5** weighting produces sequences that hold up on native refolding:

```python
import jax
import numpy as np
from mufold import Assembly, Protein
from mufold.design import AMINO_ACIDS, BinderTargetContact, WithinBinderContact, optimize_then_sharpen
from mufold.models import esmfold2, mpnn, opendde
from mufold.models.esmfold2.design import ESMFold2DesignLoss
from mufold.models.esmfold2.design_features import ESMFold2DesignFeatures
from mufold.models.mpnn.design import InverseFoldingSequenceRecovery

target = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
job = Assembly([Protein(target), Protein("A" * 40)])
prepared = esmfold2.features_for_job(job)
binder_rows = np.flatnonzero(prepared.token_chain_id == "B")  # second chain

model = esmfold2.load_model("esmfold2_fast")

objective = (
    2.0 * BinderTargetContact(epitope_idx=[7, 43, 69])  # target hotspot residues (0-based on target)
    + 1.0 * WithinBinderContact()
    + 5.0 * InverseFoldingSequenceRecovery(mpnn.load_model("soluble_mpnn"))
)
loss = ESMFold2DesignLoss(model, ESMFold2DesignFeatures(prepared, binder_rows), output_loss=objective)

key = jax.random.key(0)
init = jax.nn.softmax(jax.random.normal(key, (4, len(binder_rows), 20)))

design = optimize_then_sharpen(loss, init, key=key)
sequences = ["".join(AMINO_ACIDS[i] for i in row) for row in np.asarray(design.final.argmax(-1))]

# Independently refold the top candidate with a different model
refold = opendde.predict(
    opendde.load_model("opendde-v2-co"),
    Assembly([Protein(target), Protein(sequences[0])]),
)
best = refold.samples()[refold.best]
print(best.iptm, best.chain_plddt)
```

`optimize_then_sharpen` runs 75 soft APGM steps followed by up to 50 sharpening steps across all 4 designs. Run this loop on a GPU rather than CPU. Always rebuild native features and refold rounded candidates independently, because continuous mixtures can outscore concrete sequences.

More building blocks in `mufold.design`:

- **Multi-model & negative design:** Combine ESMFold2, Boltz-2, OpenDDE, Promera, Mol-1, Protenix-v2, or BioEmu2 adapters via `PooledDistogramLoss` to suppress single-model hallucination exploits. Add `OffTargetIPTM(ceiling=...)` against an off-target complex for specificity, or bound any other term with `.at_most(...)` / `.at_least(...)`. *(See each model's README for its `*DesignFeatures` / `*DesignLoss` helper.)*
- **Confidence & geometry terms:** Compose `PLDDTLoss`, `IPTMLoss`, `BinderTargetIPTM`, `IPSAE`, `BinderTargetPAE`, `WithinBinderPAE`, `pTMEnergy`, `ConfidenceScoredDesignLoss`, `HelixLoss`, `StrandLoss`, and `DistogramRadiusOfGyration`.
- **Standalone differentiable signals:** Optimize directly against binding affinity in [`mufold.models.nesso1`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/nesso1/README.md) (`affinity_of_sequence`), ESM-C sparse autoencoder features in `mufold.models.esmc` (`EsmcDesigner`), or pH-switch electrostatics in [`mufold.models.proton_potts`](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/proton_potts/README.md) (`AcidOnLoss`).

### Bayesian sequence optimization (`bayesian_optimize`)

For discrete sequence optimization with adaptive soft-to-hard continuation and Pareto Bayesian optimization, swap `optimize_then_sharpen` for `bayesian_optimize` using the exact same `loss`:

```python
from mufold.design import bayesian_optimize, stop_on_convergence

# Gradient-accelerated Pareto BO (fold vs interface, or multi-state cross-species / off-target)
res = bayesian_optimize(loss, n_steps=60, batch_size=4, key=jax.random.key(0), stop_fn=stop_on_convergence)
print(res.best_sequence, res.best_loss, len(res.pareto_front))
```

`bayesian_optimize` accepts any `StructureDesignLoss`, `Combination` (including cross-species `human + cyno` or negative design with `OffTargetIPTM`), `BatchLoss`, or custom callable, and shares `fixed_mask` and `letter_mask` semantics with `batched_simplex_APGM`. Pass `pareto=False` to optimize the scalarized weighted sum as a single objective, and `stop_fn=stop_on_convergence` (or a custom predicate) to stop early once the surrogate predicts negligible remaining improvement. Every run starts on continuous designs and moves to discrete ones once they are close to one-hot or lose little by rounding. Wrap a non-differentiable or forward-only term in `NoGrad(term)` (e.g. `grad_model + NoGrad(other_model)` or `NoGrad(other_model).at_most(...)`) to combine differentiable and forward-only models in one run without backpropagating through the wrapped term.

#### Constraints

Call `.at_most(bound)` or `.at_least(bound)` on any `OutputLoss` or `BatchLoss` to require it rather than trade it off (terms are minimized, so a floor on a score like pLDDT is an upper bound on its loss):

```python
from mufold.design import OffTargetIPTM, PLDDTLoss
from mufold.models.boltz2.design import BoltzDesignLoss

on_target = BoltzDesignLoss(
    model, on_features, on_rows,
    output_loss=2.0 * BinderTargetContact() + WithinBinderContact() + PLDDTLoss().at_most(-0.8),
)
off_target = BoltzDesignLoss(model, off_features, off_rows, output_loss=OffTargetIPTM(ceiling=0.3))

res = bayesian_optimize(on_target + off_target, n_steps=60, key=jax.random.key(0))
print(res.feasible, dict(zip(res.constraint_names, res.constraint_values)))
```

- A constraint on an `OutputLoss` reads the structure its neighbours are scored on, with no extra trunk pass. Structures are sampled once if any term, constrained or not, needs coordinates or confidence. Call `.at_most(...)` / `.at_least(...)` on a `BatchLoss` to constrain another complex or a standalone scorer.
- Each constraint gets its own Gaussian process on the raw metric and stays out of the objectives. `OffTargetIPTM`, and `TargetTemplateRMSD` with a positive `tolerance`, act as constraints without being wrapped. A constraint's weight must be positive, and only scales its penalty in the soft gradient phase; a guardrail with a zero or negative weight stays an ordinary objective.
- A design is feasible when its mean evaluation meets every bound. The result is the best feasible design, or the least violating one if none was found. The last step scores it again on fresh random draws, and `res.feasible` is `True` when the mean of those evaluations holds.
- Under `batched_simplex_APGM` the same term is the hinge `relu(term - bound)` (or `relu(bound - term)` for `.at_least`), scaled by its weight. `bayesian_optimize` also sees only that hinge when the constraint sits inside a custom loss or a function, so pass it the loss itself.

### Generative design & trajectory search (RFD4, MPNN, BioEmu2)

For backbone-first binder generation, `mufold.models.rfd4` generates conditioned all-atom complexes and composes directly with `mufold.models.mpnn` and `mufold.design.beam_search` in the same process:

```python
import jax
from mufold.design.conditions import BinderDesign, Range, Span
from mufold.models import mpnn, rfd4

condition = BinderDesign(target_atoms, binder_length=Range(50, 70), interface=(Span("A", 8, 44),))
sample = rfd4.generate(rfd4.load_model(), condition, key=jax.random.key(0))
atoms = rfd4.to_atom_array(sample)  # generated binder is chain A; target follows on chain B

inp = mpnn.from_atom_array(atoms, mpnn.DesignSettings(("A",)))
redesigned = mpnn.sample(mpnn.load_model("soluble_mpnn"), inp, key=jax.random.key(1), num_sequences=8)
print(redesigned.sequences)
```

See the individual guides for full workflows:

- [RFD4 guide](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/rfd4/README.md) — `rfd4.trajectory`, `beam_search`, `Refolded`, inverse folding, and partial diffusion.
- [MPNN guide](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/mpnn/README.md) — LigandMPNN context and side-chain packing.
- [Genie 3 guide](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/genie3/README.md) — Cα backbone diffusion and trajectory search.
- [BioEmu2 guide](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/models/bioemu2/README.md) — equilibrium ensembles and MD lag-time propagation.

## All-atom scoring & FastRelax

`mufold.tmol` implements Rosetta/Tmol's 21-term `beta2016` force field, rotamer packing (`pack_rotamers`), and Cartesian FastRelax (`fast_relax`) in pure JAX, NumPy, and SciPy with no C++ build step (plus MLX Metal stages on Apple Silicon). It supports canonical proteins, including disulfides; ligands, ions, metals, other crosslinks, non-canonical residues, and missing side-chain heavy atoms raise before scoring.

Because structure predictors output heavy atoms only, `complete_atoms` first places missing hydrogens and terminal oxygens and returns a differentiable coordinate map (`completed.builder`). For proteins with neutral histidines (such as His68 in ubiquitin), pass `residue_types` or a `tmol_residue_type` annotation to select `"HIS"` or `"HIS_D"` explicitly so protonation states are never guessed:

```python
import equinox as eqx
import jax
import jax.numpy as jnp
from mufold.atom_array import get_residue_starts
from mufold.tmol import complete_atoms, fast_relax, prepare

# Extract chain A heavy atoms from a prediction (e.g., best.atoms from a fold)
heavy_atoms = best.atoms[best.atoms.chain_id == "A"]
res_types = ["HIS" if r == "HIS" else None for r in heavy_atoms.res_name[get_residue_starts(heavy_atoms)]]
completed = complete_atoms(heavy_atoms, residue_types=res_types)
system = prepare(completed.atoms)

# Cartesian FastRelax (side-chain repacking + ramped minimization)
relaxed = fast_relax(system)
print(f"beta2016: {relaxed.initial_energy:.2f} -> {relaxed.energy:.2f}")

# Or differentiate beta2016 back to the original heavy-atom coordinates
energy_and_grad = eqx.filter_jit(
    lambda scorer, builder, xyz: jax.value_and_grad(lambda x: scorer(builder(x)))(xyz)
)
energy, grad = energy_and_grad(system.scorer, completed.builder, jnp.asarray(heavy_atoms.coord))
```

`relaxed.energy` and `energy` are in Tmol score units (`grad` is in score units per Ångström). `prepare` defaults to `score_function="beta2016"` (all 21 terms; pass `score_function="subset"` for the 11-term subset). See the [Tmol guide](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/tmol/README.md) for details on residue templates, `pack_rotamers`, and `relax`.

## Performance & hardware notes

Warm GPU runtimes measured on an **NVIDIA RTX PRO 6000 Blackwell** using `cuda13` (`precision="bf16"`, real ColabFold MSAs except single-sequence `esmfold2_fast`, 5 diffusion samples, excluding one-time cold XLA compile):

| Model (default recycles, steps, samples) | Ubiquitin (`N=76`) | Trypsin+Zn (`N=227`) | Hemoglobin (`N=746`) |
| --- | ---: | ---: | ---: |
| `esmfold2_fast` (10, 200, 5) | 0.41 s | 1.27 s | 12.05 s |
| `esmfold2` (10, 200, 5) | 0.53 s | 2.25 s | 22.80 s |
| `promera` (3, 200, 5) | 0.75 s | 1.35 s | 7.25 s |
| `boltz2` (3, 200, 5) | 0.87 s | 1.87 s | 13.01 s |
| `opendde` (9, 200, 5) | 1.00 s | 3.84 s | 33.70 s |
| `opendde2` (9, 200, 5) | 1.09 s | 5.14 s | 45.21 s |
| `mol1` (19, 200, 5) | 1.76 s | 7.25 s | 63.03 s |

Warm runtimes on an **Apple M1 Max (32c, 64 GB)** using `mlx` (`precision="bf16"`, real ColabFold MSAs except single-sequence `esmfold2_fast`, 5 diffusion samples, excluding one-time lazy compile):

| Model (default recycles, steps, samples) | Ubiquitin (`N=76`) | Trypsin+Zn (`N=227`) |
| --- | ---: | ---: |
| `esmfold2_fast` (10, 200, 5) | 8.44 s | 38.16 s |
| `promera` (3, 200, 5) | 12.00 s | 32.64 s |
| `boltz2` (3, 200, 5) | 12.27 s | 38.97 s |
| `esmfold2` (10, 200, 5) | 14.14 s | 63.37 s |
| `opendde` (9, 200, 5) | 21.21 s | 114.12 s |
| `opendde2` (9, 200, 5) | 28.40 s | 152.11 s |
| `mol1` (19, 200, 5) | 36.97 s | 181.51 s |

## Weights, caching & offline use

Public checkpoints and Tmol scoring tables stream on demand from `https://mufold.revanta.bio/v1/weights/` through [tensorferry](https://github.com/Revanta-Inc/tensorferry). **Local disk caching is enabled by default** in `$XDG_CACHE_HOME/tensorferry` (`~/.cache/tensorferry`) so later runs load locally. In ephemeral containers with tight disk limits, set `TENSORFERRY_CACHE_MAX_BYTES` to cap cache size or `TENSORFERRY_CACHE=0` to stream without writing to disk.

| Environment variable | Purpose |
| --- | --- |
| `TENSORFERRY_CACHE` | Local checkpoint cache (enabled by default in `~/.cache/tensorferry`; set to a path to redirect, or `0` to disable). |
| `TENSORFERRY_CACHE_MAX_BYTES` | Optional byte limit for the local tensorferry disk cache. |
| `MUFOLD_WEIGHTS` | Override the checkpoint root with a local directory, HTTP URL, or object-store prefix (`s3://`, `gs://`, `az://`). |
| `MUFOLD_MSA_CACHE` | Directory for cached ColabFold MSAs (enabled by default in `~/.cache/mufold/msa`; set to `0` or pass `cache=False` to disable). |
| `MMSEQS_SERVICE_HOST_URL` | Override the ColabFold MMseqs2 API endpoint (default `https://api.colabfold.com`). |
| `JAX_COMPILATION_CACHE_DIR` | Persist compiled XLA executables across processes (pairs with `PadTo` for multi-target sweeps). |
| `HIGHPAIRFORMER_MLX` | Set to `0` on Apple Silicon to disable MLX and run JAX on CPU. |

**Air-gapped clusters & private weights:** To self-host checkpoints without contacting `mufold.revanta.bio`, mirror the weights root into a local directory or private `s3://`/`gs://` bucket and set `MUFOLD_WEIGHTS`. Protenix-v2 weights are not hosted publicly; point `MUFOLD_WEIGHTS` to an authorized private root containing `protenix2/` or pass an explicit path to `protenix2.load_model(...)`.

## Attributions

mufold's design stack (loss algebra, simplex APGM, and soft-to-sharpened binder recipes) is based on [Mosaic](https://github.com/escalante-bio/mosaic) by [Escalante Bio](https://github.com/escalante-bio) (MIT License; [MOSAIC_LICENSE.txt](https://github.com/Revanta-Inc/mufold/blob/main/src/mufold/design/MOSAIC_LICENSE.txt)).

## License & upstream models

mufold's source code is licensed under the **Apache License 2.0** ([LICENSE](https://github.com/Revanta-Inc/mufold/blob/main/LICENSE)).

Ported models, parameter tables, design assets, and published checkpoints remain subject to their respective upstream licenses. Check the **Weight license** column in [Models & deep dives](#models--deep-dives) and each module's `NOTICE` and `LICENSE` files before using them commercially.
