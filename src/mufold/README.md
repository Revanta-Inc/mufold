# mufold

The pieces shared by the model ports in this repository.

[`steering.py`](steering.py) optimizes pair-state offsets through one native
trunk pass, then releases them before sampling. See the [steering API and
validation](../../docs/steering.md) for the six supported ports, objectives,
distance conventions, and confidence limitations.

`benchmark.py` runs design benchmark sweeps with isolated cold and warm caches
and times the gradient step inside each child process.

Framework-level code lives here: the checkpoint loader and converter, the
parameter-layout-preserving layers, and the triangle kernels with their
cuEquivariance dispatch. So do modules named after a checkpoint lineage that
more than one port loads — promera and Boltz-2 share Boltz's torch layers
verbatim, so those layers are written once here and re-exported by both.

**The rule for what belongs here:** anything named after a single reference's
checkpoint stays in that port. A layer moves into `mufold` when a second port
loads the same torch module under the same name, because then the two must agree
bit for bit anyway.

## Layers

| | |
| --- | --- |
| `nn/linear.py`, `nn/norm.py`, `nn/embedding.py` | `Linear`, `LayerNorm`, `Embedding`, stored `(out, in)` as torch does |
| `nn/attention.py` | Multi-head attention and the windowed variant used on atom sequences |
| `nn/triangle.py`, `nn/trimul.py` | Triangle attention and the triangle multiplicative update (AF3 Alg. 11–14) |
| `nn/kernels.py` | `kernel="auto" \| "xla" \| "highpairformer"` dispatch |
| `nn/transition.py`, `nn/msa.py` | SwiGLU transition, outer product mean, pair-weighted averaging |
| `nn/conditioning.py`, `nn/diffusion_transformer.py` | Adaptive-norm conditioning and the diffusion transformer |
| `nn/atoms.py` | Atom windows, atom↔token maps as gathers and segment sums |
| `nn/scan.py` | Rolled loops over identical blocks, with checkpoint-compatible parameters |
| `nn/recycling.py` | `RecyclingState`, a trunk's recycled carry, with its start; `recycle`, the recycling loop, which under `stop_gradient` differentiates only the last pass so the earlier ones store no residuals |
| `nn/precision.py` | `autocast`, mixed precision the way torch's does it, at trace time; `Precision`, the named `"fp32"`/`"bf16"` option |
| `nn/stages.py` | A forward pass as a few separately compiled stages, compiled concurrently and cached by signature |
| `geometry.py` | Rigid-body geometry for AF3-style diffusion samplers |

OpenDDE, Protenix, ESMFold2, Boltz-2, Promera and Nesso use `nn/stages.py` for
compilation. Each of their `inference` modules exposes `compilation_cache`:
`len(compilation_cache)` counts cached signatures, `compilation_cache.history()`
returns their cold compilation costs, and `compilation_cache.clear()` resets both.
Records contain `stage_seconds` in native stage order (`None` for a skipped
stage), `wall_seconds` including lowering, and the allocated `token_count`.
The cache holds executables, with model weights supplied at execution time;
shape-only and loaded models share them. Stage boundaries, precision scopes and
compiler options remain defined by each port.

`kernel="auto"` prefers `highpairformer` (which dispatches to CUDA, cuEquivariance,
or Apple Silicon MLX depending on the device) and falls back to XLA. An explicit
choice that cannot be honored raises rather than silently degrading; the XLA path
is the parity baseline everywhere.

`nn.transition.pack_transitions(model)` optionally assembles SwiGLU input
projections once before rolled loops. It composes with `nn.scan.prestack` in
either order. TensorFerry loads the original `fc1.weight`/`fc2.weight` keys
directly into the packed runtime allocation; checkpoints retain their native
layout. BioEmu2 uses this preparation in its standard loader.

## AlphaFold3-architecture layers

The layers OpenDDE and Protenix-v2 share are their own package,
[`mufold.nn.alphafold3`](nn/alphafold3/README.md): their names follow Protenix's torch
modules and collide with the Boltz-lineage layers above.

## Loading checkpoints

```python
import equinox as eqx, jax
from mufold.convert import load_weights

shape = eqx.filter_eval_shape(Module, ...)  # the tree, unallocated
model = load_weights(shape, "model.safetensors")  # filled straight from the file
```

No mapping table: every Equinox module and field is named after its torch
counterpart, so a parameter's pytree path renders exactly as its `state_dict`
key. A rename on either side fails loudly as a missing key rather than quietly
loading the wrong tensor. Shape disagreements are always errors; `strict=False`
relaxes only the missing/unexpected key checks. `prefix` selects a submodule out
of a whole-model checkpoint.

`convert/torchzip.py` reads torch checkpoint ZIPs without importing torch, which
is what lets most conversions run with no torch installed.

`weights.path()` and `weights.repo_path()` resolve files under
`$MUFOLD_WEIGHTS`, defaulting to `https://mufold.revanta.bio/v1/weights/`. Both use the same
root, including for tests and scripts. Set the variable to a local directory
or another URL to override it.

[TensorFerry](https://github.com/Revanta-Inc/tensorferry) loads the resolved checkpoints;
`TENSORFERRY_CACHE` controls local caching. Storage helpers (`exists`, `is_url`,
`join`) live in TensorFerry, and NPZ stores use `tensorferry.load_arrays()` directly.

## Data

| | |
| --- | --- |
| `job.py` | Unified `Assembly`, `Protein`, `DNA`, `RNA`, `Ligand` shared across all 7 folding ports (re-exported from `mufold`) |
| `api.py` | Fold API documents: `prepare_prediction` builds an `Assembly` from a `PredictionJobInput`, `write_result` writes ranked samples and returns the `PredictionResult`; shared by `mufold predict` and the fold worker |
| `requests.py` | Shared `Bond`, `Modification`, `Entity`, `InputCapabilities`, and chain-ID / component helpers |
| `templates.py` | Shared `Template` (`Template.from_file`, `Template.from_bytes`) and residue placement rules across template-capable ports |
| `ccd.py` | Chemical Component Dictionary (`ConformerStore`, `Component.from_smiles`/`from_mol`/`from_cif`) |
| `msa.py` | A3M/FASTA parsing and cross-port `pairing_key` extraction |
| `msa_server.py` | Client for the ColabFold MMseqs2 service and `fetch_msas(job)` |
| `cif.py` | mmCIF categories, and `cif_file`, the file assembly, shared by every port's structure writer |
| `structure.py` | Host-side structure preparation: add or strip terminal protein oxygens |

## Prediction results

Diffusion folding ports share `recycling_steps`, `sampling_steps`, `num_samples`,
`key`, `kernel`, and `precision` controls on `predict`. Counts override those in
the native `sampler` or `cfg`; omitted values retain each model's defaults.
Advanced noise schedules, steering, and language-model options remain native.
`key` accepts a JAX key or an integer seed (`key=7` is `key=jax.random.key(7)`).
Supplied JAX keys retain each port's existing random streams. AF2 and Nesso also
accept `key`, deriving a host seed for their native featurization pipelines;
AF2's reference-compatible `seed` option remains available separately.
`kernel` sets the triangle kernels together; native per-kernel overrides remain
available. `precision=None` retains the port's default and device restrictions.

Folding ports, including BioEmu2, implement `prediction.StructurePrediction`: `samples()`
returns shared `Sample` objects in sampling order, `n_sample` counts them,
`ranking` holds sample indices best first, and `best` is the first index.
Use `result.samples()[result.best]` for the top structure. AF2 returns one sample
with ranking `[0]`; ranking across AF2 models remains separate. Native result
fields and summaries stay available.

`result.distogram_distribution` exposes a shared `DistanceDistribution` in all
folding ports and Nesso: native `logits`, representative `bins`, training
`boundaries`, `token_mask`, `token_index`, and the native `atom_token` map.
`probabilities` applies softmax to `logits`; `pair_mask` is the outer product of
the token mask. Original arrays and
gradient paths remain intact, including on `StructureOutput` in design.
Missing heads return None; unknown distance layouts retain None bins/boundaries
(BioEmu2 preview). AF2 exposes its actual boundaries without inventing outer
bin representatives. Nesso's merged distogram keeps the original token axis;
its refine and affinity crop masks remain separate native outputs.
Design views require native training boundaries; derived pool distributions
with a non-distance disagreement bin retain their existing design fields.

## Exporting structures

```python
from mufold.output import write_prediction

manifest = write_prediction(result, "out/complex", name="complex")
manifest.path  # out/complex/manifest.json
manifest.samples[0].index  # original sample index of the best structure
manifest.samples[0].structure  # its sample_0.cif
```

Pass `binary=True` to `write_prediction` to write the ranked structures as `sample_<rank>.bcif`.

All folding ports use this exporter. Each rank gets a CIF, a compressed NPZ
with atom/token pLDDT ([0, 1]), token identity/mapping and available PAE/PDE in
Angstroms, and a JSON summary with the same scores as `result.yaml`. Both
`plddt` and `chains[id].plddt` use 0–100. Each entry in `chain_pairs` names
the `aligned` and `scored` chains. Native confidence tables stay under
`native`. Job-wide metadata includes Boltz affinity results. The manifest records ranks,
original sample indices and relative artifact paths. NPZ arrays require no
pickle. Coordinates include each port's native repairs, and CIFs retain bonds.

For a single structure or generated backbone, use `mufold.cif.write_cif(atoms, path)`
for text mmCIF or `mufold.cif.write_bcif(atoms, path)` for BinaryCIF. Both accept
a filesystem path or an open stream (`StringIO` for mmCIF, `BytesIO` for BinaryCIF)
and leave caller-owned streams open. The entry name defaults to the filename stem
for a path or `"structure"` for a stream. Use `name=` to override it. The atoms need a
`mol_type` annotation (`protein`, `dna`, `rna` or `ligand`), which predictions have
and structures read from a file do not.

For a structure that needs terminal oxygen completion before force-field
preparation, call `add_terminal_oxygens` explicitly on its atom array:

```python
from mufold.cif import write_cif
from mufold.structure import add_terminal_oxygens

sample = result.samples()[result.best]
prepared = add_terminal_oxygens(sample.atoms)
write_cif(prepared, "prepared.cif")
```

Both this helper and `mufold.structure.strip_terminal_oxygens(atoms)` return
independent `AtomArray` copies. Adding fills missing OXT atoms at free
protein C termini; supply bonds to identify caps and cycles. Prediction
confidence arrays and atom-to-token mappings still describe the original
output. See [structure.py](structure.py) for geometry and annotation rules.

Models without confidence heads return `None` for atom/token pLDDT and omit
those arrays from exported NPZs. The shared sample builder leaves the B-factor
annotation absent and the summary omits missing scores. BioEmu2 retains
sampling order instead of inventing a confidence ranking.

## Design

`design/` is the batch-native sequence optimization layer: composable
per-structure objectives and accelerated projected gradient minimization.

```python
from mufold.design import batch_value_and_grad, batched_simplex_APGM, simplex_APGM
```

It exports the loss contract (`BatchLoss`, `OutputLoss`, `StructureOutput`) and
ready-made terms — `BinderTargetContact`, `WithinBinderContact`,
`BinderTargetPAE`, `TargetBinderPAE`, `WithinBinderPAE`, `PLDDTLoss`,
`IPTMLoss`, `pTMEnergy` — plus `optimize_then_sharpen`. Model weights stay
fixed; only the amino-acid probabilities are differentiated.

`WithinBinderPAE(target=6.0)` uses `max(0, mean_pae - target)` in Å, with
zero loss and gradient at or below the target. The mean zeros the diagonal
and divides by the square of the real binder length; `bb_pae` reports that
raw mean. Set `target=0` to minimize mean PAE directly.

`PooledDistogramLoss(members, names=names, output_loss=objective)` routes
compatible contacts through a common distogram, structure/confidence terms
through native member outputs, and sequence terms once. `loss.routing` shows
the result.

`ConfidenceScoredDesignLoss(source, confidence, mapping, output_loss=objective)`
combines one adapter's sampled geometry/distogram with another adapter's
confidence outputs. `ProteinAtomMapping(source_job, confidence_job)` matches
canonical proteins by chain/residue identity and atom name, including dynamic
rounded sequence topology. BioEmu2 and ESMFold2 implement the shared
`atom_layout(state)` interface used by this mapping. Confidence coordinates are
stopped; direct sequence gradients through the evaluator remain live, and
source geometry terms retain their explicit gradient policy. Both trunks run
once, the evaluator's sampler is skipped, and source batching/sample averaging
is retained. The complete objective belongs on the wrapper; the members' own
terms are ignored. These are transferred estimates requiring separate
calibration, and both jobs must have matching initial sequences and selections.
See [the BioEmu2 example](models/bioemu2/README.md#transferred-confidence).

## Inverse folding and sequence pools

`mufold.design.InverseFolding` composes an inverse-folding sampler into a
sequence pool for `Refolded` and `Refolded.resample`:

```python
from mufold.design import InverseFolding, Refolded

designer = InverseFolding(sampler, num_sequences=4, include_original=True)
oracle = Refolded(designer, fold_loss)
```

Calling `designer(sample, key=key)` returns `DesignedSequence` with `.sequence`
and `.aux` metrics. `Refolded` retains the winning sequence's metrics automatically.

The shared `SequenceSampler` protocol is
`sampler(sample, *, key, num_sequences) -> DesignedSequence`. Backends return
`[num_sequences,L,20]` sequences in the shared alphabet, plus a mapping of
floating per-draw metrics. Missing log probabilities become NaN. The designer
owns pool sizing, optional original-sequence inclusion, and metric composition;
it imports no concrete models. Its default `include_original=False` supports
backbone-only generators. With True, `sample.sequence[L,20]` is prepended and
wins reward ties, with NaN metrics because it was not sampled by the backend.

Model packages provide samplers and generator-specific input adapters:

- `mufold.models.rfd4.RFD4SequenceSampler(model, run, cfg=..., guidance=...)` owns native
  latent diffusion on fixed CA anchors. Its `sample_structures` method also
  returns decoded structures with matching sequences and export metadata.
- `mufold.models.mpnn.MPNNSequenceSampler(model, adapter, temperature=0.1)` owns MPNN
  sampling, alphabet conversion, and decoding log probabilities. All draws
  share one encoder invocation.
- `mufold.models.rfd4.MPNNAdapter(run)` supplies full N/CA/C/O input geometry;
  `mufold.models.genie3.search.MPNNAdapter(run)` supplies CA-only geometry. Both retain
  fixed motifs and target identities while selecting the reward's design rows.

See the [RFD4](models/rfd4/README.md#binder-and-motif-search) and
[Genie3](models/genie3/README.md) search examples.
