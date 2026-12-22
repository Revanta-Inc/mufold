# mufold.models.bioemu2

All-atom protein conformational ensembles, molecular-dynamics lag-time
propagation, and differentiable sequence design based on
[BioEmu2](https://github.com/microsoft/bioemu2).

## Capabilities

| Capability | Support |
| --- | --- |
| Proteins (monomers & multimers) | Yes |
| DNA / RNA | No |
| Ligands (CCD & SMILES) | No |
| Modified residues & covalent bonds | No |
| Cyclic polymers | No |
| Protein MSAs | Yes (unpaired heteromer MSAs are cut to the shallowest one supplied) |
| RNA MSAs | No |
| Templates | No |
| Confidence (pLDDT, PAE, pTM, ipTM) | No |
| Pair-state steering | No |
| Sequence design | Yes |

BioEmu2 also supports **equilibrium and single-structure sampling modes**
(`mode="equilibrium"` / `"structure"`), **MD lag-time propagation and
trajectories** (`propagate`, `simulate_trajectory`), and **physical potentials /
FKC steering samplers**.

## Quick start

```python
from mufold import Assembly, Protein
from mufold.models import bioemu2
from mufold.output import write_prediction

model = bioemu2.load_model()  # loads in the background

job = Assembly(components=[Protein("MKLVRQ...", ids="A")])

result = bioemu2.predict(model, job, num_samples=10, mode="equilibrium", key=0)
write_prediction(result, "out/example")
```

Defaults: `recycling_steps=3` (4 passes), `sampling_steps=200`, `num_samples=1`,
`mode="equilibrium"`.

## Usage

### Dynamics propagation and trajectories

Propagate a starting structure forward by a lag time (in nanoseconds) or roll
out multi-step trajectories:

```python
from mufold.models.bioemu2 import propagate, simulate_trajectory

next_frame = propagate(model, job, x0=starting_atoms, lag_time_ns=10.0)
trajectories = simulate_trajectory(model, job, x0=starting_atoms, lag_time_ns=10.0, num_trajectory_steps=5)
```

For repeated sampling on the same sequence, call `embed(model, job)` once and
reuse the trunk embeddings via `propagate_with_embeddings` or
`simulate_trajectory_with_embeddings`.

### Sequence design

`BioEmu2DesignLoss` adapts BioEmu2 to `mufold.design` using distogram,
sampled-coordinate, MPNN recovery, and Proton-Potts objectives:

```python
from mufold.models.bioemu2.data import features_for_job
from mufold.models.bioemu2.design import BioEmu2DesignLoss
from mufold.models.bioemu2.design_features import BioEmu2DesignFeatures
from mufold.models.bioemu2.predict import load_model

pending = load_model()
design_feats = BioEmu2DesignFeatures(features_for_job(job), binder_rows)
loss = BioEmu2DesignLoss(pending.result(), design_feats, output_loss=objective)
```

### Fixed shapes and precompilation

Pass `pad_to=PadTo(...)` to reuse compiled shapes across varying input sizes,
and call `precompile(model, job, ...)` to compile ahead of execution.
