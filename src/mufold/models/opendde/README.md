# mufold.models.opendde

All-atom biomolecular co-folding with diffusion, distance constraints and
confidence scoring based on [OpenDDE](https://github.com/aurekaresearch/OpenDDE).

## Capabilities

| Capability | Support |
| --- | --- |
| Proteins (monomers & multimers) | Yes |
| DNA / RNA | Yes |
| Ligands (CCD & SMILES) | Yes |
| Modified residues & covalent bonds | Yes |
| Cyclic polymers | Yes |
| Protein MSAs | Yes |
| RNA MSAs | Yes |
| Templates | Yes |
| Confidence (pLDDT, PAE, pTM, ipTM) | Yes |
| Pair-state steering | Yes |
| Sequence design | Yes |

OpenDDE also supports **antibody–antigen and v2 co-folding checkpoints**
(`opendde-v1`, `opendde-v1-abag`, `opendde-v2`, `opendde-v2-co`) and **v2 distance
constraints** (`PairDistanceConstraint`, `SiteDistanceConstraint`).

`mufold.models.opendde.tfg` is a standalone TFG guided sampler for contact and
epitope restraints. `predict` does not use it: call `guided_sample_diffusion` with
your own denoiser.

## Quick start

```python
from mufold import Assembly, Ligand, Protein
from mufold.models import opendde
from mufold.output import write_prediction

model = opendde.load_model("opendde-v2-co")  # loads in the background

job = Assembly(
    components=[
        Protein("MKLVRQ...", ids="A"),
        Ligand(smiles="CC(=O)Oc1ccccc1C(=O)O", ids="B"),
    ],
)

result = opendde.predict(model, job, num_samples=5, key=0)
best = result.samples()[result.best]
print(best.ptm, best.iptm, best.ranking_score)

write_prediction(result, "out/example")
```

Defaults: `recycling_steps=9` (10 passes), `sampling_steps=200`, `num_samples=5`.

## Usage

### Checkpoints

Pass a catalog name to `opendde.load_model(...)`:
- `"opendde-v1"` (default) — general v1 checkpoint
- `"opendde-v1-abag"` — antibody–antigen v1 checkpoint
- `"opendde-v2"` — 512-channel v2 checkpoint with distance-constraint conditioning
- `"opendde-v2-co"` — v2 co-folding checkpoint

### Distance constraints and steering

- **Distance constraints (v2)**: pass `distance_constraint=DistanceConstraint(...)`
  built from `PairDistanceConstraint` / `SiteDistanceConstraint` (`mufold.models.opendde`).
- **Pair-state steering**: call `opendde.steered_predict(model, job, objective=...)`.

### Sequence design

Build design features from a prepared job and pass them to the loss:

```python
from mufold.models.opendde import features_for_job, load_model
from mufold.models.opendde.design import OpenDDEDesignLoss
from mufold.models.opendde.design_features import OpenDDEDesignFeatures

pending = load_model()
design_feats = OpenDDEDesignFeatures(features_for_job(job), binder_rows)
loss = OpenDDEDesignLoss(pending.result(), design_feats, output_loss=objective)
```

### Fixed shapes and precompilation

Pass `pad_to=PadTo(...)` to reuse compiled shapes across varying input sizes,
and call `opendde.precompile(model, job, ...)` to compile ahead of execution.
