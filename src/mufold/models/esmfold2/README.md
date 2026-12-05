# mufold.models.esmfold2

All-atom biomolecular structure prediction and confidence scoring built on a
frozen ESM-C language model backbone, based on [ESMFold2](https://github.com/Biohub/esm).

## Capabilities

| Capability | Support |
| --- | --- |
| Proteins (monomers & multimers) | Yes |
| DNA / RNA | Yes |
| Ligands (CCD & SMILES) | Yes |
| Modified residues & covalent bonds | Yes |
| Cyclic polymers | Yes |
| Protein MSAs | Yes (non-Fast variants) |
| RNA MSAs | No |
| Templates | No |
| Confidence (pLDDT, PAE, pTM, ipTM) | Yes |
| Pair-state steering | Yes |
| Sequence design | Yes |

ESMFold2 also supports **Release, Fast (no-MSA), and Experimental / Cutoff2025
checkpoints** (`esmfold2.catalog.CATALOG`) and **chain-break notation** (`:` / `|`)
inside a single `Protein` entry.

## Quick start

```python
import jax.numpy as jnp

from mufold import Job, Protein
from mufold.models import esmfold2
from mufold.models.esmc.loading import load_model as load_esmc
from mufold.output import write_prediction
from mufold.weights import path as weights_path

esmc = load_esmc(weights_path("esmc", "esmc-6b-bf16"), dtype=jnp.bfloat16)
model = esmfold2.load_model("esmfold2", esmc=esmc)  # loads in the background

job = Job(name="example", sequences=[Protein("MKLVRQ...", ids="A")])

result = esmfold2.predict(model, job, key=0)
best = result.samples()[result.best]
print(best.ptm, best.ranking_score)

write_prediction(result, "out/example")
```

Defaults: `recycling_steps=20` (21 passes), `sampling_steps=200`, `num_samples=1`.

## Usage

### Checkpoints

Pass a catalog name to `esmfold2.load_model(...)`:
- `"esmfold2"` (default, ESMFold2.1), `"esmfold2_fast"` (ESMFold2.1-Fast, no MSA)
- `"esmfold2_0"`, `"esmfold2_0_fast"` (ESMFold2 2.0 aliases)
- `"esmfold2_experimental"`, `"esmfold2_experimental_fast"`
- `"esmfold2_experimental_cutoff2025"`, `"esmfold2_experimental_fast_cutoff2025"`

### Pair-state steering

Call `esmfold2.steered_predict(model, job, objective=...)` to steer predicted
distances before sampling ([docs/steering.md](../../../../docs/steering.md)).

### Sequence design

```python
from mufold.models.esmfold2 import features_for_job, load_model
from mufold.models.esmfold2.design import ESMFold2DesignLoss
from mufold.models.esmfold2.design_features import ESMFold2DesignFeatures

pending = load_model("esmfold2", esmc=esmc)
design_feats = ESMFold2DesignFeatures(features_for_job(job), binder_rows)
loss = ESMFold2DesignLoss(pending.result(), design_feats, output_loss=objective)
```

### Fixed shapes and precompilation

Pass `pad_to=PadTo(...)` to reuse compiled shapes across varying input sizes,
and call `esmfold2.precompile(model, job, ...)` to compile ahead of execution.
