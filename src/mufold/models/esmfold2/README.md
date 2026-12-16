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

from mufold import Assembly, Protein
from mufold.models import esmfold2
from mufold.models.esmc.loading import load_model as load_esmc
from mufold.output import write_prediction
from mufold.weights import path as weights_path

esmc = load_esmc(weights_path("esmc", "esmc-6b-bf16"), dtype=jnp.bfloat16)
model = esmfold2.load_model("esmfold2", esmc=esmc)  # loads in the background

job = Assembly(name="example", components=[Protein("MKLVRQ...", chain_ids="A")])

result = esmfold2.predict(model, job, key=0)
best = result.samples()[result.best]
print(best.ptm, best.ranking_score)

write_prediction(result, "out/example")
```

Defaults: `recycling_steps=10` (11 trunk passes), `sampling_steps=200`, `num_samples=1`.

## Usage

### Checkpoints

Pass a catalog name to `esmfold2.load_model(...)`:
- `"esmfold2"` (default, ESMFold2.1), `"esmfold2_fast"` (ESMFold2.1-Fast, no MSA)
- `"esmfold2_0"`, `"esmfold2_0_fast"` (ESMFold2 2.0 aliases)
- `"esmfold2_experimental"`, `"esmfold2_experimental_fast"`
- `"esmfold2_experimental_cutoff2025"`, `"esmfold2_experimental_fast_cutoff2025"`

### Unloading ESM-C before folding

ESM-C 6B accounts for ~11.8 GiB of ESMFold2's ~12.5 GiB weights, while the folding trunk, diffusion sampler, and confidence head take ~0.7 GiB. Because ESM-C runs only once per sequence to produce hidden states (`(n_token, 81, 2560)` in `bf16`, ~500–650 MB at 1,100–1,500 tokens), keeping it resident during the folding trunk wastes nearly 12 GiB of GPU or unified memory.

To free those weights before folding without changing numerics, embed your jobs inside a `with load_esmc(...) as lm:` block, then load the folding model with `esmc=None` and pass `lm_hidden_states=`:

```python
import jax.numpy as jnp

from mufold import Assembly, Protein
from mufold.models import esmfold2
from mufold.models.esmc.loading import load_model as load_esmc
from mufold.weights import path as weights_path

jobs = [Assembly(name="long", components=[Protein("MKLVRQ...", chain_ids="A")])]

# 1. Embed all jobs (11.8 GiB), then release ESM-C on context exit.
with load_esmc(weights_path("esmc", "esmc-6b-bf16"), dtype=jnp.bfloat16, stacked=True) as lm:
    embeddings = [esmfold2.embed(lm, job) for job in jobs]

# 2. Fold with only the 0.7 GiB folding weights loaded.
with esmfold2.load_model("esmfold2_fast", esmc=None) as model:
    results = [
        esmfold2.predict(model, job, lm_hidden_states=states, key=0)
        for job, states in zip(jobs, embeddings, strict=True)
    ]
```

Both `with` blocks return the `Pending` handle so compilation still overlaps with weight streaming, and release the loaded weights (and MLX cache) as soon as the block exits. `mufold predict -m esmfold2` and `-m esmfold2:fast` do this automatically. Keep `esmc` attached via `load_model(..., esmc=esmc)` when you need repeated interactive folds without reloading ESM-C or gradients through ESM-C for sequence design.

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
