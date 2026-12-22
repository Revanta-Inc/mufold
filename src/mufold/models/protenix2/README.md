# mufold.models.protenix2

All-atom biomolecular co-folding and confidence scoring based on
[Protenix-v2](https://github.com/bytedance/Protenix).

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

Protenix-v2 requires an authorized private checkpoint (set `MUFOLD_WEIGHTS` to a
private root or pass an explicit path to `load_model`). Reference conformers come
from `protenix2/conformers.npz` under the weights root or, when that is absent,
from Mol-1's `mol1/conformers.npz`, whose coordinates differ.

## Quick start

```python
from mufold import Assembly, Ligand, Protein
from mufold.models import protenix2
from mufold.output import write_prediction

model = protenix2.load_model("/path/to/protenix-v2.safetensors.index.json")

job = Assembly(
    components=[
        Protein("MKLVRQ...", ids="A"),
        Ligand(smiles="CC(=O)Oc1ccccc1C(=O)O", ids="B"),
    ],
)

result = protenix2.predict(model, job, num_samples=5, key=0)
best = result.samples()[result.best]
print(best.ptm, best.iptm, best.ranking_score)

write_prediction(result, "out/example")
```

Defaults: `recycling_steps=9` (10 passes), `sampling_steps=200`, `num_samples=5`.

## Usage

### Pair-state steering

Call `protenix2.steered_predict(model, job, objective=...)` to optimize the pair
representation against an objective on the predicted distances before sampling.

### Sequence design

```python
from mufold.models.protenix2 import features_for_job, load_model
from mufold.models.protenix2.design import ProtenixDesignLoss
from mufold.models.protenix2.design_features import ProtenixDesignFeatures

pending = load_model("/path/to/protenix-v2.safetensors.index.json")
design_feats = ProtenixDesignFeatures(features_for_job(job), binder_rows)
loss = ProtenixDesignLoss(pending.result(), design_feats, output_loss=objective)
```

### Fixed shapes and precompilation

Pass `pad_to=PadTo(...)` to reuse compiled shapes across varying input sizes,
and call `protenix2.precompile(model, job, ...)` to compile ahead of execution.
