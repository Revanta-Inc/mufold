# mufold.models.mol1

All-atom biomolecular co-folding with PairMixer, diffusion, and confidence
scoring based on [Mol-1](https://github.com/molence/Mol-1).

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

## Quick start

```python
from mufold import Assembly, Ligand, Protein
from mufold.models import mol1
from mufold.output import write_prediction

model = mol1.load_model()  # loads mol-1-base in the background

job = Assembly(
    name="example",
    components=[
        Protein("MKLVRQ...", chain_ids="A"),
        Ligand(smiles="CC(=O)Oc1ccccc1C(=O)O", chain_ids="B"),
    ],
)

result = mol1.predict(model, job, num_samples=5, key=0)
best = result.samples()[result.best]
print(best.ptm, best.iptm, best.ranking_score)

write_prediction(result, "out/example")
```

Defaults: `recycling_steps=19` (20 passes), `sampling_steps=200`, `num_samples=5`.

## Usage

### Pair-state steering

Call `mol1.steered_predict(model, job, objective=...)` to steer predicted
distances before sampling ([docs/steering.md](../../../../docs/steering.md)).

### Sequence design

```python
from mufold.models.mol1 import features_for_job, load_model
from mufold.models.mol1.design import MolDesignFeatures, MolDesignLoss

pending = load_model()
design_feats = MolDesignFeatures(features_for_job(job), binder_rows)
loss = MolDesignLoss(pending.result(), design_feats, output_loss=objective)
```

### Fixed shapes and precompilation

Pass `pad_to=PadTo(...)` to reuse compiled shapes across varying input sizes,
and call `mol1.precompile(model, job, ...)` to compile ahead of execution.
