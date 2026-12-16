# mufold.models.promera

All-atom biomolecular structure prediction and confidence scoring based on
[Promera](https://github.com/bjing2016/promera).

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
| Templates | No |
| Confidence (pLDDT, PAE, pTM, ipTM) | Yes |
| Pair-state steering | Yes |
| Sequence design | Yes |

Promera also supports **taxonomy**, **epitope**, and **distance conditioning**
(`taxonomy`, `epitopes`, `conditioning`).

## Quick start

```python
from mufold import Assembly, Ligand, Protein
from mufold.models import promera
from mufold.output import write_prediction

model = promera.load_model()  # loads in the background

job = Assembly(
    name="example",
    components=[
        Protein("MKLVRQ...", chain_ids="A"),
        Ligand(smiles="CC(=O)Oc1ccccc1C(=O)O", chain_ids="B"),
    ],
)

result = promera.predict(model, job, num_samples=5, key=0)
best = result.samples()[result.best]
print(best.ptm, best.iptm, best.ranking_score)

write_prediction(result, "out/example")
```

Defaults: `recycling_steps=3` (4 passes), `sampling_steps=200`, `num_samples=5`.

## Usage

### Conditioning and steering

- **Epitopes**: pass `epitopes={"A": [12, 13, 14]}` (1-based residue indices).
- **Taxonomy & distance conditioning**: pass `taxonomy=` or `conditioning=`
  (`DistanceConditioning`) to `predict()` or `features_for_job()`.
- **Pair-state steering**: call `promera.steered_predict(model, job, objective=...)`
  ([docs/steering.md](../../../../docs/steering.md)).

### Sequence design

See [docs/promera-design.md](../../../../docs/promera-design.md) for full details:

```python
from mufold.models.promera import features_for_job, load_model
from mufold.models.promera.design import PromeraDesignLoss
from mufold.models.promera.design_features import PromeraDesignFeatures

pending = load_model()
feats = features_for_job(job)
design_feats = PromeraDesignFeatures(feats.features, binder_rows, atom_names=feats.atom_array.atom_name)
loss = PromeraDesignLoss(pending.result(), design_feats, output_loss=objective)
```

### Fixed shapes and precompilation

Pass `pad_to=PadTo(...)` to reuse compiled shapes across varying input sizes,
and call `promera.precompile(model, job, ...)` to compile ahead of execution.
