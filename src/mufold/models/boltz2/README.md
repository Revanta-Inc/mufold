# mufold.models.boltz2

All-atom biomolecular co-folding, confidence, B-factor, and binding affinity
prediction based on [Boltz-2](https://github.com/jwohlwend/boltz).

## Capabilities

| Capability | Support |
| --- | --- |
| Proteins (monomers & multimers) | Yes |
| DNA / RNA | Yes |
| Ligands (CCD & SMILES) | Yes |
| Modified residues & covalent bonds | Yes |
| Cyclic polymers | Yes |
| Protein MSAs | Yes |
| RNA MSAs | No |
| Templates | Yes |
| Confidence (pLDDT, PAE, pTM, ipTM) | Yes |
| Pair-state steering | Yes |
| Sequence design | Yes |

Boltz-2 also supports **predicted B-factors** (`pbfactor`), **binding affinity
prediction** (`load_model(affinity=True)`), **pocket and contact constraints**,
**experimental method conditioning**, and **physical potentials / FK steering**
(`use_potentials=True`).

## Quick start

```python
from mufold import Assembly, Ligand, Protein
from mufold.models import boltz2
from mufold.output import write_prediction

model = boltz2.load_model()  # loads in the background

job = Assembly(
    components=[
        Protein("MKLVRQ...", ids="A"),
        Ligand(smiles="CC(=O)Oc1ccccc1C(=O)O", ids="B"),
    ],
)

result = boltz2.predict(model, job, num_samples=5, key=0)
best = result.samples()[result.best]
print(best.ptm, best.iptm, best.ranking_score)

write_prediction(result, "out/example")
```

Defaults: `recycling_steps=3` (4 passes), `sampling_steps=200`, `num_samples=1`.

## Usage

### Binding affinity

Load the affinity checkpoint alongside the structure model and name the
single-copy ligand chain to score:

```python
model = boltz2.load_model()
aff_model = boltz2.load_model(affinity=True)

result = boltz2.predict(model, job, affinity="B", affinity_model=aff_model)
print(result.affinity)
# affinity_pred_value, affinity_probability_binary, plus per-head *1 / *2 keys
```

The affinity pass defaults to `recycling_steps=5`, `sampling_steps=200`,
`num_samples=5` (override with `affinity_cfg`).

### Constraints, templates, and conditioning

- **Constraints**: pass `constraints=[Pocket(...), Contact(...)]` from
  `mufold.models.boltz2.data` (`(chain, res_idx)` 1-based for polymers;
  `(chain, atom_name)` for ligands).
- **Templates**: attach `Template` to `Protein.templates` or pass
  `templates=[BoltzTemplate(...)]` from `mufold.models.boltz2.data`.
- **Method**: pass `method=` (default `"x-ray diffraction"`; e.g. `"md"`,
  `"electron microscopy"`, `"solution nmr"`, `"afdb"`).
- **MSA deletions**: every row's deletion counts are used, as in Boltz 2.0 and
  2.1. Boltz 2.2+ keeps only the query's; pass `zero_deletions=True` to match it.
- **Potentials & steering**: set `use_potentials=True` for diffusion potentials /
  FK steering, or call `boltz2.steered_predict(model, job, objective=...)` for
  distogram pair-state steering ([docs/steering.md](../../../../docs/steering.md)).

### Sequence design

```python
from mufold.models.boltz2 import features_for_job, load_model
from mufold.models.boltz2.design import BoltzDesignLoss

model = load_model()
feats = features_for_job(job)
loss = BoltzDesignLoss(model, feats.features, binder_rows, output_loss=objective)
```

### Fixed shapes and precompilation

Pass `pad_to=PadTo(...)` to reuse compiled shapes across varying input sizes,
and call `boltz2.precompile(model, job, ...)` to compile ahead of execution.
