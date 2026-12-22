# mufold.models.alphafold2

Protein monomer and multimer structure prediction with confidence scoring based
on [AlphaFold2](https://github.com/google-deepmind/alphafold), including a
[ColabFold](https://github.com/sokrypton/ColabFold) execution profile.

## Capabilities

| Capability | Support |
| --- | --- |
| Proteins (monomers & multimers) | Yes |
| DNA / RNA | No |
| Ligands (CCD & SMILES) | No |
| Modified residues & covalent bonds | No |
| Cyclic polymers | Yes |
| Protein MSAs | Yes |
| RNA MSAs | No |
| Templates | Yes |
| Confidence (pLDDT, PAE, pTM, ipTM) | Yes |
| Pair-state steering | No |
| Sequence design | No |

AlphaFold2 supports **Monomer (`model_1_ptm`..`model_5_ptm`) and Multimer v3
(`model_1_multimer_v3`..`model_5_multimer_v3`) checkpoints**, as well as
`profile="deepmind"` (default) and `profile="colabfold"` (with optional early
stopping and automatic MMseqs2 MSA fetching via `fetch_msas=True`).

## Quick start

```python
from mufold import Assembly, Protein
from mufold.models import alphafold2
from mufold.output import write_prediction

model = alphafold2.load_model("model_1_multimer_v3")  # loads in the background

job = Assembly(
    components=[
        Protein("MKLVRQ...", ids="A"),
        Protein("GSSYKL...", ids="B"),
    ],
)

result = alphafold2.predict(model, job, fetch_msas=True, key=0)
best = result.samples()[result.best]
print(best.ptm, best.iptm, best.ranking_score)

write_prediction(result, "out/example")
```

Defaults: monomer `recycling_steps=3` (4 passes); multimer `recycling_steps=20`
(21 passes).

## Usage

### Profiles and checkpoints

- **Monomer**: `alphafold2.load_model("model_1_ptm")`
- **Multimer v3**: `alphafold2.load_model("model_1_multimer_v3")`
- **ColabFold profile**: `alphafold2.load_model("model_1_multimer_v3", profile="colabfold")`
  (supports ColabFold's MSA limits `max_msa=...` and recycle early stopping).

### Templates and fixed shapes

- Attach `Template` objects to `Protein.templates`. Multimer models and monomer
  models 1 and 2 take them; monomer models 3 to 5 and ColabFold pTM do not.
- Copies of a chain share one MSA but may have different templates.
- Pass `pad_to=PadTo(...)` on `profile="deepmind"` models to reuse compiled
  shapes across varying lengths.
