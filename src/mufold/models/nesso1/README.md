# mufold.models.nesso1

Protein–ligand distogram and binding affinity prediction (built on ESM-2),
differentiable with respect to the protein sequence, based on
[Nesso-1](https://huggingface.co/recursionpharma/nesso).

## Capabilities

| Capability | Support |
| --- | --- |
| Proteins (monomers & multimers) | Yes, with at least one ligand |
| Ligands (CCD & SMILES) | Yes |
| DNA / RNA | No |
| Protein / RNA MSAs | No |
| Templates | No |
| Distogram & binding affinity | Yes |
| Differentiable in protein sequence | Yes (`affinity_of_sequence`) |

## Quick start

```python
from mufold import Assembly, Ligand, Protein
from mufold.models import nesso1

model = nesso1.load_model()  # loads Nesso-1 and ESM-2 in the background

job = Assembly(
    components=[
        Protein("MKLVRQ...", ids="A"),
        Ligand(smiles="CC(=O)Oc1ccccc1C(=O)O", ids="B"),
    ],
)

result = nesso1.predict(model, job)
print(result.affinity_pred_value, result.ic50_micromolar, result.affinity_probability_binary)
```

## Usage

### Sequence gradients for design

Differentiate predicted binding affinity directly with respect to a soft
`[L, 20]` protein sequence distribution (flowing through both ESM-2 and Nesso-1):

```python
import jax

from mufold.models.nesso1.inference import affinity_of_sequence, featurize

feats = featurize(model, job)  # reusable: only the sequence inputs change between steps
value, grad = jax.value_and_grad(affinity_of_sequence)(probs, model, None, feats=feats)
```

The gradient treats the predicted binding pocket as fixed; the affinity jumps when a
residue enters or leaves it.
