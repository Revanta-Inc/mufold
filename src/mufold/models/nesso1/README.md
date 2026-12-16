# mufold.models.nesso1

Protein–ligand distogram and binding affinity prediction (built on ESM-2),
differentiable with respect to the protein sequence, based on
[Nesso-1](https://huggingface.co/recursionpharma/nesso).

## Capabilities

| Capability | Support |
| --- | --- |
| Proteins (monomers & multimers) | Yes |
| Ligands (CCD & SMILES) | Yes |
| DNA / RNA | No |
| Protein / RNA MSAs | No |
| Templates | No |
| Distogram & binding affinity | Yes |
| Differentiable in protein sequence | Yes (`affinity_of_sequence`) |

## Quick start

```python
from mufold.models import nesso1
from mufold.models.nesso1 import Assembly, Ligand, Protein

model = nesso1.load_model()  # loads Nesso-1 and ESM-2 in the background

job = Assembly(
    name="example",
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

from mufold.models.nesso1.predict import affinity_of_sequence

value, grad = jax.value_and_grad(affinity_of_sequence)(probs, model, job)
```
