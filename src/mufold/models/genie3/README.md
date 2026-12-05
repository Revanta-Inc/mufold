# mufold.models.genie3

Protein Cα backbone diffusion and trajectory search based on
[Genie 3](https://github.com/aqlaboratory/genie3).

## Capabilities

| Capability | Support |
| --- | --- |
| Unconditional backbone generation | Yes |
| Motif / structure conditioning | Yes |
| All-atom & sequence co-generation | No (Cα only) |
| Non-protein context (ligands / DNA / RNA) | No |
| Inverse folding | No |
| Partial diffusion | No |
| Side-chain packing | No |
| Trajectory search | Yes |

## Quick start

```python
import jax

from mufold.models import genie3

model = genie3.load_model()  # loads in the background

coords = genie3.generate(model, 100, key=jax.random.key(0))  # 100-residue Cα backbone
genie3.to_cif(coords, "out/backbone.cif")
```

Defaults: `SamplerConfig(n_sample_step=100, direction_scale=0.8, eta=1.0)`.

## Usage

### Motif conditioning

Pass a `mufold.design.conditions.Condition` as the target instead of an integer
length:

```python
coords = generate(model, condition, key=jax.random.key(0), pad_to=128)
```

### Trajectory search

Use `mufold.models.genie3.search.trajectory` to step through DDIM diffusion
with branching or scoring (for example, paired with `MPNNAdapter`):

```python
from mufold.models.genie3.search import trajectory

run = trajectory(model, condition, key=jax.random.key(0), pad_to=128)
```
