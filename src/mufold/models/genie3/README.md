# mufold.models.genie3

Protein Cα backbone diffusion and trajectory search based on
[Genie 3](https://github.com/aqlaboratory/genie3).

## Capabilities

| Capability | Support |
| --- | --- |
| Unconditional backbone generation | Yes |
| Motif scaffolding and binder design | Yes |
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

### Binder and motif conditioning

Pass a `BinderDesign` or `MotifScaffolding` from `mufold.design.conditions`
instead of a length:

```python
from mufold.cif import CIFFile, get_structure
from mufold.design.conditions import BinderDesign, Range, Span

target = get_structure(CIFFile.read("target.cif"), model=1)
condition = BinderDesign(target, Range(60, 80), interface=(Span("A", 44, 48),))
coords = genie3.generate(model, condition, key=jax.random.key(0), representation="atom14")
```

Binders need `representation="atom14"`; motifs also accept the default `"calpha"`.
Only protein residues of the structure are used. An interface or motif residue
that the structure lacks is an error, as are residues that differ only by
insertion code. `coords` holds one row per token: Cα atoms, plus the side-chain
atoms of interface or motif residues with `"atom14"`.

### Trajectory search

Use `mufold.models.genie3.search.trajectory` to step through DDIM diffusion
with branching or scoring (for example, paired with `MPNNAdapter`):

```python
from mufold.models.genie3.search import trajectory

run = trajectory(model, condition, key=jax.random.key(0), representation="atom14")
```
