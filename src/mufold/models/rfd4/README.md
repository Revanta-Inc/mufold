# mufold.models.rfd4

All-atom protein sequence and structure flow matching, conditioning, inverse
folding, partial diffusion, side-chain packing, and trajectory search based on
[RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina).

## Capabilities

| Capability | Support |
| --- | --- |
| Unconditional backbone generation | Yes |
| Motif / structure conditioning | Yes |
| All-atom & sequence co-generation | Yes |
| Non-protein context (ligands / DNA / RNA) | Yes |
| Inverse folding | Yes |
| Partial diffusion | Yes |
| Side-chain packing | Yes |
| Trajectory search | Yes |

RFD4 also supports **classifier-free / custom guidance** (`Guidance`,
`GuidanceSchedule`), **spatial / per-token release schedules** (`SpatialSampling`,
`TokenSampling`), and **structural interaction annotations** (`annotate_atoms`).

## Quick start

```python
import jax

from mufold.models import rfd4

model = rfd4.load_model(scan=True)

sample = rfd4.generate(model, 100, key=jax.random.key(0))
rfd4.to_cif(sample, "out/design.cif")
```

Defaults: `SamplerConfig(num_steps=60, tail_steps=10)`.

## Usage

### Conditioning, inverse folding, and partial diffusion

- **Conditioned generation**: pass a `mufold.design.conditions.Condition`,
  `AtomArray`, or feature mapping from `features_from_structure(...)` /
  `features_from_partial_structure(...)` to `rfd4.generate(...)`.
- **Inverse folding**: redesign sequence on a fixed Cα backbone:

  ```python
  sample = rfd4.inverse_fold(model, backbone_atoms, key=jax.random.key(1))
  ```

- **Partial diffusion**: noise and re-denoise an existing structure with
  `rfd4.partial_diffuse(model, atoms, ...)`.
- **Side-chain packing**: repack side chains and inspect geometry findings with
  `rfd4.pack_side_chains(...)`.

### Trajectory search

Build a reusable `RFD4Trajectory` for branching or search workflows (with
`MPNNAdapter` / `RFD4SequenceSampler` in `mufold.models.rfd4`):

```python
run = rfd4.trajectory(model, condition, key=jax.random.key(0), pad_to=128)
```
