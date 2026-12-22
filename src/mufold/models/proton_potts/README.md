# mufold.models.proton_potts

pH-aware Potts inverse folding, protonation-state scoring, and acid-switch
binder redesign based on
[ProtonPottsMPNN](https://github.com/christian-creator/ProtonPottsMPNN).

## Capabilities

| Capability | Support |
| --- | --- |
| Fixed-backbone sequence sampling | Yes |
| Multi-chain complexes | Yes |
| Non-protein context (ligands / DNA / RNA / metals) | No |
| Side-chain packing | No |
| Sequence design integration | Yes (`AcidOnLoss`) |

Proton-PottsMPNN models **30 protonation-aware EV6 residue states** (explicit
HIS/ASP/GLU protonation states) and provides **pH binder redesign**
(`PottsMPNNPHEngine`), **acid-switch differentiable loss** (`AcidOnLoss`), and
**acid-aware mutation bias** (`ProtonPottsMutationBias`).

## Quick start

```python
from mufold.models.proton_potts import (
    ProtonLabeler,
    ProtonPottsMPNN,
    energy,
    from_cif,
    mutation_deltas,
)

pending = ProtonPottsMPNN.from_checkpoint_async()
inp = from_cif("complex.cif", design_chains=("A",), labeler=ProtonLabeler.from_checkpoint())

context = pending.result().encode(inp)
total_e = energy(context, inp.features.sequence)
deltas = mutation_deltas(context, inp.features.sequence)  # [L, 30]
```

Rows are protein residues. Selenomethionine is read as methionine; other modified residues, waters and ligands are left
out, as in the original pipeline. Residues without a complete N/CA/C/O backbone keep a row but have no energy and are
never redesigned.

## Usage

### pH binder redesign

Run acid-switch redesign across target pH states with `PottsMPNNPHEngine`:

```python
from mufold.models.proton_potts import PHDesignCriteria, PottsMPNNPHEngine

engine = PottsMPNNPHEngine()
designs = engine.run_ph_redesign(inp, binder_chain="A", criteria_list=[PHDesignCriteria()])
```

### Differentiable acid-switch loss

Use `AcidOnLoss` (with `expected_energy`) inside `mufold.design` optimization
loops, or attach `ProtonPottsMutationBias` for acid-aware recovery proposals.
