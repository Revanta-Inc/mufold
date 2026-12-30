# mufold.models.promera2

All-atom biomolecular structure prediction, PAE confidence scoring, and sequence design based on
[Promera-2](https://github.com/DivergenceLabs/promera2).

Promera-2 pairs an ESM-C 6B language-model pair embedder with an ESMFold2-style pair-only Pairformer trunk,
3D RoPE diffusion score model, and two PAE-only confidence heads (trunk-only and sample-conditioned).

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
| Confidence (PAE, pTM, ipTM, ipSAE; no pLDDT/PDE) | Yes |
| Pair-state steering | Yes |
| Sequence design (trunk or sample PAE + distogram) | Yes |

## Quick start

```python
from mufold import Assembly, Ligand, Protein
from mufold.models import promera2
from mufold.output import write_prediction

model = promera2.load_model()  # streams promera2_score_a52k + ESM-C 6B in the background

job = Assembly(
    components=[
        Protein("MKLVRQ...", ids="A"),
        Ligand(smiles="CC(=O)Oc1ccccc1C(=O)O", ids="B"),
    ],
)

result = promera2.predict(model, job, num_samples=5, key=0)
best = result.samples()[result.best]
print(best.ptm, best.iptm, best.ranking_score)

write_prediction(result, "out/example")
```

Defaults: `recycling_steps=3` (4 trunk iterations), `sampling_steps=200`, `num_samples=5`.

## Usage

### Checkpoints

Pass any catalog name to `promera2.load_model(...)` (or CLI spec via `mufold predict -m ...`):

- `"promera2_score_a52k"` (default, CLI `promera2` / `promera2:score-a52k`)
- `"promera2_score_a40k"` (`promera2:score-a40k`)
- `"promera2_score_b40k"` (`promera2:score-b40k`)
- `"promera2_score_c40k"` (`promera2:score-c40k`)
- `"promera2_design_50k"` (`promera2:design-50k`)
- `"promera2_design_54k"` (`promera2:design-54k`)

### Unloading ESM-C before folding

To free ESM-C 6B (~11.8 GiB) before running the ~0.9 GiB Promera-2 fold model:

```python
from mufold.models import promera2
from mufold.models.esmc.loading import load_model as load_esmc
from mufold.weights import path as weights_path

with load_esmc(weights_path("esmc", promera2.DEFAULT_ESMC), stacked=True) as lm:
    embeddings = [promera2.embed(lm, job) for job in jobs]

with promera2.load_model("promera2_score_a52k", esmc=None) as model:
    results = [
        promera2.predict(model, job, lm_hidden_states=states, key=0)
        for job, states in zip(jobs, embeddings, strict=True)
    ]
```

### Sequence design

```python
from mufold.design import BinderTargetContact, IPTMLoss
from mufold.models.promera2 import features_for_job, load_model
from mufold.models.promera2.design import Promera2DesignLoss
from mufold.models.promera2.design_features import Promera2DesignFeatures

pending = load_model("promera2_design_50k")
feats = features_for_job(job)
design_feats = Promera2DesignFeatures(feats.features, binder_rows, atom_names=feats.atom_array.atom_name)
loss = Promera2DesignLoss(
    pending,
    design_feats,
    output_loss=IPTMLoss() + 0.5 * BinderTargetContact(contact_distance=12.0),
    confidence_source="trunk",  # trunk-only PAE (no diffusion); use "sample" for sample-conditioned PAE
    lm_dropout=0.5,  # upstream optimizes with 0.5; Promera2DesignLoss defaults to 0.0 for deterministic eval
)
```

By default, `Promera2DesignFeatures` matches upstream Promera-2's `design_inputs`: soft probabilities and gradients
enter through `restype` only, while the MSA query row (`alignment`), `profile`, and ESM-C (`lm_input="hard"`)
receive the detached argmax sequence. Upstream also applies `lm_dropout=0.5` on `esmc_pair_embedder` during
optimization steps, while `Promera2DesignLoss` defaults `lm_dropout=0.0` so evaluation stays deterministic unless
opted in.

### Fixed shapes and precompilation

Pass `pad_to=PadTo(...)` to reuse compiled shapes across varying input sizes,
and call `promera2.precompile(model, job, ...)` to compile ahead of execution.
