# SimpleFold2

JAX / Equinox port of Apple's [SimpleFold2](https://github.com/apple-aiml-research/ml-simplefold)
(pinned to commit `79af3612c0aa8972e4133085bbca23434b0bfb29`) and Profluent's
[E1-600m](https://huggingface.co/Profluent-Bio/E1-600m) protein language model
(commit `219c7c7a3a803b8552ae6a44ce6dd24f133fefbd`).

## Scope

Ported:

- All five released structure models (`simplefold2_3b`, `simplefold2_3b_pdbonly`, `simplefold2_850m`,
  `simplefold2_410m`, `simplefold2_155m`) with direct key-for-key safetensors loading via TensorFerry.
- SimpleFold2-Confidence (`simplefold2_confidence`): live-weight 3B trunk, 4-block confidence head
  (dispatched through `mufold.nn.triangle` kernels), and full confidence metrics (pLDDT, pAE, pDE,
  pTM, ipTM, chain pTM, chain-pair ipTM, ligand ipTM, gPDE, clash veto, RASA disorder, interface pLDDT/pDE,
  and AF3 ranking score).
- Protein language models: `E1Model` (`Profluent-Bio/E1-600m`) with pure-NumPy tokenizer and scanned
  layers, plus `mufold.models.esmc` (`biohub/ESMC-6B`) with exact 81-layer alignment and full-sequence
  / joined-sequence budgeting.
- Pure-Python/NumPy/Biotite/RDKit featurizer (`features_for_job`) supporting proteins, DNA, RNA,
  modified residues, CCD ligands, SMILES ligands (with InChIKey CCD matching and stereochemistry-preserving
  3D embedding), covalent bonds (with leaving-group displacement and covalent-modification reassignment),
  R/S chirality features, token-bond graph Laplacian eigenvectors, and unpaired MSAs.
- Staged compilation (`mufold.nn.stages`), `PadTo` bucketing, and `RankedPrediction` / `Sample` export.

Not ported:

- Upstream `atomworks` runtime dependency, upstream CLI, and ColabFold HTTP MSA client (use `mufold`'s
  native `Assembly`, `mufold.msa_server`, and `mufold predict` CLI).
- PyTorch / MLX training code and E1 KV-cache decoding.

## Usage

```python
from mufold import Assembly, Ligand, Protein
from mufold.models import simplefold2
from mufold.models.esmc.loading import load_model as load_esmc
from mufold.weights import path as weights_path

job = Assembly([Protein("MKTAYIAKQRQISFVKSHFSRQLE", ids="A"), Ligand("ATP", ids="B")])

lm_esmc = load_esmc(weights_path("esmc", "esmc-6b-bf16"), stacked=True)
lm_e1 = simplefold2.load_e1(weights_path("e1", "e1-600m"), stacked=True)
model = simplefold2.load_model("simplefold2_3b", esmc=lm_esmc, e1=lm_e1)
conf = simplefold2.load_confidence_model()

pred = simplefold2.predict(model, job, confidence_model=conf, num_samples=5)
```

To release ESM-C and E1 before folding, embed first inside a `with` block and load the fold model with `esmc=None, e1=None`:

```python
with (
    load_esmc(weights_path("esmc", "esmc-6b-bf16"), stacked=True) as lm_esmc,
    simplefold2.load_e1(weights_path("e1", "e1-600m"), stacked=True) as lm_e1,
):
    layers = simplefold2.embed(lm_esmc, lm_e1, job, key=0, num_samples=5)

with simplefold2.load_model("simplefold2_3b", esmc=None, e1=None) as model:
    pred = simplefold2.predict(model, job, key=0, num_samples=5, per_sample_esm_layers=layers)
```

### Soft sequence inputs & sequence design

`simplefold2.predict` and `simplefold2.embed` accept `soft_inputs=SoftInputs(...)` (passing soft token mixtures through `restype`, ESM-C, and E1 when `lm_input="soft"`). For gradient-based binder design, build `SimpleFold2DesignFeatures` and `SimpleFold2DesignLoss`:

```python
from mufold.design import BinderTargetContact, PLDDTLoss, batched_simplex_APGM
from mufold.models.simplefold2.design import SimpleFold2DesignLoss
from mufold.models.simplefold2.design_features import SimpleFold2DesignFeatures, binder_rows_of_chain

prepared = simplefold2.features_for_job(job)
design_feats = SimpleFold2DesignFeatures(prepared, binder_rows_of_chain(prepared, "A"))
loss = SimpleFold2DesignLoss(
    model,
    design_feats,
    confidence_model=conf,
    output_loss=BinderTargetContact(contact_distance=20.0) + PLDDTLoss(),
)
```

## Checkpoints

Released safetensors checkpoints load directly with no offline conversion or key-mapping table:

| Name | Parameters | Upstream source | SHA-256 (index or single file) |
| --- | --- | --- | --- |
| `simplefold2_3b` | 3.3B | `apple/simplefold2_3b` | `32f7cbb059c4d8c6cd1f00f19272a73c02789e3e0a476d20fd638aa7b4b37e3f` |
| `simplefold2_3b_pdbonly` | 3.3B | `apple/simplefold2_3b_pdbonly` | `fa0f15f3d60f416d3c99934a94e38e9ee24d0fe5c74419767b5a71814c676136` |
| `simplefold2_850m` | 856M | `apple/simplefold2_850m` | `d302...` (see upstream `metadata/simplefold2_850m.json`) |
| `simplefold2_410m` | 411M | `apple/simplefold2_410m` | see upstream `metadata/simplefold2_410m.json` |
| `simplefold2_155m` | 155M | `apple/simplefold2_155m` | `8b8dea934025523b885643013755d34957574bffed83957bd4b088d8bc7eb3be` |
| `simplefold2_confidence` | 3.5B | `apple/simplefold2_confidence` | `1f1d2511d96d3294755f788ca2d754f42e38e2e61795ce1a5c457a58099d3c47` (`confidence.safetensors`) |
| `e1-600m` | 600M | `Profluent-Bio/E1-600m` (`52d959fb`) | Hugging Face revision `52d959fb87a609d15cf223a485127b29ed5c382a` |
| `esmc-6b-bf16` | 6B | `biohub/ESMC-6B` (`89c554c4`) | Hugging Face revision `89c554c46a44d825fbfbe3ce2a6bdc539770bdaa` |
