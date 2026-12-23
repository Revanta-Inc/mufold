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
- Pure-Python/NumPy/RDKit featurizer (`features_for_job`) supporting proteins, DNA, RNA,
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

job = Assembly([Protein("MKTAYIAKQRQISFVKSHFSRQLE", ids="A"), Ligand("ATP", ids="B")])

model = simplefold2.load_model("simplefold2_3b")  # auto-loads ESM-C 6B and E1-600M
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

Defaults: `sampling_steps=16`, `num_samples=1`. Every objective runs the sampler, because the distogram
comes from the confidence head, which reads coordinates. With fewer steps, set
`sampler=SamplerConfig(step_scale=1)`; otherwise losses score noise, and mufold warns.

## Checkpoints

Hosted checkpoints are stored as selective-BF16 safetensors (`*_bf16/`): projection weights are pre-cast to
`bfloat16` (matching `cast_projections(..., jnp.bfloat16)` bit-for-bit), while norms, RoPE bases, Fourier
encodings, `esm_combine`, `distance_bins`, and `plddt_weight` remain in `float32`. This cuts download size in
half with zero runtime difference under `precision="bf16"` (and TensorFerry upcasts transparently when
`precision="fp32"` is requested). The original FP32 checkpoints remain archived under the unsuffixed prefixes.

| Name | Bucket folder | Size | Upstream source | SHA-256 (`.safetensors.index.json`) |
| --- | --- | --- | --- | --- |
| `simplefold2_3b` | `simplefold2_3b_bf16` | 6.59 GB (15 shards) | `apple/simplefold2_3b` | `01cdc44ccd8eb026ef1202c96d078f4978338c773a8e2e4dcf97c81546042898` |
| `simplefold2_3b_pdbonly` | `simplefold2_3b_pdbonly_bf16` | 6.59 GB (15 shards) | `apple/simplefold2_3b_pdbonly` | `dd172799227c0e7ba69ddd3839a8717bbec39a1c2808ac980a96da3b4b06e1db` |
| `simplefold2_850m` | `simplefold2_850m_bf16` | 1.71 GB (4 shards) | `apple/simplefold2_850m` | `59c5b7b8184a2dd92ab1a1c59cc96fe30263853cbf82eef604ffc217641fa935` |
| `simplefold2_410m` | `simplefold2_410m_bf16` | 0.82 GB (2 shards) | `apple/simplefold2_410m` | `7fd8d7b1a557e94df2cd82ea5a05cfde886de895a952e75bcdfa2d3997ec390b` |
| `simplefold2_155m` | `simplefold2_155m_bf16` | 0.31 GB (1 shard) | `apple/simplefold2_155m` | `6983028028b1a587ff41809becd9f303db7a9ae2c5943c4b7216ed06eded838f` |
| `simplefold2_confidence` (trunk) | `simplefold2_confidence_bf16` | 6.59 GB (15 shards) | `apple/simplefold2_confidence` | `89cd11356acbb0affa701128c83ca4862699776d76404feefb89a8351d089080` |
| `simplefold2_confidence` (head) | `simplefold2_confidence_bf16` | 0.44 GB (1 shard) | `apple/simplefold2_confidence` | `17fb220ccd3815151b9c172829015342f1a2e7cefe695a0bc351972f9e38b7bc` |
| `e1-600m` | `e1-600m` | 600M params | `Profluent-Bio/E1-600m` (`52d959fb`) | Hugging Face revision `52d959fb87a609d15cf223a485127b29ed5c382a` |
| `esmc-6b-bf16` | `esmc-6b-bf16` | 6B params | `biohub/ESMC-6B` (`89c554c4`) | Hugging Face revision `89c554c46a44d825fbfbe3ce2a6bdc539770bdaa` |
