# mufold.nn.alphafold3

The AlphaFold3-architecture layers that [`mufold.models.opendde`](../../models/opendde/README.md) and
[`mufold.models.protenix2`](../../models/protenix2/README.md) and [`mufold.models.mol1`](../../models/mol1/README.md) load. They are named after Protenix's
torch modules: OpenDDE is a Protenix fork that kept those module and parameter names,
so their checkpoints load into the same modules. Where the references differ in
arithmetic, a module takes a flag (`MSABlock(opm_first=...)`: Protenix's AF3 block
order and last block without an MSA update, against OpenDDE's); where only widths
differ, the constructor's arguments cover it.

| Module | What |
| --- | --- |
| [`constants.py`](constants.py) | shared residue, atom, element, and MSA feature encodings |
| [`embedders.py`](embedders.py) | input embedder, relative position encoding, Fourier noise embedding |
| [`atom.py`](atom.py) | atom attention encoder and decoder |
| [`template.py`](template.py) | template pair features, template embedder, identical-slot folding |
| [`msa.py`](msa.py) | MSA module and its blocks |
| [`pairformer.py`](pairformer.py) | Pairformer, Mol-1 PairMixer, width adapters and scanned stacks |
| [`transformer.py`](transformer.py), [`diffusion.py`](diffusion.py) | diffusion conditioning, transformer and module |
| [`sampler.py`](sampler.py) | the AF3 diffusion sampler, with replayable draws |
| [`heads.py`](heads.py) | distogram and confidence heads |
| [`confidence.py`](confidence.py) | host-side bin scoring, pTM/ipTM, chain confidence tables and AF3 clash detection |
| [`norm.py`](norm.py), [`transition.py`](transition.py), [`utils.py`](utils.py) | adaptive layer norm, transition, atom-token maps and windowing |

Everything framework-level -- linear layers, attention, the triangle kernels and
their dispatch, autocast, block scanning -- comes from [`mufold`](../../README.md).
The layers' names collide with mufold's Boltz-lineage layers (`Transition`,
`OuterProductMean`, `AttentionPairBias`, ...), which have other parameter names and,
in places, other arithmetic; hence a package of their own.

Their parity with the references is tested by the ports that load them
(`src/mufold/models/opendde/tests`, `src/mufold/models/protenix2/tests`, `src/mufold/models/mol1/tests`).
