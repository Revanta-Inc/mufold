# mufold.models.mpnn

Fixed-backbone sequence design and side-chain packing based on
[ProteinMPNN](https://github.com/dauparas/ProteinMPNN) and
[LigandMPNN](https://github.com/dauparas/LigandMPNN).

## Capabilities

| Capability | Support |
| --- | --- |
| Fixed-backbone sequence sampling | Yes |
| Multi-chain complexes | Yes |
| Non-protein context (ligands / DNA / RNA / metals) | Yes (`ligand_mpnn`) |
| Side-chain packing | Yes (`pack_side_chains`) |
| Sequence design integration | Yes |

Checkpoints available via `mpnn.load_model(kind)` (or `MPNN.from_checkpoint_async(kind)`):
- `"protein_mpnn"` — standard ProteinMPNN
- `"soluble_mpnn"` — SolubleMPNN
- `"ligand_mpnn"` — LigandMPNN (ligand, nucleic-acid, and metal atom context)
- `"ca_protein_mpnn"` — Cα-only ProteinMPNN

## Quick start

```python
import jax

from mufold.models.mpnn import DesignSettings, from_atom_array, load_model, sample

model = load_model("ligand_mpnn")  # loads in the background
inp = from_atom_array(atoms, DesignSettings(design_chains=("A",), temperature=0.1))

out = sample(model, inp, key=jax.random.key(0), num_sequences=8)
print(out.sequences)
```

`from_atom_array` reads selenomethionine as methionine and ignores waters,
hydrogens and atoms with zero occupancy. Atoms of other modified residues are
ligand context and get no sequence position. Residues missing a backbone atom
(N, CA, C or O; only CA for `ca_protein_mpnn`) are not designed and keep their
input amino acid.

## Usage

### Side-chain packing

Pack side-chain rotamers onto a backbone (with optional ligand context and
fixed-residue masks):

```python
import jax

from mufold.models.mpnn import PackerNetwork, pack_side_chains

packer = PackerNetwork.from_checkpoint_async().result()
packed = pack_side_chains(atoms, sequence, key=jax.random.key(0), model=packer)
```

### Bias and symmetry

`MPNNInput` accepts per-position amino-acid `bias`, pairwise `pair_bias`, and
`symmetry_group` / `symmetry_weight` for tied multi-chain or symmetric design.
Residues with the same non-negative group id receive the same amino acid.
