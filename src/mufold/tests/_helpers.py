from collections.abc import Callable, Iterable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold import Assembly, Template
from mufold.alphabet import AMINO_ACIDS
from mufold.atom_array import Atom, AtomArray
from mufold.design import OutputLoss, OutputRequirements
from mufold.models.boltz2.data.features import features_for_job as boltz2_features
from mufold.models.esmfold2.data import features_for_job as esmfold2_features
from mufold.models.mol1.data import features_for_job as mol1_features
from mufold.models.opendde.data import features_for_job as opendde_features
from mufold.models.promera.data import features_for_job as promera_features
from mufold.models.promera2.data import features_for_job as promera2_features
from mufold.models.protenix2.data import features_for_job as protenix_features
from mufold.prepared import PreparedJob
from mufold.sampling import SamplerDraws

_AA_THREE = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
}

CUSTOM_AA_CIF = """data_XAA
_chem_comp.id XAA
_chem_comp.type 'L-peptide linking'
_chem_comp.one_letter_code A
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
N N 0 N -1.4 0.0 0.0
CA C 0 N 0.0 0.0 0.0
C C 0 N 0.5 1.4 0.0
O O 0 N 0.0 2.5 0.0
CB C 0 N 0.5 -0.7 1.2
OXT O 0 Y 1.8 1.5 0.0
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
N CA SING
CA C SING
CA CB SING
C O DOUB
C OXT SING
"""

ALL_ATOM_FEATURIZERS: dict[str, Callable[[Assembly], PreparedJob]] = {
    "boltz2": lambda job: boltz2_features(job, seed=0, augment=False),
    "protenix2": lambda job: protenix_features(job, ref_pos_augment=False),
    "mol1": lambda job: mol1_features(job, ref_pos_augment=False),
    "opendde": lambda job: opendde_features(job, rng=np.random.default_rng(0)),
    "promera": lambda job: promera_features(job, rng=np.random.RandomState(0)),
    "promera2": lambda job: promera2_features(job, rng=np.random.RandomState(0)),
    "esmfold2": lambda job: esmfold2_features(job),
}


def featurize_all_atom_ports(job: Assembly, *, ports: Iterable[str] | None = None) -> dict[str, PreparedJob]:
    names = ALL_ATOM_FEATURIZERS if ports is None else ports
    return {name: ALL_ATOM_FEATURIZERS[name](job) for name in names}


def randomize_tree[M](module: M, key: jax.Array, scale: float = 0.2, *, only_zeros: bool = False) -> M:
    leaves, treedef = jax.tree.flatten(module)
    keys = jax.random.split(key, len(leaves))

    def fill(leaf: Any, k: jax.Array) -> Any:
        if not eqx.is_inexact_array(leaf):
            return leaf
        if only_zeros and bool(jnp.any(leaf != 0)):
            return leaf
        return (jax.random.normal(k, leaf.shape, leaf.dtype) * scale).astype(leaf.dtype)

    return jax.tree.unflatten(treedef, [fill(leaf, k) for leaf, k in zip(leaves, keys, strict=True)])


def one_hot_sequence(seq: str) -> np.ndarray:
    arr = np.zeros((len(seq), len(AMINO_ACIDS)), dtype=np.float32)
    for i, ch in enumerate(seq):
        arr[i, AMINO_ACIDS.index(ch)] = 1.0
    return arr


def soft_probabilities(seq: str, *, sharpness: float = 0.8) -> jax.Array:
    oh = one_hot_sequence(seq)
    return jnp.asarray(sharpness * oh + (1.0 - sharpness) / len(AMINO_ACIDS), dtype=jnp.float32)


def synthetic_backbone_atoms(seq: str, *, chain_id: str = "T", include_o: bool = True) -> AtomArray:
    backbone = [("N", "N", -1.2, 0.4), ("CA", "C", 0.0, 0.0), ("C", "C", 1.3, 0.5)]
    if include_o:
        backbone.append(("O", "O", 1.8, 1.6))
    atoms: list[Atom] = []
    for idx, letter in enumerate(seq, start=1):
        res_name = _AA_THREE.get(letter, "ALA")
        x = float(idx) * 3.8
        for aname, el, dx, dy in backbone:
            atoms.append(
                Atom([x + dx, dy, 0.0], chain_id=chain_id, res_id=idx, res_name=res_name, atom_name=aname, element=el)
            )
        if letter != "G":
            atoms.append(
                Atom([x, -1.2, 0.8], chain_id=chain_id, res_id=idx, res_name=res_name, atom_name="CB", element="C")
            )
    arr = AtomArray(len(atoms))
    for i, atom in enumerate(atoms):
        arr[i] = atom
    return arr


def synthetic_backbone_template(
    seq: str,
    *,
    chain_id: str = "T",
    name: str | None = None,
    include_o: bool = True,
) -> Template:
    return Template(synthetic_backbone_atoms(seq, chain_id=chain_id, include_o=include_o), chain_id, name=name)


class BackboneLoss(OutputLoss):
    coordinate_gradients: bool = eqx.field(static=True, default=True)
    scale: float = eqx.field(static=True, default=1.0)

    @property
    def requires_structure(self) -> bool:
        return True

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(backbone=True, coordinate_gradients=self.coordinate_gradients)

    def __call__(self, sequence, output, *, key):
        del sequence, key
        value = jnp.square(output.backbone_coordinates * self.scale).mean()
        return value, {"backbone": value}


def sampler_draws(
    n_atom: int,
    pad_atoms: int = 0,
    *,
    num_samples: int = 2,
    num_steps: int = 3,
    seed: int = 5,
) -> SamplerDraws:
    keys = jax.random.split(jax.random.key(seed), 4)
    init = jax.random.normal(keys[0], (num_samples, n_atom, 3))
    noise = jax.random.normal(keys[1], (num_samples, num_steps, n_atom, 3))
    rotation = jnp.broadcast_to(jnp.eye(3), (num_samples, num_steps, 3, 3))
    translation = jax.random.normal(keys[2], (num_samples, num_steps, 3))
    pad = ((0, 0), (0, pad_atoms), (0, 0))
    return SamplerDraws(
        jnp.pad(init, pad),
        jnp.pad(noise, ((0, 0), *pad)),
        rotation,
        translation,
    )


def relative_deviation(a: jax.Array | np.ndarray, b: jax.Array | np.ndarray) -> float:
    a_np, b_np = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a_np - b_np).max() / max(float(np.abs(b_np).max()), 1e-6))


def record_token_shapes(monkeypatch: Any, cls: type) -> list[tuple[int, int]]:
    """Record ``(batch, length)`` of each ``cls.__call__`` invocation's primary token/embedding input."""
    calls: list[tuple[int, int]] = []
    orig = cls.__call__

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        tok = next(
            v
            for v in (*args[:1], *(kwargs.get(k) for k in ("input_ids", "inputs_embeds", "soft_tokens")))
            if v is not None
        )
        calls.append((int(tok.shape[0]), int(tok.shape[1])))
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(cls, "__call__", spy)
    return calls
