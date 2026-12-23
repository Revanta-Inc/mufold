from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.alphabet import AMINO_ACIDS
from mufold.ccd import ConformerStore
from mufold.design.inputs import token_rows
from mufold.job import Assembly, Protein
from mufold.models.esmc.tokenizer import amino_acid_probabilities
from mufold.models.esmfold2.data.ccd import Ccd
from mufold.models.esmfold2.data.constants import ESM_PROTEIN_VOCAB, MOL_TYPE_PROTEIN, PROTEIN_1TO3, PROTEIN_HEAVY_ATOMS
from mufold.models.esmfold2.data.features import padded_atom_count
from mufold.models.esmfold2.data.lm import lm_inputs
from mufold.models.esmfold2.data.pipeline import JobFeatures, features_for_job
from mufold.models.esmfold2.model.common import NUM_RES_TYPES
from mufold.soft import (
    DEFAULT_STRAIGHT_THROUGH,
    SEQUENCE_INPUTS,
    encode_soft_channels,
    inject_soft_sequence,
    straight_through_inputs,
)
from mufold.soft import straight_through as straight_through_probs

__all__ = [
    "AA_RES_TYPES",
    "ESMC_VOCAB",
    "ESM_IDS",
    "RES_TYPE_OFFSET",
    "SLOT_WIDTH",
    "AtomTemplates",
    "ESMFold2DesignFeatures",
    "binder_rows_of_chain",
    "build_atom_templates",
    "soft_lm_tokens",
    "token_rows",
]

RES_TYPE_OFFSET = 2
"""The 20 standard amino acids start at this offset, in AMINO_ACIDS order."""
AA_RES_TYPES = tuple(range(RES_TYPE_OFFSET, RES_TYPE_OFFSET + len(AMINO_ACIDS)))
ESM_IDS = tuple(ESM_PROTEIN_VOCAB[a] for a in AMINO_ACIDS)
"""Indexed by the shared amino acid alphabet."""
SLOT_WIDTH = max(len(PROTEIN_HEAVY_ATOMS[PROTEIN_1TO3[a]]) for a in AMINO_ACIDS)
ESMC_VOCAB = 64
_BACKBONE = ("N", "CA", "C", "O")
_ATOM_FIELDS = ("ref_pos", "ref_element", "ref_charge", "ref_atom_name_chars")


class AtomTemplates(eqx.Module):
    """The reference conformer atoms of the 20 standard residues, padded to `SLOT_WIDTH` slots."""

    ref_pos: jax.Array  # [20, W, 3]
    ref_element: jax.Array  # [20, W]
    ref_charge: jax.Array  # [20, W]
    ref_atom_name_chars: jax.Array  # [20, W, 4]
    mask: jax.Array  # [20, W]
    representative: jax.Array  # [20]


def build_atom_templates(ccd: Ccd | ConformerStore | Path | str | None = None) -> AtomTemplates:
    """Build once on the host, from the same featurizer and CCD store as a prediction."""
    job = features_for_job(Assembly((Protein(AMINO_ACIDS),)), ccd=ccd)
    f = job.features
    real = np.asarray(f["atom_attention_mask"], bool)
    owner = np.asarray(f["atom_to_token"])
    names = np.asarray(job.atom_array.atom_name)
    n = len(AMINO_ACIDS)
    arrays = {
        name: np.zeros((n, SLOT_WIDTH, *np.asarray(f[name]).shape[1:]), np.asarray(f[name]).dtype)
        for name in _ATOM_FIELDS
    }
    mask = np.zeros((n, SLOT_WIDTH), bool)
    representative = np.zeros(n, np.int32)
    for token in range(n):
        atoms = np.flatnonzero(real & (owner == token))
        if len(atoms) > SLOT_WIDTH or tuple(names[atoms[:4]]) != _BACKBONE:
            raise ValueError("expected one standard residue per token, starting N, CA, C, O")
        mask[token, : len(atoms)] = True
        for name in _ATOM_FIELDS:
            arrays[name][token, : len(atoms)] = np.asarray(f[name])[atoms]
        representative[token] = int(f["distogram_atom_idx"][token]) - atoms[0]
    return AtomTemplates(
        **{name: jnp.asarray(value) for name, value in arrays.items()},
        mask=jnp.asarray(mask),
        representative=jnp.asarray(representative),
    )


def soft_lm_tokens(
    lm_input_ids: jax.Array,
    lm_positions: jax.Array | np.ndarray,
    probabilities: jax.Array | np.ndarray,
    *,
    soft: bool = True,
    straight_through: bool = False,
) -> jax.Array:
    """Build pure-JAX ESM-C inputs: hard token ids ``[Lm]`` or soft token weights ``[Lm, ESMC_VOCAB]``.

    With ``soft=True, straight_through=True``, ESM-C sees rounded one-hot tokens in the forward pass while
    retaining the straight-through gradient with respect to ``probabilities``.
    """
    ids_in = jnp.asarray(lm_input_ids, dtype=jnp.int32)
    pos = jnp.asarray(lm_positions, dtype=jnp.int32)
    probs = jnp.asarray(probabilities)
    if not soft:
        ids = jnp.asarray(ESM_IDS, jnp.int32)[jax.lax.stop_gradient(probs.argmax(-1))]
        return ids_in.at[pos].set(ids)
    if straight_through:
        probs = straight_through_probs(probs)
    base = jax.nn.one_hot(ids_in, ESMC_VOCAB, dtype=probs.dtype)
    return base.at[pos].set(amino_acid_probabilities(probs))


def _check_binder(job: JobFeatures, rows: np.ndarray) -> None:
    """The binder must be one whole chain of standard residues, one token each, with an entity of its own."""
    f = job.features
    asym, residue, entity = job.asym_id, job.residue_index, job.entity_id
    mol_type, res_type = np.asarray(f["mol_type"]), np.asarray(f["res_type"])
    if not np.array_equal(rows, np.flatnonzero(asym == asym[rows[0]])):
        raise ValueError("design currently requires one complete chain in residue order")
    if np.any(mol_type[rows] != MOL_TYPE_PROTEIN) or np.any(~np.isin(res_type[rows], AA_RES_TYPES)):
        raise ValueError("design currently supports standard amino acids in the mutable chain only")
    if len(np.unique(residue[rows])) != len(rows):
        raise ValueError("the mutable chain must have one token per residue (no modified residues)")
    if np.any(np.isin(np.delete(entity, rows), entity[rows])):
        raise ValueError("the mutable chain must have an entity distinct from fixed chains")
    if "msa" in f and np.asarray(f["msa"]).shape[0] > 1:
        raise ValueError(
            "design feeds the model a depth-one soft alignment of the complex, as the reference does; "
            "build the job with unpaired_msa=None and paired_msa=None on each Protein"
        )


class ESMFold2DesignFeatures(eqx.Module):
    """The mutable chain must be complete and contain only standard amino acids."""

    features: dict[str, jax.Array]
    templates: AtomTemplates
    binder_rows: jax.Array  # [L] token rows
    binder_atoms: jax.Array  # [L, W] buffer indices of each binder residue's slots
    fixed_res_type: jax.Array  # [n, 33] one-hot residue types of the fixed tokens (zero on binder rows)
    fixed_distogram_atom_idx: jax.Array  # [n] buffer index of each fixed token's representative atom
    intra_token_idx: jax.Array  # [A] position of each atom within its token
    backbone_indices: jax.Array  # [n, 4] N, CA, C, O buffer indices (0 where the token has no backbone)
    backbone_mask: jax.Array  # [n, 4] all True for a complete protein residue, all False otherwise
    ligand_atoms: jax.Array  # [K] buffer indices of the atoms of tokens that are not complete protein residues
    ligand_atomic_numbers: jax.Array  # [K]
    lm_input_ids: jax.Array  # [Lm] ESM-C ids of the placeholder job
    lm_sequence_id: jax.Array  # [Lm]
    token_lm_index: jax.Array  # [n]
    lm_binder_positions: jax.Array  # [L] ESM-C positions of the binder residues
    atom_capacity: int = eqx.field(static=True)
    straight_through: frozenset[str] = eqx.field(static=True)
    soft_inputs = frozenset(SEQUENCE_INPUTS)

    def __init__(
        self,
        job: JobFeatures,
        binder_rows: np.ndarray,
        *,
        templates: AtomTemplates | None = None,
        ccd: Ccd | ConformerStore | Path | str | None = None,
        straight_through: Collection[str] = DEFAULT_STRAIGHT_THROUGH,
    ) -> None:
        if (
            job.n_allocated_token != job.n_token
            or not bool(np.all(job.token_mask))
            or not bool(np.all(job.atom_mask[: job.n_atom]))
            or job.n_allocated_atom != padded_atom_count(job.n_atom)
        ):
            raise ValueError("design preparation requires an unpadded JobFeatures")
        self.straight_through = straight_through_inputs(straight_through)
        f: Mapping[str, Any] = job.features
        n = job.n_token
        rows = token_rows(binder_rows, n, "binder_rows")
        _check_binder(job, rows)
        fixed = np.setdiff1d(np.arange(n), rows)
        res_type = np.asarray(f["res_type"])
        self.templates = build_atom_templates(ccd) if templates is None else templates

        # Buffer layout: fixed tokens keep their atoms, binder tokens get SLOT_WIDTH slots, in token order.
        real = np.asarray(f["atom_attention_mask"], bool)
        old_owner = np.asarray(f["atom_to_token"])[real]
        n_real = len(old_owner)
        counts = np.bincount(old_owner, minlength=n)
        is_binder = np.zeros(n, bool)
        is_binder[rows] = True
        width = np.where(is_binder, SLOT_WIDTH, counts)
        start = np.cumsum(width) - width
        capacity = padded_atom_count(int(width.sum()))
        old_start = np.cumsum(counts) - counts
        keep = ~is_binder[old_owner]
        within = np.arange(n_real) - old_start[old_owner]
        to_new = np.full(n_real, -1, np.int64)
        to_new[keep] = start[old_owner[keep]] + within[keep]
        new_atoms = to_new[keep]

        def scatter(values: np.ndarray) -> np.ndarray:
            out = np.zeros((capacity, *values.shape[1:]), values.dtype)
            out[new_atoms] = values[real][keep]
            return out

        owner = np.zeros(capacity, np.int64)
        space_uid = np.zeros(capacity, np.int64)
        slot_owner = np.repeat(np.arange(n), width)
        owner[: len(slot_owner)] = slot_owner
        # A binder residue's atoms share its residue counter; read it off one of the placeholder's atoms.
        residue_uid = np.zeros(n, np.int64)
        residue_uid[old_owner] = np.asarray(f["ref_space_uid"])[real]
        space_uid[: len(slot_owner)] = residue_uid[slot_owner]
        fixed_mask = np.zeros(capacity, bool)
        fixed_mask[new_atoms] = True
        intra = np.zeros(capacity, np.int64)
        intra[: len(slot_owner)] = np.arange(len(slot_owner)) - start[slot_owner]
        atom_features = {
            "atom_to_token": owner,
            "ref_space_uid": space_uid,
            "atom_attention_mask": fixed_mask,
            **{name: scatter(np.asarray(f[name])) for name in _ATOM_FIELDS},
        }

        token_features = {
            "token_index": job.token_index,
            "residue_index": job.residue_index,
            "asym_id": job.asym_id,
            "sym_id": np.asarray(f["sym_id"]),
            "entity_id": job.entity_id,
            "token_bonds": np.asarray(f["token_bonds"]),
            "mol_type": np.asarray(f["mol_type"]),
        }
        token_features["token_attention_mask"] = np.asarray(f["token_attention_mask"], bool)
        self.features = {k: jnp.asarray(v) for k, v in (token_features | atom_features).items()}

        fixed_res_type = np.zeros((n, NUM_RES_TYPES), np.float32)
        fixed_res_type[fixed, res_type[fixed]] = 1.0
        rep = np.zeros(n, np.int64)
        rep[fixed] = to_new[np.asarray(f["distogram_atom_idx"])[fixed]]
        rep[rows] = start[rows]  # overwritten by the rounded residue type
        names = np.asarray(job.atom_array.atom_name)
        backbone = np.zeros((n, 4), np.int64)
        complete = np.zeros(n, bool)
        for token in job.tokens:
            if is_binder[token.token_index] or token.mol_type != MOL_TYPE_PROTEIN:
                continue
            atoms = np.arange(token.atom_start, token.atom_start + token.atom_count)
            found = [np.flatnonzero(names[atoms] == name) for name in _BACKBONE]
            if all(len(i) == 1 for i in found):
                backbone[token.token_index] = to_new[atoms[[int(i[0]) for i in found]]]
                complete[token.token_index] = True
        complete[rows] = True
        backbone[rows] = start[rows, None] + np.arange(4)
        ligand = np.flatnonzero(~complete[old_owner] & ~is_binder[old_owner])
        self.binder_rows = jnp.asarray(rows, jnp.int32)
        self.binder_atoms = jnp.asarray(start[rows, None] + np.arange(SLOT_WIDTH), jnp.int32)
        self.fixed_res_type = jnp.asarray(fixed_res_type)
        self.fixed_distogram_atom_idx = jnp.asarray(rep, jnp.int32)
        self.intra_token_idx = jnp.asarray(intra, jnp.int32)
        self.backbone_indices = jnp.asarray(backbone, jnp.int32)
        self.backbone_mask = jnp.asarray(np.broadcast_to(complete[:, None], (n, 4)))
        self.ligand_atoms = jnp.asarray(to_new[ligand], jnp.int32)
        self.ligand_atomic_numbers = jnp.asarray(np.asarray(f["ref_element"])[real][ligand], jnp.int32)

        lm = lm_inputs(f)
        if np.any(lm.token_lm_index[rows] < 0):
            raise ValueError("every binder residue must be an ESM-C position")
        self.lm_input_ids = jnp.asarray(lm.lm_input_ids, jnp.int32)
        self.lm_sequence_id = jnp.asarray(lm.lm_sequence_id, jnp.int32)
        self.token_lm_index = jnp.asarray(lm.token_lm_index, jnp.int32)
        self.lm_binder_positions = jnp.asarray(lm.token_lm_index[rows], jnp.int32)
        self.atom_capacity = capacity

    @property
    def n_tokens(self) -> int:
        return len(self.fixed_res_type)

    @property
    def design_length(self) -> int:
        return len(self.binder_rows)

    def _check(self, probabilities: jax.Array) -> None:
        if probabilities.shape != (self.design_length, len(AMINO_ACIDS)):
            raise ValueError("expected [L_design,20] sequence probabilities")

    def sequence_features(self, probabilities: jax.Array) -> dict[str, jax.Array]:
        """Fixed rows stay one-hot. Straight-through inputs round binder rows while retaining their soft gradient."""
        self._check(probabilities)
        channels = encode_soft_channels(probabilities, self.straight_through, AA_RES_TYPES, NUM_RES_TYPES)
        res_type, alignment, profile = inject_soft_sequence(
            self.fixed_res_type,
            self.fixed_res_type[None],
            self.fixed_res_type,
            self.binder_rows,
            channels,
            replace_profile=True,
        )
        assert alignment is not None
        assert profile is not None
        return {**self.features, "res_type": res_type, "profile": profile, "alignment": alignment[0]}

    def __call__(self, probabilities: jax.Array) -> dict[str, jax.Array]:
        f = self.sequence_features(probabilities)
        ids = jax.lax.stop_gradient(probabilities.argmax(-1))
        t, slots = self.templates, self.binder_atoms
        for name in _ATOM_FIELDS:
            f[name] = f[name].at[slots].set(getattr(t, name)[ids])
        f["atom_attention_mask"] = f["atom_attention_mask"].at[slots].set(t.mask[ids])
        f["distogram_atom_idx"] = self.fixed_distogram_atom_idx.at[self.binder_rows].set(
            slots[:, 0] + t.representative[ids]
        )
        f["intra_token_idx"] = self.intra_token_idx
        return f

    def lm_tokens(self, probabilities: jax.Array, *, soft: bool = True, straight_through: bool = False) -> jax.Array:
        """The ESM-C input: ids `[Lm]` of the rounded sequence, or weights `[Lm, vocab]` with the binder soft."""
        self._check(probabilities)
        return soft_lm_tokens(
            self.lm_input_ids,
            self.lm_binder_positions,
            probabilities,
            soft=soft,
            straight_through=straight_through,
        )


def binder_rows_of_chain(job: JobFeatures, chain_id: str) -> np.ndarray:
    for asym, chain in enumerate(job.chains):
        if chain.chain_id == chain_id:
            return np.flatnonzero(job.asym_id == asym)
    raise KeyError(f"no chain {chain_id!r}; the job has {[c.chain_id for c in job.chains]}")
