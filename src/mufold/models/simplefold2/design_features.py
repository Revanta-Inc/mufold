from collections.abc import Collection
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.alphabet import AMINO_ACIDS
from mufold.design.inputs import token_rows
from mufold.job import Assembly, Protein
from mufold.models.simplefold2.config import PLMConfig
from mufold.models.simplefold2.data.constants import AF3_TOKENS
from mufold.models.simplefold2.data.featurize import JobFeatures, features_for_job
from mufold.models.simplefold2.data.msa import sample_msa_inputs
from mufold.models.simplefold2.model.e1 import E1_VOCAB_SIZE, E1Tokenizer, soft_e1_tokens
from mufold.models.simplefold2.model.plm import (
    ESMC_VOCAB,
    E1Plan,
    EsmcPlan,
    build_e1_plan,
    build_esmc_plan,
    soft_esmc_tokens,
)
from mufold.nn.atoms import token_atom_table
from mufold.soft import DEFAULT_STRAIGHT_THROUGH, SEQUENCE_INPUTS, encode_soft_channel, straight_through_inputs

__all__ = [
    "AA_RES_TYPES",
    "E1_VOCAB_SIZE",
    "ESMC_VOCAB",
    "NUM_RES_TYPES",
    "SLOT_WIDTH",
    "AtomTemplates",
    "SimpleFold2DesignFeatures",
    "binder_rows_of_chain",
    "build_atom_templates",
    "token_rows",
]

AA_RES_TYPES: tuple[int, ...] = tuple(range(len(AMINO_ACIDS)))
NUM_RES_TYPES = len(AF3_TOKENS)
SLOT_WIDTH = 14
_BACKBONE = ("N", "CA", "C", "O")
_ATOM_FIELDS = (
    "ref_pos", "ref_element", "ref_charge", "ref_atom_name_chars",
    "ref_mask", "resolved_atom_mask", "atom_to_tokatom_idx",
)  # fmt: skip
_TOKEN_FIELDS = (
    "asym_id", "entity_id", "is_atomized", "is_dna", "is_ligand", "is_protein",
    "is_rna", "residue_index", "sym_id", "token_bonds_laplacian", "token_chiral_feats",
    "token_pad_mask", "max_num_tokens",
)  # fmt: skip


class AtomTemplates(eqx.Module):
    """Reference conformer atoms of the 20 standard amino acids, padded to ``SLOT_WIDTH`` slots."""

    ref_pos: jax.Array
    ref_element: jax.Array
    ref_charge: jax.Array
    ref_atom_name_chars: jax.Array
    ref_mask: jax.Array
    resolved_atom_mask: jax.Array
    atom_to_tokatom_idx: jax.Array
    mask: jax.Array
    representative: jax.Array


def build_atom_templates(*, ref_scale: float = 5.0) -> AtomTemplates:
    """Build once on the host from the same featurizer as SimpleFold2 inference."""
    job = features_for_job(Assembly((Protein(AMINO_ACIDS),)), ref_scale=ref_scale)
    f, owner, names = job.features, np.asarray(job.features["atom_to_token_map"]), np.asarray(job.atom_array.atom_name)
    n = len(AMINO_ACIDS)
    arrays = {k: np.zeros((n, SLOT_WIDTH, *np.asarray(f[k]).shape[1:]), np.asarray(f[k]).dtype) for k in _ATOM_FIELDS}
    mask, rep = np.zeros((n, SLOT_WIDTH), bool), np.zeros(n, np.int32)
    for tok in range(n):
        atoms = np.flatnonzero(owner == tok)
        if len(atoms) > SLOT_WIDTH or tuple(names[atoms[:4]]) != _BACKBONE:
            raise ValueError("expected one standard residue per token, starting N, CA, C, O")
        mask[tok, : len(atoms)] = True
        for k in _ATOM_FIELDS:
            arrays[k][tok, : len(atoms)] = np.asarray(f[k])[atoms]
        rep[tok] = int(f["token_rep_atom_idxs"][tok]) - int(atoms[0])
    return AtomTemplates(
        **{k: jnp.asarray(v) for k, v in arrays.items()}, mask=jnp.asarray(mask), representative=jnp.asarray(rep)
    )


def _check_binder(job: JobFeatures, rows: np.ndarray) -> str:
    f = job.features
    if not np.array_equal(rows, np.flatnonzero(job.asym_id == job.asym_id[rows[0]])):
        raise ValueError("design requires one complete chain in residue order")
    if (
        not bool(np.asarray(f["is_protein"])[rows].all())
        or bool(np.asarray(f["is_atomized"])[rows].any())
        or np.any(np.asarray(f["restype"])[rows].argmax(-1) >= len(AMINO_ACIDS))
    ):
        raise ValueError("design supports standard amino acids in the mutable chain only")
    if len(np.unique(job.residue_index[rows])) != len(rows):
        raise ValueError("the mutable chain must have one token per residue (no modified residues)")
    if np.any(np.isin(np.delete(job.entity_id, rows), job.entity_id[rows])):
        raise ValueError("the mutable chain must have an entity distinct from fixed chains")
    chain_id = str(job.token_chain_id[rows[0]])
    if chain_id in job.chain_msas:
        raise ValueError("build the mutable binder chain with unpaired_msa=None for sequence design")
    return chain_id


def _build_esmc_plan(job: JobFeatures, binder_chain: str, binder_rows: np.ndarray, plm: PLMConfig) -> EsmcPlan:
    plan, _ = build_esmc_plan(
        job.full_seqs,
        job.seq_gather_idxs,
        job.seq_scatter_idxs,
        job.features["is_protein"],
        n_tokens=job.n_token,
        max_chain_len=plm.esmc_max_full_seq_len,
        max_total_len=plm.esmc_max_total_seq_len,
        dedup=False,
        binder_chain=binder_chain,
        binder_rows=binder_rows,
    )
    if plan is None:
        raise ValueError("ESM-C full-sequence plan could not place the binder chain")
    return plan


def _build_e1_plan(
    job: JobFeatures, binder_chain: str, binder_rows: np.ndarray, plm: PLMConfig, *, msa_seed: int
) -> E1Plan:
    msa_in = sample_msa_inputs(
        full_seqs=job.full_seqs,
        seq_scatter_idxs=job.seq_scatter_idxs,
        chain_msas=job.chain_msas,
        rng=np.random.default_rng(msa_seed),
        n_msa=plm.n_msa,
        max_msa_seqlen=plm.max_msa_seqlen,
        max_context_tokens=plm.max_msa_context_tokens,
        e1_max_query_len=plm.e1_max_query_len,
        tokenizer=E1Tokenizer(max_num_positions_within_seq=plm.e1_max_query_len),
    )
    plan, _ = build_e1_plan(
        msa_in["e1_batch"],
        msa_in["e1_chains"],
        msa_in["e1_query_mask"],
        job.seq_gather_idxs,
        job.seq_scatter_idxs,
        n_tokens=job.n_token,
        binder_chain=binder_chain,
        binder_rows=binder_rows,
    )
    if plan is None:
        raise ValueError("E1 plan could not place the binder chain")
    return plan


class SimpleFold2DesignFeatures(eqx.Module):
    """Differentiable feature view for SimpleFold2 sequence design (mutable chain + fixed context)."""

    features: dict[str, jax.Array]
    templates: AtomTemplates
    binder_rows: jax.Array
    binder_atoms: jax.Array
    fixed_restype: jax.Array
    fixed_rep_atom_idxs: jax.Array
    token_atom_index: jax.Array
    token_atom_valid: jax.Array
    backbone_indices: jax.Array
    backbone_mask: jax.Array
    ligand_atoms: jax.Array
    ligand_atomic_numbers: jax.Array
    esmc_plan: EsmcPlan
    e1_plan: E1Plan
    atom_capacity: int = eqx.field(static=True)
    straight_through: frozenset[str] = eqx.field(static=True)
    soft_inputs = frozenset(SEQUENCE_INPUTS)

    def __init__(
        self,
        job: JobFeatures,
        binder_rows: np.ndarray,
        *,
        templates: AtomTemplates | None = None,
        straight_through: Collection[str] = DEFAULT_STRAIGHT_THROUGH,
        ref_scale: float = 5.0,
        plm: PLMConfig | None = None,
        msa_seed: int = 0,
    ) -> None:
        plm = PLMConfig() if plm is None else plm
        if (
            job.n_allocated_token != job.n_token
            or not bool(np.all(job.token_mask))
            or job.n_allocated_atom != job.n_atom
            or not bool(np.all(job.atom_mask))
        ):
            raise ValueError("design preparation requires an unpadded JobFeatures")
        self.straight_through = straight_through_inputs(straight_through)
        f, n = job.features, job.n_token
        rows = token_rows(binder_rows, n, "binder_rows")
        binder_chain = _check_binder(job, rows)
        fixed = np.setdiff1d(np.arange(n), rows)
        self.templates = build_atom_templates(ref_scale=ref_scale) if templates is None else templates

        # Buffer layout: fixed tokens keep their exact atoms; binder tokens get SLOT_WIDTH slots.
        old_owner = np.asarray(f["atom_to_token_map"], dtype=np.int64)
        counts = np.bincount(old_owner, minlength=n)
        is_binder = np.zeros(n, bool)
        is_binder[rows] = True
        width = np.where(is_binder, SLOT_WIDTH, counts)
        start, old_start = np.cumsum(width) - width, np.cumsum(counts) - counts
        capacity = int(width.sum())
        keep = ~is_binder[old_owner]
        to_new = np.full(len(old_owner), -1, np.int64)
        to_new[keep] = start[old_owner[keep]] + (np.arange(len(old_owner)) - old_start[old_owner])[keep]
        new_atoms = to_new[keep]

        def scatter(values: np.ndarray) -> np.ndarray:
            out = np.zeros((capacity, *values.shape[1:]), values.dtype)
            out[new_atoms] = values[keep]
            return out

        slot_owner = np.repeat(np.arange(n, dtype=np.int32), width)
        residue_uid = np.zeros(n, np.int32)
        residue_uid[old_owner] = np.asarray(f["ref_space_uid"], dtype=np.int32)
        fixed_mask = np.zeros(capacity, bool)
        fixed_mask[new_atoms] = True
        ta_idx, ta_valid = token_atom_table(slot_owner, np.ones(capacity, bool), n)

        atom_features: dict[str, Any] = {
            "atom_to_token_map": slot_owner,
            "ref_space_uid": residue_uid[slot_owner],
            "atom_pad_mask": fixed_mask,
            "is_atomized_atom_level": scatter(np.asarray(f["is_atomized_atom_level"], bool)),
            **{name: scatter(np.asarray(f[name])) for name in _ATOM_FIELDS},
        }
        token_features = {k: np.asarray(f[k]) for k in _TOKEN_FIELDS}
        self.features = {k: jnp.asarray(v) for k, v in (token_features | atom_features).items()}

        fixed_restype = np.asarray(f["restype"], dtype=np.float32).copy()
        fixed_restype[rows] = 0.0
        rep = np.zeros(n, np.int32)
        rep[fixed], rep[rows] = to_new[np.asarray(f["token_rep_atom_idxs"])[fixed]], start[rows]

        names = np.asarray(job.atom_array.atom_name)
        is_prot, is_atom = np.asarray(f["is_protein"], bool), np.asarray(f["is_atomized"], bool)
        backbone, complete = np.zeros((n, 4), np.int32), np.zeros(n, bool)
        for t in np.flatnonzero(is_prot & ~is_atom & ~is_binder):
            atoms = np.flatnonzero(old_owner == t)
            found = [np.flatnonzero(names[atoms] == nm) for nm in _BACKBONE]
            if all(len(i) == 1 for i in found):
                backbone[t], complete[t] = to_new[atoms[[int(i[0]) for i in found]]], True
        complete[rows] = True
        backbone[rows] = start[rows, None] + np.arange(4, dtype=np.int32)
        ligand = np.flatnonzero(~complete[old_owner] & keep)

        self.binder_rows = jnp.asarray(rows, jnp.int32)
        self.binder_atoms = jnp.asarray(start[rows, None] + np.arange(SLOT_WIDTH), jnp.int32)
        self.fixed_restype = jnp.asarray(fixed_restype)
        self.fixed_rep_atom_idxs = jnp.asarray(rep, jnp.int32)
        self.token_atom_index = jnp.asarray(ta_idx, jnp.int32)
        self.token_atom_valid = jnp.asarray(ta_valid, jnp.bool_)
        self.backbone_indices = jnp.asarray(backbone, jnp.int32)
        self.backbone_mask = jnp.asarray(np.broadcast_to(complete[:, None], (n, 4)))
        self.ligand_atoms = jnp.asarray(to_new[ligand], jnp.int32)
        self.ligand_atomic_numbers = jnp.asarray(np.asarray(f["ref_element"])[ligand], jnp.int32)
        self.atom_capacity = capacity
        self.esmc_plan = _build_esmc_plan(job, binder_chain, rows, plm)
        self.e1_plan = _build_e1_plan(job, binder_chain, rows, plm, msa_seed=msa_seed)

    @property
    def n_tokens(self) -> int:
        return len(self.fixed_restype)

    @property
    def design_length(self) -> int:
        return len(self.binder_rows)

    def _check(self, probabilities: jax.Array) -> None:
        if probabilities.shape != (self.design_length, len(AMINO_ACIDS)):
            raise ValueError("expected [L_design,20] sequence probabilities")

    def __call__(self, probabilities: jax.Array) -> dict[str, jax.Array]:
        self._check(probabilities)
        res_soft = encode_soft_channel(probabilities, "residues", self.straight_through, AA_RES_TYPES, NUM_RES_TYPES)
        ids = jax.lax.stop_gradient(probabilities.argmax(-1))
        t, slots = self.templates, self.binder_atoms
        f = dict(self.features)
        f["restype"] = self.fixed_restype.astype(res_soft.dtype).at[self.binder_rows].set(res_soft)
        for name in _ATOM_FIELDS:
            f[name] = f[name].at[slots].set(getattr(t, name)[ids])
        atom_mask = f["atom_pad_mask"].at[slots].set(t.mask[ids])
        f["atom_pad_mask"] = atom_mask
        f["token_rep_atom_idxs"] = self.fixed_rep_atom_idxs.at[self.binder_rows].set(
            slots[:, 0] + t.representative[ids]
        )
        return {
            **{k: v[None] for k, v in f.items()},
            "token_atom_index": self.token_atom_index,
            "token_atom_mask": self.token_atom_valid & atom_mask[self.token_atom_index],
        }

    def esmc_tokens(self, probabilities: jax.Array, *, soft: bool = True) -> jax.Array:
        self._check(probabilities)
        p = self.esmc_plan
        return soft_esmc_tokens(p.input_ids, p.binder_b, p.binder_pos, probabilities, soft=soft)

    def e1_tokens(self, probabilities: jax.Array, *, soft: bool = True) -> jax.Array:
        self._check(probabilities)
        p = self.e1_plan
        return soft_e1_tokens(p.input_ids, p.binder_b, p.binder_pos, probabilities, soft=soft)


def binder_rows_of_chain(job: JobFeatures, chain_id: str) -> np.ndarray:
    rows = np.flatnonzero(job.token_chain_id == chain_id)
    if len(rows) == 0:
        raise KeyError(f"no chain {chain_id!r}; the job has {[c.chain_id for c in job.chains]}")
    return rows
