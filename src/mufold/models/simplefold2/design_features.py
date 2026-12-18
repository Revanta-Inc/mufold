from collections.abc import Collection
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.alphabet import AMINO_ACIDS
from mufold.design.inputs import token_rows
from mufold.job import Assembly, Protein
from mufold.models.esmc.tokenizer import EsmcTokenizer
from mufold.models.simplefold2.config import PLMConfig
from mufold.models.simplefold2.data.constants import AF3_TOKENS
from mufold.models.simplefold2.data.featurize import JobFeatures, features_for_job
from mufold.models.simplefold2.data.msa import sample_msa_inputs
from mufold.models.simplefold2.model.e1 import E1_VOCAB_SIZE, E1Tokenizer, soft_e1_tokens
from mufold.models.simplefold2.model.plm import ESMC_VOCAB, plan_esmc_full_seq_rows, soft_esmc_tokens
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
    "ref_pos",
    "ref_element",
    "ref_charge",
    "ref_atom_name_chars",
    "ref_mask",
    "resolved_atom_mask",
    "atom_to_tokatom_idx",
)


class AtomTemplates(eqx.Module):
    """Reference conformer atoms of the 20 standard amino acids, padded to ``SLOT_WIDTH`` slots."""

    ref_pos: jax.Array  # [20, W, 3]
    ref_element: jax.Array  # [20, W]
    ref_charge: jax.Array  # [20, W]
    ref_atom_name_chars: jax.Array  # [20, W, 4]
    ref_mask: jax.Array  # [20, W]
    resolved_atom_mask: jax.Array  # [20, W]
    atom_to_tokatom_idx: jax.Array  # [20, W]
    mask: jax.Array  # [20, W]
    representative: jax.Array  # [20]


def build_atom_templates(*, ref_scale: float = 5.0) -> AtomTemplates:
    """Build once on the host from the same featurizer as SimpleFold2 inference."""
    job = features_for_job(Assembly((Protein(AMINO_ACIDS),)), ref_scale=ref_scale)
    f = job.features
    owner = np.asarray(f["atom_to_token_map"])
    names = np.asarray(job.atom_array.atom_name)
    n = len(AMINO_ACIDS)
    arrays = {
        name: np.zeros((n, SLOT_WIDTH, *np.asarray(f[name]).shape[1:]), np.asarray(f[name]).dtype)
        for name in _ATOM_FIELDS
    }
    mask = np.zeros((n, SLOT_WIDTH), bool)
    representative = np.zeros(n, np.int32)
    for tok in range(n):
        atoms = np.flatnonzero(owner == tok)
        if len(atoms) > SLOT_WIDTH or tuple(names[atoms[:4]]) != _BACKBONE:
            raise ValueError("expected one standard residue per token, starting N, CA, C, O")
        mask[tok, : len(atoms)] = True
        for name in _ATOM_FIELDS:
            arrays[name][tok, : len(atoms)] = np.asarray(f[name])[atoms]
        representative[tok] = int(f["token_rep_atom_idxs"][tok]) - int(atoms[0])
    return AtomTemplates(
        **{name: jnp.asarray(val) for name, val in arrays.items()},
        mask=jnp.asarray(mask),
        representative=jnp.asarray(representative),
    )


def _check_binder(job: JobFeatures, rows: np.ndarray) -> str:
    f = job.features
    asym, residue, entity = job.asym_id, job.residue_index, job.entity_id
    if not np.array_equal(rows, np.flatnonzero(asym == asym[rows[0]])):
        raise ValueError("design requires one complete chain in residue order")
    if not bool(np.asarray(f["is_protein"])[rows].all()) or bool(np.asarray(f["is_atomized"])[rows].any()):
        raise ValueError("design supports standard amino acids in the mutable chain only")
    if np.any(np.asarray(f["restype"])[rows].argmax(-1) >= len(AMINO_ACIDS)):
        raise ValueError("design supports standard amino acids in the mutable chain only")
    if len(np.unique(residue[rows])) != len(rows):
        raise ValueError("the mutable chain must have one token per residue (no modified residues)")
    if np.any(np.isin(np.delete(entity, rows), entity[rows])):
        raise ValueError("the mutable chain must have an entity distinct from fixed chains")
    chain_id = str(job.token_chain_id[rows[0]])
    if chain_id in job.chain_msas:
        raise ValueError("build the mutable binder chain with unpaired_msa=None for sequence design")
    return chain_id


def _build_esmc_plan(
    job: JobFeatures, binder_chain: str, binder_rows: np.ndarray, plm: PLMConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    is_prot = np.asarray(job.features["is_protein"], dtype=bool)
    chains = [
        cid
        for cid, seq in job.full_seqs.items()
        if seq
        and cid in job.seq_gather_idxs
        and cid in job.seq_scatter_idxs
        and len(job.seq_scatter_idxs[cid]) > 0
        and bool(is_prot[job.seq_scatter_idxs[cid]].any())
    ]
    rows_str, placement = plan_esmc_full_seq_rows(
        job.full_seqs,
        job.seq_gather_idxs,
        chains,
        max_chain_len=plm.esmc_max_full_seq_len,
        max_total_len=plm.esmc_max_total_seq_len,
        dedup=False,
    )
    if not rows_str or binder_chain not in placement:
        raise ValueError("ESM-C full-sequence plan could not place the binder chain")
    tokenizer = EsmcTokenizer()
    ids = np.asarray(
        tokenizer(rows_str, padding=True, add_special_tokens=True, return_tensors="np")["input_ids"], dtype=np.int32
    )
    seq_id = np.where(ids != tokenizer.pad_token_id, 0, -1).astype(np.int32)
    s_rows, s_b, s_pos = [], [], []
    binder_map: dict[int, tuple[int, int]] = {}
    for cid in chains:
        b, p = placement[cid]
        pos = p + 1
        sc = np.asarray(job.seq_scatter_idxs[cid], dtype=np.int32)
        s_rows.append(sc)
        s_b.append(np.full(len(sc), b, dtype=np.int32))
        s_pos.append(pos.astype(np.int32))
        if cid == binder_chain:
            for tok_row, esm_pos in zip(sc.tolist(), pos.tolist(), strict=True):
                binder_map[tok_row] = (b, esm_pos)
    binder_b = np.array([binder_map[int(r)][0] for r in binder_rows], dtype=np.int32)
    binder_pos = np.array([binder_map[int(r)][1] for r in binder_rows], dtype=np.int32)
    return (
        ids,
        seq_id,
        np.concatenate(s_rows),
        np.concatenate(s_b),
        np.concatenate(s_pos),
        binder_b,
        binder_pos,
    )


def _build_e1_plan(
    job: JobFeatures, binder_chain: str, binder_rows: np.ndarray, plm: PLMConfig, *, msa_seed: int
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    tok = E1Tokenizer(max_num_positions_within_seq=plm.e1_max_query_len)
    msa_in = sample_msa_inputs(
        full_seqs=job.full_seqs,
        seq_scatter_idxs=job.seq_scatter_idxs,
        chain_msas=job.chain_msas,
        rng=np.random.default_rng(msa_seed),
        n_msa=plm.n_msa,
        max_msa_seqlen=plm.max_msa_seqlen,
        max_context_tokens=plm.max_msa_context_tokens,
        e1_max_query_len=plm.e1_max_query_len,
        tokenizer=tok,
    )
    e1_batch, e1_chains, e1_qmask = msa_in["e1_batch"], msa_in["e1_chains"], msa_in["e1_query_mask"]
    if not e1_batch or binder_chain not in e1_chains:
        raise ValueError("E1 plan could not place the binder chain")
    positions = [np.flatnonzero(np.asarray(m, dtype=bool)) for m in e1_qmask]
    gather = np.zeros((len(positions), max(len(p) for p in positions)), dtype=np.int32)
    for b, p in enumerate(positions):
        gather[b, : len(p)] = p
    s_rows, s_b, s_q = [], [], []
    binder_map: dict[int, tuple[int, int]] = {}
    for b, cid in enumerate(e1_chains):
        g = np.asarray(job.seq_gather_idxs[cid], dtype=np.int32)
        sc = np.asarray(job.seq_scatter_idxs[cid], dtype=np.int32)
        s_rows.append(sc)
        s_b.append(np.full(len(sc), b, dtype=np.int32))
        s_q.append(g)
        if cid == binder_chain:
            for tok_row, gv in zip(sc.tolist(), g.tolist(), strict=True):
                binder_map[tok_row] = (b, int(positions[b][gv]))
    binder_b = np.array([binder_map[int(r)][0] for r in binder_rows], dtype=np.int32)
    binder_pos = np.array([binder_map[int(r)][1] for r in binder_rows], dtype=np.int32)
    return (
        np.asarray(e1_batch["input_ids"], dtype=np.int32),
        np.asarray(e1_batch["within_seq_position_ids"], dtype=np.int32),
        np.asarray(e1_batch["global_position_ids"], dtype=np.int32),
        np.asarray(e1_batch["sequence_ids"], dtype=np.int32),
        gather,
        np.concatenate(s_rows),
        np.concatenate(s_b),
        np.concatenate(s_q),
        binder_b,
        binder_pos,
    )


class SimpleFold2DesignFeatures(eqx.Module):
    """Differentiable feature view for SimpleFold2 sequence design (mutable chain + fixed context)."""

    features: dict[str, jax.Array]
    templates: AtomTemplates
    binder_rows: jax.Array  # [L]
    binder_atoms: jax.Array  # [L, W]
    fixed_restype: jax.Array  # [T, 32]
    fixed_rep_atom_idxs: jax.Array  # [T]
    token_atom_index: jax.Array  # [T, max_w]
    token_atom_valid: jax.Array  # [T, max_w]
    backbone_indices: jax.Array  # [T, 4]
    backbone_mask: jax.Array  # [T, 4]
    ligand_atoms: jax.Array  # [K]
    ligand_atomic_numbers: jax.Array  # [K]
    esmc_input_ids: jax.Array  # [Be, Se]
    esmc_sequence_id: jax.Array  # [Be, Se]
    esmc_scatter_rows: jax.Array  # [Ke]
    esmc_scatter_b: jax.Array  # [Ke]
    esmc_scatter_pos: jax.Array  # [Ke]
    esmc_binder_b: jax.Array  # [L]
    esmc_binder_pos: jax.Array  # [L]
    e1_input_ids: jax.Array  # [B1, L1]
    e1_within_pos: jax.Array  # [B1, L1]
    e1_global_pos: jax.Array  # [B1, L1]
    e1_sequence_ids: jax.Array  # [B1, L1]
    e1_gather: jax.Array  # [B1, G1]
    e1_scatter_rows: jax.Array  # [K1]
    e1_scatter_b: jax.Array  # [K1]
    e1_scatter_q: jax.Array  # [K1]
    e1_binder_b: jax.Array  # [L]
    e1_binder_pos: jax.Array  # [L]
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
        f = job.features
        n = job.n_token
        rows = token_rows(binder_rows, n, "binder_rows")
        binder_chain = _check_binder(job, rows)
        fixed = np.setdiff1d(np.arange(n), rows)
        self.templates = build_atom_templates(ref_scale=ref_scale) if templates is None else templates

        # Buffer layout: fixed tokens keep their exact atoms; binder tokens get SLOT_WIDTH slots.
        old_owner = np.asarray(f["atom_to_token_map"], dtype=np.int64)
        n_real = len(old_owner)
        counts = np.bincount(old_owner, minlength=n)
        is_binder = np.zeros(n, bool)
        is_binder[rows] = True
        width = np.where(is_binder, SLOT_WIDTH, counts)
        start = np.cumsum(width) - width
        capacity = int(width.sum())
        old_start = np.cumsum(counts) - counts
        keep = ~is_binder[old_owner]
        within = np.arange(n_real) - old_start[old_owner]
        to_new = np.full(n_real, -1, np.int64)
        to_new[keep] = start[old_owner[keep]] + within[keep]
        new_atoms = to_new[keep]

        def scatter(values: np.ndarray) -> np.ndarray:
            out = np.zeros((capacity, *values.shape[1:]), values.dtype)
            out[new_atoms] = values[keep]
            return out

        slot_owner = np.repeat(np.arange(n, dtype=np.int32), width)
        residue_uid = np.zeros(n, np.int32)
        residue_uid[old_owner] = np.asarray(f["ref_space_uid"], dtype=np.int32)
        space_uid = residue_uid[slot_owner]
        fixed_mask = np.zeros(capacity, bool)
        fixed_mask[new_atoms] = True
        atomized_atom = np.zeros(capacity, bool)
        atomized_atom[new_atoms] = np.asarray(f["is_atomized_atom_level"], bool)[keep]

        max_w = max(int(width.max()), 1)
        ta_idx = np.zeros((n, max_w), np.int32)
        ta_valid = np.zeros((n, max_w), bool)
        for t in range(n):
            w_t = int(width[t])
            ta_idx[t, :w_t] = start[t] + np.arange(w_t, dtype=np.int32)
            ta_valid[t, :w_t] = True

        atom_features: dict[str, Any] = {
            "atom_to_token_map": slot_owner,
            "ref_space_uid": space_uid,
            "atom_pad_mask": fixed_mask,
            "is_atomized_atom_level": atomized_atom,
            **{name: scatter(np.asarray(f[name])) for name in _ATOM_FIELDS},
        }
        token_keys = (
            "asym_id",
            "entity_id",
            "is_atomized",
            "is_dna",
            "is_ligand",
            "is_protein",
            "is_rna",
            "residue_index",
            "sym_id",
            "token_bonds_laplacian",
            "token_chiral_feats",
            "token_pad_mask",
        )
        token_features: dict[str, Any] = {k: np.asarray(f[k]) for k in token_keys}
        token_features["max_num_tokens"] = np.asarray(f["max_num_tokens"], dtype=np.int32)
        self.features = {k: jnp.asarray(v) for k, v in (token_features | atom_features).items()}

        fixed_restype = np.asarray(f["restype"], dtype=np.float32).copy()
        fixed_restype[rows] = 0.0
        rep = np.zeros(n, np.int32)
        rep[fixed] = to_new[np.asarray(f["token_rep_atom_idxs"])[fixed]]
        rep[rows] = start[rows]

        names = np.asarray(job.atom_array.atom_name)
        is_prot = np.asarray(f["is_protein"], bool)
        is_atom = np.asarray(f["is_atomized"], bool)
        backbone = np.zeros((n, 4), np.int32)
        complete = np.zeros(n, bool)
        for t in range(n):
            if is_binder[t] or not is_prot[t] or is_atom[t]:
                continue
            atoms = np.flatnonzero(old_owner == t)
            found = [np.flatnonzero(names[atoms] == nm) for nm in _BACKBONE]
            if all(len(i) == 1 for i in found):
                backbone[t] = to_new[atoms[[int(i[0]) for i in found]]]
                complete[t] = True
        complete[rows] = True
        backbone[rows] = start[rows, None] + np.arange(4, dtype=np.int32)
        ligand = np.flatnonzero(~complete[old_owner] & ~is_binder[old_owner])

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

        e_ids, e_seq, es_r, es_b, es_p, eb_b, eb_p = _build_esmc_plan(job, binder_chain, rows, plm)
        self.esmc_input_ids = jnp.asarray(e_ids, jnp.int32)
        self.esmc_sequence_id = jnp.asarray(e_seq, jnp.int32)
        self.esmc_scatter_rows = jnp.asarray(es_r, jnp.int32)
        self.esmc_scatter_b = jnp.asarray(es_b, jnp.int32)
        self.esmc_scatter_pos = jnp.asarray(es_p, jnp.int32)
        self.esmc_binder_b = jnp.asarray(eb_b, jnp.int32)
        self.esmc_binder_pos = jnp.asarray(eb_p, jnp.int32)

        o_ids, o_wp, o_gp, o_sid, o_g, os_r, os_b, os_q, ob_b, ob_p = _build_e1_plan(
            job, binder_chain, rows, plm, msa_seed=msa_seed
        )
        self.e1_input_ids = jnp.asarray(o_ids, jnp.int32)
        self.e1_within_pos = jnp.asarray(o_wp, jnp.int32)
        self.e1_global_pos = jnp.asarray(o_gp, jnp.int32)
        self.e1_sequence_ids = jnp.asarray(o_sid, jnp.int32)
        self.e1_gather = jnp.asarray(o_g, jnp.int32)
        self.e1_scatter_rows = jnp.asarray(os_r, jnp.int32)
        self.e1_scatter_b = jnp.asarray(os_b, jnp.int32)
        self.e1_scatter_q = jnp.asarray(os_q, jnp.int32)
        self.e1_binder_b = jnp.asarray(ob_b, jnp.int32)
        self.e1_binder_pos = jnp.asarray(ob_p, jnp.int32)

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
        restype = self.fixed_restype.astype(res_soft.dtype).at[self.binder_rows].set(res_soft)
        ids = jax.lax.stop_gradient(probabilities.argmax(-1))
        t, slots = self.templates, self.binder_atoms

        f = dict(self.features)
        f["restype"] = restype
        for name in _ATOM_FIELDS:
            f[name] = f[name].at[slots].set(getattr(t, name)[ids])
        atom_mask = f["atom_pad_mask"].at[slots].set(t.mask[ids])
        f["atom_pad_mask"] = atom_mask
        f["token_rep_atom_idxs"] = self.fixed_rep_atom_idxs.at[self.binder_rows].set(
            slots[:, 0] + t.representative[ids]
        )

        batched = {k: v[None] for k, v in f.items()}
        batched["token_atom_index"] = self.token_atom_index
        batched["token_atom_mask"] = self.token_atom_valid & atom_mask[self.token_atom_index]
        return batched

    def esmc_tokens(self, probabilities: jax.Array, *, soft: bool = True) -> jax.Array:
        """ESM-C input: hard ids ``[Be, Se]`` or soft weights ``[Be, Se, ESMC_VOCAB]``."""
        self._check(probabilities)
        return soft_esmc_tokens(self.esmc_input_ids, self.esmc_binder_b, self.esmc_binder_pos, probabilities, soft=soft)

    def e1_tokens(self, probabilities: jax.Array, *, soft: bool = True) -> jax.Array:
        """E1 input: hard ids ``[B1, L1]`` or soft weights ``[B1, L1, E1_VOCAB_SIZE]``."""
        self._check(probabilities)
        return soft_e1_tokens(self.e1_input_ids, self.e1_binder_b, self.e1_binder_pos, probabilities, soft=soft)


def binder_rows_of_chain(job: JobFeatures, chain_id: str) -> np.ndarray:
    rows = np.flatnonzero(job.token_chain_id == chain_id)
    if len(rows) == 0:
        raise KeyError(f"no chain {chain_id!r}; the job has {[c.chain_id for c in job.chains]}")
    return rows
