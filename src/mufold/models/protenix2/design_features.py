from collections.abc import Collection

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.alphabet import AMINO_ACIDS
from mufold.design.inputs import token_rows
from mufold.job import Assembly, Protein
from mufold.models.protenix2.data import features_for_job
from mufold.models.protenix2.data.constants import PROTEIN_ONE_TO_CCD, STD_RESIDUES
from mufold.models.protenix2.data.pipeline import JobFeatures
from mufold.nn.alphafold3.sampler import uniform_random_rotation
from mufold.nn.alphafold3.template import fold_template_slots
from mufold.nn.alphafold3.utils import block_qk
from mufold.soft import (
    DEFAULT_STRAIGHT_THROUGH,
    SEQUENCE_INPUTS,
    encode_soft_channels,
    inject_soft_sequence,
    straight_through_inputs,
)

__all__ = ["AA_COLUMNS", "AtomTemplates", "ProtenixDesignFeatures", "build_atom_templates"]

AA_COLUMNS = tuple(STD_RESIDUES[PROTEIN_ONE_TO_CCD[a]] for a in AMINO_ACIDS)
GAP = 31  # the gap's residue type, in the alignment and the template slots
_ATOM_FIELDS = ("ref_pos", "ref_mask", "ref_element", "ref_charge", "ref_atom_name_chars", "atom_to_tokatom_idx")
_WIDTH = 15  # a terminal tryptophan, OXT included
# Residue-level features carried as they are; the atom-level ones are rebuilt per sequence.
_RESIDUE_KEYS = {
    "restype",
    "profile",
    "deletion_mean",
    "token_bonds",
    "token_index",
    "residue_index",
    "asym_id",
    "entity_id",
    "sym_id",
    "cyclic_period",
    "has_frame",
    "has_deletion",
    "deletion_value",
    "token_mask",
    "msa_row_mask",
}


class AtomTemplates(eqx.Module):
    """Every amino acid's reference atoms, internal and C-terminal: ``[2, 20, 15, ...]``, in canonical order."""

    atoms: dict[str, jax.Array]
    counts: jax.Array
    representative: jax.Array
    backbone: jax.Array


def build_atom_templates(*, conformer_namespace: str = "protenix2") -> AtomTemplates:
    """Built once on the host by the prediction featurizer, from tripeptides."""
    atoms: dict[str, np.ndarray] = {}
    counts = np.zeros((2, 20), np.int32)
    representative = np.zeros((2, 20), np.int32)
    backbone = np.zeros((2, 20, 4), np.int32)
    for terminal in range(2):
        for aa, letter in enumerate(AMINO_ACIDS):
            sequence, row = ("GG" + letter, 2) if terminal else ("G" + letter + "G", 1)
            job = features_for_job(
                Assembly((Protein(sequence),), name="residue"),
                ref_pos_augment=False,
                conformer_namespace=conformer_namespace,
            )
            f = job.features
            indices = np.flatnonzero(f["atom_to_token_idx"] == row)
            names = job.atom_array.atom_name[indices]
            counts[terminal, aa] = len(indices)
            representative[terminal, aa] = np.flatnonzero(f["distogram_rep_atom_mask"][indices])[0]
            backbone[terminal, aa] = [np.flatnonzero(names == name)[0] for name in ("N", "CA", "C", "O")]
            for name in _ATOM_FIELDS:
                values = np.asarray(f[name])[indices]
                if name not in atoms:
                    atoms[name] = np.zeros((2, 20, _WIDTH, *values.shape[1:]), values.dtype)
                atoms[name][terminal, aa, : len(indices)] = values
    return AtomTemplates(
        jax.tree.map(jnp.asarray, atoms), jnp.asarray(counts), jnp.asarray(representative), jnp.asarray(backbone)
    )


class ProtenixDesignFeatures(eqx.Module):
    """A prepared complex with one complete, query-only designed chain."""

    features: dict[str, jax.Array]
    templates: AtomTemplates
    binder_rows: jax.Array
    atoms: dict[str, jax.Array]
    counts: jax.Array
    terminal: jax.Array
    representative: jax.Array
    backbone: jax.Array
    ligand_tokens: jax.Array
    uids: jax.Array
    query_entries: jax.Array
    atom_capacity: int = eqx.field(static=True)
    n_queries: int = eqx.field(static=True)
    n_keys: int = eqx.field(static=True)
    straight_through: frozenset[str] = eqx.field(static=True)
    soft_inputs = frozenset(SEQUENCE_INPUTS)

    def __init__(
        self,
        job: JobFeatures,
        binder_rows: np.ndarray,
        *,
        straight_through: Collection[str] = DEFAULT_STRAIGHT_THROUGH,
        templates: AtomTemplates | None = None,
        n_queries: int = 32,
        n_keys: int = 128,
    ) -> None:
        # Sequence inputs ("residues", "alignment", "profile") that read the rounded sequence, with the soft gradient.
        self.straight_through = straight_through_inputs(straight_through)
        f = {k: np.asarray(v) for k, v in job.features.items()}
        rows = np.asarray(binder_rows)
        n = job.n_token
        rows = token_rows(rows, n, "binder_rows")
        if not np.all(f["token_mask"]) or not np.all(f["atom_mask"]):
            raise ValueError("design features are built from an unpadded job")
        asym_id = job.asym_id
        entity_id = job.entity_id
        chain = asym_id[rows[0]]
        if not np.array_equal(rows, np.flatnonzero(asym_id == chain)):
            raise ValueError("design currently requires one complete chain in residue order")
        if np.any(f["is_dna"]) or np.any(f["is_rna"]):
            raise ValueError("design does not support nucleic-acid chains")
        owner = f["atom_to_token_idx"]
        ligand_atom = f["is_ligand"].astype(bool)
        token_is_ligand = np.array([bool(ligand_atom[owner == row].all()) and np.any(owner == row) for row in range(n)])
        identity = f["restype"].argmax(-1)
        if np.any(token_is_ligand[rows]):
            raise ValueError("the designed chain must be standard protein residues")
        fixed = np.setdiff1d(np.arange(n), rows)
        if np.any((identity[fixed] >= 20) & ~token_is_ligand[fixed]):
            raise ValueError("fixed residues must be canonical amino acids or ligand atoms")
        if np.any(f["token_bonds"][rows]):
            raise ValueError("covalent bonds must not touch the designed chain")
        if np.any(np.isin(entity_id[fixed], entity_id[rows])):
            raise ValueError("the designed chain must have an entity distinct from fixed chains")
        ids = f["msa"][:, rows]
        query_rows = np.all(ids == identity[rows], axis=-1)
        gap_rows = np.all(ids == GAP, axis=-1)
        if not query_rows.any() or not np.all(query_rows | gap_rows):
            raise ValueError("the designed chain's alignment columns must hold only query copies and gaps")
        if not np.allclose(f["profile"][rows], f["restype"][rows]):
            raise ValueError("the designed chain's profile must be query-only (no binder homologs)")
        self.query_entries = jnp.asarray(np.broadcast_to(query_rows[:, None], ids.shape))

        atoms = {name: np.zeros((n, _WIDTH, *f[name].shape[1:]), f[name].dtype) for name in _ATOM_FIELDS}
        counts, terminal, representative = np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32)
        backbone = np.zeros((n, 4), np.int32)
        uids = np.zeros((n, _WIDTH), np.int32)
        for row in range(n):
            indices = np.flatnonzero(owner == row)
            names = job.atom_array.atom_name[indices]
            if token_is_ligand[row]:
                if len(indices) != 1:
                    raise ValueError("expected one atom per ligand token")
            elif not 4 <= len(indices) <= _WIDTH:
                raise ValueError("expected one standard protein residue per token")
            counts[row] = len(indices)
            # One conformer id per residue, over the whole slot, so a longer amino acid chosen later keeps it.
            uids[row, :] = f["ref_space_uid"][indices[0]]
            representative[row] = np.flatnonzero(f["distogram_rep_atom_mask"][indices])[0]
            if not token_is_ligand[row]:
                terminal[row] = int("OXT" in names)
                backbone[row] = [np.flatnonzero(names == name)[0] for name in ("N", "CA", "C", "O")]
            for name in atoms:
                atoms[name][row, : len(indices)] = f[name][indices]
        self.templates = (
            build_atom_templates(conformer_namespace=job.conformer_namespace) if templates is None else templates
        )
        features = {k: jnp.asarray(v) for k, v in f.items() if k in _RESIDUE_KEYS}
        features |= {
            "asym_id": jnp.asarray(asym_id),
            "entity_id": jnp.asarray(entity_id),
            "residue_index": jnp.asarray(job.residue_index),
        }
        # The template slots stay fixed as the sequence changes, so identical ones are folded once, here.
        slots, multiplicity = fold_template_slots(f)
        features |= {k: jnp.asarray(v) for k, v in slots.items()}
        features["template_multiplicity"] = jnp.asarray(multiplicity)
        # The alignment as a one-hot, so the designed chain's query rows can carry probabilities.
        features["msa"] = jax.nn.one_hot(f["msa"], 32)
        self.features = features
        self.binder_rows = jnp.asarray(rows, jnp.int32)
        self.atoms = jax.tree.map(jnp.asarray, atoms)
        self.counts, self.terminal = jnp.asarray(counts), jnp.asarray(terminal)
        self.representative, self.backbone = jnp.asarray(representative), jnp.asarray(backbone)
        self.ligand_tokens = jnp.asarray(token_is_ligand)
        self.uids = jnp.asarray(uids)
        self.atom_capacity = int(counts[fixed].sum() + np.asarray(self.templates.counts)[terminal[rows]].max(-1).sum())
        self.n_queries, self.n_keys = n_queries, n_keys

    def sequence_features(self, probabilities: jax.Array) -> dict[str, jax.Array]:
        if probabilities.shape != (len(self.binder_rows), 20):
            raise ValueError("expected [L_design, 20] sequence probabilities")
        f, rows = self.features, self.binder_rows

        channels = encode_soft_channels(probabilities, self.straight_through, AA_COLUMNS, 32)
        restype, msa, profile = inject_soft_sequence(
            f["restype"],
            f["msa"],
            f["profile"],
            rows,
            channels,
            query_entries=self.query_entries,
            replace_profile=True,
        )
        assert msa is not None
        assert profile is not None
        return f | {"restype": restype, "msa": msa, "profile": profile}

    def __call__(self, probabilities: jax.Array, *, key: jax.Array | None = None) -> dict[str, jax.Array]:
        """The network's batch for `probabilities`; `key=None` keeps the conformers centered."""
        f = self.sequence_features(probabilities)
        rows, t = self.binder_rows, self.templates
        ids = jax.lax.stop_gradient(probabilities.argmax(-1))
        terminal = self.terminal[rows]
        atoms = {name: base.at[rows].set(t.atoms[name][terminal, ids]) for name, base in self.atoms.items()}
        counts = self.counts.at[rows].set(t.counts[terminal, ids])
        if key is not None:
            kr, kt = jax.random.split(key)
            rotation = uniform_random_rotation(kr, (len(rows),))
            pos = jnp.einsum("lac,ldc->lad", atoms["ref_pos"][rows], rotation)
            pos += jax.random.normal(kt, (len(rows), 1, 3))
            atoms["ref_pos"] = atoms["ref_pos"].at[rows].set(pos)
        n, capacity = len(counts), self.atom_capacity
        starts = jnp.cumsum(counts) - counts
        local = jnp.arange(_WIDTH)[None, :]
        valid = local < counts[:, None]
        dest = jnp.where(valid, starts[:, None] + local, capacity).reshape(-1)
        for name, values in atoms.items():
            packed = jnp.zeros((capacity, *values.shape[2:]), values.dtype)
            f[name] = packed.at[dest].set(values.reshape(-1, *values.shape[2:]), mode="drop").astype(jnp.float32)
        f["atom_to_tokatom_idx"] = f["atom_to_tokatom_idx"].astype(jnp.int32)
        owner = jnp.broadcast_to(jnp.arange(n)[:, None], valid.shape).reshape(-1)
        f["atom_to_token_idx"] = jnp.full((capacity,), n, jnp.int32).at[dest].set(owner, mode="drop")
        f["atom_mask"] = jnp.arange(capacity) < counts.sum()
        # Padding keeps id n, so it shares no residue's conformer.
        f["ref_space_uid"] = jnp.full((capacity,), n, jnp.int32).at[dest].set(self.uids.reshape(-1), mode="drop")
        f["ref_atom_name_chars"] = f["ref_atom_name_chars"].reshape(capacity, 4, 64)
        q_pos, k_pos = block_qk(f["ref_pos"], self.n_queries, self.n_keys)
        q_uid, k_uid = block_qk(f["ref_space_uid"], self.n_queries, self.n_keys, axis=-1)
        f["d_lm"] = q_pos[:, :, None] - k_pos[:, None, :]
        f["v_lm"] = (q_uid[:, :, None] == k_uid[:, None, :])[..., None].astype(jnp.float32)
        bb_local = self.backbone.at[rows].set(t.backbone[terminal, ids])
        f["rep_atom_idx"] = starts + self.representative.at[rows].set(t.representative[terminal, ids])
        f["backbone_indices"] = starts[:, None] + bb_local
        return f
