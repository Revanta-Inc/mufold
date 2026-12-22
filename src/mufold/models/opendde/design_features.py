from collections.abc import Collection

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.alphabet import AMINO_ACIDS
from mufold.design.inputs import token_rows
from mufold.models.opendde.data.constants import GAP_RESTYPE, PROTEIN_ONE_TO_CCD, STD_RESIDUES
from mufold.models.opendde.data.features import build_features
from mufold.models.opendde.data.pipeline import JobFeatures
from mufold.models.opendde.data.structure import Chain, build_atom_array, residues_for_sequence
from mufold.nn.alphafold3.sampler import uniform_random_rotation
from mufold.nn.alphafold3.utils import block_qk
from mufold.soft import (
    DEFAULT_STRAIGHT_THROUGH,
    encode_soft_channels,
    inject_soft_sequence,
    straight_through_inputs,
)

AA_COLUMNS = tuple(STD_RESIDUES[PROTEIN_ONE_TO_CCD[a]] for a in AMINO_ACIDS)
_ATOM_FIELDS = (
    "ref_pos",
    "ref_mask",
    "ref_element",
    "ref_charge",
    "ref_atom_name_chars",
    "atom_to_tokatom_idx",
    "atom_to_structural_tokatom_idx",
    "atom_is_sidechain",
)
_WIDTH = 15  # terminal tryptophan, including OXT


class AtomTemplates(eqx.Module):
    """Native internal/terminal conformers: [2,20,15,...], in canonical order."""

    atoms: dict[str, jax.Array]
    counts: jax.Array
    representative: jax.Array
    backbone: jax.Array


def build_atom_templates() -> AtomTemplates:
    atoms = {}
    counts = np.zeros((2, 20), np.int32)
    representative = np.zeros((2, 20), np.int32)
    backbone = np.zeros((2, 20, 4), np.int32)
    for terminal in range(2):
        for aa, letter in enumerate(AMINO_ACIDS):
            sequence, row = ("GG" + letter, 2) if terminal else ("G" + letter + "G", 1)
            array = build_atom_array([Chain("A", 0, "protein", residues_for_sequence(sequence, "protein"))])
            f = build_features(array)
            f["atom_is_sidechain"] = f["subtoken_role_id"][f["atom_to_structural_token_idx"]] == 2
            indices = np.flatnonzero(f["atom_to_token_idx"] == row)
            names = array.atom_name[indices]
            counts[terminal, aa] = len(indices)
            representative[terminal, aa] = np.flatnonzero(f["distogram_rep_atom_mask"][indices])[0]
            backbone[terminal, aa] = [np.flatnonzero(names == name)[0] for name in ("N", "CA", "C", "O")]
            for name in _ATOM_FIELDS:
                values = f[name][indices]
                if name not in atoms:
                    atoms[name] = np.zeros((2, 20, _WIDTH, *values.shape[1:]), values.dtype)
                atoms[name][terminal, aa, : len(indices)] = values
    return AtomTemplates(
        jax.tree.map(jnp.asarray, atoms), jnp.asarray(counts), jnp.asarray(representative), jnp.asarray(backbone)
    )


class OpenDDEDesignFeatures(eqx.Module):
    """Prepared protein complex with one complete, query-only mutable chain."""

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
    frame_owner: jax.Array
    frame_local: jax.Array
    center: jax.Array
    struct_parent: jax.Array
    struct_role: jax.Array
    struct_polymer: jax.Array
    struct_mask: jax.Array
    struct_base: jax.Array
    token_prev: jax.Array
    token_next: jax.Array
    query_entries: jax.Array | None
    # Sequence inputs ("residues", "alignment", "profile") that read the rounded sequence, with the soft gradient.
    straight_through: frozenset[str] = eqx.field(static=True)
    atom_capacity: int = eqx.field(static=True)
    n_queries: int = eqx.field(static=True)
    n_keys: int = eqx.field(static=True)

    def __init__(
        self,
        job: JobFeatures,
        binder_rows: np.ndarray,
        *,
        templates: AtomTemplates | None = None,
        n_queries: int = 32,
        n_keys: int = 128,
        straight_through: Collection[str] = DEFAULT_STRAIGHT_THROUGH,
    ) -> None:
        self.straight_through = straight_through_inputs(straight_through)
        f = job.features
        f = f | {"atom_is_sidechain": f["subtoken_role_id"][f["atom_to_structural_token_idx"]] == 2}
        rows = np.asarray(binder_rows)
        n = job.n_token
        rows = token_rows(rows, n, "binder_rows")
        asym_id = job.asym_id
        chain = asym_id[rows[0]]
        if not np.array_equal(rows, np.flatnonzero(asym_id == chain)):
            raise ValueError("design currently requires one complete chain in residue order")
        if np.any(f["is_dna"]) or np.any(f["is_rna"]):
            raise ValueError("design does not support nucleic-acid chains")
        owner = f["atom_to_token_idx"]
        ligand_atom = f["is_ligand"].astype(bool)
        token_is_ligand = np.fromiter(
            (bool(ligand_atom[owner == row].all()) and np.any(owner == row) for row in range(n)),
            dtype=bool,
            count=n,
        )
        identity = f["restype"].argmax(-1)
        if np.any(token_is_ligand[rows]):
            raise ValueError("the mutable chain must be standard protein residues")
        fixed = np.setdiff1d(np.arange(n), rows)
        modified = np.isin(np.arange(n), owner[f["modified_res_mask"].astype(bool)])
        if np.any(((identity >= 20) | modified)[fixed] & ~token_is_ligand[fixed]):
            raise ValueError("fixed residues must be canonical amino acids or ligand atoms")
        if np.any(f["token_bonds"][rows]):
            raise ValueError("covalent bonds must not touch the mutable chain")
        entity_id = job.entity_id
        if np.any(np.isin(entity_id[fixed], entity_id[rows])):
            raise ValueError("the mutable chain must have an entity distinct from fixed chains")
        self.query_entries = None
        if "msa" in f:
            ids = f["msa"][:, rows].argmax(-1)
            query = f["restype"][rows].argmax(-1)
            query_rows = np.all(ids == query, axis=-1)
            gap_rows = np.all(ids == GAP_RESTYPE, axis=-1)
            if not query_rows.any() or not np.all(query_rows | gap_rows):
                raise ValueError("binder MSA must contain only query copies and gap rows")
            if not np.allclose(f["profile"][rows], f["restype"][rows]):
                raise ValueError("binder profile must be query-only (no binder homologs)")
            self.query_entries = jnp.asarray(np.broadcast_to(query_rows[:, None], ids.shape))

        atoms = {name: np.zeros((n, _WIDTH, *f[name].shape[1:]), f[name].dtype) for name in _ATOM_FIELDS}
        counts, terminal, representative = np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32)
        backbone = np.zeros((n, 4), np.int32)
        center = np.zeros(n, np.int32)
        uids = np.zeros((n, _WIDTH), np.int32)
        local_of_atom = np.zeros(len(owner), np.int32)
        for row in range(n):
            indices = np.flatnonzero(owner == row)
            names = job.atom_array.atom_name[indices]
            if token_is_ligand[row]:
                if len(indices) != 1:
                    raise ValueError("expected one atom per ligand token")
            elif not 4 <= len(indices) <= _WIDTH:
                raise ValueError("expected one standard protein residue per token")
            counts[row] = len(indices)
            local_of_atom[indices] = np.arange(len(indices))
            # One conformer id per residue. Fill the whole slot so a longer
            # amino acid, chosen later, keeps that id.
            uids[row, :] = f["ref_space_uid"][indices[0]]
            representative[row] = np.flatnonzero(f["distogram_rep_atom_mask"][indices])[0]
            if not token_is_ligand[row]:
                terminal[row] = int("OXT" in names)
                backbone[row] = [np.flatnonzero(names == name)[0] for name in ("N", "CA", "C", "O")]
                center[row] = backbone[row, 1]
            for name in atoms:
                atoms[name][row, : len(indices)] = f[name][indices]
        # Ligand frames cite atoms in other tokens of the same conformer, so the
        # corners are stored as (token, local index) and remapped after packing.
        native_frame = f["frame_atom_index"]
        frame_owner = np.full((n, 3), -1, np.int32)
        frame_local = np.zeros((n, 3), np.int32)
        for row in range(n):
            for corner, atom in enumerate(int(index) for index in native_frame[row]):
                if atom < 0:
                    continue
                frame_owner[row, corner] = int(owner[atom])
                frame_local[row, corner] = int(local_of_atom[atom])
        binder = set(rows.tolist())
        struct_parent: list[int] = []
        struct_role: list[int] = []
        struct_polymer: list[int] = []
        struct_mask: list[bool] = []
        struct_base = np.zeros(n, np.int32)
        for row in range(n):
            struct_base[row] = len(struct_parent)
            if token_is_ligand[row]:
                struct_parent.append(row)
                struct_role.append(0)
                struct_polymer.append(0)
                struct_mask.append(True)
                continue
            # Fixed glycine has no sidechain slot in native tokenization. The
            # binder slot stays and is masked from the rounded sequence.
            struct_parent.extend((row, row))
            struct_role.extend((1, 2))
            struct_polymer.extend((1, 1))
            struct_mask.extend((True, not (identity[row] == STD_RESIDUES["GLY"] and row not in binder)))
        # Same residue-index rule as the featurizer: the first token whose
        # residue id is one away on this chain, including consecutive ligand
        # components. Sequence changes do not move these links.
        residue_index = job.residue_index
        cyclic_period = f.get("cyclic_period", np.zeros(n, np.int64))
        token_prev, token_next = np.full(n, -1, np.int32), np.full(n, -1, np.int32)
        for index in range(n):
            p = int(cyclic_period[index])
            prev_res = p if p > 0 and residue_index[index] == 1 else residue_index[index] - 1
            next_res = 1 if p > 0 and residue_index[index] == p else residue_index[index] + 1
            here = (asym_id == asym_id[index]) & (residue_index == prev_res)
            there = (asym_id == asym_id[index]) & (residue_index == next_res)
            back, forward = np.flatnonzero(here), np.flatnonzero(there)
            if len(back):
                token_prev[index] = back[0]
            if len(forward):
                token_next[index] = forward[0]
        self.templates = build_atom_templates() if templates is None else templates
        # Carry only residue/MSA/template metadata. Atom-indexed arrays are
        # rebuilt below; retaining the old structural maps would be unsafe.
        residue_keys = {
            "restype",
            "profile",
            "deletion_mean",
            "token_bonds",
            "distance_constraint",
            "token_index",
            "residue_index",
            "asym_id",
            "entity_id",
            "sym_id",
            "cyclic_period",
            "has_frame",
            "msa",
            "has_deletion",
            "deletion_value",
            "msa_mask",
        }
        self.features = {k: jnp.asarray(v) for k, v in f.items() if k in residue_keys or k.startswith("template_")}
        self.binder_rows = jnp.asarray(rows, jnp.int32)
        self.atoms = jax.tree.map(jnp.asarray, atoms)
        self.counts, self.terminal = jnp.asarray(counts), jnp.asarray(terminal)
        self.representative, self.backbone = jnp.asarray(representative), jnp.asarray(backbone)
        self.ligand_tokens = jnp.asarray(token_is_ligand)
        self.uids = jnp.asarray(uids, jnp.int32)
        self.frame_owner = jnp.asarray(frame_owner, jnp.int32)
        self.frame_local = jnp.asarray(frame_local, jnp.int32)
        self.center = jnp.asarray(center, jnp.int32)
        self.struct_parent = jnp.asarray(struct_parent, jnp.int32)
        self.struct_role = jnp.asarray(struct_role, jnp.int32)
        self.struct_polymer = jnp.asarray(struct_polymer, jnp.int32)
        self.struct_mask = jnp.asarray(struct_mask)
        self.struct_base = jnp.asarray(struct_base, jnp.int32)
        self.token_prev = jnp.asarray(token_prev)
        self.token_next = jnp.asarray(token_next)
        self.atom_capacity = int(counts[fixed].sum() + np.asarray(self.templates.counts)[terminal[rows]].max(-1).sum())
        self.n_queries, self.n_keys = n_queries, n_keys

    @property
    def soft_inputs(self) -> frozenset[str]:
        return frozenset({"residues"} | ({"alignment", "profile"} if self.query_entries is not None else set()))

    def sequence_features(self, probabilities: jax.Array) -> dict[str, jax.Array]:
        if probabilities.shape != (len(self.binder_rows), 20):
            raise ValueError("expected [L_design,20] sequence probabilities")
        f, rows = self.features, self.binder_rows

        channels = encode_soft_channels(probabilities, self.straight_through, AA_COLUMNS, 32)
        restype, msa, profile = inject_soft_sequence(
            f["restype"],
            None if self.query_entries is None else f["msa"],
            None if self.query_entries is None else f["profile"],
            rows,
            channels,
            query_entries=self.query_entries,
            replace_profile=True,
        )
        out = f | {"restype": restype}
        if msa is not None and profile is not None:
            out["msa"] = msa
            out["profile"] = profile
        return out

    def __call__(self, probabilities: jax.Array, *, key: jax.Array | None = None) -> dict[str, jax.Array]:
        """Refresh rounded geometry; `key=None` keeps native centered poses."""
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
            pos += jax.random.uniform(kt, (len(rows), 1, 3), minval=-1.0, maxval=1.0)
            atoms["ref_pos"] = atoms["ref_pos"].at[rows].set(pos)
        n, capacity = len(counts), self.atom_capacity
        starts = jnp.cumsum(counts) - counts
        local = jnp.arange(_WIDTH)[None, :]
        valid = local < counts[:, None]
        dest = jnp.where(valid, starts[:, None] + local, capacity).reshape(-1)
        for name, values in atoms.items():
            f[name] = (
                jnp.zeros((capacity, *values.shape[2:]), values.dtype)
                .at[dest]
                .set(values.reshape(-1, *values.shape[2:]), mode="drop")
            )
        owner = jnp.broadcast_to(jnp.arange(n)[:, None], valid.shape).reshape(-1)
        f["atom_to_token_idx"] = jnp.full((capacity,), n, jnp.int32).at[dest].set(owner, mode="drop")
        f["atom_mask"] = jnp.arange(capacity) < counts.sum()
        # Padding stays at n so it does not share residue 0's conformer id.
        f["ref_space_uid"] = jnp.full((capacity,), n, jnp.int32).at[dest].set(self.uids.reshape(-1), mode="drop")
        # Protein-only layout is still two slots per residue: struct_base[i] is
        # 2*i. Clip the token index because `where` evaluates the sink branch
        # and the padding token n is outside struct_base.
        token = jnp.clip(f["atom_to_token_idx"], 0, n - 1)
        n_struct = len(self.struct_parent)
        f["atom_to_structural_token_idx"] = jnp.where(
            f["atom_mask"], self.struct_base[token] + f["atom_is_sidechain"].astype(jnp.int32), n_struct
        )
        # Fixed glycine sidechains are already masked. Binder sidechains follow
        # the rounded sequence. Glycine is index 7 in both alphabets.
        gly_slots = self.struct_base[rows] + 1
        f["structural_token_mask"] = self.struct_mask.at[gly_slots].set(ids != STD_RESIDUES["GLY"])
        q_pos, k_pos = block_qk(f["ref_pos"], self.n_queries, self.n_keys)
        q_uid, k_uid = block_qk(f["ref_space_uid"], self.n_queries, self.n_keys, axis=-1)
        f["d_lm"] = q_pos[:, :, None] - k_pos[:, None, :]
        f["v_lm"] = (q_uid[:, :, None] == k_uid[:, None, :])[..., None].astype(jnp.float32)
        bb_local = self.backbone.at[rows].set(t.backbone[terminal, ids])
        rep = starts + self.representative.at[rows].set(t.representative[terminal, ids])
        bb = starts[:, None] + bb_local
        center = self.center.at[rows].set(bb_local[rows, 1])
        f["distogram_rep_atoms"], f["backbone_indices"] = rep, bb
        # Ligand frames cite atoms in other tokens of the same conformer, so
        # remap (token, local) through the packed starts. Protein frames are
        # that residue's N, CA and C.
        frame_owner = self.frame_owner.at[rows].set(jnp.broadcast_to(rows[:, None], (len(rows), 3)))
        frame_local = self.frame_local.at[rows].set(bb_local[rows, :3])
        clipped = jnp.clip(frame_owner, 0, n - 1)
        f["frame_atom_index"] = jnp.where(frame_owner < 0, -1, starts[clipped] + frame_local)
        f["distogram_rep_atom_mask"] = jnp.zeros(capacity, jnp.int32).at[rep].set(1)
        f["pae_rep_atom_mask"] = jnp.zeros(capacity, jnp.int32).at[starts + center].set(1)
        protein = ~self.ligand_tokens
        plddt = jnp.where(protein, starts + center, capacity)
        f["plddt_m_rep_atom_mask"] = (
            jnp.zeros(capacity, jnp.int32).at[plddt].set(protein.astype(jnp.int32), mode="drop")
        )
        return f
