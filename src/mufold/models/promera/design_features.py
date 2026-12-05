from collections.abc import Collection

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.alphabet import AMINO_ACIDS
from mufold.design.inputs import token_rows
from mufold.design.losses import DEFAULT_STRAIGHT_THROUGH, SEQUENCE_INPUTS, sequence_input, straight_through_inputs
from mufold.geometry import random_rotations
from mufold.models.promera.config import NUM_TOKENS
from mufold.models.promera.data.ccd import PROTEIN, TOKEN_INDEX, letter_to_rname, residue_template
from mufold.models.promera.data.features import ATOM_KEYS

AA_COLUMNS = tuple(TOKEN_INDEX[letter_to_rname(a, PROTEIN)] for a in AMINO_ACIDS)
_WIDTH = 14  # Promera removes all polymer leaving atoms, including OXT.
_ATOM_FEATURES = ("ref_pos", "ref_element", "ref_charge", "ref_hydrogens", "ref_atom_name_chars")


class AtomTemplates(eqx.Module):
    atoms: dict[str, jax.Array]  # [20,14,...], canonical alphabet
    counts: jax.Array
    representative: jax.Array
    backbone: jax.Array


def build_atom_templates() -> AtomTemplates:
    atoms = {}
    counts, representative, backbone = [], [], []
    for i, aa in enumerate(AMINO_ACIDS):
        t = residue_template(letter_to_rname(aa, PROTEIN), keep_leaving=False)
        counts.append(len(t))
        representative.append(t.index("CA" if aa == "G" else "CB"))
        backbone.append([t.index(name) for name in ("N", "CA", "C", "O")])
        values = {
            "ref_pos": (t.coord - t.coord.mean(0)).astype(np.float32),
            "ref_element": t.atomic_number.astype(np.int32),
            "ref_charge": t.charge.astype(np.int32),
            "ref_hydrogens": t.n_hydrogens.astype(np.int32),
            "ref_atom_name_chars": np.array([[ord(c) - 32 for c in name.ljust(4)] for name in t.atom_name], np.int32),
        }
        for name, v in values.items():
            if name not in atoms:
                atoms[name] = np.zeros((20, _WIDTH, *v.shape[1:]), v.dtype)
            atoms[name][i, : len(t)] = v
    return AtomTemplates(
        jax.tree.map(jnp.asarray, atoms), jnp.asarray(counts), jnp.asarray(representative), jnp.asarray(backbone)
    )


class PromeraDesignFeatures(eqx.Module):
    features: dict[str, jax.Array]
    binder_rows: jax.Array
    templates: AtomTemplates
    atoms: dict[str, jax.Array]
    counts: jax.Array
    representative: jax.Array
    backbone: jax.Array
    query_entries: jax.Array
    ligand_tokens: jax.Array
    protein_tokens: jax.Array
    std_tokens: jax.Array
    uids: jax.Array
    atom_capacity: int = eqx.field(static=True)
    query_window: int = eqx.field(static=True)
    straight_through: frozenset[str] = eqx.field(static=True)
    soft_inputs = frozenset(SEQUENCE_INPUTS)

    def __init__(
        self,
        features: dict,
        binder_rows: np.ndarray,
        *,
        atom_names: np.ndarray,
        templates: AtomTemplates | None = None,
        query_window: int = 32,
        straight_through: Collection[str] = DEFAULT_STRAIGHT_THROUGH,
    ) -> None:
        # Sequence inputs ("residues", "alignment", "profile") that read the rounded sequence, with the soft gradient.
        self.straight_through = straight_through_inputs(straight_through)
        f = {k: np.asarray(v) for k, v in features.items()}
        rows, names = np.asarray(binder_rows), np.asarray(atom_names)
        n = len(f["restype"])
        rows = token_rows(rows, n, "binder_rows")
        if not np.array_equal(rows, np.flatnonzero(f["asym_id"] == f["asym_id"][rows[0]])):
            raise ValueError("design requires one complete mutable chain in residue order")
        valid = f["atom_pad_mask"].astype(bool)
        if not f["token_pad_mask"].all():
            raise ValueError("design supports unpadded tokens only")
        if (f["atom_is_rna"][valid] | f["atom_is_dna"][valid]).any():
            raise ValueError("design does not support nucleic-acid chains")
        if names.shape != (int(valid.sum()),) or not valid[: len(names)].all() or valid[len(names) :].any():
            raise ValueError("atom_names must describe the contiguous real-atom prefix")
        fixed = np.setdiff1d(np.arange(n), rows)
        binder_atoms = valid & np.isin(f["atom_to_token"], rows)
        binder_is_protein = f["is_std"][rows].all() and f["atom_is_protein"][binder_atoms].all()
        if not binder_is_protein or f["atom_is_ligand"][binder_atoms].any():
            raise ValueError("the mutable chain must be standard protein residues")
        if f["token_bonds"][rows].any():
            raise ValueError("covalent bonds must not touch the mutable chain")
        if not np.isin(f["restype"][rows], (*AA_COLUMNS, TOKEN_INDEX["UNK"])).all():
            raise ValueError("binder must contain canonical residues or UNK")
        if np.intersect1d(f["entity_id"][rows], f["entity_id"][fixed]).size:
            raise ValueError("mutable and fixed chains must have distinct entities")
        if query_window < 1:
            raise ValueError("query_window must be positive")
        query = np.all(f["msa"][:, rows] == f["restype"][rows], axis=-1)
        absent = np.all(np.isin(f["msa"][:, rows], (0, 1)), axis=-1)
        if not query.any() or not (query | absent).all():
            raise ValueError("binder MSA must contain only query copies and missing/gap rows")
        if not np.allclose(f["profile"][rows], np.eye(NUM_TOKENS)[f["restype"][rows]]):
            raise ValueError("binder profile must be query-only")
        self.query_entries = jnp.asarray(np.broadcast_to(query[:, None], (len(query), len(rows))))
        counts, representative, backbone, uids = [], [], [], []
        ligand = np.zeros(n, bool)
        protein = np.zeros(n, bool)
        atoms = {k: np.zeros((n, _WIDTH, *f[k].shape[1:]), f[k].dtype) for k in _ATOM_FEATURES}
        canonical = set(AA_COLUMNS)
        binder = {int(row) for row in rows}
        for row in range(n):
            indices = np.flatnonzero(valid & (f["atom_to_token"] == row))
            is_ligand = bool(indices.size and f["atom_is_ligand"][indices].all())
            ligand[row] = is_ligand
            protein[row] = bool(indices.size and f["atom_is_protein"][indices].all())
            if is_ligand:
                if len(indices) != 1:
                    raise ValueError("expected one atom per ligand token")
            elif row not in binder and (not f["is_std"][row] or int(f["restype"][row]) not in canonical):
                raise ValueError("fixed residues must be canonical amino acids or ligand atoms")
            elif not 4 <= len(indices) <= _WIDTH:
                raise ValueError("expected one standard protein residue per token")
            counts.append(len(indices))
            # One conformer id per residue. Atom tokens of one ligand share it.
            uids.append(int(f["ref_space_uid"][indices[0]]))
            rep = np.flatnonzero(indices == f["token_to_rep_atom"][row])
            if len(rep) != 1:
                raise ValueError("representative atom must belong to its residue")
            representative.append(int(rep[0]))
            if is_ligand:
                backbone.append([0, 0, 0, 0])
            else:
                bb = []
                for name in ("N", "CA", "C", "O"):
                    hit = np.flatnonzero(names[indices] == name)
                    if len(hit) != 1:
                        raise ValueError("each protein residue requires exactly one N, CA, C and O")
                    bb.append(int(hit[0]))
                backbone.append(bb)
            for name in atoms:
                atoms[name][row, : len(indices)] = f[name][indices]
        self.templates = build_atom_templates() if templates is None else templates
        capacity = sum(counts[i] for i in fixed) + len(rows) * int(self.templates.counts.max())
        self.atom_capacity = ((capacity + query_window - 1) // query_window) * query_window
        self.query_window = query_window
        self.binder_rows = jnp.asarray(rows, jnp.int32)
        self.atoms = jax.tree.map(jnp.asarray, atoms)
        self.counts, self.representative, self.backbone = map(jnp.asarray, (counts, representative, backbone))
        self.ligand_tokens = jnp.asarray(ligand)
        self.protein_tokens = jnp.asarray(protein)
        self.std_tokens = jnp.asarray(f["is_std"].astype(bool))
        self.uids = jnp.asarray(uids, jnp.int32)
        self.features = {
            k: jnp.asarray(v) for k, v in f.items() if k not in (*ATOM_KEYS, "token_to_rep_atom", "frames_idx")
        }

    def __call__(self, probabilities: jax.Array, *, key: jax.Array | None = None) -> dict[str, jax.Array]:
        if probabilities.shape != (len(self.binder_rows), 20):
            raise ValueError("expected [L_design,20]")
        f, rows, t = self.features, self.binder_rows, self.templates

        def entry(name: str) -> jax.Array:
            # The soft sequence, or for an input named in `straight_through` the rounded one with its gradient.
            return sequence_input(probabilities, name, self.straight_through, AA_COLUMNS, NUM_TOKENS)

        soft = entry("profile")
        restype = jax.nn.one_hot(f["restype"], NUM_TOKENS).at[rows].set(entry("residues"))
        msa = jax.nn.one_hot(f["msa"], NUM_TOKENS)
        msa = msa.at[:, rows].set(jnp.where(self.query_entries[..., None], entry("alignment"), msa[:, rows]))
        ids = jax.lax.stop_gradient(probabilities.argmax(-1))
        atoms = {name: base.at[rows].set(t.atoms[name][ids]) for name, base in self.atoms.items()}
        counts = self.counts.at[rows].set(t.counts[ids])
        if key is not None:
            shift, rotation = jax.random.split(key)
            pos = atoms["ref_pos"][rows] + jax.random.normal(shift, (len(rows), 1, 3))
            atoms["ref_pos"] = (
                atoms["ref_pos"].at[rows].set(jnp.einsum("lad,lds->las", pos, random_rotations(rotation, len(rows))))
            )
        ends = jnp.cumsum(counts)
        starts = ends - counts
        index = jnp.arange(self.atom_capacity)
        valid = index < ends[-1]
        owner = jnp.minimum(jnp.searchsorted(ends, index, side="right"), len(counts) - 1)
        local = jnp.clip(index - starts[owner], 0, _WIDTH - 1)
        real_owner = jnp.where(valid, owner, 0)
        packed = {}
        for name, values in atoms.items():
            value = values[owner, local]
            packed[name] = jnp.where(valid.reshape((len(index),) + (1,) * (value.ndim - 1)), value, 0)
        return (
            f
            | packed
            | {
                "restype": f["restype"].at[rows].set(jnp.asarray(AA_COLUMNS)[ids]),
                "restype_probabilities": restype,
                "msa_probabilities": msa,
                "msa": f["msa"]
                .at[:, rows]
                .set(jnp.where(self.query_entries, jnp.asarray(AA_COLUMNS)[ids], f["msa"][:, rows])),
                "profile": f["profile"].at[rows].set(soft),
                "atom_pad_mask": valid,
                "atom_to_token": jnp.where(valid, owner, 0),
                "ref_space_uid": jnp.where(valid, self.uids[real_owner], 0),
                "atom_is_std": valid & self.std_tokens[real_owner],
                "atom_is_protein": valid & self.protein_tokens[real_owner],
                "atom_is_ligand": valid & self.ligand_tokens[real_owner],
                "token_to_rep_atom": starts + self.representative.at[rows].set(t.representative[ids]),
                "backbone_indices": starts[:, None] + self.backbone.at[rows].set(t.backbone[ids]),
            }
        )
