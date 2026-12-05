import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from mufold.alphabet import AMINO_ACIDS, AMINO_ACIDS_WITH_X
from mufold.design.inputs import token_rows
from mufold.design.losses import DEFAULT_STRAIGHT_THROUGH, sequence_input, straight_through_inputs
from mufold.models.bioemu2.data.pipeline import TOKEN_IDS, JobFeatures, polymer_templates

AA_COLUMNS = jnp.asarray([TOKEN_IDS[a] for a in AMINO_ACIDS], jnp.int32)
ALL_COLUMNS = jnp.asarray([TOKEN_IDS[a] for a in AMINO_ACIDS_WITH_X], jnp.int32)


def binder_rows_of_chain(prepared: JobFeatures, chain_id: str) -> np.ndarray:
    return token_rows(np.flatnonzero(prepared.token_chain_id == chain_id), prepared.n_token, "binder_rows")


class BioEmu2DesignFeatures(eqx.Module):
    features: dict[str, Array]
    full_sequence: Array
    base_rounded: Array
    binder_rows: Array
    template_tables: dict[str, Array]
    template_mask: Array
    backbone_local_index: Array
    center_local_index: Array
    distogram_local_index: Array
    capacity: int = eqx.field(static=True)
    window_size: int = eqx.field(static=True)
    straight_through: frozenset[str] = eqx.field(static=True)

    def __init__(
        self,
        prepared: JobFeatures,
        binder_rows: np.ndarray,
        *,
        window_size: int = 32,
        straight_through: frozenset[str] = DEFAULT_STRAIGHT_THROUGH,
    ) -> None:
        n = prepared.n_token
        if prepared.n_allocated_token != n:
            raise ValueError("design preparation currently requires an unpadded protein token axis")
        rows = token_rows(binder_rows, n, "binder_rows", token_mask=prepared.token_mask)
        if window_size < 2 or window_size % 2:
            raise ValueError("window_size must be positive and even")
        if bool(np.asarray(prepared.features["is_dynamics_conditioned"]).any()):
            raise ValueError(
                "sequence design requires unconditioned frames; use predict for fixed-sequence propagation"
            )
        self.features = jax.tree.map(jnp.asarray, prepared.features)
        self.binder_rows = jnp.asarray(rows)
        native = np.asarray(prepared.features["res_type"])
        all_columns = np.asarray(ALL_COLUMNS)
        if not np.isin(native, all_columns).all():
            raise ValueError("design preparation requires canonical amino acids or UNK")
        base_rounded = np.asarray([int(np.flatnonzero(all_columns == token)[0]) for token in native], np.int32)
        self.base_rounded = jnp.asarray(base_rounded)
        self.full_sequence = jax.nn.one_hot(self.base_rounded, len(AMINO_ACIDS_WITH_X))[:, : len(AMINO_ACIDS)]
        templates = polymer_templates()
        n_templates = len(AMINO_ACIDS_WITH_X)
        masks = np.zeros((n_templates, 14), bool)
        tables = {
            key: np.zeros((n_templates, 14, *value.shape[1:]), value.dtype) for key, value in templates["A"].items()
        }
        bb, centers, disto = [], [], []
        for index, aa in enumerate(AMINO_ACIDS_WITH_X):
            template = templates[aa]
            size = len(template["element"])
            masks[index, :size] = True
            for key in tables:
                tables[key][index, :size] = template[key]
            names = ["".join(chr(int(c) + 32) for c in row).strip() for row in template["name_encoding"]]
            bb.append([names.index(atom) for atom in ("N", "CA", "C", "O")])
            centers.append(names.index("CA"))
            disto.append(names.index("CA" if aa == "G" else "CB"))
        self.template_tables = jax.tree.map(jnp.asarray, tables)
        self.template_mask = jnp.asarray(masks)
        self.backbone_local_index = jnp.asarray(bb)
        self.center_local_index = jnp.asarray(centers)
        self.distogram_local_index = jnp.asarray(disto)
        fixed = np.setdiff1d(np.arange(n), rows)
        max_atoms = int(masks[base_rounded[fixed]].sum()) + 14 * len(rows)
        self.capacity = ((max_atoms + window_size - 1) // window_size) * window_size
        self.window_size = window_size
        self.straight_through = straight_through_inputs(straight_through)

    def __call__(self, sequence: Array) -> tuple[dict[str, Array], Array, Array]:
        if sequence.shape != (len(self.binder_rows), 20):
            raise ValueError("expected [L_design,20]")
        full = self.full_sequence.at[self.binder_rows].set(sequence)
        native = (
            jax.nn.one_hot(self.features["res_type"], 33, dtype=sequence.dtype)
            .at[self.binder_rows]
            .set(sequence_input(sequence, "residues", self.straight_through, AA_COLUMNS, 33))
        )
        rounded = self.base_rounded.at[self.binder_rows].set(jnp.argmax(sequence, -1))
        mask = self.template_mask[rounded]
        counts = mask.sum(-1)
        offsets = jnp.cumsum(counts) - counts
        # Packed atoms preserve native sliding windows. Fixed 14-slot windows per
        # residue would change the model, even for a hard one-hot sequence.
        packed = jnp.nonzero(mask.reshape(-1), size=self.capacity, fill_value=0)[0]
        valid = jnp.arange(self.capacity) < counts.sum()
        owners = packed // 14
        feats = self.features.copy()
        for name, table in self.template_tables.items():
            value = table[rounded].reshape(-1, *table.shape[2:])[packed]
            feats[name] = jnp.where(valid[(...,) + (None,) * (value.ndim - 1)], value, 0)
        atom_ids = jnp.where(valid, owners, -1)
        feats.update(
            atom_pad_mask=valid,
            atom_mask=valid,
            token_idx_at_atom=atom_ids,
            residue_idx=atom_ids,
            ref_space_uid=atom_ids,
            res_type=native,
            residue_type=jnp.where(valid, ALL_COLUMNS[rounded[owners]], 0),
            token_center_atom_index=offsets + self.center_local_index[rounded],
            distogram_index=offsets + self.distogram_local_index[rounded],
            coords=jnp.zeros((self.capacity, 3)),
            coords_cond=jnp.zeros((self.capacity, 3)),
            mol_type=jnp.zeros(self.capacity, jnp.int32),
            num_nodes=counts.sum()[None],
        )
        msa = feats["msa"].astype(sequence.dtype)
        alignment = (
            msa[0]
            .at[self.binder_rows]
            .set(sequence_input(sequence, "alignment", self.straight_through, AA_COLUMNS, 33))
        )
        profile = (
            msa[0].at[self.binder_rows].set(sequence_input(sequence, "profile", self.straight_through, AA_COLUMNS, 33))
        )
        feats["msa"] = msa.at[0].set(alignment)
        feats["profile"] = feats["profile"] + (profile - msa[0]) / msa.shape[0]
        bb_index = offsets[:, None] + self.backbone_local_index[rounded]
        return feats, full, bb_index
