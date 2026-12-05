from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int, PRNGKeyArray
from tensorferry import Pending

from mufold.alphabet import AMINO_ACIDS
from mufold.design.conditions import Condition
from mufold.geometry import weighted_rigid_align
from mufold.models.genie3.conditional import Representation
from mufold.models.genie3.config import SamplerConfig
from mufold.models.genie3.diffusion import ddim_advance, ddim_step, ddim_table, reconstruct
from mufold.models.genie3.features import ATOM_TYPES
from mufold.models.genie3.generate import rollout_features
from mufold.models.genie3.model.denoiser import V1Denoiser
from mufold.models.mpnn.alphabet import LEGACY_ALPHABET
from mufold.models.mpnn.model import MPNNInput
from mufold.weights import resolve_model

__all__ = ["Genie3Sample", "Genie3Trajectory", "MPNNAdapter", "trajectory"]

_CA = ATOM_TYPES.index("CA")


class Genie3Sample(eqx.Module):
    """One generated structure, every token including padding."""

    coordinates: Float[Array, "n 3"]
    conditioned_rmsd: Float[Array, " g"]


class Genie3Trajectory(eqx.Module):
    model: V1Denoiser
    features: dict[str, Array]
    table: dict[str, Array]
    cfg: SamplerConfig = eqx.field(static=True)
    groups: tuple[int, ...] = eqx.field(static=True)

    @property
    def num_steps(self) -> int:
        return self.table["t"].shape[0]

    @property
    def design_rows(self) -> np.ndarray:
        """Residue tokens of the first chain, in order: one C-alpha per residue, no sidechain tokens or padding."""
        return self._residue_rows()[0]

    @property
    def target_rows(self) -> np.ndarray:
        """Residue tokens of the other chains, in order, as for :attr:`design_rows`."""
        return self._residue_rows()[1]

    def init(self, *, key: PRNGKeyArray) -> Float[Array, "n 3"]:
        return jax.random.normal(key, (self.features["gt_atom_mask"].shape[0], 3))

    def advance(
        self, state: Float[Array, "n 3"], start: Int[Array, ""], stop: Int[Array, ""], *, key: PRNGKeyArray
    ) -> Float[Array, "n 3"]:
        return ddim_advance(
            self._denoise, state, self.table, self.features["gt_atom_mask"], self.cfg, key=key, start=start, stop=stop
        )

    def denoised(self, state: Float[Array, "n 3"], step: Int[Array, ""]) -> Genie3Sample:
        _, clean = reconstruct(self._denoise, state, self._row(step), self.features["gt_atom_mask"])
        return self.output(clean)

    def lookahead(
        self, state: Float[Array, "n 3"], step: Int[Array, ""], *, key: PRNGKeyArray, num_steps: int
    ) -> Genie3Sample:
        remaining = self.num_steps - step
        count = jnp.minimum(num_steps, remaining)
        keys = jax.random.split(key, self.num_steps)

        def advance(i: Array, xl: Array) -> Array:
            index = step + i * remaining // count
            next_index = jnp.minimum(step + (i + 1) * remaining // count, self.num_steps - 1)
            row, nxt = self._row(index), self._row(next_index)
            # Use the table's actual alpha values rather than recovering integer
            # timesteps from float32 t or rebuilding a schedule from cfg.
            one_minus_s = row["sqrt_one_minus_acp_s"] ** 2
            one_minus_t = nxt["sqrt_one_minus_acp_s"] ** 2
            acp_t = nxt["sqrt_acp_s"] ** 2
            sigma = self.cfg.eta * jnp.sqrt(
                jnp.maximum(one_minus_t / one_minus_s * (one_minus_s - one_minus_t) / acp_t, 0)
            )
            coarse = {
                **row,
                "sqrt_acp_t": nxt["sqrt_acp_s"],
                "sigma": sigma,
                "direction": jnp.sqrt(jnp.maximum(one_minus_t - sigma**2, 0)),
                "final": (i == count - 1).astype(jnp.float32),
            }
            coefficients = jax.tree.map(lambda a, b: jnp.where(count == remaining, a, b), row, coarse)
            return ddim_step(self._denoise, xl, coefficients, keys[index], self.features["gt_atom_mask"], self.cfg)

        finished = jax.lax.fori_loop(0, count, advance, state)
        return self.output(finished)

    def output(self, state: Float[Array, "n 3"]) -> Genie3Sample:
        if not self.groups:
            return Genie3Sample(state, jnp.zeros((0,)))
        reference = self.features["gt_atom_positions"]
        present = self.features["cond_struct_mask"] * self.features["gt_atom_mask"]

        def superposed(group: int) -> tuple[Array, Array]:
            weights = present * (self.features["cond_group"] == group)
            moved = weighted_rigid_align(state[None], reference[None], weights[None], jnp.ones_like(weights)[None])[0]
            return moved, jnp.sqrt((weights * jnp.square(moved - reference).sum(-1)).sum() / weights.sum())

        placed = [superposed(group) for group in self.groups]
        coordinates = placed[0][0] * self.features["gt_atom_mask"][:, None]
        return Genie3Sample(coordinates, jnp.stack([rmsd for _, rmsd in placed]))

    def _denoise(self, xl: Array, t: Array) -> Array:
        return self.model(self.features, xl, t)

    def _row(self, i: Array) -> dict[str, Array]:
        return {name: column[i] for name, column in self.table.items()}

    def _residue_rows(self) -> tuple[np.ndarray, np.ndarray]:
        atom_type = np.asarray(self.features["atom_type"])
        residue = (atom_type.argmax(-1) == _CA) & (np.asarray(self.features["token_mask"]) > 0)
        first = np.asarray(self.features["asym_id"]) == 0
        rows = (np.flatnonzero(residue & first), np.flatnonzero(residue & ~first))
        for array in rows:
            array.flags.writeable = False
        return rows


def trajectory(
    model: V1Denoiser | Pending[V1Denoiser],
    target: int | Condition,
    *,
    key: PRNGKeyArray,
    cfg: SamplerConfig | None = None,
    representation: Representation = "calpha",
    pad_to: int | None = None,
) -> Genie3Trajectory:
    cfg = cfg or SamplerConfig()
    features, _ = rollout_features(target, key=key, representation=representation, pad_to=pad_to)
    host = {name: np.asarray(value) for name, value in features.items()}
    conditioned = host["cond_group"][(host["cond_struct_mask"] * host["gt_atom_mask"]) > 0].astype(int)
    groups, counts = np.unique(conditioned, return_counts=True)
    return Genie3Trajectory(
        resolve_model(model),
        features,
        {name: jnp.asarray(column, jnp.float32) for name, column in ddim_table(cfg).items()},
        cfg,
        groups=tuple(int(group) for group in groups[(counts >= 3) & (groups > 0)]),
    )


class MPNNAdapter(eqx.Module):
    """CA-only MPNN input and output rows for a Genie 3 trajectory."""

    supported_kinds: ClassVar[tuple[str, ...]] = ("ca_protein_mpnn",)
    rows: Int[Array, " r"]
    sequence: Int[Array, " r"]
    residue_idx: Int[Array, " r"]
    chain: Int[Array, " r"]
    present: Array
    designed: Array
    design_rows: Int[Array, " l"]

    def __init__(self, trajectory: Genie3Trajectory) -> None:
        host = {name: np.asarray(value) for name, value in trajectory.features.items()}
        rows = np.flatnonzero((host["atom_type"].argmax(-1) == _CA) & (host["token_mask"] > 0)).astype(np.int32)
        restype = host["gt_restype"][rows]
        known = (host["cond_seq_mask"][rows] > 0) & (restype.sum(-1) > 0)
        letters = [AMINO_ACIDS[i] if k else "X" for i, k in zip(restype.argmax(-1), known, strict=True)]
        self.rows = jnp.asarray(rows)
        self.sequence = jnp.asarray([LEGACY_ALPHABET.index(letter) for letter in letters], jnp.int32)
        self.residue_idx = jnp.asarray(host["residue_index"][rows], jnp.int32)
        self.chain = jnp.asarray(host["asym_id"][rows], jnp.int32)
        self.present = jnp.asarray(host["gt_atom_mask"][rows] > 0)
        self.designed = jnp.asarray((host["asym_id"][rows] == 0) & ~known)
        self.design_rows = jnp.asarray(np.flatnonzero(host["asym_id"][rows] == 0), jnp.int32)

    def __call__(self, sample: Genie3Sample) -> MPNNInput:
        # CA-only MPNN builds its neighbor graph from the residue mask, so both masks carry presence.
        return MPNNInput(
            sample.coordinates[self.rows],
            self.present,
            self.sequence,
            self.residue_idx,
            self.chain,
            self.present,
            self.designed,
        )
