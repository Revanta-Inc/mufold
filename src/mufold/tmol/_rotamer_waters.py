from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from .lkball import LKBall


@jax.jit
def _water_coordinates(
    source: LKBall,
    coordinates: Array,
    donor_indices: Array,
    donor_slots: Array,
    acceptor_indices: Array,
    acceptor_slots: Array,
    acceptor_ids: Array,
) -> Array:
    local = eqx.tree_at(
        lambda s: (
            s.donor_indices,
            s.donor_slots,
            s.acceptor_indices,
            s.acceptor_slots,
            s.acceptor_ring,
            s.geometry,
            s.water_valid,
        ),
        source,
        (
            donor_indices,
            donor_slots,
            acceptor_indices,
            acceptor_slots,
            source.acceptor_ring[acceptor_ids],
            source.geometry[acceptor_ids],
            jnp.zeros((len(coordinates), 4), bool),
        ),
    )
    return local.waters(coordinates)


_current_waters = jax.jit(lambda source, xyz: source.waters(xyz))


@dataclass
class RotamerWaterBuilder:
    source: LKBall
    maps: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        self.frames = []
        self.cache: dict[tuple, tuple[Array, ...]] = {}
        di, ds, ai, acs = jax.device_get(
            (
                self.source.donor_indices,
                self.source.donor_slots,
                self.source.acceptor_indices,
                self.source.acceptor_slots,
            )
        )
        for mapping in self.maps:
            inverse = np.full(len(self.source.water_valid), -1, np.int32)
            inverse[mapping] = np.arange(len(mapping))
            dk, ak = np.isin(ds[:, 0], mapping), np.isin(acs[:, 0], mapping)
            donors, acceptors = inverse[di[dk]], inverse[ai[ak]]
            if (donors < 0).any() or (acceptors < 0).any():
                raise ValueError("rotamer water frames must belong to their residue")
            dslots, aslots = ds[dk].copy(), acs[ak].copy()
            dslots[:, 0], aslots[:, 0] = inverse[dslots[:, 0]], inverse[aslots[:, 0]]
            self.frames.append((donors, dslots, acceptors, aslots, np.flatnonzero(ak).astype(np.int32)))

    def __call__(self, coordinates: Array, offsets: np.ndarray, counts: np.ndarray, xyz: Array) -> tuple[Array, Array]:
        width = coordinates.shape[1]
        key = coordinates.shape, tuple(counts[:-1])
        if key not in self.cache:
            entries: list[list[np.ndarray]] = [[], [], [], [], []]
            for r, frames in enumerate(self.frames):
                starts = (offsets[r] + np.arange(counts[r], dtype=np.int32)) * width
                for k, frame in enumerate(frames):
                    if k == 4:
                        values = np.broadcast_to(frame, (len(starts), *frame.shape))
                    else:
                        values = np.broadcast_to(frame, (len(starts), *frame.shape)).copy()
                        if k in (0, 2):
                            values += starts[:, None, None]
                        else:
                            values[:, :, 0] += starts[:, None]
                    entries[k].append(values.reshape(-1, *frame.shape[1:]))
            fields = [np.concatenate(e) for e in entries]
            for group in ((0, 1), (2, 3, 4)):
                count = len(fields[group[0]])
                capacity = 1 << max(0, (count - 1).bit_length()) if count else 0
                for k in group:
                    padding = np.repeat(fields[k][:1], capacity - count, axis=0)
                    if k in (1, 3):
                        padding = padding.copy()
                        padding[:, 0] = 0  # Reserved dummy rotamer, never a real atom.
                    fields[k] = np.concatenate((fields[k], padding))
            if len(self.cache) >= 64:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = jax.device_put(tuple(fields))
        water = _water_coordinates(self.source, coordinates.reshape(-1, 3), *self.cache[key])
        features = jnp.concatenate((coordinates, water.reshape(*coordinates.shape[:2], 12)), axis=-1)
        return _current_waters(self.source, xyz), features
