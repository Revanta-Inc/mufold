from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from .hbond import HBond, hbond_score

if TYPE_CHECKING:
    from ._rotamer_tables import TableRequest
    from .packing import _PairScore

_CONTACT_BATCH_SIZE = 32_768
_QUERY_BUDGET = 1_048_576


@jax.jit
def _contact_energies(
    source: HBond,
    coordinates: Array,
    donor_types: Array,
    acceptor_types: Array,
    entries: Array,
    valid: Array,
    weight: Array,
    output: Array,
) -> Array:
    active = valid & (jnp.sum((coordinates[:, 1] - coordinates[:, 2]) ** 2, -1) < source.globals["max_ha_dis"] ** 2)
    dummy = jnp.asarray([[3, 0.3, 0.2], [2, 0.2, 0.1], [0, 0, 0], [-1, 0, 0], [-1, 1, 0]], coordinates.dtype)
    coordinates = jnp.where(active[:, None, None], coordinates, dummy)
    pair = {name: value[donor_types, acceptor_types] for name, value in source.pair_params.items()}
    polynomials = {
        name: {field: value[donor_types, acceptor_types] for field, value in poly.items()}
        for name, poly in source.polynomials.items()
    }
    values = hbond_score(*(coordinates[:, k] for k in range(5)), pair, polynomials, source.globals)
    return output.at[entries].add(jnp.where(active, weight * values, 0))


class RotamerHBondBuilder:
    """Select finite-range contacts on the host and score them in shared batches."""

    def __init__(self, source: HBond, maps: tuple[np.ndarray, ...]) -> None:
        self.source, self.maps = source, maps
        self.owner = np.full(source.n_atoms, -1, np.int32)
        self.local = np.full(source.n_atoms, -1, np.int32)
        for r, mapping in enumerate(maps):
            self.owner[mapping], self.local[mapping] = r, np.arange(len(mapping))
        self.models: dict[int, tuple[eqx.Module, eqx.Module, list[tuple] | None]] = {}
        self.last_contacts = 0
        self.last_launches = 0
        self.cutoff = float(source.globals["max_ha_dis"])

    def _model(self, model: eqx.Module) -> tuple[eqx.Module, list[tuple] | None]:
        key = id(model)
        if key not in self.models:
            hb = cast("_PairScore", model).hbond
            donors, acceptors, di, ai, eligible, a, b = jax.device_get(
                (hb.donors, hb.acceptors, hb.pair_donor, hb.pair_acceptor, hb.eligible, hb.region_a, hb.region_b)
            )
            records: list[tuple] | None = []
            for d, ac in zip(di, ai, strict=True):
                h, heavy, dt = donors[d]
                acceptor, base, base0, at, _ = acceptors[ac]
                if not eligible[d, ac] or not ((a[h] and b[acceptor]) or (b[h] and a[acceptor])):
                    continue
                d_res, a_res = self.owner[h], self.owner[acceptor]
                if self.owner[heavy] != d_res or not np.all(self.owner[[base, base0]] == a_res):
                    records = None
                    break
                records.append((d_res, a_res, self.local[[heavy, h]], self.local[[acceptor, base, base0]], dt, at))
            if records is None:
                stripped = model
            else:
                grouped = {}
                for d, a, donor, acceptor, dt, at in records:
                    grouped.setdefault((d, a), []).append((donor, acceptor, dt, at))
                records = [
                    (
                        d,
                        a,
                        np.stack([x[0] for x in rows]),
                        np.stack([x[1] for x in rows]),
                        np.asarray([x[2] for x in rows], np.int32),
                        np.asarray([x[3] for x in rows], np.int32),
                    )
                    for (d, a), rows in grouped.items()
                ]
                empty = jax.device_put(
                    (
                        np.empty((0, 3), np.int32),
                        np.empty((0, 5), np.int32),
                        np.empty((0, 0), bool),
                        np.empty(0, np.int32),
                        np.empty(0, np.int32),
                    ),
                    hb.region_a.device,
                )
                hb = eqx.tree_at(
                    lambda s: (s.donors, s.acceptors, s.eligible, s.pair_donor, s.pair_acceptor),
                    hb,
                    empty,
                )
                object.__setattr__(hb, "n_donors", 0)
                object.__setattr__(hb, "n_acceptors", 0)
                object.__setattr__(hb, "tile_size", 1)
                stripped = eqx.tree_at(lambda s: s.hbond, model, hb)
            if len(self.models) >= 4096:
                self.models.pop(next(iter(self.models)))
            self.models[key] = model, stripped, records
        _, stripped, records = self.models[key]
        return stripped, records

    def evaluate(
        self,
        requests: Sequence[TableRequest],
        conformers: Sequence[np.ndarray],
        offsets: np.ndarray,
        total: int,
        weights: Array,
        dtype: np.dtype,
    ) -> tuple[Array, dict[int, eqx.Module]]:
        output = jnp.zeros(1 << max(0, (total - 1).bit_length()), dtype)
        replacements = {}
        self.last_contacts, self.last_launches = 0, 0
        coordinate_parts, entry_parts, donor_parts, acceptor_parts = [], [], [], []
        pending = 0
        chunk = _CONTACT_BATCH_SIZE

        def flush() -> None:
            nonlocal output, pending
            if not pending:
                return
            coordinates = np.concatenate(coordinate_parts)
            entries, donors, acceptors = map(np.concatenate, (entry_parts, donor_parts, acceptor_parts))
            for start in range(0, len(entries), chunk):
                count = min(chunk, len(entries) - start)
                capacity = min(chunk, max(256, 1 << (count - 1).bit_length()))
                padding = capacity - count
                output = _contact_energies(
                    self.source,
                    np.pad(coordinates[start : start + count], ((0, padding), (0, 0), (0, 0))),
                    np.pad(donors[start : start + count], (0, padding)),
                    np.pad(acceptors[start : start + count], (0, padding)),
                    np.pad(entries[start : start + count], (0, padding)),
                    np.arange(capacity) < count,
                    weights[4],
                    output,
                )
                self.last_launches += 1
            coordinate_parts.clear()
            entry_parts.clear()
            donor_parts.clear()
            acceptor_parts.clear()
            pending = 0

        for index, request in enumerate(requests):
            if request.right >= len(self.maps):
                continue
            stripped, records = self._model(request.scorer)
            if records is None or any(
                d not in (request.left, request.right) or a not in (request.left, request.right) or d == a
                for d, a, *_ in records
            ):
                continue
            replacements[index] = stripped
            selected = {
                request.left: conformers[request.left][-1:] if request.left_current else conformers[request.left],
                request.right: conformers[request.right][-1:] if request.right_current else conformers[request.right],
            }
            nright = len(selected[request.right])
            for d_res, a_res, donor_ids, acceptor_ids, dt, at in records:
                donor, acceptor = selected[d_res], selected[a_res]
                radius = self.cutoff * (1 + 8 * np.finfo(np.float32).eps)
                max_pairs = max(1, _QUERY_BUDGET // len(donor_ids))
                for a_start in range(0, len(acceptor), max_pairs):
                    ac = acceptor[a_start : a_start + max_pairs]
                    donor_chunk = max(1, max_pairs // len(ac))
                    for d_start in range(0, len(donor), donor_chunk):
                        d = donor[d_start : d_start + donor_chunk]
                        delta = d[:, None, donor_ids[:, 1]] - ac[None, :, acceptor_ids[:, 0]]
                        di, ai, kind = np.nonzero(np.sum(delta * delta, -1) < radius * radius)
                        di, ai = di + d_start, ai + a_start
                        for start in range(0, len(di), chunk):
                            ds, acs, k = (
                                di[start : start + chunk],
                                ai[start : start + chunk],
                                kind[start : start + chunk],
                            )
                            frames = np.concatenate(
                                (donor[ds[:, None], donor_ids[k]], acceptor[acs[:, None], acceptor_ids[k]]), 1
                            )
                            left, right = (ds, acs) if d_res == request.left else (acs, ds)
                            coordinate_parts.append(frames)
                            entry_parts.append(np.asarray(offsets[index] + left * nright + right, np.int32))
                            donor_parts.append(dt[k])
                            acceptor_parts.append(at[k])
                            pending += len(ds)
                            self.last_contacts += len(ds)
                            if pending >= chunk:
                                flush()
        flush()
        return output, replacements
