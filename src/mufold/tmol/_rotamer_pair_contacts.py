from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import KDTree

if TYPE_CHECKING:
    from ._rotamer_tables import TableRequest

_SHELL_SKIN = 0.125
_SHELL_BYTES = 768 << 20
_SHELL_REFERENCES = 8

type _ContactRecord = tuple[int, int, bool | np.ndarray, np.ndarray]


@dataclass(frozen=True)
class _ContactShell:
    reference: tuple[np.ndarray, np.ndarray]
    records: tuple[_ContactRecord, ...]
    origins: tuple[int, int, tuple[int, ...]]
    size: int


class PairContactBuilder:
    def __init__(self, maps: tuple[np.ndarray, ...]) -> None:
        self.maps = maps
        self.pools: dict[tuple, tuple[tuple[np.ndarray, ...], KDTree]] = {}
        self.shells: OrderedDict[tuple, list[_ContactShell]] = OrderedDict()
        self.shell_bytes = 0
        self.lock = Lock()
        self.hits = self.misses = 0

    def begin(self) -> None:
        self.pools.clear()

    def batches(
        self,
        groups: Sequence[Sequence[tuple[int, TableRequest, np.ndarray]]],
        conformers: Sequence[np.ndarray],
        offsets: np.ndarray,
        table_offsets: np.ndarray,
        width: int,
        cutoff: float,
        limit: int,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Overlap bounded NumPy/SciPy work while retaining table order."""
        self.begin()
        pending = deque()

        def collect(group: Sequence[tuple[int, TableRequest, np.ndarray]]) -> list[tuple[int, np.ndarray]]:
            return list(self.contacts(group, conformers, offsets, table_offsets, width, cutoff, limit))

        with ThreadPoolExecutor(max_workers=4) as executor:
            for group in groups:
                request = group[0][1]
                a, b = request.left, request.right
                work = len(conformers[a]) * len(self.maps[a]) * len(conformers[b]) * len(self.maps[b])
                if work > 2 * limit:
                    while pending:
                        yield from pending.popleft().result()
                    yield from self.contacts(group, conformers, offsets, table_offsets, width, cutoff, limit)
                else:
                    pending.append(executor.submit(collect, group))
                    if len(pending) == 4:
                        yield from pending.popleft().result()
            while pending:
                yield from pending.popleft().result()

    def contacts(
        self,
        specifications: Sequence[tuple[int, TableRequest, np.ndarray]],
        conformers: Sequence[np.ndarray],
        offsets: np.ndarray,
        table_offsets: np.ndarray,
        width: int,
        cutoff: float,
        limit: int,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Reuse conservative contact indices while rescoring current geometry."""
        a, b = specifications[0][1].left, specifications[0][1].right
        x, y = conformers[a], conformers[b]
        if x.size * y.size // 9 > 4 * limit:
            yield from self._contacts(specifications, conformers, offsets, table_offsets, width, cutoff, limit)
            return
        grouped = {int(r.right_current) + 2 * int(r.left_current): (i, lookup) for i, r, lookup in specifications}
        key = a, b, x.shape, y.shape, width, cutoff, tuple(grouped[k][1].tobytes() for k in range(4))
        origins = (
            int(offsets[a]) * width,
            int(offsets[b]) * width,
            tuple(int(table_offsets[grouped[k][0]]) for k in range(4)),
        )
        anchor = x[0, 0].astype(np.float64)
        reference = x.astype(np.float64) - anchor, y.astype(np.float64) - anchor
        with self.lock:
            candidates = list(self.shells.get(key, ()))
            if candidates:
                self.shells.move_to_end(key)
        # Prefer a matching layout so valid indices can be consumed directly.
        candidates.sort(key=lambda entry: entry.origins != origins)
        shell = None
        for candidate in candidates:
            motion = sum(
                np.sqrt(np.max(np.sum((now - old) ** 2, -1)))
                for now, old in zip(reference, candidate.reference, strict=True)
            )
            # Leave room for float32 distance rounding at the shell boundary.
            if motion < _SHELL_SKIN - 1e-3:
                shell = candidate
                break
        if shell is None:
            records = []
            categories = {index: category for category, (index, _) in grouped.items()}
            size = sum(value.nbytes for value in reference)
            for mode, contacts in self._contacts(
                specifications, conformers, offsets, table_offsets, width, cutoff + _SHELL_SKIN, limit
            ):
                part = contacts
                index = int(np.searchsorted(table_offsets, part[0, 4], side="right") - 1)
                forward = np.isin(part[:, 2], self.maps[a])
                if forward.all():
                    forward = True
                elif not forward.any():
                    forward = False
                else:
                    size += forward.nbytes
                part.setflags(write=False)
                records.append((mode, categories[index], forward, part))
                size += part.nbytes
            shell = _ContactShell(reference, tuple(records), origins, size)
            with self.lock:
                self.misses += 1
                if size <= _SHELL_BYTES:
                    entries = self.shells.setdefault(key, [])
                    entries.insert(0, shell)
                    self.shell_bytes += size
                    if len(entries) > _SHELL_REFERENCES:
                        self.shell_bytes -= entries.pop().size
                    self.shells.move_to_end(key)
                    while self.shell_bytes > _SHELL_BYTES:
                        _, evicted = self.shells.popitem(last=False)
                        self.shell_bytes -= sum(entry.size for entry in evicted)
        else:
            with self.lock:
                self.hits += 1
        left, right = origins[0] - shell.origins[0], origins[1] - shell.origins[1]
        for mode, category, forward, stored in shell.records:
            if origins == shell.origins:
                yield mode, stored
                continue
            part = stored.copy()
            part[:, 0] += np.where(forward, left, right)
            part[:, 1] += np.where(forward, right, left)
            part[:, 4] += origins[2][category] - shell.origins[2][category]
            yield mode, part

    def _contacts(
        self,
        specifications: Sequence[tuple[int, TableRequest, np.ndarray]],
        conformers: Sequence[np.ndarray],
        offsets: np.ndarray,
        table_offsets: np.ndarray,
        width: int,
        cutoff: float,
        limit: int,
    ) -> Iterator[tuple[int, np.ndarray]]:
        grouped = {int(r.right_current) + 2 * int(r.left_current): (i, r, lookup) for i, r, lookup in specifications}
        a, b = specifications[0][1].left, specifications[0][1].right
        lookups = np.stack([grouped[k][2] for k in range(4)])
        union = lookups.any(0)
        left_variable = lookups[[0, 1]].any((0, 2))
        right_variable = lookups[[0, 2]].any((0, 1))

        def points(r: int, selected: np.ndarray, variable: np.ndarray) -> tuple[tuple[np.ndarray, ...], KDTree]:
            key = r, selected.tobytes(), variable.tobytes()
            if key in self.pools:
                return self.pools[key]
            moving, fixed = np.flatnonzero(selected & variable), np.flatnonzero(selected & ~variable)
            n = len(conformers[r])
            local = np.r_[np.tile(moving, n), fixed]
            state = np.r_[np.repeat(np.arange(n), len(moving)), np.full(len(fixed), n - 1)]
            xyz = conformers[r][state, local]
            point = (offsets[r] + state) * width + local
            result = (xyz, local, state, point), KDTree(xyz, leafsize=16)
            self.pools[key] = result
            return result

        left, left_tree = points(a, union.any(1), left_variable)
        right, right_tree = points(b, union.any(0), right_variable)
        if not len(left[0]) or not len(right[0]):
            return
        radius = cutoff * (1 + 8 * np.finfo(np.float32).eps)
        for right_start in range(0, len(right[0]), limit):
            right_query = (
                right_tree
                if len(right[0]) <= limit
                else KDTree(right[0][right_start : right_start + limit], leafsize=16)
            )
            chunk = max(1, limit // len(right_query.data))
            for start in range(0, len(left[0]), chunk):
                query = left_tree if len(left[0]) <= chunk else KDTree(left[0][start : start + chunk], leafsize=16)
                found = query.sparse_distance_matrix(right_query, radius, output_type="ndarray")
                li, ri = found["i"] + start, found["j"] + right_start
                la, ra, ls, rs = left[1][li], right[1][ri], left[2][li], right[2][ri]
                lc, rc = ls == len(conformers[a]) - 1, rs == len(conformers[b]) - 1
                selectors = (None, np.flatnonzero(rc), np.flatnonzero(lc), np.flatnonzero(lc & rc))
                for category in range(4):
                    index, request, lookup = grouped[category]
                    selector = selectors[category]
                    code = lookup[la, ra] if selector is None else lookup[la[selector], ra[selector]]
                    keep = np.flatnonzero(code)
                    if not len(keep):
                        continue
                    chosen = keep if selector is None else selector[keep]
                    ai, aj = self.maps[a][la[chosen]], self.maps[b][ra[chosen]]
                    pi, pj = left[3][li[chosen]], right[3][ri[chosen]]
                    row = 0 if request.left_current else ls[chosen]
                    column = 0 if request.right_current else rs[chosen]
                    nright = 1 if request.right_current else len(conformers[b])
                    contacts = np.empty((len(ai), 5), np.int32)
                    forward = ai < aj
                    contacts[:, 0], contacts[:, 1] = np.where(forward, pi, pj), np.where(forward, pj, pi)
                    contacts[:, 2], contacts[:, 3] = np.minimum(ai, aj), np.maximum(ai, aj)
                    contacts[:, 4] = table_offsets[index] + row * nright + column
                    codes = code[keep]
                    present = np.flatnonzero(np.bincount(codes))
                    for mode in present[present > 0]:
                        yield mode, contacts[codes == mode]
