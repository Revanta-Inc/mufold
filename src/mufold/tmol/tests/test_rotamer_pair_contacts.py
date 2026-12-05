from types import SimpleNamespace

import numpy as np

from mufold.tmol._rotamer_pair_contacts import PairContactBuilder


def _case(poses, indices=(0, 1, 2, 3), offsets=(1, 9), origin=0, lookups=None, limit=1024):
    if lookups is None:
        lookups = [
            np.asarray(x, np.uint8) for x in ([[1, 0], [0, 0]], [[1, 7], [0, 0]], [[1, 0], [7, 0]], [[1, 7], [7, 1]])
        ]
    requests = [
        (index, SimpleNamespace(left=0, right=1, left_current=bool(k & 2), right_current=bool(k & 1)), lookups[k])
        for k, index in enumerate(indices)
    ]
    n, m = map(len, poses)
    sizes = np.ones(max(indices) + 1, np.int32)
    for index, size in zip(indices, (n * m, n, m, 1), strict=True):
        sizes[index] = size
    tables = np.r_[origin, np.cumsum(sizes) + origin]
    return [requests], poses, np.asarray(offsets, np.int32), tables, 4, 6.0, limit


def _physical(parts, record):
    poses, offsets, width, cutoff = record[1], record[2], record[4], record[5]
    xyz = np.zeros((max(o + len(c) for o, c in zip(offsets, poses, strict=True)) * width, 3), np.float32)
    for offset, coords in zip(offsets, poses, strict=True):
        points = np.pad(coords, ((0, 0), (0, width - coords.shape[1]), (0, 0))).reshape(-1, 3)
        xyz[offset * width : (offset + len(coords)) * width] = points
    rows = []
    for mode, contacts in parts:
        delta = xyz[contacts[:, 0]].astype(np.float64) - xyz[contacts[:, 1]].astype(np.float64)
        keep = np.sum(delta * delta, -1) < cutoff**2
        rows.extend((int(mode), *map(int, row)) for row in contacts[keep])
    return sorted(rows)


def _poses():
    left = np.asarray([[[0, 0, 0], [0, 1, 0]], [[0.2, 0, 0], [0, 1, 0]], [[0.4, 0, 0], [0, 1, 0]]], np.float32)
    right = np.asarray(
        [
            [[6.52, 0, 0], [7.1, 1, 0]],
            [[6.42, 0, 0], [7.1, 1, 0]],
            [[6.32, 0, 0], [7.1, 1, 0]],
            [[6.62, 0, 0], [7.1, 1, 0]],
        ],
        np.float32,
    )
    return left, right


def test_shells_include_new_contacts_and_relocate_all_factored_table_categories():
    builder = PairContactBuilder((np.asarray([3, 0]), np.asarray([1, 2])))
    left, right = _poses()
    records = [
        _case((left, right)),
        _case((left, right - [0.05, 0, 0]), (1, 3, 4, 7), (20, 60), 17),
        _case((left, right - [0.4, 0, 0]), (0, 2, 4, 6), (3, 10), 27),
        _case((left + 100, right - [0.4, 0, 0] + 100), (2, 4, 6, 8), (14, 30), 19),
    ]
    counts = []
    for record in records:
        actual = _physical(builder.batches(*record), record)
        builder.begin()
        expected = _physical(builder._contacts(record[0][0], *record[1:]), record)
        assert actual == expected
        counts.append(len(actual))
    assert counts[1] > counts[0]
    assert builder.hits == 2
    assert builder.misses == 2

    changed = [specification[2].copy() for specification in records[-1][0][0]]
    changed[3][:] = 0
    record = _case(records[-1][1], (2, 4, 6, 8), (14, 30), 19, changed)
    actual = _physical(builder.batches(*record), record)
    builder.begin()
    assert actual == _physical(builder._contacts(record[0][0], *record[1:]), record)
    assert builder.misses == 3


def test_shell_budget_evicts_references_and_uncacheable_pairs_still_stream(monkeypatch):
    from mufold.tmol import _rotamer_pair_contacts

    builder = PairContactBuilder((np.asarray([3, 0]), np.asarray([1, 2])))
    left, right = _poses()
    record = _case((left, right))
    list(builder.batches(*record))
    budget = builder.shell_bytes
    assert budget > 0
    monkeypatch.setattr(_rotamer_pair_contacts, "_SHELL_BYTES", budget)
    changed = [specification[2].copy() for specification in record[0][0]]
    changed[3][:] = 0
    list(builder.batches(*_case((left, right), lookups=changed)))
    assert len(builder.shells) == 1
    assert builder.shell_bytes <= budget
    list(builder.batches(*record))
    assert builder.misses == 3
    before = builder.hits, builder.misses, builder.shell_bytes
    limited = _case((left, right), limit=1)
    actual = _physical(builder.batches(*limited), limited)
    builder.begin()
    assert actual == _physical(builder._contacts(limited[0][0], *limited[1:]), limited)
    assert (builder.hits, builder.misses, builder.shell_bytes) == before
