import sys
from collections.abc import Callable, Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from mufold import AtomArray
from mufold.design import PairContacts
from mufold.distributions import DistanceDistribution
from mufold.nn.alphafold3 import confidence, heads
from mufold.nn.linear import Linear
from mufold.nn.precision import autocast
from mufold.nn.stages import (
    StageCache,
    call_consuming,
    compile_stages,
    concat_host_tree,
    partition_params,
    staged_executables,
)
from mufold.prepared import PreparedJob, compact_token_pair, is_prefix_mask
from mufold.steering import bypass_report

KEY = jax.random.key(0)


class FakeCudaArray:
    def __init__(self, data: np.ndarray, *, on_slice: Callable[[], None] | None = None) -> None:
        self._data = np.asarray(data)
        self._on_slice = on_slice
        self.shape = self._data.shape
        self.dtype = self._data.dtype
        self.ndim = self._data.ndim

    def to_numpy(self) -> np.ndarray:
        return self._data.copy()

    def slice_view(self, starts: tuple[int, ...], limits: tuple[int, ...]) -> "FakeCudaArray":
        if self._on_slice is not None:
            self._on_slice()
        slices = tuple(slice(s, e) for s, e in zip(starts, limits, strict=True))
        return FakeCudaArray(self._data[slices], on_slice=self._on_slice)

    def __getitem__(self, idx: Any) -> Any:
        slices = idx if isinstance(idx, tuple) else (idx,)
        if len(slices) <= self.ndim and all(isinstance(s, slice) for s in slices):
            resolved = [s.indices(d) for s, d in zip(slices, self.shape, strict=False)]
            if all(step == 1 for _, _, step in resolved):
                starts = tuple(a for a, _, _ in resolved) + (0,) * (self.ndim - len(resolved))
                limits = tuple(b for _, b, _ in resolved) + self.shape[len(resolved) :]
                return (
                    self if (starts == (0,) * self.ndim and limits == self.shape) else self.slice_view(starts, limits)
                )
        return self._data[idx]


def patch_fake_stages(monkeypatch: Any, target: Any, *attrs: str, pos: int | None = None) -> dict[str, Any]:
    module = sys.modules[target.__module__] if callable(target) else target
    stats: dict[str, Any] = {"calls": [], "slice_views": 0}

    def on_slice() -> None:
        stats["slice_views"] += 1

    def wrap_out(leaf: Any) -> Any:
        return FakeCudaArray(np.asarray(leaf), on_slice=on_slice) if eqx.is_array(leaf) else leaf

    def wrap_stage(idx: int, fn: Any) -> Any:
        if fn is None:
            return None

        def wrapped(*xs: Any) -> Any:
            while len(stats["calls"]) <= idx:
                stats["calls"].append(0)
            stats["calls"][idx] += 1
            return jax.tree.map(wrap_out, hpf_jax.to_jax(fn(*hpf_jax.to_jax(xs))))

        return wrapped

    def wrap_tuple(stages: Any) -> tuple[Any, ...]:
        return tuple(wrap_stage(i, fn) for i, fn in enumerate(stages))

    def wrap_result(out: Any) -> Any:
        if pos is None:
            return wrap_tuple(out)
        return (*out[:pos], wrap_tuple(out[pos]), *out[pos + 1 :])

    for attr in attrs:
        orig = getattr(module, attr)
        monkeypatch.setattr(module, attr, lambda *a, f=orig, **kw: wrap_result(f(*a, **kw)))
    return stats


class Net(eqx.Module):
    first: Linear
    second: Linear
    scale: float = eqx.field(static=True)


def net() -> Net:
    k1, k2 = jax.random.split(KEY)
    return Net(Linear(4, 6, key=k1), Linear(6, 3, key=k2), 2.0)


def bind(static: Net, statics: Mapping[str, Any]) -> tuple:
    def widen(params, x):
        return eqx.combine(params, static).first(x)

    def reduce(params, h):
        model = eqx.combine(params, static)
        return model.second(h) * model.scale + statics["offset"]

    def total(params, h, y):
        return h.sum() + y.sum()

    return widen, reduce, total


def plan(params, arrays):
    (x,) = arrays
    return (
        lambda outs: (params, x),
        lambda outs: (params, outs[0]),
        lambda outs: (params, outs[0], outs[1]),
    )


def executables(model, x, cache, offset=1.0):
    return staged_executables(cache, model, (x,), {"offset": offset}, bind=bind, options=(None,) * 3, plan=plan)


def test_the_executables_compute_what_the_composed_stages_do():
    model, x = net(), jax.random.normal(KEY, (5, 4))
    params, _ = partition_params(model)
    widen, reduce, total = executables(model, x, StageCache())
    h = widen(params, x)
    y = reduce(params, h)
    np.testing.assert_allclose(y, model.second(model.first(x)) * 2.0 + 1.0, rtol=1e-6)
    np.testing.assert_allclose(total(params, h, y), h.sum() + y.sum(), rtol=1e-6)


def test_a_signature_is_compiled_once_and_a_shape_only_model_shares_it():
    model, x, cache = net(), jax.random.normal(KEY, (5, 4)), StageCache()
    first = executables(model, x, cache)
    assert executables(eqx.filter_eval_shape(net), x, cache) is first
    assert executables(model, jax.ShapeDtypeStruct(x.shape, x.dtype), cache) is first
    record = cache.record(first)
    assert cache.history() == (record,)
    assert record is not None
    assert record.wall_seconds is not None
    assert record.wall_seconds > 0
    assert all(seconds is not None and seconds > 0 for seconds in record.stage_seconds)
    executables(model, x, cache, offset=2.0)
    executables(model, x[:3], cache)
    assert len(cache) == 3
    cache.clear()
    assert not cache.history()
    assert not cache


def test_a_stage_may_be_skipped_and_a_trace_composes_the_bound_bodies_instead_of_compiling():
    model, x, cache = net(), jax.random.normal(KEY, (5, 4)), StageCache()
    params, static = partition_params(model)
    hidden = jax.ShapeDtypeStruct((5, 6), jnp.float32)
    skipped = compile_stages(
        bind(static, {"offset": 1.0})[:2], (None, None), (lambda outs: None, lambda outs: (params, hidden))
    )
    assert skipped[0] is None
    assert skipped[1](params, jnp.ones((5, 6))).shape == (5, 3)

    @jax.jit
    def traced(model, x):
        traced_params, _ = partition_params(model)
        widen, reduce, _ = executables(model, x, cache)
        return reduce(traced_params, widen(traced_params, x))

    np.testing.assert_allclose(traced(model, x), model.second(model.first(x)) * 2.0 + 1.0, rtol=1e-6)
    assert not cache


def test_stage_cache_keys_hpf_cache_key_and_thresholds(monkeypatch):
    model, x, cache = net(), jax.random.normal(KEY, (5, 4)), StageCache()
    base = executables(model, x, cache)
    with hpf_jax.allow_fp8(True):
        assert executables(model, x, cache) is base
    with hpf_jax.allow_fp8(False):
        assert executables(model, x, cache) is not base
    with jax.default_matmul_precision("highest"):
        assert executables(model, x, cache) is not base
    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "512")
    assert executables(model, x, cache) is not base
    for dt in (jnp.bfloat16, jnp.float32):
        with autocast(dt):
            assert executables(model, x, cache) is executables(model, x, cache)
    assert len(cache) == 6


def test_stage_host_conversion_and_consuming():
    raw = np.arange(12, dtype=np.float32).reshape(3, 4)
    jax_arr = jnp.asarray(raw)
    tree = {"cuda": FakeCudaArray(raw), "jax": jax_arr, "none": None}

    host = hpf_jax.to_numpy(tree)
    assert isinstance(host["cuda"], np.ndarray)
    assert host["none"] is None
    np.testing.assert_array_equal(host["cuda"], raw)

    as_jax = hpf_jax.to_jax(tree)
    assert isinstance(as_jax["cuda"], jax.Array)
    assert as_jax["jax"] is jax_arr
    np.testing.assert_array_equal(np.asarray(as_jax["cuda"]), raw)

    single = np.ones((1, 3), dtype=np.float32)
    assert concat_host_tree([single], to_cpu=False) is single

    # call_consuming prefers .call_consuming(args_list) and falls back to clearing args after call.
    seen: list[str] = []

    class _Consumer:
        def call_consuming(self, args: list[Any]) -> Any:
            seen.append("consuming")
            val = args[0] + 1
            args.clear()
            return val

    a1 = [1]
    assert call_consuming(_Consumer(), a1) == 2
    assert a1 == []
    a2 = [2]
    assert call_consuming(lambda x: x + 1, a2) == 3
    assert a2 == []
    assert seen == ["consuming"]


def test_af3_confidence_compaction_and_prepared_helpers():
    raw_pair = np.arange(64, dtype=np.float32).reshape(2, 4, 4, 2)
    raw_atom = np.arange(30, dtype=np.float32).reshape(2, 5, 3)
    preds: Any = heads.ConfidencePredictions(
        FakeCudaArray(raw_atom), FakeCudaArray(raw_pair), FakeCudaArray(raw_pair), None
    )
    t_nonprefix = np.array([True, False, True, False])
    a_nonprefix = np.array([True, False, True, True, False])

    cut = confidence.cut_af3_confidence(preds, 2, 3)
    assert isinstance(cut.pae, FakeCudaArray)
    np.testing.assert_array_equal(hpf_jax.to_numpy(cut.pae), raw_pair[:, :2, :2])

    coords_out, conf_out, disto_out = confidence.compact_af3_outputs(
        FakeCudaArray(raw_atom), preds, FakeCudaArray(raw_pair[0]), t_nonprefix, a_nonprefix
    )
    assert not is_prefix_mask(t_nonprefix)
    assert isinstance(coords_out, np.ndarray)
    assert isinstance(conf_out.pae, np.ndarray)
    assert conf_out.resolved is None
    np.testing.assert_array_equal(coords_out, raw_atom[:, [0, 2, 3]])
    np.testing.assert_array_equal(conf_out.pae, raw_pair[:, [0, 2]][:, :, [0, 2]])
    np.testing.assert_array_equal(disto_out, raw_pair[0][np.ix_([0, 2], [0, 2])])
    np.testing.assert_array_equal(compact_token_pair(raw_pair[0], t_nonprefix), raw_pair[0][np.ix_([0, 2], [0, 2])])

    # Prefix compaction copies rather than pinning the full padded host buffer.
    t_prefix = np.array([True, True, False, False])
    prefix_pair = compact_token_pair(raw_pair[0], t_prefix)
    assert not np.shares_memory(prefix_pair, raw_pair[0])
    np.testing.assert_array_equal(prefix_pair, raw_pair[0, :2, :2])

    # compact_atom_token returns consistent int64 across prefix and non-prefix token masks.
    base_feats = {
        "ref_pos": raw_pair[0, :, :3, 0],
        "atom_pad_mask": a_nonprefix[:4],
        "atom_to_token": np.array([0, 1, 0, 2]),
    }
    nonprefix_job = PreparedJob(base_feats | {"token_pad_mask": t_nonprefix}, AtomArray(3))
    prefix_job = PreparedJob(
        base_feats | {"token_pad_mask": t_prefix, "atom_to_token": np.array([0, 1, 0, 1])},
        AtomArray(3),
    )
    assert nonprefix_job.compact_atom_token.dtype == np.int64
    assert prefix_job.compact_atom_token.dtype == np.int64
    np.testing.assert_array_equal(nonprefix_job.compact_atom_token, [0, 0, 1])
    np.testing.assert_array_equal(prefix_job.compact_atom_token, [0, 0, 1])


def test_bypass_report_accepts_foreign_stage_distogram():
    logits: Any = FakeCudaArray(np.zeros((3, 3, 2), np.float32))
    dist = DistanceDistribution(
        logits,
        bins=np.array([3.0, 8.0]),
        boundaries=np.array([5.0]),
        token_mask=np.ones(3, dtype=bool),
    )
    rep = bypass_report(PairContacts([[0, 2]], cutoff=5.0), dist)
    assert np.isfinite(rep.loss_before)
