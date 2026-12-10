from collections.abc import Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.nn.alphafold3.confidence import ReducedAf3Confidence, prepare_af3_summary_inputs
from mufold.nn.kernels import fast_inference
from mufold.nn.linear import Linear
from mufold.nn.stages import (
    StageCache,
    compile_stages,
    partition_params,
    staged_executables,
    to_host_numpy,
    to_jax_arrays,
)

KEY = jax.random.key(0)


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


def test_stage_cache_keys_effective_fast_inference_and_matmul_precision(monkeypatch):
    import mufold.nn.kernels as kernels

    model, x, cache = net(), jax.random.normal(KEY, (5, 4)), StageCache()
    base = executables(model, x, cache)
    with fast_inference(False):
        assert executables(model, x, cache) is base  # off CUDA, all fast_inference settings share one entry
    with fast_inference(True):
        assert executables(model, x, cache) is base
    with jax.default_matmul_precision("highest"):
        assert executables(model, x, cache) is not base
    assert len(cache) == 2

    cache.clear()
    monkeypatch.setattr(kernels, "_has_fast_inference_backend", lambda: True)
    cuda_default = executables(model, x, cache)
    with fast_inference(True):
        assert executables(model, x, cache) is cuda_default
    with fast_inference(False):
        assert executables(model, x, cache) is not cuda_default
    assert len(cache) == 2

    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "512")
    assert executables(model, x, cache) is not cuda_default
    assert len(cache) == 3


def test_to_host_numpy_and_to_jax_arrays_convert_foreign_cuda_arrays():
    class FakeCudaArray:
        def __init__(self, data: np.ndarray) -> None:
            self._data = data
            self.shape = data.shape
            self.dtype = data.dtype

        def to_numpy(self) -> np.ndarray:
            return self._data.copy()

    raw = np.arange(12, dtype=np.float32).reshape(3, 4)
    jax_arr = jnp.asarray(raw)
    tree = {"cuda": FakeCudaArray(raw), "jax": jax_arr, "none": None, "scalar": 3}

    host = to_host_numpy(tree)
    assert isinstance(host["cuda"], np.ndarray)
    assert isinstance(host["jax"], np.ndarray)
    assert host["none"] is None
    assert host["scalar"] == 3
    np.testing.assert_array_equal(host["cuda"], raw)
    np.testing.assert_array_equal(host["jax"], raw)

    as_jax = to_jax_arrays(tree)
    assert isinstance(as_jax["cuda"], jax.Array)
    assert as_jax["jax"] is jax_arr  # existing JAX arrays are left untouched
    assert as_jax["none"] is None
    assert as_jax["scalar"] == 3
    np.testing.assert_array_equal(np.asarray(as_jax["cuda"]), raw)

    # prepare_af3_summary_inputs converts FakeCudaArray leaves cleanly to host NumPy arrays.
    n_tok, n_atom = 4, 6
    disto = FakeCudaArray(np.zeros((n_tok, n_tok, 8), dtype=np.float32))
    coords = FakeCudaArray(np.ones((2, n_atom, 3), dtype=np.float32))
    reduced: Any = ReducedAf3Confidence(
        plddt_atom=FakeCudaArray(np.full((2, n_atom), 0.8, dtype=np.float32)),  # type: ignore[arg-type]
        pae=FakeCudaArray(np.full((2, n_tok, n_tok), 2.0, dtype=np.float32)),  # type: ignore[arg-type]
        pde=FakeCudaArray(np.full((2, n_tok, n_tok), 1.5, dtype=np.float32)),  # type: ignore[arg-type]
        ptm_arr=FakeCudaArray(np.full((2, n_tok, n_tok), 0.9, dtype=np.float32)),  # type: ignore[arg-type]
        pair_ptm_arr=FakeCudaArray(np.full((2, n_tok, n_tok), 0.85, dtype=np.float32)),  # type: ignore[arg-type]
    )
    contact, coords_host, sample_scores = prepare_af3_summary_inputs(
        distogram=disto,
        confidence=reduced,
        coords=coords,
        asym_id=np.zeros(n_tok, dtype=np.int32),
        contact_mask=np.array([True, True, False, False, False, False, False, False]),
    )
    assert isinstance(contact, np.ndarray)
    assert contact.shape == (n_tok, n_tok)
    assert isinstance(coords_host, np.ndarray)
    assert coords_host.shape == (2, n_atom, 3)
    assert len(sample_scores) == 2
    plddt_s, pde_s, pae_s, (ptm_s, pair_ptm_s) = sample_scores[0]["reduced"]
    assert all(isinstance(a, np.ndarray) for a in (plddt_s, pde_s, pae_s, ptm_s, pair_ptm_s))
