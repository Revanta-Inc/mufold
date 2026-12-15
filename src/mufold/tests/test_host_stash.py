from dataclasses import fields

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.nn import host_stash
from mufold.nn.host_stash import host_residual, host_stash_scope


def test_host_residual_matches_the_device_residual_and_frees_its_stash():
    x = jax.random.normal(jax.random.key(0), (300, 7, 4))
    bias = jnp.arange(300.0)[:, None, None]

    def run(x: jax.Array, bias: jax.Array) -> jax.Array:
        # A pytree with a None leaf, a non-multiple-of-chunk row count, and an fn that consumes x.
        return host_residual(
            (x, None, bias),
            lambda x, scale: jnp.tanh(x) * scale,
            lambda xs, y_rows, _i0, _size: xs[0] + xs[2] + y_rows,
            x,
            jnp.float32(2.0),
            chunk_size=128,
        )

    got = jax.jit(run)(x, bias)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(x + bias + jnp.tanh(x) * 2.0))
    assert not host_stash._STASHES


def test_host_residual_leaves_the_stashed_input_dead_on_device():
    def run(x: jax.Array, s: jax.Array) -> jax.Array:
        return host_residual(x, lambda s: jnp.broadcast_to(s, x.shape), lambda x, y, _i0, _size: x + y, s)

    jaxpr = jax.make_jaxpr(run)(jnp.ones((256, 4)), jnp.ones((4,))).jaxpr
    barrier = next(i for i, e in enumerate(jaxpr.eqns) if e.primitive.name == "optimization_barrier")
    # Stage interpreters free a value after its last reader, so nothing from the barrier on may read x.
    assert all(jaxpr.invars[0] not in e.invars for e in jaxpr.eqns[barrier:])


def test_host_stash_is_needed_once_the_live_pairs_and_trimul_workspace_exceed_the_device(monkeypatch):
    import highpairformer.jax as hpf_jax

    pair = jax.ShapeDtypeStruct((1024, 1024, 128), jnp.bfloat16)
    weights = {"w": jax.ShapeDtypeStruct((1024, 1024), jnp.float32)}
    fits = 2 * 1024 * 1024 * 128 * 2 + 1024 * 1024 * 4 + hpf_jax.trimul_workspace_bytes(1024, 128, jnp.bfloat16)
    for capacity, needed in ((fits, False), (fits - 1, True), (None, False)):
        monkeypatch.setattr(host_stash, "_device_capacity", lambda c=capacity: c)
        assert host_stash.host_stash_needed(pair, live_pairs=2, weights=weights) is needed


def test_host_stash_scope_frees_the_stash_of_a_call_that_raises():
    def fail(x: np.ndarray) -> np.ndarray:
        raise RuntimeError("boom")

    def trunk(x: jax.Array) -> jax.Array:
        return jax.pure_callback(fail, jax.ShapeDtypeStruct(x.shape, x.dtype), x)

    x = jnp.ones((4, 4))
    with pytest.raises(Exception, match="boom"), host_stash_scope():
        host_residual(x, trunk, lambda x, y, _i0, _size: x + y, x)
    assert not host_stash._STASHES


def test_esmfold2_large_n_stash_is_bit_identical_to_the_device_path(monkeypatch):
    from mufold import Job, Protein
    from mufold.models.esmfold2._inference_stages import compilation_cache
    from mufold.models.esmfold2.data import features_for_job
    from mufold.models.esmfold2.inference import SamplerConfig, predict
    from mufold.models.esmfold2.model import heads, release
    from mufold.models.esmfold2.tests._fixtures import tiny_model

    job = features_for_job(Job("pair", [Protein("MKTAYIAKQRQ"), Protein("GSHSAKVLTG")]))
    model = tiny_model("release", esmc=True)
    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "4")  # every large-N path: row-wise inject, recomputed z_init

    def run(stash: bool) -> list[np.ndarray]:
        for mod in (release, heads):
            monkeypatch.setattr(mod, "host_stash_needed", lambda *_, **__: stash)
        compilation_cache.clear()
        first = next(host_stash._IDS)
        pred = predict(
            model, job, key=1, precision="bf16", kernel="xla", recycling_steps=1, sampler=SamplerConfig(2, 1)
        )
        # The trunk stashes once per loop step and the confidence head once.
        assert (next(host_stash._IDS) - first > 2) == stash
        confidence = (getattr(pred.confidence, f.name) for f in fields(pred.confidence))
        arrays = (pred.coords, pred.distogram_logits, *(v for v in confidence if isinstance(v, np.ndarray | jax.Array)))
        return [np.asarray(a) for a in arrays]

    for want, got in zip(run(False), run(True), strict=True):
        np.testing.assert_array_equal(got, want)
    assert not host_stash._STASHES
