from dataclasses import fields

import highpairformer.jax as hpf_jax
import jax
import jax.numpy as jnp
import numpy as np

from mufold.nn import host_stash


def test_host_stash_is_needed_once_the_live_pairs_and_trimul_workspace_exceed_the_device(monkeypatch):
    pair = jax.ShapeDtypeStruct((1024, 1024, 128), jnp.bfloat16)
    weights = {"w": jax.ShapeDtypeStruct((1024, 1024), jnp.float32)}
    fits = 2 * 1024 * 1024 * 128 * 2 + 1024 * 1024 * 4 + hpf_jax.trimul_workspace_bytes(1024, 128, jnp.bfloat16)
    for capacity, needed in ((fits, False), (fits - 1, True), (None, False)):
        monkeypatch.setattr(host_stash, "_device_capacity", lambda c=capacity: c)
        assert host_stash.host_stash_needed(pair, live_pairs=2, weights=weights) is needed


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
    stashes = []

    def counted(*args, **kwargs):
        stashes.append(args[0])
        return hpf_jax.host_residual(*args, **kwargs)

    def run(stash: bool) -> list[np.ndarray]:
        for mod in (release, heads):
            monkeypatch.setattr(mod, "host_stash_needed", lambda *_, **__: stash)
            monkeypatch.setattr(mod, "host_residual", counted)
        compilation_cache.clear()
        stashes.clear()
        pred = predict(
            model, job, key=1, precision="bf16", kernel="xla", recycling_steps=1, sampler=SamplerConfig(2, 1)
        )
        # The trunk stashes its carry (and the MSA term) in each loop step, and the confidence head its pair.
        assert (len(stashes) >= 2) == stash
        confidence = (getattr(pred.confidence, f.name) for f in fields(pred.confidence))
        arrays = (pred.coords, pred.distogram_logits, *(v for v in confidence if isinstance(v, np.ndarray | jax.Array)))
        return [np.asarray(a) for a in arrays]

    for want, got in zip(run(False), run(True), strict=True):
        np.testing.assert_array_equal(got, want)
