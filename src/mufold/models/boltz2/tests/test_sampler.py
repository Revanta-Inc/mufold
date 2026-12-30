import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.geometry import weighted_rigid_align
from mufold.models.boltz2.config import DiffusionConfig, Dims, ScoreModelConfig
from mufold.models.boltz2.model.diffusion import AtomDiffusion
from mufold.models.boltz2.model.diffusion_conditioning import DiffusionConditioningOutput
from mufold.models.boltz2.sampler import noise_schedule, sample
from mufold.models.boltz2.tests import _fixtures as fx_
from mufold.sampling import SamplerDraws
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "diffusion"
CFG = DiffusionConfig()
KEY = jax.random.key(0)
DIMS = Dims(
    atom_s=16,
    atom_z=4,
    token_s=16,
    token_z=8,
    atom_feature_dim=388,
    atoms_per_window_queries=8,
    atoms_per_window_keys=32,
)
SCORE = ScoreModelConfig(
    dim_fourier=16,
    atom_encoder_depth=2,
    atom_encoder_heads=2,
    token_transformer_depth=2,
    token_transformer_heads=4,
    atom_decoder_depth=2,
    atom_decoder_heads=2,
)


def _score_model_and_context(fx: dict[str, np.ndarray]):
    model = fx_.load(AtomDiffusion(DIMS, SCORE, key=KEY), fx)
    inp = fx_.inputs(fx)
    feats = {k.removeprefix("in.feats."): jnp.asarray(v) for k, v in fx.items() if "feats." in k}
    cond = DiffusionConditioningOutput(
        **{f: jnp.asarray(fx[f"in.cond.{f}"]) for f in DiffusionConditioningOutput._fields}
    )
    ctx = eqx.filter_jit(model.context)(feats, inp["s_inputs"], inp["s_trunk"], cond)
    return model, ctx, inp


def draws_of(inp: dict[str, jax.Array]) -> SamplerDraws:
    return SamplerDraws(
        inp["draws.init_noise"],
        jnp.swapaxes(inp["draws.eps"], 0, 1),
        jnp.swapaxes(inp["draws.rot"], 0, 1),
        jnp.swapaxes(inp["draws.trans"].squeeze(-2), 0, 1),
    )


def run_rollout(fx, inp, steering=None):
    model, ctx, _ = _score_model_and_context(fx)
    steps = int(inp["draws.eps"].shape[0])
    return {
        "coords": eqx.filter_jit(sample)(
            model,
            ctx,
            CFG,
            num_samples=2,
            num_steps=steps,
            key=jax.random.key(0),
            draws=draws_of(inp),
            steering=steering,
        )
    }


def run_align(fx, inp):
    return eqx.filter_jit(weighted_rigid_align)(inp["true"], inp["pred"], inp["weights"], inp["mask"])


def run_schedule(fx, inp):
    return {f"sigmas{n}": noise_schedule(CFG, n) for n in (5, 12, 200)}


RUNNERS = {
    "sampler_rollout": run_rollout,
    "weighted_rigid_align": run_align,
    "sample_schedule": run_schedule,
}
TOLS = {
    "sampler_rollout": {"atol": 1e-2, "rtol": 1e-5},
    "weighted_rigid_align": {"atol": 5e-5, "rtol": 1e-5},
    "sample_schedule": {"atol": 0.0, "rtol": 2.5e-7},
}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_parity(name: str) -> None:
    fx = fx_.load_fixture(AREA, name)
    fx_.compare(RUNNERS[name](fx, fx_.inputs(fx)), fx, **TOLS[name])


def test_keyed_sampling_is_deterministic_and_finite(on_cpu) -> None:
    fx = fx_.load_fixture(AREA, "sampler_rollout")
    model, ctx, _ = _score_model_and_context(fx)

    @eqx.filter_jit
    def run(model: AtomDiffusion, ctx, key):
        return sample(model, ctx, CFG, num_samples=3, num_steps=4, key=key)

    a = run(model, ctx, jax.random.key(1))
    b = run(model, ctx, jax.random.key(1))
    c = run(model, ctx, jax.random.key(2))
    legacy = run(model, ctx, jax.random.PRNGKey(1))
    assert a.shape == (3, ctx.n_atoms, 3)
    assert np.isfinite(a).all()
    assert np.isfinite(legacy).all()
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_checkpointed_rollout_preserves_value_and_conditioning_gradient(on_cpu) -> None:
    fx = fx_.load_fixture(AREA, "sampler_rollout")
    model, ctx, _ = _score_model_and_context(fx)

    @eqx.filter_jit
    def evaluate(model, ctx, remat):
        def objective(conditioning):
            coords = sample(model, conditioning, CFG, num_samples=1, num_steps=5, key=jax.random.key(7), remat=remat)
            return jnp.square(coords).mean()

        return eqx.filter_value_and_grad(objective)(ctx)

    plain = evaluate(model, ctx, False)
    checkpointed = evaluate(model, ctx, True)
    for actual, expected in zip(jax.tree.leaves(checkpointed), jax.tree.leaves(plain), strict=True):
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=1e-4)
    assert any(np.any(np.asarray(g) != 0) for g in jax.tree.leaves(checkpointed[1]))


def test_sample_flows_alignment_gradient(on_cpu) -> None:
    from types import SimpleNamespace
    from typing import Any

    probe = jax.random.normal(jax.random.key(20), (1, 12, 3))
    target = jax.random.normal(jax.random.key(21), (1, 12, 3)) * 5.0
    d = jax.random.normal(jax.random.key(22), target.shape)
    d = d / jnp.linalg.norm(d)
    index = SimpleNamespace(atom_pad_mask=jnp.ones((12,), jnp.float32))
    diff: Any = SimpleNamespace(denoise=lambda ctx, noisy, _s: ctx.target + 0.05 * noisy)

    def loss(t):
        ctx: Any = SimpleNamespace(n_atoms=12, index=index, target=t)
        return jnp.sum(sample(diff, ctx, CFG, num_samples=1, num_steps=2, key=jax.random.key(0)) * probe)

    eps = 0.1  # smaller steps drown in float32 noise: the coordinates reach ~900
    fd = float((loss(target + eps * d) - loss(target - eps * d)) / (2 * eps))
    np.testing.assert_allclose(float(jnp.sum(jax.grad(loss)(target) * d)), fd, rtol=2e-2, atol=2e-2)
