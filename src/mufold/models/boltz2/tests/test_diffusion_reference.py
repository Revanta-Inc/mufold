import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.convert import load_weights
from mufold.models.boltz2.config import DiffusionConfig, boltz2_conf
from mufold.models.boltz2.model.diffusion import AtomDiffusion
from mufold.models.boltz2.model.diffusion_conditioning import (
    DiffusionConditioning,
    DiffusionConditioningOutput,
)
from mufold.models.boltz2.model.encoders import InputEmbedder
from mufold.models.boltz2.sampler import sample
from mufold.models.boltz2.tests._fixtures import FIXTURES
from mufold.sampling import SamplerDraws
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import repo_path

WEIGHTS = repo_path("boltz2", "boltz2_conf.safetensors.index.json")
CASES = ("protein", "complex")

pytestmark = pytest.mark.skipif(
    not exists(WEIGHTS) or not all((FIXTURES / "reference" / f"{c}.npz").exists() for c in CASES),
    reason="needs weights/boltz2/boltz2_conf.safetensors and the local reference captures",
)

FEATS = (
    "ref_pos",
    "atom_pad_mask",
    "ref_space_uid",
    "ref_charge",
    "ref_element",
    "ref_atom_name_chars",
    "atom_to_token",
    "token_pad_mask",
    "res_type",
    "profile",
    "deletion_mean",
    "method_feature",
    "modified",
    "cyclic_period",
    "mol_type",
)
TOL = {
    "s_inputs": {"atol": 1e-4, "rtol": 1e-4},
    "cond": {"atol": 2e-4, "rtol": 1e-4},
    "denoise": {"atol": 2e-3, "rtol": 1e-4},
    "rollout": {"atol": 2e-2, "rtol": 1e-4},
}


def _load(module_type, prefix: str, *args):
    shape = eqx.filter_eval_shape(module_type, *args, key=jax.random.key(0))
    return load_weights(shape, WEIGHTS, prefix=prefix)


@pytest.fixture(scope="module")
def models():
    cfg = boltz2_conf()
    return {
        "embedder": _load(InputEmbedder, "input_embedder", cfg.dims, cfg.embedder),
        "conditioning": _load(DiffusionConditioning, "diffusion_conditioning", cfg.dims, cfg.score_model),
        "diffusion": _load(AtomDiffusion, "structure_module", cfg.dims, cfg.score_model),
    }


def _case(name: str) -> dict[str, np.ndarray]:
    with np.load(FIXTURES / "reference" / f"{name}.npz") as f:
        return dict(f)


def _feats(ref: dict[str, np.ndarray]) -> dict[str, jax.Array]:
    return {k: jnp.asarray(ref[f"feat.{k}"]) for k in FEATS}


def _check(name: str, got, want: np.ndarray, tol: dict) -> float:
    got = np.asarray(got)
    assert got.shape == want.shape, f"{name}: {got.shape} != {want.shape}"
    worst = float(np.abs(got - want).max())
    print(f"{name}: worst |d| = {worst:.2e} on |ref| <= {float(np.abs(want).max()):.3g}")
    np.testing.assert_allclose(got, want, err_msg=name, **tol)
    return worst


def _reference_conditioning(ref: dict[str, np.ndarray]) -> DiffusionConditioningOutput:
    return DiffusionConditioningOutput(
        **{f: jnp.asarray(ref[f"cond.{f}"]) for f in DiffusionConditioningOutput._fields}
    )


@pytest.mark.parametrize("case", CASES)
def test_input_embedder(models, case: str) -> None:
    ref = _case(case)
    s_inputs = eqx.filter_jit(lambda m, f: m(f))(models["embedder"], _feats(ref))
    _check(f"{case} s_inputs", s_inputs, ref["s_inputs"], TOL["s_inputs"])


@pytest.mark.parametrize("case", CASES)
def test_diffusion_conditioning(models, case: str) -> None:
    ref = _case(case)
    out = eqx.filter_jit(lambda m, *a: m(*a))(
        models["conditioning"],
        jnp.asarray(ref["s"]),
        jnp.asarray(ref["z"]),
        jnp.asarray(ref["relpos"]),
        _feats(ref),
    )
    for field in DiffusionConditioningOutput._fields:
        _check(f"{case} cond.{field}", getattr(out, field), ref[f"cond.{field}"], TOL["cond"])


def _context(models, ref):
    diffusion = models["diffusion"]
    ctx = eqx.filter_jit(diffusion.context)(
        _feats(ref),
        jnp.asarray(ref["s_inputs"]),
        jnp.asarray(ref["s"]),
        _reference_conditioning(ref),
    )
    return diffusion, ctx


@pytest.mark.parametrize("case", CASES)
def test_denoiser(models, case: str) -> None:
    ref = _case(case)
    diffusion, ctx = _context(models, ref)
    denoise = eqx.filter_jit(diffusion.denoise)
    for j in range(2):
        noisy = jnp.asarray(ref[f"denoise{j}.noisy"])
        sigma = jnp.full((noisy.shape[0],), ref[f"denoise{j}.sigma"])
        out = denoise(ctx, noisy, sigma)
        _check(f"{case} denoise{j}", out, ref[f"denoise{j}.out"], TOL["denoise"])


@pytest.mark.parametrize("case", CASES)
def test_denoiser_on_port_conditioning(models, case: str) -> None:
    ref = _case(case)
    feats = _feats(ref)
    diffusion = models["diffusion"]

    @eqx.filter_jit
    def run(conditioning, diffusion, noisy, sigma):
        cond = conditioning(jnp.asarray(ref["s"]), jnp.asarray(ref["z"]), jnp.asarray(ref["relpos"]), feats)
        ctx = diffusion.context(feats, jnp.asarray(ref["s_inputs"]), jnp.asarray(ref["s"]), cond)
        return diffusion.denoise(ctx, noisy, sigma)

    noisy = jnp.asarray(ref["denoise1.noisy"])
    sigma = jnp.full((noisy.shape[0],), ref["denoise1.sigma"])
    out = run(models["conditioning"], diffusion, noisy, sigma)
    _check(f"{case} denoise1 (port cond)", out, ref["denoise1.out"], TOL["denoise"])


@pytest.mark.parametrize("case", CASES)
def test_replayed_rollout(models, case: str) -> None:
    ref = _case(case)
    diffusion, ctx = _context(models, ref)
    draws = SamplerDraws(
        jnp.asarray(ref["rollout.init_noise"]),
        jnp.asarray(ref["rollout.eps"]).swapaxes(0, 1),
        jnp.asarray(ref["rollout.rot"]).swapaxes(0, 1),
        jnp.asarray(ref["rollout.trans"]).squeeze(-2).swapaxes(0, 1),
    )
    steps = int(ref["rollout.steps"])
    num_samples = draws.init_noise.shape[0]

    @eqx.filter_jit
    def run(diffusion, ctx, draws):
        return sample(
            diffusion,
            ctx,
            DiffusionConfig(),
            num_samples=num_samples,
            num_steps=steps,
            key=jax.random.key(0),
            draws=draws,
        )

    coords = run(diffusion, ctx, draws)
    _check(f"{case} rollout", coords, ref["rollout.coords"], TOL["rollout"])
