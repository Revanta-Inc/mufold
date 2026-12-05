from functools import partial
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold.cif import write_cif
from mufold.convert import load_weights_async
from mufold.design.conditions import Condition
from mufold.models.genie3.conditional import Representation, features_from_condition
from mufold.models.genie3.config import Genie3Config, SamplerConfig, genie3_v1
from mufold.models.genie3.diffusion import sample
from mufold.models.genie3.features import features_from_length, pad_features
from mufold.models.genie3.model.denoiser import V1Denoiser
from mufold.models.genie3.output import ca_atom_array
from mufold.nn.precision import Precision, with_precision
from mufold.weights import checkpoint_path, resolve_model

__all__ = ["generate", "load_denoiser", "load_denoiser_async", "load_model", "rollout_features", "to_cif"]


def load_denoiser(
    weights: str | Path | None = None, cfg: Genie3Config | None = None, *, cache: CacheLike = None
) -> V1Denoiser:
    """Build the shape-only tree and fill it from the converted checkpoint."""
    return load_denoiser_async(weights, cfg, cache=cache).result()


def load_denoiser_async(
    weights: str | Path | None = None, cfg: Genie3Config | None = None, *, cache: CacheLike = None
) -> Pending[V1Denoiser]:
    """Start loading the denoiser; compile against ``pending.shape`` while its weights arrive."""
    shape = eqx.filter_eval_shape(V1Denoiser, cfg or genie3_v1(), key=jax.random.key(0))
    return load_weights_async(shape, checkpoint_path(weights, "genie3", "genie3_v1.safetensors"), cache=cache)


load_model = load_denoiser_async


@partial(
    with_precision,
    jit=True,
    compiler_options={
        "xla_gpu_enable_triton_gemm": False,
        "xla_disable_hlo_passes": "cublas-pad-for-gemms,dot-merger",
    },
)
def _rollout(model: V1Denoiser, feats: dict, cfg: SamplerConfig, key: PRNGKeyArray) -> Float[Array, "n 3"]:
    return sample(lambda xl, t: model(feats, xl, t), feats["gt_atom_mask"], cfg, key=key)


def generate(
    model: V1Denoiser | Pending[V1Denoiser],
    target: int | Condition,
    *,
    key: PRNGKeyArray,
    cfg: SamplerConfig | None = None,
    representation: Representation = "calpha",
    pad_to: int | None = None,
    precision: Precision | None = None,
) -> np.ndarray:
    feats, n_token = rollout_features(target, key=key, representation=representation, pad_to=pad_to)
    # Slice on the host so varying output lengths do not introduce JAX shapes.
    return np.asarray(_rollout(resolve_model(model), feats, cfg or SamplerConfig(), key, precision=precision))[:n_token]


def rollout_features(
    target: int | Condition,
    *,
    key: PRNGKeyArray,
    representation: Representation = "calpha",
    pad_to: int | None = None,
) -> tuple[dict[str, Array], int]:
    if isinstance(target, int):
        numpy_features = features_from_length(target)
    else:
        seed = int(jax.random.randint(key, (), 0, 2**31 - 1))
        numpy_features = features_from_condition(target, representation=representation, rng=np.random.default_rng(seed))
    n_token = len(numpy_features["token_mask"])
    if pad_to is not None:
        numpy_features = pad_features(numpy_features, pad_to)
    return {k: jnp.asarray(v) for k, v in numpy_features.items()}, n_token


def to_cif(coords: np.ndarray, path: str | Path) -> None:
    """Write a C-alpha-only mmCIF, one GLY residue per coordinate."""
    write_cif(ca_atom_array([np.asarray(coords)]), path)
