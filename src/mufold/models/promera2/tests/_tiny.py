import functools
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.models.esmc.config import EsmcConfig
from mufold.models.esmc.model import EsmcModel
from mufold.models.promera.tests._tiny import needs_store, small_templates, store_available
from mufold.models.promera2.config import (
    ConfidenceConfig,
    Dims,
    ESMCConfig,
    MSAConfig,
    PairformerConfig,
    Promera2Config,
    RoPEConfig,
    ScoreModelConfig,
)
from mufold.models.promera2.model import Promera2Model

__all__ = [
    "needs_store",
    "random_lm_states",
    "small_templates",
    "store_available",
    "tiny_config",
    "tiny_esmc",
    "tiny_model",
]


def tiny_config(**overrides: Any) -> Promera2Config:
    defaults: dict[str, Any] = {
        "dims": Dims(atom_s=24, atom_z=4, token_s=16, token_z=8),
        "esmc": ESMCConfig(model_name="tiny", lm_dim=16, num_layers=2),
        "msa": MSAConfig(msa_s=8, msa_blocks=1),
        "pairformer": PairformerConfig(num_blocks=1),
        "confidence": ConfidenceConfig(num_dist_bins=64, max_dist=22.0, num_blocks=1),
        "score_model": ScoreModelConfig(
            dim_fourier=16,
            atom_encoder_depth=1,
            atom_encoder_heads=2,  # head_dim = 12, half_dim = 6 -> 3 * 2 pairs
            atom_rope=RoPEConfig(
                spatial_pairs_per_axis=2,
                spatial_base_frequency=100.0,
                spatial_frequency_scale=100.53096491487338,
            ),
            token_transformer_depth=1,
            token_transformer_heads=2,  # 2*token_s=32, head_dim=16, half_dim=8 -> 3 * 2 pairs
            token_rope=RoPEConfig(
                spatial_pairs_per_axis=2,
                spatial_base_frequency=625.0,
                spatial_frequency_scale=25.132741228718345,
            ),
            atom_decoder_depth=1,
            atom_decoder_heads=2,
            conditioning_transition_layers=1,
        ),
    }
    return Promera2Config(**(defaults | overrides))


@functools.cache
def tiny_esmc(seed: int = 5, *, lm_dim: int = 16, num_layers: int = 2, scale: float = 0.1) -> EsmcModel:
    cfg = EsmcConfig(hidden_size=lm_dim, num_attention_heads=2, num_hidden_layers=num_layers)
    shape = eqx.filter_eval_shape(EsmcModel, cfg, key=jax.random.key(0))
    rng = np.random.default_rng(seed)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0.0, scale, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x,
        shape,
    )


@functools.cache
def _build(config: Promera2Config, seed: int, scale: float, with_esmc: bool) -> Promera2Model:
    shape = eqx.filter_eval_shape(Promera2Model, config, key=jax.random.key(0))
    rng = np.random.default_rng(seed)
    model = jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0.0, scale, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x,
        shape,
    )
    if with_esmc:
        esmc = tiny_esmc(seed=seed + 100, lm_dim=config.esmc.lm_dim, num_layers=config.esmc.num_layers, scale=scale)
        model = eqx.tree_at(lambda m: m.esmc, model, esmc, is_leaf=lambda x: x is None)
    return model


def tiny_model(
    seed: int = 7,
    *,
    config: Promera2Config | None = None,
    esmc: bool = False,
    scale: float = 0.1,
    **overrides: Any,
) -> Promera2Model:
    if config is not None and overrides:
        raise ValueError("pass either config or overrides, not both")
    return _build(config if config is not None else tiny_config(**overrides), seed, scale, esmc)


def random_lm_states(n_tokens: int, *, cfg: Promera2Config | None = None, seed: int = 3) -> np.ndarray:
    c = cfg or tiny_config()
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.1, (n_tokens, c.esmc.num_layers + 1, c.esmc.lm_dim)).astype(np.float32)
