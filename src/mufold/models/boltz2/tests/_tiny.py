import functools
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.models.boltz2.config import (
    AffinityConfig,
    Boltz2Config,
    ConfidenceConfig,
    Dims,
    EmbedderConfig,
    MSAConfig,
    PairformerConfig,
    ScoreModelConfig,
    TemplateConfig,
)
from mufold.models.boltz2.data.mols import default_store_path
from mufold.models.boltz2.model.boltz2 import Boltz2


def store_available() -> bool:
    try:
        return exists(default_store_path())
    except Exception:
        return False


needs_store = pytest.mark.skipif(
    not store_available(),
    reason="no converted molecule store (python -m mufold.models.boltz2.data.mols ~/.boltz/mols ...)",
)


def tiny_config(*, use_templates: bool = False, affinity: bool = False, **overrides: Any) -> Boltz2Config:
    pf = PairformerConfig(num_blocks=1, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2)
    defaults: dict[str, Any] = {
        "dims": Dims(atom_s=16, atom_z=4, token_s=16, token_z=8),
        "embedder": EmbedderConfig(atom_encoder_depth=1, atom_encoder_heads=2),
        "msa": MSAConfig(msa_s=8, msa_blocks=1, pairwise_head_width=4, pairwise_num_heads=2),
        "pairformer": pf,
        "use_templates": use_templates,
        "template": TemplateConfig(template_dim=8, template_blocks=1),
        "score_model": ScoreModelConfig(
            dim_fourier=16,
            atom_encoder_depth=1,
            atom_encoder_heads=2,
            token_transformer_depth=1,
            token_transformer_heads=2,
            atom_decoder_depth=1,
            atom_decoder_heads=2,
            conditioning_transition_layers=1,
        ),
        "predict_bfactor": not affinity,
        "confidence": ConfidenceConfig(pairformer=pf),
        "affinity": AffinityConfig(pairformer_blocks=(2, 2)) if affinity else None,
    }
    return Boltz2Config(**(defaults | overrides))


@functools.cache
def _build(config: Boltz2Config, seed: int, scale: float) -> Boltz2:
    shape = eqx.filter_eval_shape(Boltz2, config, key=jax.random.key(0))
    rng = np.random.default_rng(seed)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0.0, scale, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x,
        shape,
    )


def tiny_model(
    seed: int = 0,
    *,
    config: Boltz2Config | None = None,
    use_templates: bool = False,
    affinity: bool = False,
    scale: float = 0.1,
    **overrides: Any,
) -> Boltz2:
    if config is not None and (use_templates or affinity or overrides):
        raise ValueError("pass either config or keyword overrides, not both")
    cfg = config if config is not None else tiny_config(use_templates=use_templates, affinity=affinity, **overrides)
    return _build(cfg, seed, scale)
