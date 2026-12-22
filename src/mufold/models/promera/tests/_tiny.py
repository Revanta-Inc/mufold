import functools
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.models.promera.config import (
    Dims,
    MSAConfig,
    PairformerConfig,
    PromeraConfig,
    ScoreModelConfig,
)
from mufold.models.promera.data.ccd import ResidueTemplate
from mufold.models.promera.model import PromeraModel
from mufold.weights import repo_path

CCD = repo_path("promera", "ccd_ideal.npz")


def store_available() -> bool:
    try:
        return exists(CCD)
    except Exception:
        return False


needs_store = pytest.mark.skipif(not store_available(), reason="no weights/promera/ccd_ideal.npz")


@pytest.fixture
def small_templates(monkeypatch: pytest.MonkeyPatch) -> None:
    def template(code: str, keep_leaving: bool) -> ResidueTemplate:
        return ResidueTemplate(
            code=code,
            atom_name=np.array(["N", "CA", "C", "CB"]),
            symbol=np.array(["N", "C", "C", "C"]),
            atomic_number=np.array([7, 6, 6, 6]),
            charge=np.zeros(4, dtype=int),
            n_hydrogens=np.zeros(4, dtype=int),
            coord=np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 1, 0]], dtype=float),
            bonds=np.zeros((0, 2), dtype=int),
        )

    monkeypatch.setattr("mufold.models.promera.data.structure.residue_template", template)


def tiny_config(**overrides: Any) -> PromeraConfig:
    pf = PairformerConfig(num_blocks=1, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2)
    defaults: dict[str, Any] = {
        "dims": Dims(atom_s=16, atom_z=4, token_s=16, token_z=8),
        "input_embedder_atom_encoder_depth": 0,
        "input_embedder_atom_encoder_heads": 2,
        "msa": MSAConfig(msa_s=8, msa_blocks=1, pairwise_head_width=4, pairwise_num_heads=2),
        "pairformer": pf,
        "confidence_pairformer": pf,
        "contact_pairformer": pf,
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
    }
    return PromeraConfig(**(defaults | overrides))


@functools.cache
def _build(config: PromeraConfig, seed: int, scale: float) -> PromeraModel:
    shape = eqx.filter_eval_shape(PromeraModel, config, key=jax.random.key(0))
    rng = np.random.default_rng(seed)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0.0, scale, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x,
        shape,
    )


def tiny_model(
    seed: int = 7,
    *,
    config: PromeraConfig | None = None,
    scale: float = 0.1,
    **overrides: Any,
) -> PromeraModel:
    if config is not None and overrides:
        raise ValueError("pass either config or overrides, not both")
    return _build(config if config is not None else tiny_config(**overrides), seed, scale)
