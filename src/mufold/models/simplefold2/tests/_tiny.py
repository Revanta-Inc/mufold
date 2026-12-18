import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.models.simplefold2.confidence.head import SimpleFold2Confidence
from mufold.models.simplefold2.config import (
    ConfidenceHeadConfig,
    E1Config,
    FourierConfig,
    ModelConfig,
    RoPEConfig,
    TrunkConfig,
)
from mufold.models.simplefold2.model.e1 import E1Model
from mufold.models.simplefold2.model.flow_transformer import BioMoleculeFlowTransformer


def spread_tree(tree, seed: int = 0, std: float = 0.1):
    rng = np.random.default_rng(seed)

    def _fill(path, leaf):
        if not eqx.is_inexact_array(leaf):
            return leaf
        if path and getattr(path[-1], "name", None) in {"bases", "freqs"}:
            return leaf
        if leaf.ndim == 1 and jnp.allclose(leaf, 1.0):
            return jnp.asarray(1.0 + rng.normal(0.0, std, leaf.shape), dtype=leaf.dtype)
        return jnp.asarray(rng.normal(0.0, std, leaf.shape), dtype=leaf.dtype)

    return jax.tree_util.tree_map_with_path(_fill, tree)


def tiny_model_config(*, multiple_of: int = 16, bond_dim: int = 256) -> ModelConfig:
    token_rope = RoPEConfig(embed_dim=32, num_heads=2, num_axes=4, base=(2000.0, 10.0, 10.0, 10.0))
    atom_rope = RoPEConfig(embed_dim=32, num_heads=2, num_axes=4, base=(2000.0, 20.0, 20.0, 20.0))
    return ModelConfig(
        name="TinySimpleFold2",
        hidden_size=32,
        num_heads=2,
        atom_hidden_size_enc=16,
        atom_hidden_size_dec=16,
        atom_num_heads=1,
        encoding_trunk=TrunkConfig(2, 32, 2, mlp_ratio=2.0, is_dit=False, rope=token_rope, multiple_of=multiple_of),
        flow_trunk=TrunkConfig(2, 32, 2, mlp_ratio=2.0, is_dit=True, rope=token_rope, multiple_of=multiple_of),
        atom_encoder=TrunkConfig(
            2,
            16,
            1,
            mlp_ratio=2.0,
            is_dit=True,
            rope=atom_rope,
            mask_n_queries=4,
            mask_n_keys=8,
            multiple_of=multiple_of,
        ),
        atom_decoder=TrunkConfig(
            2,
            16,
            1,
            mlp_ratio=2.0,
            qkv_bias=True,
            ffn_bias=True,
            is_dit=True,
            rope=atom_rope,
            mask_n_queries=4,
            mask_n_keys=8,
            multiple_of=multiple_of,
        ),
        coord_embedder=FourierConfig(in_dim=3, num_freqs=8, max_period=20.0),
        index_embedder=FourierConfig(in_dim=1, num_freqs=8, max_period=2000.0),
        time_embedder=FourierConfig(in_dim=1, num_freqs=8, max_period=10.0, embed_mlp=False, embed_dim=32),
        bond_dim=bond_dim,
        plm_dims=(12, 16),
        plm_num_layers=(3, 4),
        plm_is_fused=True,
    )


def tiny_confidence_head_config(*, multiple_of: int = 16) -> ConfidenceHeadConfig:
    return ConfidenceHeadConfig(
        hidden_size=32,
        pair_rank=16,
        depth=2,
        num_heads=2,
        mlp_ratio=2.0,
        multiple_of=multiple_of,
        rope=RoPEConfig(embed_dim=32, num_heads=2, num_axes=4, base=(2000.0, 10.0, 10.0, 10.0)),
        max_atoms_per_token=24,
    )


def tiny_e1_config() -> E1Config:
    return E1Config(
        vocab_size=34,
        hidden_size=12,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_num_sequences=16,
        max_num_positions_within_seq=64,
        max_num_positions_global=256,
        global_attention_every_n_layers=2,
    )


def tiny_model(seed: int = 0) -> BioMoleculeFlowTransformer:
    cfg = tiny_model_config()
    m = BioMoleculeFlowTransformer(cfg, key=jax.random.key(seed))
    return spread_tree(m, seed=seed + 100, std=0.1)


def tiny_confidence_model(seed: int = 1) -> SimpleFold2Confidence:
    m = SimpleFold2Confidence.build(tiny_model_config(), tiny_confidence_head_config(), key=jax.random.key(seed))
    return spread_tree(m, seed=seed + 200, std=0.1)


def tiny_e1_model(seed: int = 2) -> E1Model:
    m = E1Model(tiny_e1_config(), key=jax.random.key(seed))
    return spread_tree(m, seed=seed + 300, std=0.1)


def random_esm_layers(n_tokens: int, *, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return (
        rng.normal(0.0, 0.2, (1, n_tokens, 3, 12)).astype(np.float32),
        rng.normal(0.0, 0.2, (1, n_tokens, 4, 16)).astype(np.float32),
    )
