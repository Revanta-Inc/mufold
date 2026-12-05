from dataclasses import dataclass
from typing import Any

__all__ = [
    "Esm2Config",
    "esm2_t6_8m",
    "esm2_t12_35m",
    "esm2_t33_650m",
]


@dataclass(frozen=True, slots=True)
class Esm2Config:
    vocab_size: int = 33
    hidden_size: int = 1280
    num_hidden_layers: int = 33
    num_attention_heads: int = 20
    intermediate_size: int = 5120
    layer_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    position_embedding_type: str = "rotary"
    token_dropout: bool = True
    emb_layer_norm_before: bool = False
    mask_token_id: int = 32
    pad_token_id: int = 1

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.position_embedding_type != "rotary":
            # Learned/absolute positions would need EsmEmbeddings.position_embeddings
            # and the offset-by-pad_token_id indexing that goes with it. Every
            # released ESM-2 is rotary, so this port only implements rotary.
            raise ValueError(f"only rotary positions are ported, not {self.position_embedding_type}")

    @property
    def attention_head_size(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "Esm2Config":
        """A released ``config.json`` as an :class:`Esm2Config`, ignoring unused keys."""
        fields = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in values.items() if k in fields})


def esm2_t33_650m() -> Esm2Config:
    return Esm2Config()


def esm2_t12_35m() -> Esm2Config:
    return Esm2Config(hidden_size=480, num_hidden_layers=12, num_attention_heads=20, intermediate_size=1920)


def esm2_t6_8m() -> Esm2Config:
    return Esm2Config(hidden_size=320, num_hidden_layers=6, num_attention_heads=20, intermediate_size=1280)
