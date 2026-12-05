import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


def esmc_intermediate_size(hidden_size: int) -> int:
    return int(((8 / 3 * hidden_size) + 255) // 256 * 256)


@dataclass(frozen=True)
class EsmcConfig:
    vocab_size: int = 64
    hidden_size: int = 2560
    num_attention_heads: int = 40
    num_hidden_layers: int = 80
    intermediate_size: int | None = None
    pad_token_id: int = 1
    mask_token_id: int = 32
    initializer_range: float = 0.02
    classifier_dropout: float = 0.1
    num_labels: int = 2
    problem_type: str | None = None
    output_hidden_states: bool = False
    output_attentions: bool = False
    return_dict: bool = True

    def __post_init__(self) -> None:
        if min(self.hidden_size, self.num_attention_heads, self.num_hidden_layers) <= 0:
            raise ValueError("ESMC dimensions must be positive")
        if self.hidden_size % self.num_attention_heads or self.head_dim % 2:
            raise ValueError("hidden_size must divide into heads of even dimension")
        derived = esmc_intermediate_size(self.hidden_size)
        if self.intermediate_size is not None and self.intermediate_size != derived:
            raise ValueError(f"ESMC requires intermediate_size={derived}")
        object.__setattr__(self, "intermediate_size", derived)

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EsmcConfig":
        raw = dict(raw)
        for old, new in (
            ("d_model", "hidden_size"),
            ("n_heads", "num_attention_heads"),
            ("n_layers", "num_hidden_layers"),
        ):
            if old in raw:
                raw.setdefault(new, raw.pop(old))
        for name in (
            "vocab_size",
            "hidden_size",
            "num_attention_heads",
            "num_hidden_layers",
            "pad_token_id",
            "mask_token_id",
        ):
            if name not in raw:
                raise KeyError(f"config.json is missing required ESMC field {name!r}")
        if "id2label" in raw:
            raw.setdefault("num_labels", len(raw["id2label"]))
        return cls(**{field.name: raw[field.name] for field in fields(cls) if field.name in raw})

    def to_dict(self) -> dict[str, Any]:
        return {"model_type": "esmc", **asdict(self)}

    def save_pretrained(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(json.dumps(self.to_dict(), indent=2) + "\n")
