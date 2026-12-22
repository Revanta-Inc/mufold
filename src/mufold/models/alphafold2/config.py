import copy
from collections.abc import Iterator, Mapping
from typing import Any, Literal

from mufold.models.alphafold2._presets import DIFFS, MONOMER, MULTIMER

__all__ = ["MODEL_NAMES", "Config", "Profile", "is_multimer", "model_config"]

type Profile = Literal["deepmind", "colabfold"]

MODEL_NAMES: tuple[str, ...] = tuple(DIFFS)


class Config(Mapping[str, Any]):
    """A read-only nested mapping whose keys are also attributes."""

    __slots__ = ("_data", "_hash")

    def __init__(self, data: Mapping[str, Any]) -> None:
        frozen = {k: Config(v) if isinstance(v, Mapping) else _freeze(v) for k, v in data.items()}
        object.__setattr__(self, "_data", frozen)
        object.__setattr__(self, "_hash", None)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(name) from None

    def __reduce__(self) -> tuple[type["Config"], tuple[dict[str, Any]]]:
        return Config, (self.to_dict(),)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("Config is read-only; use .replace()")

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __hash__(self) -> int:
        if self._hash is None:
            object.__setattr__(self, "_hash", hash(tuple(sorted(self._data.items()))))
        return self._hash

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Config) and self._data == other._data

    def __repr__(self) -> str:
        return f"Config({self.to_dict()!r})"

    def to_dict(self) -> dict[str, Any]:
        return {k: v.to_dict() if isinstance(v, Config) else _thaw(v) for k, v in self.items()}

    def replace(self, updates: Mapping[str, Any]) -> "Config":
        """A copy with dotted-key overrides applied (``{"model.num_recycle": 1}``)."""
        data = self.to_dict()
        for dotted, value in updates.items():
            *head, last = dotted.split(".")
            node = data
            for part in head:
                node = node[part]
            if last not in node:
                raise KeyError(f"no config key {dotted!r}")
            node[last] = value
        return Config(data)


def _freeze(value: Any) -> Any:
    return tuple(_freeze(v) for v in value) if isinstance(value, list | tuple) else value


def _thaw(value: Any) -> Any:
    return [_thaw(v) for v in value] if isinstance(value, tuple) else value


def is_multimer(name: str) -> bool:
    return "multimer" in name


def model_config(name: str, *, profile: Profile = "deepmind") -> Config:
    if name not in DIFFS:
        raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")
    if profile == "colabfold":
        from mufold.models.alphafold2.colabfold.config import model_config as colabfold_config

        return colabfold_config(name)
    if profile != "deepmind":
        raise ValueError(f"unknown profile {profile!r}; expected 'deepmind' or 'colabfold'")
    base = copy.deepcopy(MULTIMER if is_multimer(name) else MONOMER)
    return Config(base).replace(DIFFS[name])
