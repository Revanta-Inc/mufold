import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import tensorferry.jax as tfj
from jaxtyping import Array, PRNGKeyArray
from tensorferry import join
from tensorferry.cache import CacheLike

from mufold.convert.load import default_backend, to_numpy, tree_keys
from mufold.nn.precision import Precision, cast, precision_jit

from .loading import read_config


@dataclass(frozen=True)
class EsmcSaeParams:
    d_model: int = 2560
    codebook_dim: int = 65536
    k: int = 64
    layer: int = 0
    use_residual_update_instead_of_states: bool = False

    def __post_init__(self) -> None:
        if self.d_model < 2 or not 0 < self.k <= self.codebook_dim or self.layer < 0:
            raise ValueError("SAE requires d_model >= 2, 0 < k <= codebook_dim, layer >= 0")


@dataclass(frozen=True)
class EsmcSaeConfig:
    d_model: int = 2560
    codebook_dim: int = 65536
    k: int = 64
    available_layers: tuple[int, ...] = (0,)
    use_residual_update_instead_of_states: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "available_layers", tuple(self.available_layers))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EsmcSaeConfig":
        return cls(
            d_model=raw["d_model"],
            codebook_dim=raw["codebook_dim"],
            k=raw["k"],
            available_layers=tuple(raw["available_layers"] if raw.get("available_layers") is not None else [0]),
            use_residual_update_instead_of_states=raw.get("use_residual_update_instead_of_states", False),
        )

    def save_pretrained(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(json.dumps({"model_type": "esmc_sae", **asdict(self)}, indent=2) + "\n")


class EsmcSaeOutput(eqx.Module):
    feature_magnitudes: Array
    reconstruction_loss: Array | None = None


class EsmcSaeLayer(eqx.Module):
    W_enc: Array
    W_dec: Array
    b_dec: Array
    idf: Array
    max: Array
    params: EsmcSaeParams = eqx.field(static=True)

    def __init__(self, params: EsmcSaeParams, *, key: PRNGKeyArray) -> None:
        self.params = params
        key1, key2 = jax.random.split(key)
        self.W_enc = jax.random.normal(key1, (params.d_model, params.codebook_dim)) / params.d_model**0.5
        self.W_dec = jax.random.normal(key2, (params.codebook_dim, params.d_model)) / params.codebook_dim**0.5
        self.b_dec = jnp.zeros(params.d_model)
        self.idf = jnp.ones(params.codebook_dim)
        self.max = jnp.ones(params.codebook_dim)

    @property
    def layer(self) -> int:
        return self.params.layer

    @staticmethod
    def _zscore_normalize_representation(x: Array) -> Array:
        centered = x - x.mean(axis=-1, keepdims=True)
        # torch.std defaults to correction=1; epsilon goes outside the sqrt.
        variance = jnp.var(centered, axis=-1, ddof=1, keepdims=True)
        # torch.std defines a zero gradient at zero variance. JAX's raw sqrt
        # backward would create 0/0 here, including at masked constant tokens.
        nonzero = variance > 0
        std = jnp.where(nonzero, jnp.sqrt(jnp.where(nonzero, variance, 1)), 0)
        return centered / (std + 1e-5)

    def encode(self, x: Array) -> tuple[Array, Array]:
        """Return top-k values and indices without allocating dense feature outputs."""
        normalized = self._zscore_normalize_representation(x)
        activations = jax.nn.relu(jnp.matmul(*cast(normalized - self.b_dec, self.W_enc)))
        return jax.lax.top_k(activations, self.params.k)

    def features(self, x: Array, *, normalize: bool = False) -> Array:
        values, indices = self.encode(x)
        flat_indices = indices.reshape(-1, self.params.k)
        flat_values = values.reshape(-1, self.params.k)
        dense = jnp.zeros((flat_values.shape[0], self.params.codebook_dim), dtype=values.dtype)
        dense = dense.at[jnp.arange(dense.shape[0])[:, None], flat_indices].set(flat_values)
        dense = dense.reshape((*x.shape[:-1], self.params.codebook_dim))
        return dense / self.max * self.idf if normalize else dense

    @precision_jit
    def __call__(self, x: Array, *, precision: Precision | None = None) -> EsmcSaeOutput:
        features = self.features(x)
        reconstructed = jnp.matmul(*cast(features, self.W_dec)).astype(jnp.float32) + self.b_dec
        loss = jnp.mean((reconstructed - self._zscore_normalize_representation(x)) ** 2, axis=-1)
        return EsmcSaeOutput(features, loss)

    def get_sae_output(self, layer_states: Array, token_mask: Array) -> EsmcSaeOutput:
        """Keep batch/sequence axes, zeroing padding instead of boolean gathering."""
        out = self(layer_states)
        assert out.reconstruction_loss is not None
        return EsmcSaeOutput(
            jnp.where(token_mask[..., None], out.feature_magnitudes, 0),
            jnp.where(token_mask, out.reconstruction_loss, 0),
        )


class EsmcSaeModel(eqx.Module):
    config: EsmcSaeConfig = eqx.field(static=True)
    layers: dict[str, EsmcSaeLayer]
    _location: str | Path | None = eqx.field(static=True)
    _dtype: Any = eqx.field(static=True)
    _cache: CacheLike = eqx.field(static=True)

    def __init__(self, config: EsmcSaeConfig) -> None:
        self.config = config
        self.layers = {}
        self._location = None
        self._dtype = jnp.float32
        self._cache = None

    def initialize_layers(self, layers: tuple[int, ...] | list[int]) -> "EsmcSaeModel":
        """Return an updated container; assign the result (Equinox is immutable)."""
        if self._location is None:
            raise ValueError("Create the container with load_sae before initialize_layers")
        loaded = dict(self.layers)
        for index in layers:
            if index not in self.config.available_layers:
                raise KeyError(f"Layer {index} not available: {self.config.available_layers}")
            if str(index) in loaded:
                continue
            params = EsmcSaeParams(
                self.config.d_model,
                self.config.codebook_dim,
                self.config.k,
                index,
                self.config.use_residual_update_instead_of_states,
            )
            shape = eqx.filter_eval_shape(EsmcSaeLayer, params, key=jax.random.key(0))
            loaded[str(index)] = tfj.load(
                shape,
                join(self._location, f"layer_{index}.safetensors"),
                dtype=self._dtype,
                backend=default_backend(),
                cache=self._cache,
            ).result()
        return eqx.tree_at(lambda m: m.layers, self, loaded)

    def release_layer(self, layer: int) -> "EsmcSaeModel":
        return eqx.tree_at(
            lambda m: m.layers,
            self,
            {key: value for key, value in self.layers.items() if key != str(layer)},
        )

    def loaded_layers(self) -> list[int]:
        return sorted(map(int, self.layers))

    def __call__(self, x: Array, layer: int | None = None) -> EsmcSaeOutput:
        if layer is None:
            if len(self.layers) != 1:
                raise ValueError(f"Select a loaded SAE layer; loaded={self.loaded_layers()}")
            layer = self.loaded_layers()[0]
        return self.layers[str(layer)](x)

    def save_pretrained(self, directory: str | Path) -> None:
        from safetensors.numpy import save_file

        directory = Path(directory)
        replace(self.config, available_layers=tuple(self.loaded_layers())).save_pretrained(directory)
        for key, layer in self.layers.items():
            save_file(
                {name: to_numpy(value) for name, value in tree_keys(layer)},
                str(directory / f"layer_{key}.safetensors"),
            )


def load_sae(location: str | Path, *, dtype: Any = jnp.float32, cache: CacheLike = None) -> EsmcSaeModel:
    model = EsmcSaeModel(EsmcSaeConfig.from_dict(read_config(location, cache=cache)))
    # Static metadata is set only while constructing this immutable module.
    object.__setattr__(model, "_location", location)
    object.__setattr__(model, "_dtype", dtype)
    object.__setattr__(model, "_cache", cache)
    if len(model.config.available_layers) == 1:
        model = model.initialize_layers(model.config.available_layers)
    return model
