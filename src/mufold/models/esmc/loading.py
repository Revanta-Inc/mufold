import json
import re
from collections.abc import Callable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import tensorferry.jax as tfj
from jaxtyping import DTypeLike
from tensorferry import Index, Part, Pending, Stack, exists, index, join, resolve
from tensorferry.cache import CacheLike, resolve_cache

from mufold.convert.load import default_backend, is_parameter, stacked_keys, to_numpy


def read_config(location: str | Path, *, cache: CacheLike = None) -> dict[str, Any]:
    blob = resolve(join(location, "config.json"))
    if disk_cache := resolve_cache(cache):
        blob = disk_cache.wrap(blob)
    return json.loads(bytes(blob.fetch_exact(0, blob.size())))


def _keys(model: Any, tensors: Index, prefix: str) -> Callable[[tuple[Any, ...], Any], list[Part]]:
    native: dict[str, list[str | None]] = {}
    for name in tensors:
        if name.endswith("_extra_state"):
            continue
        target, part, count = _native_key(name)
        slots = native.setdefault(target, [None] * count)
        part = 0 if part is None else part
        if len(slots) != count or slots[part] is not None:
            raise ValueError(f"Mixed or duplicate checkpoint layouts for {target}")
        slots[part] = name
    if any(None in slots for slots in native.values()):
        raise ValueError("Incomplete split Q/K/V or gate/up checkpoint projections")
    runtime_keys = stacked_keys(model)

    def keys(path: tuple[Any, ...], shape: Any) -> list[Part]:
        runtime = runtime_keys(path, shape)
        names = runtime.keys if isinstance(runtime, Stack) else (runtime,)
        pieces = []
        for layer, name in enumerate(names):
            target = f"{prefix}.{name}" if prefix else name
            stored = native.get(target, [target])
            head = (layer,) if isinstance(runtime, Stack) else ()
            offset = 0
            for key in stored:
                assert key is not None  # Complete projection groups checked above.
                at = head
                if len(stored) > 1:
                    size = tensors[key].shape[0]
                    at += (slice(offset, offset + size),)
                    offset += size
                pieces.append(Part(key, at))
        return pieces

    return keys


def _native_key(name: str) -> tuple[str, int | None, int]:
    prefix = "esmc." if name.startswith("esmc.") else ""
    suffix = name[len(prefix) :]
    roots = {"embed_tokens.weight": "embed.weight", "norm.weight": "transformer.norm.weight"}
    if suffix in roots:
        return prefix + roots[suffix], None, 1
    for published, native in (("dense", "0"), ("layer_norm", "2"), ("decoder", "3")):
        if name.startswith(f"lm_head.{published}."):
            return name.replace(f"lm_head.{published}.", f"lm_head.{native}.", 1), None, 1
    match = re.fullmatch(r"layers\.(\d+)\.(.+)", suffix)
    if match is None:
        return name, None, 1
    index, tail = match.groups()
    root = f"{prefix}transformer.blocks.{index}."
    simple = {
        "input_layernorm.weight": "attn.layernorm_qkv.layer_norm_weight",
        "input_layernorm.bias": "attn.layernorm_qkv.layer_norm_bias",
        "self_attn.q_norm.weight": "attn.q_ln.weight",
        "self_attn.k_norm.weight": "attn.k_ln.weight",
        "self_attn.o_proj.weight": "attn.out_proj.weight",
        "post_attention_layernorm.weight": "ffn.layer_norm_weight",
        "post_attention_layernorm.bias": "ffn.layer_norm_bias",
        "mlp.down_proj.weight": "ffn.fc2_weight",
    }
    if tail in simple:
        return root + simple[tail], None, 1
    for parts, target in (
        (
            ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"),
            "attn.layernorm_qkv.weight",
        ),
        (("mlp.gate_proj.weight", "mlp.up_proj.weight"), "ffn.fc1_weight"),
    ):
        if tail in parts:
            return root + target, parts.index(tail), len(parts)
    return name, None, 1


def load_model(
    location: str | Path,
    cls: type | None = None,
    *,
    dtype: DTypeLike = jnp.bfloat16,
    stacked: bool = False,
    cache: CacheLike = None,
    **config_overrides: Any,
) -> Pending[Any]:
    from .config import EsmcConfig
    from .model import EsmcModel
    from .sae import EsmcSaeLayer, EsmcSaeParams

    cls = cls or EsmcModel
    if stacked and cls is not EsmcModel:
        raise ValueError("stacked loading is for the bare encoder (EsmcModel)")
    raw = read_config(location, cache=cache)
    raw.update(config_overrides)
    config = EsmcConfig.from_dict(raw)

    def model_tree() -> Any:
        model = cls(config, key=jax.random.key(0))
        if raw.get("sae_params"):
            model = model.add_sae_models(
                [
                    EsmcSaeLayer(EsmcSaeParams(**params), key=jax.random.key(i + 1))
                    for i, params in enumerate(raw["sae_params"])
                ]
            )
        return model.prestacked() if stacked else model

    model = eqx.filter_eval_shape(model_tree)
    source = join(location, "model.safetensors.index.json")
    if not exists(source):
        source = join(location, "model.safetensors")
    blob = resolve(source)
    if disk_cache := resolve_cache(cache):
        blob = disk_cache.wrap(blob)
    tensors = index(blob)
    # Loading the bare encoder from a masked-LM release explicitly excludes its task head, but still checks every
    # encoder key and shape strictly.
    prefix = "esmc" if cls is EsmcModel and any(name.startswith("esmc.") for name in tensors) else ""
    return tfj.load(
        model,
        blob,
        keys=_keys(model, tensors, prefix),
        prefix=f"{prefix}." if prefix else "",
        ignore=lambda name: name.endswith("_extra_state"),
        dtype=dtype,
        backend=default_backend(),
        cache=cache,
    )


def _tensors(model: Any) -> Iterator[tuple[str, np.ndarray]]:
    keys = stacked_keys(model)
    for path, leaf in jax.tree_util.tree_leaves_with_path(eqx.filter(model, is_parameter)):
        key, value = keys(path, leaf), to_numpy(leaf)
        if isinstance(key, Stack):
            yield from zip(key.keys, value, strict=True)
        else:
            yield key, value


def save_pretrained(model: Any, directory: str | Path) -> None:
    """Write the native layout, directly reloadable by this port and Biohub."""
    from safetensors.numpy import save_file

    directory = Path(directory)
    model.config.save_pretrained(directory)
    encoder = getattr(model, "esmc", model)
    if encoder._sae_models:
        raw = model.config.to_dict()
        raw["sae_params"] = [asdict(layer.params) for layer in encoder._sae_models.values()]
        (directory / "config.json").write_text(json.dumps(raw, indent=2) + "\n")
    # Written beside the destination and renamed: a reader never sees half a file.
    partial = directory / "model.safetensors.partial"
    save_file(dict(_tensors(model)), str(partial))
    partial.replace(directory / "model.safetensors")
    # A shard index takes precedence over model.safetensors (see load_model), so one left by an earlier
    # sharded save would reload its old shards. The shards themselves are left in place.
    (directory / "model.safetensors.index.json").unlink(missing_ok=True)
