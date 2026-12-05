from dataclasses import replace
from typing import Literal

import equinox as eqx
import jax
from jaxtyping import Array

from .prepare import PreparedSystem
from .scoring import ScoreFunction

ExecutionDevice = Literal["auto", "input", "cpu", "hybrid"]


def model_key(scorer: ScoreFunction) -> tuple:
    """Retained parameter identities distinguish topology/mask changes from weight ramps."""
    leaves, structure = jax.tree_util.tree_flatten(scorer)
    return structure, tuple(id(x) for x in leaves if x is not scorer.weights)


def execution_device(coordinates: Array, policy: ExecutionDevice) -> jax.Device:
    if policy not in ("auto", "input", "cpu", "hybrid"):
        raise ValueError("execution_device must be 'auto', 'input', 'cpu', or 'hybrid'")
    device = coordinates.device
    if not isinstance(device, jax.Device):
        raise ValueError("optimization coordinates must reside on a single device")
    # Small score/gradient graphs on Metal cost more than their CPU equivalents.
    # Make the choice once per protocol, avoiding transfers at each stage.
    small = coordinates.ndim > 0 and len(coordinates) <= 256
    if policy == "cpu" or (policy in ("auto", "hybrid") and device.platform == "mps" and small):
        return jax.devices("cpu")[0]
    return device


def system_on_device(system: PreparedSystem, coordinates: Array, device: jax.Device) -> PreparedSystem:
    key = device, model_key(system.scorer)
    if key not in system._device_cache:
        if len(system._device_cache) >= 4:
            system._device_cache.clear()
        copied = PreparedSystem(
            jax.device_put(system.scorer, device),
            jax.device_put(coordinates, device),
            system.residue_types,
            system.topology,
        )
        # Keep original leaves alive so their object IDs cannot be recycled.
        system._device_cache[key] = system.scorer, copied
    _, cached = system._device_cache[key]
    weights = jax.device_put(system.scorer.weights, device)
    return replace(
        cached,
        scorer=eqx.tree_at(lambda s: s.weights, cached.scorer, weights),
        coordinates=jax.device_put(coordinates, device),
    )
