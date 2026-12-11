"""Accelerator detection, synchronization, peak-memory tracking, and hardware profiles."""

from __future__ import annotations

import contextlib
import gc
import importlib
import platform
import sys
from typing import Any, Literal

from mufold_bench._store import git_sha

type HardwareProfile = Literal["apple", "gpu"]
type ProfileOption = Literal["auto", "apple", "gpu"]

_MLX, _CUDA = ("mlx", "mlx.core"), ("cuda_rt", "highpairformer.jax._cuda_array")


def active_hpf_backend() -> str:
    try:
        from highpairformer import jax as hpf_jax

        return str(hpf_jax.active_backend() or "none")
    except Exception:
        return "none"


def resolve_profile(profile: ProfileOption = "auto") -> HardwareProfile:
    key = profile.strip().lower()
    if key == "apple":
        return "apple"
    if key == "gpu":
        return "gpu"
    if key == "auto":
        apple = active_hpf_backend() == "mlx" or (
            sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}
        )
        return "apple" if apple else "gpu"
    raise ValueError(f"unknown hardware profile {profile!r}; expected auto, apple, or gpu")


def _mod(backend: str, name: str) -> Any | None:
    if active_hpf_backend() == backend:
        with contextlib.suppress(ImportError):
            return importlib.import_module(name)
    return None


def sync_device(value: Any = None) -> None:
    if (mx := _mod(*_MLX)) is not None:
        if value is not None and (arr_t := getattr(mx, "array", None)) is not None:
            import jax

            leaves = (
                [value] if isinstance(value, arr_t) else [x for x in jax.tree.leaves(value) if isinstance(x, arr_t)]
            )
            if leaves:
                mx.eval(*leaves)
        mx.synchronize()
        return
    if (cu := _mod(*_CUDA)) is not None and hasattr(cu, "synchronize"):
        cu.synchronize()
        return
    import jax
    import jax.numpy as jnp

    jax.block_until_ready(value if value is not None else jnp.zeros((), dtype=jnp.int32))


def reset_peak_memory() -> None:
    for pair in (_MLX, _CUDA):
        if (m := _mod(*pair)) is not None and hasattr(m, "reset_peak_memory"):
            m.reset_peak_memory()
            return


def peak_memory_mb() -> float | None:
    if (mx := _mod(*_MLX)) is not None and hasattr(mx, "get_peak_memory"):
        return round(float(mx.get_peak_memory()) / (1024**2), 1)
    peak = 0
    if (cu := _mod(*_CUDA)) is not None:
        for attr in ("get_peak_memory", "peak_bytes", "pool_peak_bytes"):
            if callable(fn := getattr(cu, attr, None)):
                with contextlib.suppress(Exception):
                    peak = max(peak, int(fn()))
    with contextlib.suppress(Exception):
        import jax

        if devs := jax.local_devices():
            peak = max(peak, int((devs[0].memory_stats() or {}).get("peak_bytes_in_use", 0) or 0))
    return round(float(peak) / (1024**2), 1) if peak > 0 else None


def clear_device_cache() -> None:
    gc.collect()
    for pair, fn in ((_MLX, "clear_cache"), (_CUDA, "pool_trim")):
        if (m := _mod(*pair)) is not None and hasattr(m, fn):
            getattr(m, fn)()
            return


def runtime_info(*, profile: ProfileOption = "auto") -> dict[str, str]:
    import jax
    from highpairformer import jax as hpf_jax

    devs = jax.local_devices()
    dev, hpf = (devs[0].device_kind if devs else "unknown"), str(hpf_jax.active_backend() or "none")
    if hpf == "mlx" and (mx := _mod(*_MLX)) is not None:
        info: dict[str, Any] = {}
        for owner in (mx, getattr(mx, "metal", None)):
            if callable(fn := getattr(owner, "device_info", None)):
                with contextlib.suppress(Exception):
                    if isinstance(res := fn(), dict) and res:
                        info = res
                        break
        mem = info.get("memory_size")
        parts = [f"{round(mem / (1024**3))} GiB"] if isinstance(mem, (int, float)) and mem > 0 else []
        with contextlib.suppress(Exception):
            if gen := getattr(hpf_jax.gpu_capabilities(), "generation", None):
                parts.append(f"gen{gen}")
        name = str(info.get("device_name") or "Apple Silicon")
        dev = f"{name} ({', '.join(parts)})" if parts else name
    elif hpf == "cuda_rt" and hasattr(hpf_jax, "gpu_capabilities"):
        with contextlib.suppress(Exception):
            if (caps := hpf_jax.gpu_capabilities()) is not None and getattr(caps, "sm_arch", None):
                dev = f"CUDA sm_{caps.sm_arch} ({caps.sm_count} SMs, {round(caps.vram_bytes / (1024**3))} GiB)"
    return {
        "device": str(dev), "backend": str(jax.default_backend()), "hpf_backend": hpf,
        "profile": resolve_profile(profile), "git_sha": git_sha(),
    }
