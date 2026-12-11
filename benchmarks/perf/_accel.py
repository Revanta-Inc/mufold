"""Accelerator detection, synchronization, peak-memory tracking, and hardware profiles."""

from __future__ import annotations

import contextlib
import gc
import importlib
import platform
import subprocess
import sys
from typing import Any, Literal

type HardwareProfile = Literal["apple", "gpu"]
type ProfileOption = Literal["auto", "apple", "gpu"]


def active_hpf_backend() -> str:
    """Return the active ``highpairformer.jax`` backend name, or ``'none'``."""
    try:
        from highpairformer import jax as hpf_jax

        return str(hpf_jax.active_backend() or "none")
    except Exception:
        return "none"


def is_apple_silicon() -> bool:
    """True when running on Apple Silicon macOS (or with ``highpairformer[mlx]`` active)."""
    if active_hpf_backend() == "mlx":
        return True
    return sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def resolve_profile(profile: ProfileOption = "auto") -> HardwareProfile:
    """Resolve ``auto|apple|gpu`` to a concrete hardware profile."""
    key = profile.strip().lower()
    if key == "apple":
        return "apple"
    if key == "gpu":
        return "gpu"
    if key == "auto":
        return "apple" if is_apple_silicon() else "gpu"
    raise ValueError(f"unknown hardware profile {profile!r}; expected auto, apple, or gpu")


def mlx_module() -> Any | None:
    """Return ``mlx.core`` when ``highpairformer[mlx]`` is active, else ``None``."""
    if active_hpf_backend() != "mlx":
        return None
    try:
        return importlib.import_module("mlx.core")
    except ImportError:
        return None


def cuda_rt_module() -> Any | None:
    """Return ``highpairformer.jax._cuda_array`` when ``cuda_rt`` is active, else ``None``."""
    if active_hpf_backend() != "cuda_rt":
        return None
    try:
        return importlib.import_module("highpairformer.jax._cuda_array")
    except ImportError:
        return None


def _collect_mlx_leaves(value: Any, mx: Any) -> list[Any]:
    if value is None:
        return []
    import jax

    arr_type = getattr(mx, "array", None)
    if arr_type is None:
        return []
    if isinstance(value, arr_type):
        return [value]
    return [leaf for leaf in jax.tree_util.tree_leaves(value) if isinstance(leaf, arr_type)]


def sync_device(value: Any = None) -> None:
    """Synchronize the active accelerator backend, evaluating any lazy MLX arrays first."""
    mx = mlx_module()
    if mx is not None:
        mlx_leaves = _collect_mlx_leaves(value, mx)
        if mlx_leaves:
            mx.eval(*mlx_leaves)
        mx.synchronize()
        return

    cuda_mod = cuda_rt_module()
    if cuda_mod is not None and hasattr(cuda_mod, "synchronize"):
        cuda_mod.synchronize()
        return

    import jax
    import jax.numpy as jnp

    if value is not None:
        jax.block_until_ready(value)
    else:
        jax.block_until_ready(jnp.zeros((), dtype=jnp.int32))


def reset_peak_memory() -> None:
    """Reset the active backend's peak-memory watermark where supported."""
    mx = mlx_module()
    if mx is not None and hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
        return
    cuda_mod = cuda_rt_module()
    if cuda_mod is not None and hasattr(cuda_mod, "reset_peak_memory"):
        cuda_mod.reset_peak_memory()


def peak_memory_mb() -> float | None:
    """Return peak accelerator memory usage in MiB, or ``None`` when unavailable (e.g. CPU)."""
    mx = mlx_module()
    if mx is not None and hasattr(mx, "get_peak_memory"):
        return round(float(mx.get_peak_memory()) / (1024**2), 1)

    cuda_mod = cuda_rt_module()
    cuda_peak = 0
    if cuda_mod is not None:
        for attr in ("get_peak_memory", "peak_bytes", "pool_peak_bytes"):
            fn = getattr(cuda_mod, attr, None)
            if callable(fn):
                with contextlib.suppress(Exception):
                    cuda_peak = max(cuda_peak, int(fn()))

    jax_peak = 0
    try:
        import jax

        devices = jax.local_devices()
        if devices:
            stats = devices[0].memory_stats() or {}
            jax_peak = int(stats.get("peak_bytes_in_use", 0) or 0)
    except Exception:
        pass

    peak_bytes = max(cuda_peak, jax_peak)
    if peak_bytes <= 0:
        return None
    return round(float(peak_bytes) / (1024**2), 1)


def clear_device_cache() -> None:
    """Release Python garbage and trim MLX / CUDA memory caches between runs."""
    gc.collect()
    mx = mlx_module()
    if mx is not None and hasattr(mx, "clear_cache"):
        mx.clear_cache()
        return
    cuda_mod = cuda_rt_module()
    if cuda_mod is not None and hasattr(cuda_mod, "pool_trim"):
        cuda_mod.pool_trim()


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _apple_device_label(mx: Any, hpf_jax: Any) -> str:
    info: dict[str, Any] = {}
    for getter in (
        lambda: mx.device_info() if hasattr(mx, "device_info") else None,
        lambda: mx.metal.device_info() if hasattr(mx, "metal") and hasattr(mx.metal, "device_info") else None,
    ):
        try:
            res = getter()
            if isinstance(res, dict) and res:
                info = res
                break
        except Exception:
            pass
    name = str(info.get("device_name") or "Apple Silicon")
    mem_bytes = info.get("memory_size")
    parts: list[str] = []
    if isinstance(mem_bytes, (int, float)) and mem_bytes > 0:
        parts.append(f"{round(mem_bytes / (1024**3))} GiB")
    if hasattr(hpf_jax, "gpu_capabilities"):
        try:
            caps = hpf_jax.gpu_capabilities()
            gen = getattr(caps, "generation", None)
            if gen:
                parts.append(f"gen{gen}")
        except Exception:
            pass
    return f"{name} ({', '.join(parts)})" if parts else name


def runtime_info(*, profile: ProfileOption = "auto") -> dict[str, str]:
    """Collect device description, JAX backend, highpairformer backend, resolved profile, and git SHA."""
    import jax
    from highpairformer import jax as hpf_jax

    devices = jax.local_devices()
    device_kind = devices[0].device_kind if devices else "unknown"
    hpf_backend = str(hpf_jax.active_backend() or "none")
    resolved_profile = resolve_profile(profile)

    mx = mlx_module()
    if hpf_backend == "mlx" and mx is not None:
        device_kind = _apple_device_label(mx, hpf_jax)
    elif hpf_backend == "cuda_rt" and hasattr(hpf_jax, "gpu_capabilities"):
        try:
            caps = hpf_jax.gpu_capabilities()
            if caps is not None and getattr(caps, "sm_arch", None):
                vram_gb = round(caps.vram_bytes / (1024**3))
                device_kind = f"CUDA sm_{caps.sm_arch} ({caps.sm_count} SMs, {vram_gb} GiB)"
        except Exception:
            pass

    return {
        "device": str(device_kind),
        "backend": str(jax.default_backend()),
        "hpf_backend": hpf_backend,
        "profile": resolved_profile,
        "git_sha": _git_sha(),
    }
