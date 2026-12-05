from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.rfd4.config import SamplerConfig
from mufold.models.rfd4.diffusion import noise_schedule, schedule, simulation_step


@pytest.mark.parity
def test_schedules_and_sde_intervals_match_reference(on_cpu):
    path = Path(__file__).parent / "fixtures/sampler.npz"
    if not path.exists():
        pytest.skip("capture with scripts/rfd4/capture_sampler.py")
    cfg = SamplerConfig()
    with np.load(path) as f:
        for name, modality in (("bb_ca", cfg.bb_ca), ("local_latents", cfg.local_latents)):
            times = schedule(modality, cfg)
            np.testing.assert_allclose(times, f[f"schedule.{name}"], atol=2e-7, rtol=2e-6)
            np.testing.assert_allclose(
                noise_schedule(jnp.asarray(times[:-1]), modality), f[f"gt.{name}"], atol=2e-5, rtol=3e-5
            )
        for mode in ("vf", "sc", "vf_tsr"):
            for center in (False, True):
                for t in (0.001, 0.21, 0.96):
                    modality = replace(cfg.bb_ca, sampling_mode=mode, center_every_step=center)
                    out = simulation_step(
                        jnp.asarray(f["x"]),
                        jnp.asarray(f["v"]),
                        jnp.asarray(t),
                        jnp.asarray(0.02),
                        jnp.asarray(0.3),
                        jnp.asarray(f["mask"]),
                        jnp.asarray(f["noise"]),
                        modality,
                    )
                    np.testing.assert_allclose(out, f[f"step.{mode}_{int(center)}_{t}"], atol=2e-5, rtol=2e-5)
        for mode in ("uniform", "power", "log"):
            modality = replace(cfg.bb_ca, schedule=mode, sampling_mode="vf")
            plain = replace(cfg, num_steps=7, tail_steps=0, recycling_steps=0)
            np.testing.assert_allclose(schedule(modality, plain), f[f"plain_schedule.{mode}"], atol=2e-7, rtol=2e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_steps": 0},
        {"num_steps": 10},
        {"recycling_steps": -1},
        {"num_steps": 30, "tail_steps": 0},
        {"tail_step_multiplier": 0},
    ],
)
def test_invalid_sampler_settings_fail_before_tracing(kwargs):
    with pytest.raises(ValueError, match=r"num_steps|recycling_steps|tail_step_multiplier|recycle_schedule"):
        SamplerConfig(**kwargs)
