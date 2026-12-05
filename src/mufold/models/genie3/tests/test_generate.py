from typing import Any, cast

import jax
import numpy as np
import pytest
from biotite.structure import AtomArray

from mufold.design.conditions import BinderDesign, Range, Span
from mufold.models.genie3.config import SamplerConfig
from mufold.models.genie3.generate import generate
from mufold.models.genie3.model.denoiser import V1Denoiser


def _binder_condition(length=None):
    target = AtomArray(6)
    target.chain_id[:] = "T"
    target.res_id[:] = np.repeat([1, 2, 3], 2)
    target.res_name[:] = "ALA"
    target.atom_name[:] = ["CA", "CB"] * 3
    target.element[:] = "C"
    target.coord = np.array(
        [[0, 0, 0], [0, 1, 1], [3.8, 0, 0], [3.8, 1, 1], [7.2, 1, 0], [7.2, 2, 1]],
        dtype=np.float32,
    )
    return BinderDesign(target, length or Range(6, 8), interface=(Span("T", 1, 3),))


@pytest.mark.parametrize("conditional", [False, True])
@pytest.mark.parametrize("padded", [False, True])
def test_generation_reuses_padded_rollout_and_returns_real_tokens(conditional, padded):
    shapes = []

    def denoise(features, xl, t):
        shapes.append(xl.shape)  # The Python counter increments only on scan tracing.
        return (0.25 * xl + features["gt_atom_positions"]) * features["token_mask"][:, None]

    target_tokens = 6 if conditional else 0
    pad_to = 8 + target_tokens if padded else None
    for length in (6, 7, 8):
        target = _binder_condition(Range(length, length)) if conditional else length
        coords = generate(
            cast(V1Denoiser, denoise),
            target,
            key=jax.random.key(length),
            cfg=SamplerConfig(n_sample_step=2),
            representation="atom14" if conditional else "calpha",
            pad_to=pad_to,
        )
        assert isinstance(coords, np.ndarray)
        assert coords.shape == (length + target_tokens, 3)
        assert np.isfinite(coords).all()

    expected = [(pad_to, 3)] if padded else [(n + target_tokens, 3) for n in (6, 7, 8)]
    assert shapes == expected


@pytest.mark.parametrize("conditional", [False, True])
def test_exact_fit_padding_preserves_unpadded_generation(conditional):
    def denoise(features, xl, t):
        return 0.25 * xl * features["token_mask"][:, None]

    target = _binder_condition(Range(6, 6)) if conditional else 6
    kwargs: dict[str, Any] = {
        "key": jax.random.key(0),
        "cfg": SamplerConfig(n_sample_step=2),
        "representation": "atom14" if conditional else "calpha",
    }
    baseline = generate(cast(V1Denoiser, denoise), target, **kwargs)
    padded = generate(cast(V1Denoiser, denoise), target, pad_to=len(baseline), **kwargs)
    np.testing.assert_array_equal(padded, baseline)


@pytest.mark.parametrize("conditional", [False, True])
def test_undersized_padding_is_rejected_before_rollout(conditional):
    def denoise(features, xl, t):
        pytest.fail("the denoiser must not run for an undersized pad_to")

    target = _binder_condition(Range(6, 6)) if conditional else 6
    n_token = 12 if conditional else 6
    with pytest.raises(ValueError, match=f"cannot pad {n_token} tokens down to {n_token - 1}"):
        generate(
            cast(V1Denoiser, denoise),  # ty: ignore[invalid-argument-type]
            target,
            key=jax.random.key(0),
            representation="atom14" if conditional else "calpha",
            pad_to=n_token - 1,
        )
