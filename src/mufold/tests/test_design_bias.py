from dataclasses import replace

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.alphabet import AMINO_ACIDS
from mufold.design import ResidueProximityBias
from mufold.tests._design import output_for


def _output():
    coords = jnp.zeros((6, 4, 3), jnp.float32).at[2, 1, 0].set(2.0).at[0, 1, 0].set(30.0).at[3, 1, 0].set(1.0)
    mask = jnp.repeat((jnp.arange(6) < 5)[:, None], 4, axis=1)
    return replace(
        output_for(jnp.zeros((6, 6, 4)), 2),
        token_mask=jnp.arange(6) < 5,
        binder_rows=jnp.array([2, 0]),
        target_rows=jnp.array([1, 3, 4]),
        backbone_coordinates=coords,
        backbone_mask=mask,
    )


def test_proximity_bias_smooth_rigid_invariant_and_masks():
    out = _output()
    geom = ResidueProximityBias(target_row=1, beta=4.0, midpoint=2.0, width=2.0, amino_acids="DE")
    bias = eqx.filter_jit(geom)(out)
    d, e = (AMINO_ACIDS.index(a) for a in "DE")
    np.testing.assert_array_equal(bias[:, d], bias[:, e])
    np.testing.assert_allclose(bias[0, d], geom.beta / 2)
    assert 0 < bias[1, d] < bias[0, d]
    np.testing.assert_array_equal(jnp.delete(bias, jnp.array([d, e]), axis=1), 0)

    rot = jnp.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], jnp.float32)
    np.testing.assert_allclose(
        geom(replace(out, backbone_coordinates=out.backbone_coordinates @ rot + 100.0)), bias, rtol=1e-5
    )
    shifted = geom(replace(out, backbone_coordinates=out.backbone_coordinates.at[2, 1, 0].add(0.01)))
    assert 0 < float(bias[0, d] - shifted[0, d]) < 0.01

    np.testing.assert_array_equal(
        geom(eqx.tree_at(lambda o: o.backbone_mask, out, out.backbone_mask.at[2, 1].set(False)))[0], 0
    )
    np.testing.assert_array_equal(geom(eqx.tree_at(lambda o: o.token_mask, out, out.token_mask.at[1].set(False))), 0)


def test_proximity_bias_negative_beta_and_invalid_parameters():
    out = _output()
    bias = eqx.filter_jit(ResidueProximityBias(target_row=3, beta=-4.0, amino_acids="WY"))(out)
    cols = jnp.asarray([AMINO_ACIDS.index(a) for a in "WY"])
    assert jnp.all(bias[:, cols] < 0)
    np.testing.assert_array_equal(bias[:, cols[0]], bias[:, cols[1]])
    assert abs(bias[0, cols[0]]) > abs(bias[1, cols[0]])
    np.testing.assert_array_equal(jnp.delete(bias, cols, axis=1), 0)

    for bad in (
        {"width": 0},
        {"midpoint": -1},
        {"beta": np.nan},
        {"target_row": -1},
        {"target_row": True},
        {"amino_acids": ""},
        {"amino_acids": "DD"},
        {"amino_acids": "X"},
        {"amino_acids": "de"},
    ):
        with pytest.raises(ValueError, match=r"require|must be"):
            ResidueProximityBias(**({"target_row": 1, "beta": 1} | bad))
