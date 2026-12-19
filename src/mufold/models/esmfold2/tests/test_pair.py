import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.models.esmfold2.model.pair import FoldingTrunk
from mufold.nn.scan import prestack
from mufold.tests._fixtures import highest_precision as highest_precision

C = 32


def _synthetic_trunk_and_inputs():
    rng = np.random.default_rng(0)
    trunk = FoldingTrunk(3, C, key=jax.random.key(0))
    trunk = jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0.0, 0.2, x.shape), x.dtype) if eqx.is_inexact_array(x) else x,
        trunk,
    )
    pair = jnp.asarray(rng.normal(size=(8, 8, C)), jnp.float32)
    mask = jnp.ones((8, 8), jnp.float32).at[6:, :].set(0.0).at[:, 6:].set(0.0)
    return trunk, pair, mask


def test_prestacked_trunk_matches_the_list_form():
    trunk, pair, mask = _synthetic_trunk_and_inputs()
    stacked = prestack(trunk, lambda t: (t.blocks,))
    want = trunk(pair, mask, kernel="xla")
    got = stacked(pair, mask, kernel="xla")
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=0, rtol=0)
    assert jnp.abs(got).max() > 0


def test_remat_trunk_has_the_values_and_gradients_of_the_plain_trunk():
    trunk, pair, mask = _synthetic_trunk_and_inputs()

    def value_and_grad(remat):
        return jax.value_and_grad(lambda p: jnp.sum(trunk(p, mask, kernel="xla", remat=remat) ** 2))(pair)

    (value, grad), (remat_value, remat_grad) = value_and_grad(False), value_and_grad(True)
    np.testing.assert_allclose(float(remat_value), float(value), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(remat_grad), np.asarray(grad), atol=1e-5, rtol=1e-5)
    assert jnp.abs(grad).max() > 0
