import jax
import jax.numpy as jnp
import numpy as np

from mufold.models.esmfold2.model.pair import FoldingTrunk
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.tests._helpers import randomize_tree

C = 32


def test_remat_trunk_has_the_values_and_gradients_of_the_plain_trunk():
    trunk = randomize_tree(FoldingTrunk(3, C, key=jax.random.key(0)), jax.random.key(1))
    pair = jax.random.normal(jax.random.key(2), (8, 8, C))
    mask = jnp.ones((8, 8), jnp.float32).at[6:, :].set(0.0).at[:, 6:].set(0.0)

    def value_and_grad(remat):
        return jax.value_and_grad(lambda p: jnp.sum(trunk(p, mask, kernel="xla", remat=remat) ** 2))(pair)

    (value, grad), (remat_value, remat_grad) = value_and_grad(False), value_and_grad(True)
    np.testing.assert_allclose(float(remat_value), float(value), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(remat_grad), np.asarray(grad), atol=1e-5, rtol=1e-5)
    assert jnp.abs(grad).max() > 0
