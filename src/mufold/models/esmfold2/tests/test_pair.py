from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.esmfold2.model.pair import FoldingTrunk, PairUpdateBlock, Transition, TriangleMultiplicativeUpdate
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.nn.scan import prestack
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "pair"
TOL: dict[str, Any] = {"atol": 1e-5, "rtol": 1e-5}
KEY = jax.random.key(0)
C = 32

pytestmark = fx_.needs(AREA)


def run_transition(fx, inp):
    return fx_.load(Transition(C, 4, key=KEY), fx)(inp["x"])


def run_tri_mul_out(fx, inp):
    return fx_.load(TriangleMultiplicativeUpdate(C, outgoing=True, key=KEY), fx)(inp["z"], inp["mask"], kernel="xla")


def run_tri_mul_in(fx, inp):
    return fx_.load(TriangleMultiplicativeUpdate(C, outgoing=False, key=KEY), fx)(inp["z"], inp["mask"], kernel="xla")


def run_pair_update_block(fx, inp):
    return fx_.load(PairUpdateBlock(C, key=KEY), fx)(inp["pair"], inp["mask"], kernel="xla")


def run_folding_trunk(fx, inp):
    return fx_.load(FoldingTrunk(3, C, key=KEY), fx)(inp["pair"], inp["mask"], kernel="xla")


RUNNERS = {name.removeprefix("run_"): fn for name, fn in list(globals().items()) if name.startswith("run_")}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_matches_torch_reference(name):
    fx = fx_.load_fixture(AREA, name)
    out = RUNNERS[name](fx, fx_.inputs(fx))
    worst = fx_.compare(out, fx, **TOL)
    print(f"{name}: worst abs deviation {worst:.2e}")


def test_prestacked_trunk_matches_the_list_form():
    fx = fx_.load_fixture(AREA, "folding_trunk")
    inp = fx_.inputs(fx)
    trunk = fx_.load(FoldingTrunk(3, C, key=KEY), fx)
    stacked = prestack(trunk, lambda t: (t.blocks,))
    want = trunk(inp["pair"], inp["mask"], kernel="xla")
    got = stacked(inp["pair"], inp["mask"], kernel="xla")
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=0, rtol=0)
    assert jnp.abs(got).max() > 0


def test_remat_trunk_has_the_values_and_gradients_of_the_plain_trunk():
    fx = fx_.load_fixture(AREA, "folding_trunk")
    inp = fx_.inputs(fx)
    trunk = fx_.load(FoldingTrunk(3, C, key=KEY), fx)

    def value_and_grad(remat):
        return jax.value_and_grad(lambda pair: jnp.sum(trunk(pair, inp["mask"], kernel="xla", remat=remat) ** 2))(
            inp["pair"]
        )

    (value, grad), (remat_value, remat_grad) = value_and_grad(False), value_and_grad(True)
    np.testing.assert_allclose(float(remat_value), float(value), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(remat_grad), np.asarray(grad), atol=1e-5, rtol=1e-5)
    assert jnp.abs(grad).max() > 0
