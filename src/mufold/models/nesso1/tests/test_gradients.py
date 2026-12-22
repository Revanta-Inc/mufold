import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.alphabet import AMINO_ACIDS
from mufold.models.esm2 import load_esm2
from mufold.models.nesso1.data import const
from mufold.models.nesso1.inference import Model, affinity_of_sequence, res_type_probabilities
from mufold.models.nesso1.tests._fixtures import load_case, load_network, needs
from mufold.tests._helpers import one_hot_sequence, soft_probabilities

SEQUENCE = "MVTPEGNVSLVDESLLVGVTDEDRAVRSAHQFYERLIGLWAPAVMEAAHELGVFAALAEA"


def test_res_type_scatter_matches_the_hard_one_hot() -> None:
    expected = np.eye(const.num_tokens)[[const.token_ids[const.prot_letter_to_token[a]] for a in AMINO_ACIDS]]
    np.testing.assert_array_equal(res_type_probabilities(jnp.eye(20)), expected)


@pytest.mark.slow
@needs("end_to_end")
def test_sequence_affinity_and_gradient() -> None:
    feats, reference, options = load_case("small")
    try:
        esm = load_esm2()
    except FileNotFoundError as error:
        pytest.skip(str(error))

    def model(recycling_steps: int) -> Model:
        network = load_network(options | {"recycling_steps": recycling_steps})
        return Model(network, esm, network.config)

    def affinity(x: jax.Array, m: Model, **kwargs: bool) -> jax.Array:
        return affinity_of_sequence(x, m, None, feats=feats, precision="fp32", **kwargs)

    hard = affinity(jnp.asarray(one_hot_sequence(SEQUENCE)), model(options["recycling_steps"]))
    assert float(hard) == pytest.approx(reference["affinity_pred_value"].item(), abs=1e-4)

    point, once = soft_probabilities(SEQUENCE), model(1)
    gradient = np.asarray(jax.grad(affinity)(point, once))
    assert np.isfinite(gradient).all()
    assert np.any(gradient, axis=1).all()
    norm = np.linalg.norm(gradient)
    # A larger step moves residues across the pocket cutoff, where the affinity jumps.
    step = 1e-3 * gradient / norm
    numeric = (float(affinity(point + step, once)) - float(affinity(point - step, once))) / 2e-3
    assert numeric == pytest.approx(norm, rel=0.01)

    blocked = np.asarray(jax.grad(affinity)(point, once, reference_gradients=True))
    assert np.linalg.norm(blocked) < 0.5 * norm
