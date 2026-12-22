import equinox as eqx
import jax
import pytest
from tensorferry import exists

from mufold.convert import load_weights
from mufold.models.protenix2.config import protenix_v2
from mufold.models.protenix2.model.protenix import Protenix
from mufold.models.protenix2.tests._fixtures import FIXTURES
from mufold.models.protenix2.tests.test_model import check, run
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import path as weights_path

TOLERANCE = 1e-4


@pytest.fixture(scope="module")
def released() -> Protenix:
    path = weights_path("protenix2", "protenix-v2.safetensors.index.json")
    if not exists(path):
        pytest.skip(f"no converted checkpoint at {path}: run mufold.models.protenix2.convert.dump")
    shape = eqx.filter_eval_shape(Protenix, protenix_v2(), key=jax.random.key(0))
    return load_weights(shape, path)


@FIXTURES.needs("real")
@pytest.mark.parametrize("name", ["dimer_ligand", "protein_dna"])
def test_released_model_matches_the_reference(released: Protenix, name: str) -> None:
    fx = FIXTURES.load_fixture("real", name)
    n_cycle = int(fx["draw.msa_rows"].shape[0])
    check(run(released, fx, n_cycle), fx, TOLERANCE)
