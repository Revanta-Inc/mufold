from pathlib import Path

import pytest

from mufold.models.mol1.config import mol1_base
from mufold.models.protenix2.tests._tiny import store_exists
from mufold.models.protenix2.tests.test_model import TINY as PROTENIX_TINY
from mufold.tests._fixtures import FixtureSet

FIXTURES = FixtureSet(
    Path(__file__).parent / "fixtures",
    lambda area: "scripts/mol1/capture_reference.py" + (" --real" if area == "real" else ""),
)

TINY = PROTENIX_TINY.evolve(
    c_z_pairmixer=96,
    c_z_pairformer=32,
    n_blocks=4,
    n_pairmixer_blocks=2,
    n_cycle=2,
    mc_dropout_apply_rate=mol1_base().mc_dropout_apply_rate,
    mc_dropout_rate=mol1_base().mc_dropout_rate,
)

needs_store = pytest.mark.skipif(not store_exists("mol1"), reason="no Mol-1 conformer store")
