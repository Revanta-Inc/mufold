from pathlib import Path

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
    fp32_single=True,
    mc_dropout_apply_rate=0.0,
    mc_dropout_rate=0.0,
)
