import functools
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold import Assembly, Protein
from mufold.models.esmc.config import EsmcConfig
from mufold.models.esmc.loading import load_model as load_esmc
from mufold.models.esmc.model import EsmcModel
from mufold.models.esmfold2.catalog import CATALOG
from mufold.models.esmfold2.config import ModelConfig
from mufold.models.esmfold2.data import features_for_job
from mufold.models.esmfold2.design_features import ESMFold2DesignFeatures, build_atom_templates
from mufold.models.esmfold2.inference import Model, load_model
from mufold.models.esmfold2.model.experimental import ESMFold2Experimental
from mufold.models.esmfold2.model.release import ESMFold2
from mufold.models.esmfold2.tests._tiny import LM_LAYERS, LM_WIDTH, tiny_config
from mufold.tests._fixtures import FixtureSet
from mufold.tests._fixtures import Runner as Runner
from mufold.tests._fixtures import compare as compare
from mufold.tests._fixtures import expected as expected
from mufold.tests._fixtures import inputs as inputs
from mufold.tests._fixtures import load as load
from mufold.tests._fixtures import weights as weights

ROOT = Path(__file__).resolve().parents[5]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
CCD_STORE = FIXTURES / "pipeline" / "store" / "ccd.npz"

CAPTURE = {
    "atom": "capture_atom.py",
    "conditioning": "capture_diffusion.py",
    "embedders": "capture_heads.py",
    "heads": "capture_heads.py",
    "lm": "capture_lm.py",
    "model": "capture_model.py",
    "msa": "capture_msa.py",
    "msa_features": "capture_msa_features.py",
    "pair": "capture_pair.py",
    "real": "capture_real.py (requires the converted checkpoints and the original ESM-C 6B encoder)",
    "pipeline": "capture_pipeline.py",
    "sampler": "capture_diffusion.py",
}


_fixtures = FixtureSet(FIXTURES, lambda area: f"scripts/esmfold2/{CAPTURE[area]} in .venv-esmfold2-reference")
missing = _fixtures.missing
available = _fixtures.available
needs = _fixtures.needs
names = _fixtures.names
load_fixture = _fixtures.load_fixture


needs_ccd_store = pytest.mark.skipif(
    not CCD_STORE.exists(), reason="no CCD store: run scripts/esmfold2/capture_pipeline.py in .venv-esmfold2-reference"
)


@functools.cache
def tiny_model(kind: str = "experimental", *, esmc: bool = False, **changes: Any) -> Model:
    config = ModelConfig.from_json(tiny_config(kind)).evolve(**changes)
    backbone = None
    if esmc:
        backbone = EsmcModel(
            EsmcConfig(hidden_size=LM_WIDTH, num_attention_heads=4, num_hidden_layers=LM_LAYERS), key=jax.random.key(1)
        )
    cls = ESMFold2 if kind == "release" else ESMFold2Experimental
    return cls(config, key=jax.random.key(0), esmc=backbone)


def random_lm_states(n_token: int) -> jax.Array:
    return jax.random.normal(jax.random.key(5), (n_token, LM_LAYERS + 1, LM_WIDTH))


def converted(root: str, filename: str) -> str:
    path = f"{root.rstrip('/')}/esmfold2/{filename}"
    if exists(path):
        return path
    if filename.endswith(".safetensors.index.json") and exists(single := path.removesuffix(".index.json")):
        return single
    pytest.skip(f"no converted file at {path}")


def released_model(root: str, name: str = "esmfold2_experimental") -> Model:
    entry = CATALOG[name]
    checkpoint = converted(root, entry.file)
    esmc = f"{root.rstrip('/')}/esmc/{entry.esmc}"
    if not exists(f"{esmc}/config.json"):
        pytest.skip(f"no ESM-C at {esmc}: scripts/esmc/convert_bf16.py writes it")
    return load_model(
        checkpoint, config=entry.config(), esmc=load_esmc(esmc, dtype=jnp.bfloat16, stacked=True)
    ).result()


def released_binder(root: str, binder_length: int, target: str) -> ESMFold2DesignFeatures:
    ccd = converted(root, "ccd.npz")
    prepared = features_for_job(
        Assembly([Protein("G" * binder_length, ids="B"), Protein(target, ids="T")], name="q"), ccd=ccd
    )
    return ESMFold2DesignFeatures(prepared, np.arange(binder_length), templates=build_atom_templates(ccd), ccd=ccd)
