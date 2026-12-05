import equinox as eqx
import jax
import numpy as np
import pytest

from mufold.convert import load_weights_async
from mufold.models.esmfold2.catalog import CATALOG
from mufold.models.esmfold2.inference import prepare
from mufold.models.esmfold2.model.experimental import ESMFold2Experimental
from mufold.models.esmfold2.model.heads import distogram_boundaries
from mufold.models.esmfold2.model.release import ESMFold2
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.models.esmfold2.tests._forward import compare_forward, forward
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "real"
NAMES = [
    "esmfold2_experimental",
    "esmfold2_0_fast",
    "esmfold2_0",
    "esmfold2_fast",
    "esmfold2",
    "esmfold2_experimental_fast",
]
REL = 5e-4
COORD_MAX_A, COORD_RMS_A = 0.25, 0.08

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_every_key_of_the_converted_checkpoint_loads(name, weights_root):
    path = fx_.converted(weights_root, CATALOG[name].file)
    config = CATALOG[name].config()
    cls = ESMFold2 if config.type == "release" else ESMFold2Experimental
    shape = eqx.filter_eval_shape(lambda: cls(config, key=jax.random.key(0)))
    model = load_weights_async(shape, path, prepare=prepare).result()
    leaves = [leaf for leaf in jax.tree.leaves(model) if eqx.is_array(leaf)]
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in leaves[:50])


@pytest.mark.parametrize("name", NAMES)
def test_matches_torch_reference_with_real_weights(name, weights_root, on_cpu):
    entry = CATALOG[name]
    path = fx_.converted(weights_root, entry.file)
    fx = fx_.load_fixture(AREA, entry.file.removesuffix(".safetensors.index.json"))
    config = entry.config()
    if config.type == "release":
        config = config.evolve(disable_msa_features=False)
    cls = ESMFold2 if config.type == "release" else ESMFold2Experimental
    shape = eqx.filter_eval_shape(lambda: cls(config, key=jax.random.key(0)))
    out = forward(
        load_weights_async(shape, path, prepare=prepare).result(),
        fx,
        n_loops=int(fx["in.n_loops"]),
        n_steps=int(fx["in.n_steps"]),
        lm_dropout=float(fx["in.lm_dropout"]) if "in.lm_dropout" in fx else None,
    )
    compare_forward(name, out, fx, rel=REL, coordinates=(COORD_MAX_A, COORD_RMS_A))


@pytest.mark.parametrize("name", ["esmfold2", "esmfold2_experimental"])
def test_distogram_grid_fits_the_references_own_structure(name):
    fx = fx_.load_fixture(AREA, name)
    kind = "release" if name == "esmfold2" else "experimental"
    logits = fx["out.distogram_logits"][0]
    logp = logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)
    n, n_bins = logp.shape[0], logp.shape[-1]
    rep = fx["out.sample_atom_coords"][0][fx["in.feat.distogram_atom_idx"]]
    distance = np.linalg.norm(rep[:, None] - rep[None], axis=-1)
    off = ~np.eye(n, dtype=bool)

    def score(boundaries: np.ndarray) -> float:
        bins = np.searchsorted(boundaries, distance)
        return float(np.take_along_axis(logp, bins[..., None], axis=-1)[..., 0][off].mean())

    own = score(distogram_boundaries(kind, n_bins))
    lo, hi = {"release": (2.3125, 21.6875), "experimental": (2.0, 52.0)}[kind]
    others = {
        "wide": np.linspace(lo - 0.3, hi + 0.3, n_bins - 1),
        "narrow": np.linspace(lo + 0.3, hi - 0.3, n_bins - 1),
        "shifted down": np.linspace(lo - 0.3, hi - 0.3, n_bins - 1),
        "shifted up": np.linspace(lo + 0.3, hi + 0.3, n_bins - 1),
    }
    if kind == "release":
        others["endpoints 2-22 A"] = np.linspace(2.0, 22.0, n_bins - 1)
    scores = {label: score(boundaries) for label, boundaries in others.items()}
    assert own > max(scores.values()), (own, scores)
