from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.convert import load_weights, tree_keys
from mufold.models.boltz2.model.encoders import atom_features as boltz_atom_features
from mufold.models.boltz2.model.pairformer import PairformerNoSeqModule
from mufold.models.nesso1.config import Dims, EmbedderConfig, nesso1
from mufold.models.nesso1.model.encoders import (
    ATOM_FEATURE_DIM,
    atom_encoder,
    atom_features,
    relative_position_encoder,
)
from mufold.models.nesso1.model.trunk import InputEmbedder
from mufold.models.nesso1.tests import _fixtures as fx_
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import repo_path

AREA = "trunk"
TOL = {"atol": 2e-5, "rtol": 1e-5}
KEY = jax.random.key(0)

WEIGHTS = repo_path("nesso", "nesso1.safetensors")
NUM_INPUT_EMBEDDER_TENSORS = 84

DIMS = Dims(
    atom_s=16,
    atom_z=8,
    token_s=16,
    token_z=8,
    atom_feature_dim=ATOM_FEATURE_DIM,
    atoms_per_window_queries=8,
    atoms_per_window_keys=32,
)
CFG = EmbedderConfig(atom_encoder_depth=2, atom_encoder_heads=2)
PAIRFORMER_Z, PAIRFORMER_BLOCKS, PAIRFORMER_HEAD_W, PAIRFORMER_HEADS = 16, 2, 8, 2


def run_atom_encoder(fx: dict[str, np.ndarray], inp: dict[str, Any]) -> Any:
    module = fx_.load(atom_encoder(DIMS, CFG, key=KEY), fx)
    return module(fx_.feats(fx))._asdict()


def run_input_embedder(fx: dict[str, np.ndarray], inp: dict[str, Any]) -> Any:
    return fx_.load(InputEmbedder(DIMS, CFG, key=KEY), fx)(fx_.feats(fx))


def run_pairformer_noseq(fx: dict[str, np.ndarray], inp: dict[str, Any]) -> Any:
    module = PairformerNoSeqModule(PAIRFORMER_Z, PAIRFORMER_BLOCKS, PAIRFORMER_HEAD_W, PAIRFORMER_HEADS, key=KEY)
    return fx_.load(module, fx)(inp["z"], inp["pair_mask"])


def run_rel_pos(fx: dict[str, np.ndarray], inp: dict[str, Any]) -> Any:
    return fx_.load(relative_position_encoder(DIMS.token_z, key=KEY), fx)(fx_.feats(fx))


RUNNERS: dict[str, fx_.Runner] = {
    "trunk_atom_encoder": run_atom_encoder,
    "trunk_input_embedder": run_input_embedder,
    "trunk_pairformer_noseq": run_pairformer_noseq,
    "trunk_rel_pos": run_rel_pos,
}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_parity(name: str) -> None:
    fx = fx_.load_fixture(AREA, name)
    worst = fx_.compare(RUNNERS[name](fx, fx_.inputs(fx)), fx, **TOL)
    assert worst < TOL["atol"], f"{name}: {worst:.2e}"


def _atom_feats(n: int, seed: int = 0) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    return {
        "ref_pos": jnp.asarray(rng.standard_normal((n, 3)), jnp.float32),
        "ref_element": jnp.asarray(np.eye(128, dtype=np.float32)[rng.integers(0, 128, n)]),
        "ref_atom_name_chars": jnp.asarray(np.eye(64, dtype=np.float32)[rng.integers(0, 64, (n, 4))]),
        "ref_charge": jnp.asarray(rng.standard_normal(n), jnp.float32),
        "ref_chirality": jnp.asarray(rng.integers(0, 4, n)),
        "ref_hybridization": jnp.asarray(rng.integers(0, 8, n)),
    }


def test_atom_feature_columns_are_nessos_order() -> None:
    feats = _atom_feats(5)
    row = atom_features(feats)
    assert row.shape == (5, ATOM_FEATURE_DIM) == (5, 390)
    np.testing.assert_array_equal(row[:, :3], feats["ref_pos"])
    np.testing.assert_array_equal(row[:, 3:131], feats["ref_element"])
    np.testing.assert_array_equal(row[:, 131:387], feats["ref_atom_name_chars"].reshape(5, 256))
    np.testing.assert_array_equal(row[:, 387], feats["ref_charge"])
    np.testing.assert_array_equal(row[:, 388], feats["ref_chirality"])
    np.testing.assert_array_equal(row[:, 389], feats["ref_hybridization"])
    assert boltz_atom_features(feats).shape == (5, 388)
    assert not np.allclose(row[:, :4], boltz_atom_features(feats)[:, :4])


def test_unsupported_atom_feature_flags_are_refused() -> None:
    for cfg in (
        EmbedderConfig(use_no_atom_char=True),
        EmbedderConfig(add_additional_atom_features=False),
    ):
        with pytest.raises(ValueError, match="390-column"):
            atom_encoder(DIMS, cfg, key=KEY)


def released_feats(n_atoms: int = 64, n_tokens: int = 8, seed: int = 1) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    feats = _atom_feats(n_atoms, seed=seed)
    tok = np.sort(rng.integers(0, n_tokens, n_atoms))
    a2t = np.zeros((n_atoms, n_tokens), dtype=np.float32)
    a2t[np.arange(n_atoms), tok] = 1.0
    return feats | {
        "ref_space_uid": jnp.asarray(tok),
        "atom_pad_mask": jnp.ones((n_atoms,), jnp.float32),
        "atom_to_token": jnp.asarray(a2t),
        "token_pad_mask": jnp.ones((n_tokens,), jnp.float32),
        "res_type": jnp.asarray(np.eye(33, dtype=np.float32)[rng.integers(0, 33, n_tokens)]),
    }


def released_input_embedder() -> InputEmbedder:
    if not exists(WEIGHTS):
        pytest.skip(f"no released weights: run `uv run python -m mufold.models.nesso1.weights` ({WEIGHTS})")
    cfg = nesso1()
    module = eqx.filter_eval_shape(InputEmbedder, cfg.dims, cfg.embedder, key=KEY)
    return load_weights(module, WEIGHTS, prefix="input_embedder")


def test_released_input_embedder_loads_strictly() -> None:
    module = released_input_embedder()
    keys = {k for k, _ in tree_keys(module)}
    assert len(keys) == NUM_INPUT_EMBEDDER_TENSORS
    assert module.atom_encoder.embed_atom_features.weight.shape == (128, 390)
    assert module.cyclic_conditioning_init is None
    assert module.mol_type_conditioning_init is None


def test_input_embedder_is_differentiable_in_a_relaxed_sequence() -> None:
    module = released_input_embedder()
    feats = released_feats()
    logits = jnp.asarray(np.random.default_rng(3).standard_normal(feats["res_type"].shape))

    def loss(logits: jax.Array) -> jax.Array:
        soft = jax.nn.softmax(logits, axis=-1)
        return jnp.sum(module(feats | {"res_type": soft}) ** 2)

    grad = np.asarray(jax.grad(loss)(logits))
    assert np.all(np.isfinite(grad))
    assert np.all(np.abs(grad).max(axis=-1) > 0)
