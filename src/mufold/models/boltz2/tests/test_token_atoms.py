from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.boltz2.model.encoders import atom_index, token_atom_features
from mufold.nn.atoms import mean_over_atoms, mean_over_token_atoms

REFERENCE = Path(__file__).resolve().parent / "fixtures" / "reference" / "complex.npz"


def _check(feats: dict) -> None:
    feats = feats | token_atom_features(feats)
    index = atom_index({k: jnp.asarray(v) for k, v in feats.items()})
    q = jax.random.normal(jax.random.key(0), (3, index.atom_to_token.shape[0], 16))
    want = mean_over_atoms(q, index.atom_to_token, index.atom_in_token, index.n_tokens)
    assert index.token_atoms is not None
    assert index.token_atoms_mask is not None
    got = mean_over_token_atoms(q, index.token_atoms, index.token_atoms_mask)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-6, atol=1e-6)


def test_synthetic_layout_with_padding_and_an_empty_token():
    atom_to_token = np.array([0, 0, 0, 1, 3, 3, 3, 3, 0, 0])
    pad = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], np.float32)
    one_hot = np.eye(4, dtype=np.int64)[atom_to_token] * pad[:, None].astype(np.int64)
    _check({"atom_to_token": one_hot, "atom_pad_mask": pad, "token_pad_mask": np.ones(4)})


@pytest.mark.skipif(not REFERENCE.exists(), reason="local released-weight capture absent")
def test_released_capture_layout():
    with np.load(REFERENCE) as fx:
        feats = {k[5:]: fx[k] for k in fx.files if k.startswith("feat.")}
    _check(feats)
