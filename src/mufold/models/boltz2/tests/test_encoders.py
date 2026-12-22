import jax
import jax.numpy as jnp
import numpy as np

from mufold.models.boltz2.model.encoders import atom_index, token_atom_features
from mufold.models.boltz2.model.transformers import AtomTransformer
from mufold.nn.atoms import mean_over_atoms, mean_over_token_atoms, single_to_keys
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.tests._helpers import randomize_tree

KEY = jax.random.key(0)
ATOM_S = 16
W, H = 8, 32


def test_atom_transformer_samples_are_independent_and_conditions_can_be_hoisted() -> None:
    depth, heads, n_atoms = 2, 2, 24
    module = AtomTransformer(W, H, dim=ATOM_S, dim_single_cond=ATOM_S, depth=depth, heads=heads, key=KEY)
    module = randomize_tree(module, KEY, 0.25)
    kq, kc, kb = jax.random.split(jax.random.key(1), 3)
    q, c = jax.random.normal(kq, (2, n_atoms, ATOM_S)), jax.random.normal(kc, (n_atoms, ATOM_S))
    biases = module.pair_biases(jax.random.normal(kb, (n_atoms // W, W, H, depth * heads)))
    mask = jnp.ones(n_atoms).at[-3:].set(0.0)
    both = module(q, c, biases, mask)
    for i in range(2):
        np.testing.assert_allclose(module(q[i : i + 1], c, biases, mask)[0], both[i], atol=2e-5, rtol=1e-5)
    np.testing.assert_allclose(module(q, None, biases, mask, module.conditions(c)), both, atol=1e-6, rtol=1e-6)


def test_single_to_keys_gather_matches_indexing_matrix() -> None:
    x = jax.random.normal(KEY, (2, 48, 5))
    k = 48 // W
    h = H // (W // 2)
    arange = np.arange(2 * k)
    index = np.clip((arange[None, :] - arange[:, None]) + h // 2, 0, h + 1).reshape(k, 2, 2 * k)[:, 0, :]
    m = jnp.asarray(np.eye(h + 2, dtype=np.float32)[index][..., 1:-1].transpose(1, 0, 2).reshape(2 * k, h * k))
    ref = jnp.einsum("bjid,jk->bkid", x.reshape(2, 2 * k, W // 2, 5), m).reshape(2, k, H, 5)
    np.testing.assert_array_equal(np.asarray(single_to_keys(x, W, H)), np.asarray(ref))


def test_atom_index_accepts_token_indices_and_averages_padded_and_empty_tokens() -> None:
    atom_to_token = np.array([0, 0, 0, 1, 3, 3, 3, 3, 0, 0], np.int32)
    pad = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], np.float32)
    feats = {
        "atom_to_token": np.eye(4, dtype=np.float32)[atom_to_token] * pad[:, None],
        "atom_pad_mask": pad,
        "token_pad_mask": np.ones(4, np.float32),
    }
    index = atom_index({k: jnp.asarray(v) for k, v in (feats | token_atom_features(feats)).items()})
    by_token = atom_index({k: jnp.asarray(v) for k, v in (feats | {"atom_to_token": atom_to_token}).items()})
    np.testing.assert_array_equal(index.atom_to_token, by_token.atom_to_token)
    np.testing.assert_array_equal(index.atom_in_token, by_token.atom_in_token)
    assert index.token_atoms is not None
    assert index.token_atoms_mask is not None
    q = jax.random.normal(KEY, (3, 10, ATOM_S))
    np.testing.assert_allclose(
        mean_over_token_atoms(q, index.token_atoms, index.token_atoms_mask),
        mean_over_atoms(q, index.atom_to_token, index.atom_in_token, index.n_tokens),
        rtol=1e-6,
        atol=1e-6,
    )
