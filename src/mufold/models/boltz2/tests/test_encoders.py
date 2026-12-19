import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.models.boltz2.model.encoders import atom_index
from mufold.models.boltz2.model.transformers import AtomTransformer
from mufold.nn.atoms import single_to_keys
from mufold.tests._fixtures import highest_precision as highest_precision

KEY = jax.random.key(0)
ATOM_S = 16
W, H = 8, 32
ENC_DEPTH, ENC_HEADS = 2, 2


def _synthetic_atom_transformer(seed: int = 0):
    rng = np.random.default_rng(seed)
    module = AtomTransformer(W, H, dim=ATOM_S, dim_single_cond=ATOM_S, depth=ENC_DEPTH, heads=ENC_HEADS, key=KEY)
    module = jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0.0, 0.25, x.shape), x.dtype) if eqx.is_inexact_array(x) else x,
        module,
    )
    n_atoms = 24
    k = n_atoms // W
    q = jnp.asarray(rng.normal(size=(2, n_atoms, ATOM_S)), jnp.float32)
    c = jnp.asarray(rng.normal(size=(n_atoms, ATOM_S)), jnp.float32)
    bias = jnp.asarray(rng.normal(size=(k, W, H, ENC_DEPTH * ENC_HEADS)), jnp.float32)
    mask = jnp.ones((n_atoms,), jnp.float32).at[-3:].set(0.0)
    return module, q, c, bias, mask


def test_atom_bias_is_shared_across_samples() -> None:
    module, q, c, bias, mask = _synthetic_atom_transformer(seed=1)
    biases = module.pair_biases(bias)
    both = module(q, c, biases, mask)
    for i in range(q.shape[0]):
        one = module(q[i : i + 1], c, biases, mask)
        np.testing.assert_allclose(np.asarray(one[0]), np.asarray(both[i]), atol=2e-5, rtol=1e-5)


def test_atom_transformer_hoisted_conditions_match() -> None:
    module, q, c, bias, mask = _synthetic_atom_transformer(seed=2)
    biases = module.pair_biases(bias)
    plain = module(q, c, biases, mask)
    hoisted = module(q, None, biases, mask, module.conditions(c))
    np.testing.assert_allclose(np.asarray(hoisted), np.asarray(plain), atol=1e-6, rtol=1e-6)


def test_single_to_keys_gather_matches_indexing_matrix() -> None:
    x = jax.random.normal(KEY, (2, 48, 5))
    k = 48 // W
    h = H // (W // 2)
    arange = np.arange(2 * k)
    index = np.clip((arange[None, :] - arange[:, None]) + h // 2, 0, h + 1).reshape(k, 2, 2 * k)[:, 0, :]
    m = jnp.asarray(np.eye(h + 2, dtype=np.float32)[index][..., 1:-1].transpose(1, 0, 2).reshape(2 * k, h * k))
    ref = jnp.einsum("bjid,jk->bkid", x.reshape(2, 2 * k, W // 2, 5), m).reshape(2, k, H, 5)
    np.testing.assert_array_equal(np.asarray(single_to_keys(x, W, H)), np.asarray(ref))


def test_atom_index_accepts_token_indices() -> None:
    atom_to_token = np.array([0, 0, 1, 1, 2, 2, 3, 3, 0, 0], np.int32)
    pad = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], np.float32)
    feats = {
        "atom_to_token": jnp.asarray(np.eye(4, dtype=np.float32)[atom_to_token] * pad[:, None]),
        "atom_pad_mask": jnp.asarray(pad),
        "token_pad_mask": jnp.ones((4,), jnp.float32),
    }
    one_hot = atom_index(feats)
    idx = atom_index(feats | {"atom_to_token": jnp.asarray(atom_to_token)})
    np.testing.assert_array_equal(np.asarray(one_hot.atom_to_token), np.asarray(idx.atom_to_token))
    np.testing.assert_array_equal(np.asarray(one_hot.atom_in_token), np.asarray(idx.atom_in_token))
