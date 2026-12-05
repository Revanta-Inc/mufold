import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.nn.alphafold3.atom import AtomAttentionEncoder
from mufold.nn.alphafold3.utils import block_qk, gather_pair_in_trunks
from mufold.nn.attention import trunk_indices, trunk_pad_mask

N_ATOM, N_TOKEN, N_QUERIES, N_KEYS = 10, 4, 4, 8
C_ATOM, C_ATOMPAIR, C_TOKEN, C_S, C_Z = 8, 6, 12, 10, 14


@pytest.fixture
def atom_to_token_idx():
    return jnp.array([0, 0, 0, 1, 1, 2, 2, 2, 3, 3])


@pytest.fixture
def ref_features():
    keys = jax.random.split(jax.random.key(0), 5)
    n_trunks = -(-N_ATOM // N_QUERIES)
    return {
        "ref_pos": jax.random.normal(keys[0], (N_ATOM, 3)),
        "ref_charge": jax.random.normal(keys[1], (N_ATOM,)),
        "ref_mask": jnp.ones((N_ATOM,)),
        "ref_element": jax.random.normal(keys[2], (N_ATOM, 128)),
        "ref_atom_name_chars": jax.random.normal(keys[3], (N_ATOM, 4, 64)),
        "d_lm": jax.random.normal(keys[4], (n_trunks, N_QUERIES, N_KEYS, 3)),
        "v_lm": jnp.ones((n_trunks, N_QUERIES, N_KEYS, 1)),
    }


def make_encoder(has_coords, seed=1):
    return AtomAttentionEncoder(
        key=jax.random.key(seed),
        has_coords=has_coords,
        c_token=C_TOKEN,
        c_atom=C_ATOM,
        c_atompair=C_ATOMPAIR,
        c_s=C_S,
        c_z=C_Z,
        n_blocks=2,
        n_heads=2,
        n_queries=N_QUERIES,
        n_keys=N_KEYS,
    )


def test_block_qk_round_trips_against_indices():
    x = jnp.arange(N_ATOM * 2, dtype=jnp.float32).reshape(N_ATOM, 2)
    q, k = block_qk(x, N_QUERIES, N_KEYS, axis=-2)
    q_idx, _k_idx, _q_pad, pad_left, _pad_right = trunk_indices(N_ATOM, N_QUERIES, N_KEYS)
    n_trunks = q_idx.shape[0]
    assert q.shape == (n_trunks, N_QUERIES, 2)
    assert k.shape == (n_trunks, N_KEYS, 2)
    np.testing.assert_array_equal(q[0], x[:N_QUERIES])
    np.testing.assert_array_equal(k[0, :pad_left], 0.0)
    np.testing.assert_array_equal(k[0, pad_left : pad_left + N_KEYS - pad_left], x[: N_KEYS - pad_left])


def test_trunk_pad_mask_marks_only_real_atoms():
    mask = trunk_pad_mask(N_ATOM, N_QUERIES, N_KEYS)
    q_idx, *_ = trunk_indices(N_ATOM, N_QUERIES, N_KEYS)
    assert mask.shape == (q_idx.shape[0], N_QUERIES, N_KEYS)
    assert not bool(mask[-1, N_ATOM % N_QUERIES :].any())
    assert bool(mask[0, 0].any())


def test_gather_pair_in_trunks_matches_explicit_indexing(atom_to_token_idx):
    z = jax.random.normal(jax.random.key(0), (N_TOKEN, N_TOKEN, 3))
    idx_q, idx_k = block_qk(atom_to_token_idx, N_QUERIES, N_KEYS, axis=-1)
    got = gather_pair_in_trunks(z, idx_q, idx_k)
    for t in range(idx_q.shape[0]):
        for i in range(N_QUERIES):
            for j in range(N_KEYS):
                np.testing.assert_array_equal(got[t, i, j], z[idx_q[t, i], idx_k[t, j]])


def test_encoder_requires_conditioning_when_built_with_coords(ref_features, atom_to_token_idx):
    encoder = make_encoder(has_coords=True)
    with pytest.raises(ValueError, match="needs r_l, s and z"):
        encoder(**ref_features, atom_to_token_idx=atom_to_token_idx, n_token=N_TOKEN)


def test_encoder_cache_matches_recomputation(ref_features, atom_to_token_idx):
    encoder = make_encoder(has_coords=False)
    cache = encoder.prepare_cache(
        ref_features["ref_pos"],
        ref_features["ref_charge"],
        ref_features["ref_mask"],
        ref_features["ref_element"],
        ref_features["ref_atom_name_chars"],
        ref_features["d_lm"],
        ref_features["v_lm"],
        atom_to_token_idx,
    )
    from_cache = encoder(**ref_features, atom_to_token_idx=atom_to_token_idx, n_token=N_TOKEN, cache=cache)
    fresh = encoder(**ref_features, atom_to_token_idx=atom_to_token_idx, n_token=N_TOKEN)
    for lhs, rhs in zip(from_cache, fresh, strict=True):
        np.testing.assert_allclose(lhs, rhs, atol=1e-6)


def test_ref_mask_zeroes_the_single_representation(ref_features, atom_to_token_idx):
    encoder = make_encoder(has_coords=False)
    masked = {**ref_features, "ref_mask": jnp.zeros((N_ATOM,))}
    _, _, c_l, _ = encoder(**masked, atom_to_token_idx=atom_to_token_idx, n_token=N_TOKEN)
    np.testing.assert_allclose(c_l, 0.0, atol=1e-6)
