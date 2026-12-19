import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.opendde.model.structural import (
    STRUCTURAL_TOKEN_ROLES,
    StructuralTokenExpander,
    present_role_pairs,
)
from mufold.nn.precision import autocast


def _randomize(module, key, scale=0.2):
    leaves, treedef = jax.tree.flatten(module)
    keys = jax.random.split(key, len(leaves))
    return jax.tree.unflatten(
        treedef,
        [
            jax.random.normal(k, leaf.shape, leaf.dtype) * scale if eqx.is_inexact_array(leaf) else leaf
            for k, leaf in zip(keys, leaves, strict=True)
        ],
    )


@pytest.fixture
def two_residues():
    return {
        "role": jnp.array(
            [
                STRUCTURAL_TOKEN_ROLES["protein_bb"],
                STRUCTURAL_TOKEN_ROLES["protein_sc"],
                STRUCTURAL_TOKEN_ROLES["protein_bb"],
                STRUCTURAL_TOKEN_ROLES["protein_sc"],
            ]
        ),
        "parent": jnp.array([0, 0, 1, 1]),
        "asym_id": jnp.zeros(4, int),
        "polymer_type": jnp.ones(4, int),
        "prev_parent": jnp.array([-1, -1, 0, 0]),
        "next_parent": jnp.array([1, 1, -1, -1]),
    }


def test_present_role_pairs_covers_exactly_the_reachable_projections():
    role = np.array([2, 1, 1, 4])
    assert present_role_pairs(role, n_roles=7) == (8, 9, 11, 15, 16, 18, 29, 30, 32)
    assert present_role_pairs(np.zeros(3, int), n_roles=7) == (0,)
    with pytest.raises(ValueError, match="outside"):
        present_role_pairs(np.array([7]), n_roles=7)


def test_restricting_role_pairs_does_not_change_the_projection(two_residues):
    c_z = 6
    expander = StructuralTokenExpander(key=jax.random.key(0), c_s=8, c_z=c_z, c_s_inputs=10)
    expander = eqx.tree_at(
        lambda e: [p.weight for p in e.pair_block_proj],
        expander,
        [jax.random.normal(jax.random.key(i), (c_z, c_z)) for i in range(len(expander.pair_block_proj))],
    )
    role = two_residues["role"]
    z = jax.random.normal(jax.random.key(99), (4, 4, c_z))

    full = expander.project_pair_by_role(z, role)
    pruned = expander.project_pair_by_role(z, role, pairs=present_role_pairs(role))
    chunked = expander.project_pair_by_role(z, role, row_chunk=3)
    np.testing.assert_array_equal(np.asarray(pruned), np.asarray(full))
    np.testing.assert_allclose(np.asarray(chunked), np.asarray(full), rtol=1e-6, atol=1e-6)
    g_full = jax.grad(lambda a: (expander.project_pair_by_role(a, role, row_chunk=16) ** 2).sum())(z)
    g_chunked = jax.grad(lambda a: (expander.project_pair_by_role(a, role, row_chunk=3) ** 2).sum())(z)
    np.testing.assert_allclose(np.asarray(g_chunked), np.asarray(g_full), rtol=1e-5, atol=1e-5)
    assert len(present_role_pairs(role)) < len(expander.pair_block_proj)


def test_fused_expander_chunked_matches_unchunked_with_remainder(two_residues):
    n_res, c_s, c_z, c_si = 2, 8, 6, 10
    expander = _randomize(
        StructuralTokenExpander(key=jax.random.key(0), c_s=c_s, c_z=c_z, c_s_inputs=c_si), jax.random.key(1)
    )
    batch = {
        "parent_residue_idx": two_residues["parent"],
        "subtoken_role_id": two_residues["role"],
        "asym_id": jnp.zeros(n_res, int),
        "structural_polymer_type": two_residues["polymer_type"],
        "prev_parent_residue_idx": two_residues["prev_parent"],
        "next_parent_residue_idx": two_residues["next_parent"],
    }
    for dt, compute in ((jnp.float32, None), (jnp.bfloat16, jnp.bfloat16)):
        s_inputs = jax.random.normal(jax.random.key(2), (n_res, c_si)).astype(dt)
        s = jax.random.normal(jax.random.key(3), (n_res, c_s)).astype(dt)
        z = jax.random.normal(jax.random.key(4), (n_res, n_res, c_z)).astype(dt)
        with autocast(compute):
            full = expander(s_inputs, s, z, batch, row_chunk=16)[2]
            chunked = expander(s_inputs, s, z, batch, row_chunk=3)[2]
        assert chunked.dtype == dt
        assert full.dtype == dt
        np.testing.assert_allclose(np.asarray(chunked, np.float32), np.asarray(full, np.float32), rtol=1e-5, atol=1e-5)
    z32 = jax.random.normal(jax.random.key(5), (n_res, n_res, c_z))
    s_in32 = jax.random.normal(jax.random.key(6), (n_res, c_si))
    s32 = jax.random.normal(jax.random.key(7), (n_res, c_s))
    g_full = jax.grad(lambda a: (expander(s_in32, s32, a, batch, row_chunk=16)[2] ** 2).sum())(z32)
    g_chunked = jax.grad(lambda a: (expander(s_in32, s32, a, batch, row_chunk=3)[2] ** 2).sum())(z32)
    np.testing.assert_allclose(np.asarray(g_chunked), np.asarray(g_full), rtol=1e-5, atol=1e-5)
