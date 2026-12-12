from typing import Any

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
from mufold.nn.alphafold3.heads import ConfidenceHead, DistogramHead, bin_one_hot
from mufold.nn.alphafold3.msa import MSAModule, MSAPairWeightedAveraging, OuterProductMean
from mufold.nn.alphafold3.template import TemplateEmbedder, template_pair_features
from mufold.nn.precision import autocast

XLA: dict[str, Any] = {"trimul_kernel": "xla", "triattn_kernel": "xla"}


def randomize(module, key, scale=0.2):
    leaves, treedef = jax.tree.flatten(module)
    keys = jax.random.split(key, len(leaves))
    return jax.tree.unflatten(
        treedef,
        [
            jax.random.normal(k, leaf.shape, leaf.dtype) * scale if eqx.is_inexact_array(leaf) else leaf
            for k, leaf in zip(keys, leaves, strict=True)
        ],
    )


def test_outer_product_mean_ignores_masked_sequences():
    n_seq, n_token, c_m = 4, 3, 6
    opm = randomize(OuterProductMean(c_m, 8, c_hidden=4, key=jax.random.key(0)), jax.random.key(1))
    m = jax.random.normal(jax.random.key(2), (n_seq, n_token, c_m))
    mask = jnp.ones((n_seq, n_token)).at[3].set(0.0)

    corrupted = m.at[3].set(1e3)
    np.testing.assert_allclose(opm(m, mask), opm(corrupted, mask), atol=1e-4)


def test_msa_module_embeds_features_to_c_m():
    n_seq, n_token, c_m = 3, 4, 8
    module = randomize(MSAModule(key=jax.random.key(0), n_blocks=1, c_m=c_m, c_z=6, c_s_inputs=10), jax.random.key(1))
    idx = jax.random.randint(jax.random.key(2), (n_seq, n_token), 0, 32)
    has_del = jax.random.bernoulli(jax.random.key(3), 0.3, (n_seq, n_token, 1)).astype(jnp.float32)
    del_val = jax.random.normal(jax.random.key(4), (n_seq, n_token, 1))
    s_in = jax.random.normal(jax.random.key(5), (n_token, 10))
    one_hot = jax.nn.one_hot(idx, 32, dtype=jnp.float32)
    m_oh = module.embed_msa(one_hot, has_del, del_val, s_in)
    m_idx = module.embed_msa(idx, has_del, del_val, s_in)
    assert m_idx.shape == (n_seq, n_token, c_m)
    np.testing.assert_allclose(m_idx, m_oh, rtol=1e-5, atol=1e-5)


def test_af3_msa_ops_chunked_match_unchunked_with_remainder():
    n_seq, n_token, c_m, c_z = 7, 5, 8, 6
    opm = randomize(OuterProductMean(c_m, c_z, c_hidden=4, key=jax.random.key(0)), jax.random.key(1))
    pwa = randomize(
        MSAPairWeightedAveraging(key=jax.random.key(2), c_m=c_m, c=4, c_z=c_z, n_heads=2), jax.random.key(3)
    )
    m = jax.random.normal(jax.random.key(4), (n_seq, n_token, c_m))
    z = jax.random.normal(jax.random.key(5), (n_token, n_token, c_z))
    mask = (jax.random.uniform(jax.random.key(6), (n_seq, n_token)) > 0.2).astype(jnp.float32)
    tok_mask = jnp.array([True, True, True, True, False])
    with jax.default_matmul_precision("highest"):
        np.testing.assert_allclose(opm(m, mask, chunk_size=2), opm(m, mask, chunk_size=0), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            pwa(m, z, tok_mask, chunk_size=3), pwa(m, z, tok_mask, chunk_size=0), rtol=1e-5, atol=1e-5
        )
        g_ref = jax.grad(lambda a: (opm(a, mask, chunk_size=0) ** 2).sum())(m)
        g_got = jax.grad(lambda a: (opm(a, mask, chunk_size=2) ** 2).sum())(m)
    np.testing.assert_allclose(g_got, g_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("remat", [False, True])
@pytest.mark.parametrize("opm_first", [False, True])
def test_msa_module_scans_the_blocks_before_the_last_as_a_loop_runs_them(opm_first, remat):
    n_seq, n_token, c_m, c_z = 3, 5, 8, 6
    module = MSAModule(key=jax.random.key(0), n_blocks=4, c_m=c_m, c_z=c_z, c_s_inputs=10, opm_first=opm_first)
    module = randomize(module, jax.random.key(1))
    m = jax.random.normal(jax.random.key(2), (n_seq, n_token, c_m))
    z = jax.random.normal(jax.random.key(3), (n_token, n_token, c_z))
    msa_mask = (jax.random.uniform(jax.random.key(4), (n_seq, n_token)) > 0.3).astype(jnp.float32)

    def looped(z):
        carry = m
        for block in module.blocks:
            carry, z = block(carry, z, msa_mask=msa_mask, **XLA)
        return z

    def scanned(z):
        return module(m, z, msa_mask=msa_mask, remat=remat, **XLA)

    np.testing.assert_allclose(scanned(z), looped(z), rtol=1e-5, atol=1e-5)
    gradient = {f: jax.grad(lambda z, f=f: (f(z) ** 2).sum())(z) for f in (scanned, looped)}
    np.testing.assert_allclose(gradient[scanned], gradient[looped], rtol=1e-4, atol=1e-4)
    scans = [e for e in jax.make_jaxpr(scanned)(z).jaxpr.eqns if e.primitive.name == "scan"]
    assert [e.params["length"] for e in scans] == [3]


def test_template_features_are_gated_by_validity():
    n = 4
    feats = template_pair_features(
        distogram=jnp.ones((n, n, 39)),
        pseudo_beta_mask=jnp.ones((n, n)),
        aatype=jnp.zeros(n, int),
        unit_vector=jnp.ones((n, n, 3)),
        backbone_frame_mask=jnp.ones((n, n)),
        valid=jnp.zeros((n, n)),
    )
    assert feats.shape == (n, n, 108)
    np.testing.assert_allclose(feats[..., :40], 0.0)
    np.testing.assert_allclose(feats[..., 104:], 0.0)


def test_template_restype_blocks_are_row_and_column_broadcasts():
    n = 3
    aatype = jnp.array([1, 5, 9])
    feats = template_pair_features(
        distogram=jnp.zeros((n, n, 39)),
        pseudo_beta_mask=jnp.zeros((n, n)),
        aatype=aatype,
        unit_vector=jnp.zeros((n, n, 3)),
        backbone_frame_mask=jnp.zeros((n, n)),
        valid=jnp.ones((n, n)),
    )
    restype_j, restype_i = feats[..., 40:72], feats[..., 72:104]
    for i in range(n):
        for j in range(n):
            assert int(restype_j[i, j].argmax()) == int(aatype[j])
            assert int(restype_i[i, j].argmax()) == int(aatype[i])


def test_template_embedder_averages_over_templates():
    n, c_z = 4, 8
    embedder = randomize(TemplateEmbedder(key=jax.random.key(0), n_blocks=1, c=6, c_z=c_z), jax.random.key(1))
    z = jax.random.normal(jax.random.key(2), (n, n, c_z))
    one = jax.random.normal(jax.random.key(3), (1, n, n, 108))
    np.testing.assert_allclose(embedder(one, z, **XLA), embedder(jnp.concatenate([one, one]), z, **XLA), atol=1e-4)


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
    expander = randomize(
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


def test_bin_one_hot_is_a_partition_of_the_range():
    lower = jnp.array([0.0, 1.0, 2.0])
    upper = jnp.array([1.0, 2.0, 1e6])
    x = jnp.array([0.5, 1.5, 100.0])
    got = bin_one_hot(x, lower, upper)
    np.testing.assert_array_equal(got.argmax(-1), [0, 1, 2])
    np.testing.assert_array_equal(got.sum(-1), [1.0, 1.0, 1.0])


def test_distogram_head_is_symmetric():
    head = randomize(DistogramHead(key=jax.random.key(0), c_z=8, no_bins=4), jax.random.key(1))
    z = jax.random.normal(jax.random.key(2), (5, 5, 8))
    out = head(z)
    np.testing.assert_allclose(out, jnp.swapaxes(out, 0, 1), atol=1e-6)


def test_confidence_head_can_skip_outputs():
    head = ConfidenceHead(
        key=jax.random.key(0),
        n_blocks=1,
        c_s=32,
        c_z=32,
        c_s_inputs=10,
        max_atoms_per_token=4,
        distance_bin_end=10.0,
    )
    k = jax.random.split(jax.random.key(1), 4)
    preds = head(
        jax.random.normal(k[0], (3, 10)),
        jax.random.normal(k[1], (3, 32)),
        jax.random.normal(k[2], (3, 3, 32)),
        jax.random.normal(k[3], (3, 3)),
        jnp.array([0, 1, 2]),
        jnp.array([0, 0, 0]),
        compute={"pae"},
        **XLA,
    )
    assert preds.pae is not None
    assert preds.plddt is None
    assert preds.pde is None
    assert preds.resolved is None


def test_pde_head_is_symmetric_by_construction():
    head = randomize(
        ConfidenceHead(
            key=jax.random.key(0),
            n_blocks=1,
            c_s=32,
            c_z=32,
            c_s_inputs=10,
            b_pde=5,
            max_atoms_per_token=4,
            distance_bin_end=10.0,
        ),
        jax.random.key(1),
    )
    k = jax.random.split(jax.random.key(2), 4)
    preds = head(
        jax.random.normal(k[0], (4, 10)),
        jax.random.normal(k[1], (4, 32)),
        jax.random.normal(k[2], (4, 4, 32)),
        jax.random.normal(k[3], (4, 3)),
        jnp.array([0, 1, 2, 3]),
        jnp.zeros(4, int),
        compute={"pde"},
        **XLA,
    )
    np.testing.assert_allclose(preds.pde, jnp.swapaxes(preds.pde, 0, 1), atol=1e-5)
