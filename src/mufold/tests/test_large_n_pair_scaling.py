from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.nn.conditioning import PairwiseConditioning
from mufold.nn.precision import autocast, bf16_pair_carry

KEY = jax.random.key(42)


def _init_random(tree, seed: int = 0):
    rng = np.random.default_rng(seed)
    return jax.tree.map(
        lambda x: (
            jnp.asarray(rng.normal(0.0, 0.1, x.shape), x.dtype)
            if isinstance(x, jax.ShapeDtypeStruct)
            else (jnp.asarray(rng.normal(0.0, 0.1, x.shape), x.dtype) if eqx.is_inexact_array(x) else x)
        ),
        tree,
    )


def test_bf16_pair_carry_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MUFOLD_BF16_PAIR_ABOVE", raising=False)
    assert not bf16_pair_carry(4096, precision="fp32")
    assert not bf16_pair_carry(4096, precision="fp16")
    assert not bf16_pair_carry(2048, precision="bf16")
    assert bf16_pair_carry(2049, precision="bf16")

    with autocast(None):
        assert not bf16_pair_carry(4096)
    with autocast(jnp.bfloat16):
        assert not bf16_pair_carry(2048)
        assert bf16_pair_carry(2049)
        monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "8")
        assert not bf16_pair_carry(8)
        assert bf16_pair_carry(9)


# --------------------------------------------------------------------------------------
# Phase B: boltz2
# --------------------------------------------------------------------------------------


def _boltz2_feats(n: int = 11, s: int = 4, n_atoms: int = 32) -> dict[str, jax.Array]:
    rng = np.random.default_rng(1)
    asym = np.asarray([0] * 5 + [1] * (n - 5), dtype=np.int32)
    res_idx = np.concatenate([np.arange(5), np.arange(n - 5)]).astype(np.int32)
    tok_idx = np.arange(n, dtype=np.int32)
    entity = np.asarray([0] * 5 + [1] * (n - 5), dtype=np.int32)
    sym = np.zeros(n, dtype=np.int32)
    cyclic = np.asarray([5] * 5 + [0] * (n - 5), dtype=np.int32)
    cc = np.zeros((n, n, 5), dtype=np.uint8)
    cc[:, :, 0] = 1
    cc[0, 1, :] = [0, 0, 1, 0, 0]
    cc[2, 3, :] = [0, 1, 0, 0, 0]
    atom_to_token = np.clip(np.arange(n_atoms, dtype=np.int32) % n, 0, n - 1)
    rep_atom = np.arange(n, dtype=np.int32)
    return {
        "asym_id": jnp.asarray(asym),
        "residue_index": jnp.asarray(res_idx),
        "token_index": jnp.asarray(tok_idx),
        "entity_id": jnp.asarray(entity),
        "sym_id": jnp.asarray(sym),
        "cyclic_period": jnp.asarray(cyclic),
        "contact_conditioning": jnp.asarray(cc),
        "contact_threshold": jnp.asarray(rng.uniform(4.0, 20.0, (n, n)), jnp.float32),
        "token_bonds": jnp.asarray(rng.uniform(0.0, 1.0, (n, n, 1)), jnp.float32),
        "type_bonds": jnp.asarray(rng.integers(0, 4, (n, n)), jnp.int32),
        "token_pad_mask": jnp.ones((n,), jnp.float32),
        "msa": jnp.asarray(rng.integers(0, 33, (s, n)), jnp.int32),
        "msa_mask": jnp.ones((s, n), jnp.float32),
        "has_deletion": jnp.zeros((s, n), jnp.float32),
        "deletion_value": jnp.zeros((s, n), jnp.float32),
        "msa_paired": jnp.zeros((s, n), jnp.float32),
        "mol_type": jnp.zeros((n,), jnp.int32),
        "atom_pad_mask": jnp.ones((n_atoms,), jnp.float32),
        "atom_to_token": jnp.asarray(atom_to_token),
        "token_to_rep_atom": jnp.asarray(rep_atom),
        "frames_idx": jnp.stack([rep_atom, (rep_atom + 1) % n_atoms, (rep_atom + 2) % n_atoms], axis=-1),
        "conf_frame_key": jnp.full((n,), -1, jnp.int32),
        "conf_frame_atom": jnp.zeros((n,), jnp.int32),
        "conf_frame_index": jnp.zeros((n,), jnp.int32),
        "conf_chain_ids": jnp.asarray([0, 1], jnp.int32),
    }


def test_boltz2_row_chunked_trunk_and_conditioning_parity() -> None:
    from mufold.models.boltz2.model.trunk import (
        ContactConditioning,
        DistogramModule,
        RelativePositionEncoder,
    )

    feats = _boltz2_feats(n=11)
    rng = np.random.default_rng(2)
    z = jnp.asarray(rng.normal(0.0, 1.0, (11, 11, 16)), jnp.float32)

    for cyclic in (True, False):
        rel = _init_random(RelativePositionEncoder(16, cyclic_pos_enc=cyclic, key=KEY), seed=3)
        full = rel(feats, row_chunk=64)
        chunked = rel(feats, row_chunk=3)
        np.testing.assert_array_equal(np.asarray(chunked), np.asarray(full))
        np.testing.assert_array_equal(np.asarray(rel.row_slice(feats, 2, 4)), np.asarray(full[2:6]))

    cc = _init_random(ContactConditioning(16, 4.0, 20.0, key=KEY), seed=4)
    np.testing.assert_allclose(np.asarray(cc(feats, row_chunk=3)), np.asarray(cc(feats, row_chunk=64)), atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(cc.row_slice(feats, 3, 5)), np.asarray(cc(feats, row_chunk=64)[3:8]), atol=1e-6
    )

    disto = _init_random(DistogramModule(16, 12, key=KEY), seed=5)
    np.testing.assert_array_equal(np.asarray(disto(z, row_chunk=3)), np.asarray(disto(z, row_chunk=64)))

    rel_mod = _init_random(RelativePositionEncoder(16, key=KEY), seed=6)
    rel_full = rel_mod(feats, row_chunk=64)
    pw = _init_random(PairwiseConditioning(16, 16, num_transitions=2, key=KEY), seed=7)
    ref = pw(z, rel_full, row_chunk=64)
    got_chunked = pw(z, rel_full, row_chunk=3)
    got_otf = pw(z, None, relpos_slice=lambda i0, sz: rel_mod.row_slice(feats, i0, sz), row_chunk=3)
    np.testing.assert_allclose(np.asarray(got_chunked), np.asarray(ref), atol=1e-6)
    np.testing.assert_allclose(np.asarray(got_otf), np.asarray(ref), atol=1e-6)

    from mufold.models.boltz2.model.trunk import _recycle_pair as boltz2_recycle_pair
    from mufold.nn.linear import linear
    from mufold.nn.msa import OuterProductMean
    from mufold.nn.norm import LayerNorm

    z_init = jnp.asarray(rng.normal(0.0, 1.0, (11, 11, 16)), jnp.float32)
    z_norm = _init_random(LayerNorm(16), seed=8)
    z_rec = _init_random(linear(16, 16, KEY), seed=9)
    rec_full = boltz2_recycle_pair(z_init, z, z_norm, z_rec, z_dtype=jnp.float32, row_chunk=64)
    rec_chk = boltz2_recycle_pair(z_init, z, z_norm, z_rec, z_dtype=jnp.float32, row_chunk=3)
    np.testing.assert_allclose(np.asarray(rec_chk), np.asarray(rec_full), atol=1e-6)
    rec_full_bf16 = boltz2_recycle_pair(
        z_init.astype(jnp.bfloat16), z.astype(jnp.bfloat16), z_norm, z_rec, z_dtype=jnp.bfloat16, row_chunk=64
    )
    rec_chk_bf16 = boltz2_recycle_pair(
        z_init.astype(jnp.bfloat16), z.astype(jnp.bfloat16), z_norm, z_rec, z_dtype=jnp.bfloat16, row_chunk=3
    )
    assert rec_chk_bf16.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(rec_chk_bf16), np.asarray(rec_full_bf16))

    opm = _init_random(OuterProductMean(8, 16, 12, key=KEY), seed=10)
    m_shallow = jnp.asarray(rng.normal(0.0, 1.0, (2, 11, 8)), jnp.float32)
    m_mask = jnp.ones((2, 11), jnp.float32)
    opm_full = opm(m_shallow, m_mask, chunk_size=0)
    opm_chk = opm(m_shallow, m_mask, chunk_size=3)
    np.testing.assert_allclose(np.asarray(opm_chk), np.asarray(opm_full), atol=1e-6)


def test_boltz2_on_the_fly_token_biases_and_confidence_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    from mufold.models.boltz2.config import (
        Boltz2Config,
        ConfidenceConfig,
        Dims,
        EmbedderConfig,
        MSAConfig,
        PairformerConfig,
        ScoreModelConfig,
    )
    from mufold.models.boltz2.metrics import distogram_contact_probs, pde_aggregates
    from mufold.models.boltz2.model.boltz2 import Boltz2
    from mufold.models.boltz2.model.trunk import (
        _add_opm_in_place,
        _pair_init_slab,
        trunk_inputs,
    )
    from mufold.models.boltz2.model.trunk import (
        _recycle_pair as boltz2_recycle_pair,
    )

    n = 11
    n_atoms = 32
    cfg = Boltz2Config(
        dims=Dims(atom_s=16, atom_z=4, token_s=16, token_z=8, atoms_per_window_queries=16, atoms_per_window_keys=32),
        embedder=EmbedderConfig(atom_encoder_depth=1, atom_encoder_heads=2),
        msa=MSAConfig(msa_s=8, msa_blocks=1, pairwise_head_width=4, pairwise_num_heads=2),
        pairformer=PairformerConfig(num_blocks=1, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2),
        use_templates=False,
        score_model=ScoreModelConfig(
            dim_fourier=16,
            atom_encoder_depth=1,
            atom_encoder_heads=2,
            token_transformer_depth=2,
            token_transformer_heads=2,
            atom_decoder_depth=1,
            atom_decoder_heads=2,
            conditioning_transition_layers=1,
        ),
        confidence=ConfidenceConfig(
            pairformer=PairformerConfig(num_blocks=1, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2)
        ),
    )
    model = _init_random(eqx.filter_eval_shape(Boltz2, cfg, key=KEY), seed=11)
    feats = _boltz2_feats(n=n, n_atoms=n_atoms)
    rng = np.random.default_rng(12)
    feats["ref_pos"] = jnp.asarray(rng.normal(0.0, 1.0, (n_atoms, 3)), jnp.float32)
    feats["ref_charge"] = jnp.zeros((n_atoms,), jnp.float32)
    feats["ref_element"] = jnp.zeros((n_atoms, 128), jnp.float32)
    feats["ref_atom_name_chars"] = jnp.zeros((n_atoms, 4, 64), jnp.float32)
    feats["ref_space_uid"] = jnp.zeros((n_atoms,), jnp.int32)
    feats["res_type"] = jnp.zeros((n, 33), jnp.float32)
    feats["profile"] = jnp.zeros((n, 33), jnp.float32)
    feats["deletion_mean"] = jnp.zeros((n,), jnp.float32)
    feats["method_feature"] = jnp.zeros((n,), jnp.int32)
    feats["modified"] = jnp.zeros((n,), jnp.int32)

    s_inputs = jnp.asarray(rng.normal(0.0, 0.5, (n, 16)), jnp.float32)
    emb_ref = trunk_inputs(model, s_inputs, feats, return_relpos=True)
    emb_otf = trunk_inputs(model, s_inputs, feats, return_relpos=False, row_chunk=3)
    assert emb_otf.relpos is None
    assert emb_ref.z_init is not None
    assert emb_otf.z_init is not None
    np.testing.assert_allclose(np.asarray(emb_otf.s_init), np.asarray(emb_ref.s_init), atol=1e-6)
    np.testing.assert_allclose(np.asarray(emb_otf.z_init), np.asarray(emb_ref.z_init), atol=1e-6)

    # Hoisted vs on-the-fly token biases + relpos=None.
    monkeypatch.setenv("MUFOLD_DROP_RELPOS_ABOVE", "9999")
    monkeypatch.setenv("MUFOLD_HOIST_TOKEN_BIASES_ABOVE", "9999")
    trunk_hoisted = model.trunk(
        feats,
        recycling_steps=0,
        templates=False,
        kernel="xla",
        embedded=emb_ref,
    )
    assert trunk_hoisted.relpos is not None
    ctx_hoisted = model.score_context(feats, trunk_hoisted)
    assert ctx_hoisted.token_biases is not None
    assert ctx_hoisted.token_pair_z is None

    monkeypatch.setenv("MUFOLD_DROP_RELPOS_ABOVE", "0")
    monkeypatch.setenv("MUFOLD_HOIST_TOKEN_BIASES_ABOVE", "0")
    trunk_otf = trunk_hoisted._replace(relpos=None)
    ctx_otf = model.score_context(feats, trunk_otf)
    assert ctx_otf.token_biases is None
    assert ctx_otf.token_pair_z is not None

    noisy = jnp.asarray(rng.normal(0.0, 1.0, (2, n_atoms, 3)), jnp.float32)
    sigma = jnp.asarray([1.5, 1.5], jnp.float32)
    out_hoisted = model.structure_module.denoise(ctx_hoisted, noisy, sigma)
    out_otf = model.structure_module.denoise(ctx_otf, noisy, sigma)
    np.testing.assert_allclose(np.asarray(out_otf), np.asarray(out_hoisted), atol=1e-5, rtol=1e-5)

    # Recomputed z_init + in-place _recycle_pair + in-place MSALayer OPM parity.
    monkeypatch.setenv("MUFOLD_DROP_RELPOS_ABOVE", "0")
    monkeypatch.setenv("MUFOLD_RECOMPUTE_Z_INIT_ABOVE", "9999")
    trunk_mat_z = model.trunk(feats, recycling_steps=1, templates=False, kernel="xla")
    monkeypatch.setenv("MUFOLD_RECOMPUTE_Z_INIT_ABOVE", "0")
    trunk_recomp_z = model.trunk(feats, recycling_steps=1, templates=False, kernel="xla")
    np.testing.assert_allclose(np.asarray(trunk_recomp_z.s), np.asarray(trunk_mat_z.s), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(trunk_recomp_z.z), np.asarray(trunk_mat_z.z), atol=1e-5, rtol=1e-5)

    z1_1d, z2_1d = model.z_init_1(s_inputs), model.z_init_2(s_inputs)
    z_prev = jnp.asarray(rng.normal(0.0, 0.5, (n, n, 8)), jnp.float32)
    rec_mat = boltz2_recycle_pair(
        emb_otf.z_init, z_prev, model.z_norm, model.z_recycle, z_dtype=jnp.float32, row_chunk=64
    )
    rec_otf = boltz2_recycle_pair(
        None,
        z_prev,
        model.z_norm,
        model.z_recycle,
        z_dtype=jnp.float32,
        z_init_slab=lambda i0, sz: _pair_init_slab(model, z1_1d, z2_1d, feats, i0, sz, out_dtype=jnp.float32),
        row_chunk=3,
    )
    np.testing.assert_allclose(np.asarray(rec_otf), np.asarray(rec_mat), atol=1e-6)

    opm_layer = model.msa_module.layers[0].outer_product_mean
    for s_depth in (2, 36):
        m_test = jnp.asarray(rng.normal(0.0, 0.5, (s_depth, n, 8)), jnp.float32)
        mk_test = jnp.ones((s_depth, n), jnp.float32)
        opm_want = z_prev + opm_layer(m_test, mk_test)
        opm_got = _add_opm_in_place(opm_layer, z_prev, m_test, mk_test, row_chunk=3)
        np.testing.assert_allclose(np.asarray(opm_got), np.asarray(opm_want), atol=1e-5, rtol=1e-5)

    # Confidence pair_input, in-place bf16 _add_dist_embed, heads streaming (keep_pair_logits=False), 2D contact_probs.
    conf_mod = model.confidence_module
    s_ref, z_ref = conf_mod.pair_input(s_inputs, trunk_hoisted.s, trunk_hoisted.z, feats, row_chunk=64)
    s_chk, z_chk = conf_mod.pair_input(s_inputs, trunk_hoisted.s, trunk_hoisted.z, feats, row_chunk=3)
    np.testing.assert_allclose(np.asarray(s_chk), np.asarray(s_ref), atol=1e-6)
    np.testing.assert_allclose(np.asarray(z_chk), np.asarray(z_ref), atol=1e-6)

    disto_3d = trunk_hoisted.pdistogram
    contact_2d = distogram_contact_probs(disto_3d)
    d_mat = jnp.asarray(rng.uniform(2.0, 20.0, (n, n)), jnp.float32)
    z_bf16 = z_ref.astype(jnp.bfloat16)
    de_full = conf_mod._add_dist_embed(z_bf16, d_mat, row_chunk=64)
    de_chk = conf_mod._add_dist_embed(z_bf16, d_mat, row_chunk=3)
    assert de_chk.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(de_chk), np.asarray(de_full))

    h_full = conf_mod.confidence_heads(s_ref, z_ref, noisy[0], d_mat, feats, disto_3d, row_chunk=64)
    h_chk = conf_mod.confidence_heads(s_ref, z_ref, noisy[0], d_mat, feats, contact_2d, row_chunk=3)
    h_stream = conf_mod.confidence_heads(
        s_ref, z_ref, noisy[0], d_mat, feats, contact_2d, row_chunk=3, keep_pair_logits=False
    )
    assert "pae_logits" not in h_stream
    assert "pde_logits" not in h_stream
    for k in h_full:
        np.testing.assert_allclose(np.asarray(h_chk[k]), np.asarray(h_full[k]), atol=1e-5, rtol=1e-5)
    for k in h_stream:
        np.testing.assert_allclose(np.asarray(h_stream[k]), np.asarray(h_full[k]), atol=1e-5, rtol=1e-5)
    agg_3d = pde_aggregates(h_full["pde"], disto_3d, feats)
    agg_2d = pde_aggregates(h_full["pde"], contact_2d, feats)
    for k in agg_3d:
        np.testing.assert_allclose(np.asarray(agg_2d[k]), np.asarray(agg_3d[k]), atol=1e-6)

    # Verify bf16 pair carry dtype & streamed confidence head omitting pair logits via eval_shape.
    with autocast(jnp.bfloat16):
        monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "9999")
        out_fp32_carry = eqx.filter_eval_shape(
            lambda m: m.trunk(feats, recycling_steps=0, templates=False, kernel="xla"), model
        )
        assert out_fp32_carry.z.dtype == jnp.float32
        assert out_fp32_carry.s.dtype == jnp.float32

        monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "0")
        out_bf16_carry = eqx.filter_eval_shape(
            lambda m: m.trunk(feats, recycling_steps=0, templates=False, kernel="xla"), model
        )
        assert out_bf16_carry.z.dtype == jnp.bfloat16
        assert out_bf16_carry.s.dtype == jnp.float32
        assert out_bf16_carry.relpos is None
        conf_bf16_shape = eqx.filter_eval_shape(
            lambda m, t: m.confidence(feats, t, noisy[:1], kernel="xla", distogram_contact=contact_2d),
            model,
            out_bf16_carry,
        )
        assert "pae_logits" not in conf_bf16_shape
        assert "pde_logits" not in conf_bf16_shape
        assert conf_bf16_shape["pae"].dtype == jnp.float32
        assert conf_bf16_shape["iptm"].dtype == jnp.float32


# --------------------------------------------------------------------------------------
# Phase C: esmfold2
# --------------------------------------------------------------------------------------


def _esmfold2_feats(n: int = 11, n_atoms: int = 22) -> dict[str, jax.Array]:
    rng = np.random.default_rng(21)
    asym = np.asarray([0] * 5 + [1] * (n - 5), dtype=np.int32)
    return {
        "token_index": jnp.arange(n, dtype=jnp.int32),
        "residue_index": jnp.concatenate([jnp.arange(5), jnp.arange(n - 5)]).astype(jnp.int32),
        "asym_id": jnp.asarray(asym),
        "sym_id": jnp.zeros((n,), jnp.int32),
        "entity_id": jnp.asarray(asym),
        "res_type": jnp.asarray(rng.integers(0, 20, (n,)), jnp.int32),
        "token_bonds": jnp.asarray(rng.uniform(0.0, 1.0, (n, n, 1)), jnp.float32),
        "token_attention_mask": jnp.ones((n,), jnp.float32),
        "ref_pos": jnp.asarray(rng.normal(0.0, 1.0, (n_atoms, 3)), jnp.float32),
        "ref_element": jnp.asarray(rng.integers(0, 8, (n_atoms,)), jnp.int32),
        "ref_charge": jnp.zeros((n_atoms,), jnp.float32),
        "ref_atom_name_chars": jnp.zeros((n_atoms, 4), jnp.int32),
        "ref_space_uid": jnp.arange(n_atoms, dtype=jnp.int32),
        "atom_attention_mask": jnp.ones((n_atoms,), jnp.bool_),
        "atom_to_token": jnp.asarray(np.arange(n_atoms, dtype=np.int32) % n),
        "distogram_atom_idx": jnp.arange(n, dtype=jnp.int32),
        "deletion_mean": jnp.zeros((n,), jnp.float32),
    }


def test_esmfold2_row_chunked_recompute_and_streaming_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    from mufold.models.esmfold2.config import ModelConfig
    from mufold.models.esmfold2.inference import _tm_expected_jax
    from mufold.models.esmfold2.model.common import atoms_of
    from mufold.models.esmfold2.model.heads import intra_token_index
    from mufold.models.esmfold2.model.release import ESMFold2
    from mufold.models.esmfold2.tests._tiny import LM_LAYERS, LM_WIDTH, tiny_config

    raw_cfg = tiny_config("release", n_step=2)
    raw_cfg["msa_encoder"]["enabled"] = False
    cfg = ModelConfig.from_json(raw_cfg)
    model = _init_random(eqx.filter_eval_shape(ESMFold2, cfg, key=KEY), seed=22)

    n, n_atoms = 11, 22
    f = _esmfold2_feats(n=n, n_atoms=n_atoms)
    rng = np.random.default_rng(23)
    lm_states = jnp.asarray(rng.normal(0.0, 0.2, (n, LM_LAYERS + 1, LM_WIDTH)), jnp.float32)

    # 1. Relpos row-chunking & embed_pair_init parity.
    rel_full = model.rel_pos(
        f["residue_index"], f["asym_id"], f["sym_id"], f["entity_id"], f["token_index"], row_chunk=64
    )
    rel_chk = model.rel_pos(
        f["residue_index"], f["asym_id"], f["sym_id"], f["entity_id"], f["token_index"], row_chunk=3
    )
    np.testing.assert_array_equal(np.asarray(rel_chk), np.asarray(rel_full))

    inp_full = model.embed_inputs(f, retain_encodings=True)
    inp_slim = model.embed_inputs(f, retain_encodings=False)
    assert inp_slim.relpos is None
    assert inp_slim.token_bonds is None
    z_init_chk = model.embed_pair_init(inp_full.s_inputs, f, out_dtype=jnp.float32, row_chunk=3)
    assert inp_full.z_init is not None
    assert inp_slim.z_init is not None
    np.testing.assert_allclose(np.asarray(z_init_chk), np.asarray(inp_full.z_init), atol=1e-6)
    np.testing.assert_allclose(np.asarray(inp_slim.z_init), np.asarray(inp_full.z_init), atol=1e-6)

    # 2. Release trunk recompute (lm_z + z_init) vs hoisted parity.
    draws = model.draw_trunk(KEY, n, num_loops=1, lm_dropout=0.2)
    monkeypatch.setenv("MUFOLD_RECOMPUTE_LM_Z_ABOVE", "9999")
    monkeypatch.setenv("MUFOLD_RECOMPUTE_Z_INIT_ABOVE", "9999")
    z_hoist = model.trunk(f, inp_full, lm_states, draws, num_loops=1, lm_dropout=0.2, kernel="xla")

    monkeypatch.setenv("MUFOLD_RECOMPUTE_LM_Z_ABOVE", "0")
    monkeypatch.setenv("MUFOLD_RECOMPUTE_Z_INIT_ABOVE", "0")
    inp_no_z = model.embed_inputs(f, retain_encodings=False, retain_z_init=False)
    assert inp_no_z.z_init is None
    z_recomp = model.trunk(f, inp_no_z, lm_states, draws, num_loops=1, lm_dropout=0.2, kernel="xla")
    np.testing.assert_allclose(np.asarray(z_recomp), np.asarray(z_hoist), atol=1e-5, rtol=1e-5)

    # 3. Distogram row-chunk parity.
    np.testing.assert_allclose(
        np.asarray(model.distogram(z_hoist, row_chunk=3)),
        np.asarray(model.distogram(z_hoist, row_chunk=64)),
        atol=1e-6,
    )

    # 4. StructureHead prepare + denoise: rel_pos_slice + on-the-fly token biases vs hoisted.
    atoms = atoms_of(f)
    dm = model.structure_head.diffusion_module
    monkeypatch.setenv("MUFOLD_HOIST_TOKEN_BIASES_ABOVE", "9999")
    prep_hoist = dm.prepare(atoms, z_hoist, inp_full.relpos, token_mask=inp_full.token_mask, s_inputs=inp_full.s_inputs)
    assert prep_hoist.pair_biases is not None
    assert prep_hoist.pair_z is None

    monkeypatch.setenv("MUFOLD_HOIST_TOKEN_BIASES_ABOVE", "0")
    prep_otf = dm.prepare(
        atoms,
        z_hoist,
        None,
        token_mask=inp_full.token_mask,
        s_inputs=inp_full.s_inputs,
        rel_pos_slice=lambda i0, sz: model.rel_pos_encoding_slice(f, i0, sz),
    )
    assert prep_otf.pair_biases is None
    assert prep_otf.pair_z is not None

    x_noisy = jnp.asarray(rng.normal(0.0, 1.0, (n_atoms, 3)), jnp.float32)
    t_hat = jnp.asarray(1.2, jnp.float32)
    den_hoist = dm.denoise(prep_hoist, atoms, inp_full.s_inputs, inp_full.token_mask, x_noisy, t_hat)
    den_otf = dm.denoise(prep_otf, atoms, inp_full.s_inputs, inp_full.token_mask, x_noisy, t_hat)
    np.testing.assert_allclose(np.asarray(den_otf), np.asarray(den_hoist), atol=1e-5, rtol=1e-5)

    # 5. ConfidenceHead: on-the-fly rel/bonds + fused distance + streaming pae/pde/tm_expected.
    head = model.confidence_head
    assert head is not None
    intra = jnp.asarray(intra_token_index(np.asarray(atoms.atom_to_token)))
    out_ref = head(
        inp_full.s_inputs,
        z_hoist,
        x_noisy,
        f["distogram_atom_idx"],
        inp_full.token_mask,
        atoms.atom_to_token,
        intra,
        inp_full.relpos,
        inp_full.token_bonds,
        kernel="xla",
    )
    ref_tm = _tm_expected_jax(out_ref["pae_logits"], inp_full.token_mask)
    out_stream = head(
        inp_full.s_inputs,
        z_hoist,
        x_noisy,
        f["distogram_atom_idx"],
        inp_full.token_mask,
        atoms.atom_to_token,
        intra,
        rel_pos_slice=lambda i0, sz: model.rel_pos_encoding_slice(f, i0, sz),
        bonds_slice=lambda i0, sz: model.token_bonds_encoding_slice(f, i0, sz),
        kernel="xla",
        keep_logits=False,
        compute_tm_expected=True,
    )
    assert "pae_logits" not in out_stream
    assert "pde_logits" not in out_stream
    np.testing.assert_allclose(np.asarray(out_stream["pae"]), np.asarray(out_ref["pae"]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_stream["pde"]), np.asarray(out_ref["pde"]), atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(out_stream["plddt_per_atom"]), np.asarray(out_ref["plddt_per_atom"]), atol=1e-5
    )
    np.testing.assert_allclose(np.asarray(out_stream["tm_expected"]), np.asarray(ref_tm), atol=1e-5)

    # 6. Verify bf16 trunk return dtype gating via eval_shape.
    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "9999")
    z_bf16_small = eqx.filter_eval_shape(
        lambda m: m.trunk(f, inp_full, lm_states, draws, num_loops=1, lm_dropout=0.2, kernel="xla", precision="bf16"),
        model,
    )
    assert z_bf16_small.dtype == jnp.float32

    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "0")
    z_bf16_large = eqx.filter_eval_shape(
        lambda m: m.trunk(f, inp_no_z, lm_states, draws, num_loops=1, lm_dropout=0.2, kernel="xla", precision="bf16"),
        model,
    )
    assert z_bf16_large.dtype == jnp.bfloat16


def test_esmfold2_esmc_eviction_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    import mufold.models.esmfold2.inference as esm_inf

    tree = {"w": jnp.ones((4, 4), jnp.float32)}
    # Safe no-op on public highpairformer 0.6.0 (no evict_cached_arrays).
    assert not esm_inf._release_device_weights(tree, needed_bytes=100 << 30, n_tokens=6144)

    calls: list[list] = []

    def fake_evict(leaves):
        calls.append(list(leaves))

    # 1. Conditional window (EVICT_ESMC_ABOVE < N <= BF16_PAIR_ABOVE): plenty of VRAM headroom keeps ESMC resident.
    monkeypatch.setenv("MUFOLD_EVICT_ESMC_ABOVE", "1024")
    mock_plenty = SimpleNamespace(
        evict_cached_arrays=fake_evict,
        mem_info=lambda: (160 << 30, 192 << 30),
    )
    monkeypatch.setattr(esm_inf, "load_highpairformer", lambda: mock_plenty, raising=False)
    assert not esm_inf._release_device_weights(tree, needed_bytes=60 << 30, n_tokens=1536)
    assert not calls
    # Above BF16_PAIR_ABOVE (2048), eviction is unconditional regardless of reported free VRAM.
    assert esm_inf._release_device_weights(tree, needed_bytes=60 << 30, n_tokens=6144)
    assert len(calls) == 1
    calls.clear()

    # 2. N <= EVICT_ESMC_ABOVE: never evicts even under tight VRAM; conditional window with tight VRAM evicts.
    mock_tight = SimpleNamespace(
        evict_cached_arrays=fake_evict,
        mem_info=lambda: (10 << 30, 24 << 30),
    )
    monkeypatch.setattr(esm_inf, "load_highpairformer", lambda: mock_tight, raising=False)
    assert not esm_inf._release_device_weights(tree, needed_bytes=60 << 30, n_tokens=1024)
    assert not calls
    assert esm_inf._release_device_weights(tree, needed_bytes=60 << 30, n_tokens=1536)
    assert len(calls) == 1
    calls.clear()

    # 3. N > BF16_PAIR_ABOVE and free < needed: evicts.
    monkeypatch.delenv("MUFOLD_EVICT_ESMC_ABOVE", raising=False)
    assert not esm_inf._release_device_weights(tree, needed_bytes=60 << 30, n_tokens=2048)
    assert esm_inf._release_device_weights(tree, needed_bytes=60 << 30, n_tokens=6144)
    assert len(calls) == 1
    assert len(calls[0]) == 1

    # 4. N > BF16_PAIR_ABOVE without mem_info(): evicts unconditionally.
    calls.clear()
    mock_no_mem = SimpleNamespace(evict_cached_arrays=fake_evict)
    monkeypatch.setattr(esm_inf, "load_highpairformer", lambda: mock_no_mem, raising=False)
    assert esm_inf._release_device_weights(tree, needed_bytes=60 << 30, n_tokens=4096)
    assert len(calls) == 1


# --------------------------------------------------------------------------------------
# Phase D: opendde
# --------------------------------------------------------------------------------------


def test_opendde_distogram_head_row_chunk_parity() -> None:
    from mufold.nn.alphafold3.heads import DistogramHead

    head = _init_random(DistogramHead(key=KEY, c_z=16, no_bins=12), seed=31)
    rng = np.random.default_rng(32)
    z3 = jnp.asarray(rng.normal(0.0, 1.0, (11, 11, 16)), jnp.float32)
    z4 = jnp.asarray(rng.normal(0.0, 1.0, (2, 11, 11, 16)), jnp.float32)
    np.testing.assert_allclose(np.asarray(head(z3, row_chunk=3)), np.asarray(head(z3, row_chunk=64)), atol=1e-6)
    np.testing.assert_allclose(np.asarray(head(z4, row_chunk=3)), np.asarray(head(z4, row_chunk=64)), atol=1e-6)

    z_bf16 = z3.astype(jnp.bfloat16)
    np.testing.assert_allclose(
        np.asarray(head(z_bf16, row_chunk=3)), np.asarray(head(z_bf16.astype(jnp.float32), row_chunk=64)), atol=1e-6
    )


def test_opendde_split_expand_and_offload_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    import mufold.models.opendde.inference as od_inf
    from mufold.models.opendde.config import ModelConfig, StageConfig
    from mufold.models.opendde.model.opendde import OpenDDE
    from mufold.nn.alphafold3.sampler import SamplerConfig

    cfg = ModelConfig(
        c_s=32,
        c_z=32,
        c_s_inputs=73,
        c_atom=8,
        c_atompair=4,
        c_token=8,
        n_blocks=1,
        n_heads=4,
        c_m=8,
        msa_n_blocks=1,
        template_c=32,
        template_n_blocks=1,
        refiner_n_blocks=1,
        refiner_n_heads=4,
        confidence_n_blocks=1,
        diffusion_c_token=32,
        c_z_pair_diffusion=8,
        atom_encoder=StageConfig(1, 2),
        atom_decoder=StageConfig(1, 2),
        diffusion_transformer=StageConfig(1, 4),
    )
    model = _init_random(eqx.filter_eval_shape(OpenDDE, cfg, key=KEY), seed=33)

    n_tok = 6
    n_struct = 12
    n_atom = 32
    rng = np.random.default_rng(34)
    parent = np.repeat(np.arange(n_tok, dtype=np.int32), 2)
    atom_to_tok = np.clip(np.arange(n_atom, dtype=np.int32) % n_tok, 0, n_tok - 1)
    atom_to_struct = np.clip(np.arange(n_atom, dtype=np.int32) % n_struct, 0, n_struct - 1)
    residue_batch = {
        "ref_pos": jnp.asarray(rng.normal(0.0, 1.0, (n_atom, 3)), jnp.float32),
        "ref_charge": jnp.zeros((n_atom,), jnp.float32),
        "ref_mask": jnp.ones((n_atom,), jnp.float32),
        "ref_element": jnp.zeros((n_atom, 128), jnp.float32),
        "ref_atom_name_chars": jnp.zeros((n_atom, 4, 64), jnp.float32),
        "d_lm": jnp.zeros((1, 32, 128, 3), jnp.float32),
        "v_lm": jnp.zeros((1, 32, 128, 1), jnp.float32),
        "atom_to_token_idx": jnp.asarray(atom_to_tok),
        "restype": jnp.zeros((n_tok, 32), jnp.float32),
        "profile": jnp.zeros((n_tok, 32), jnp.float32),
        "deletion_mean": jnp.zeros((n_tok,), jnp.float32),
        "token_bonds": jnp.zeros((n_tok, n_tok), jnp.float32),
        "asym_id": jnp.zeros((n_tok,), jnp.int32),
        "residue_index": jnp.arange(n_tok, dtype=jnp.int32),
        "entity_id": jnp.zeros((n_tok,), jnp.int32),
        "token_index": jnp.arange(n_tok, dtype=jnp.int32),
        "sym_id": jnp.zeros((n_tok,), jnp.int32),
    }
    structural = {
        "parent_residue_idx": jnp.asarray(parent),
        "subtoken_role_id": jnp.tile(jnp.asarray([0, 1], jnp.int32), n_tok),
        "asym_id": residue_batch["asym_id"],
        "structural_polymer_type": jnp.zeros((n_struct,), jnp.int32),
        "prev_parent_residue_idx": jnp.maximum(jnp.asarray(parent) - 1, 0),
        "next_parent_residue_idx": jnp.minimum(jnp.asarray(parent) + 1, n_tok - 1),
    }
    atom_keys = ("ref_pos", "ref_charge", "ref_mask", "ref_element", "ref_atom_name_chars", "d_lm", "v_lm")
    structural_batch = {
        **{k: residue_batch[k] for k in atom_keys},
        "atom_to_token_idx": jnp.asarray(atom_to_struct),
        "asym_id": residue_batch["asym_id"][parent],
        "residue_index": residue_batch["residue_index"][parent],
        "entity_id": residue_batch["entity_id"][parent],
        "token_index": jnp.arange(n_struct, dtype=jnp.int32),
        "sym_id": residue_batch["sym_id"][parent],
    }
    rep_atoms = jnp.arange(n_tok, dtype=jnp.int32)
    tokatom = jnp.zeros((n_atom,), jnp.int32)
    sampler = SamplerConfig(num_steps=2, num_samples=1)

    od_inf.compilation_cache.clear()
    monkeypatch.setenv("MUFOLD_SPLIT_EXPAND_ABOVE", "9999")
    monkeypatch.setenv("MUFOLD_OFFLOAD_DISTOGRAM_ABOVE", "9999")
    c_ref, conf_ref, d_ref, _ = od_inf._forward(
        model,
        residue_batch,
        structural,
        structural_batch,
        None,
        None,
        rep_atoms,
        tokatom,
        KEY,
        n_token=n_tok,
        n_cycle=1,
        sampler=sampler,
        role_pairs=(0, 1, 2, 3),
        trimul_kernel="xla",
        triattn_kernel="xla",
        precision="fp32",
    )

    od_inf.compilation_cache.clear()
    monkeypatch.setenv("MUFOLD_SPLIT_EXPAND_ABOVE", "0")
    monkeypatch.setenv("MUFOLD_OFFLOAD_DISTOGRAM_ABOVE", "0")
    c_split, conf_split, d_split, _ = od_inf._forward(
        model,
        residue_batch,
        structural,
        structural_batch,
        None,
        None,
        rep_atoms,
        tokatom,
        KEY,
        n_token=n_tok,
        n_cycle=1,
        sampler=sampler,
        role_pairs=(0, 1, 2, 3),
        trimul_kernel="xla",
        triattn_kernel="xla",
        precision="fp32",
    )
    np.testing.assert_allclose(np.asarray(c_split), np.asarray(c_ref), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(d_split), np.asarray(d_ref), atol=1e-6)
    np.testing.assert_allclose(np.asarray(conf_split.plddt), np.asarray(conf_ref.plddt), atol=1e-5)
    np.testing.assert_allclose(np.asarray(conf_split.pae), np.asarray(conf_ref.pae), atol=1e-5)
    np.testing.assert_allclose(np.asarray(conf_split.pde), np.asarray(conf_ref.pde), atol=1e-5)

    # Verify structural expansion + diffusion pair_z stay in bf16 under autocast(bf16), even from fp32 z_trunk!
    with autocast(jnp.bfloat16):
        monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "0")
        trunk_bf16 = eqx.filter_eval_shape(
            lambda m: m.embed_trunk(residue_batch, n_token=n_tok, n_cycle=1, trimul_kernel="xla", triattn_kernel="xla"),
            model,
        )
        assert trunk_bf16.z.dtype == jnp.bfloat16
        exp_bf16, bias_bf16 = eqx.filter_eval_shape(
            lambda m, t: m.expand_structural_init(t, structural, role_pairs=(0, 1, 2, 3)),
            model,
            trunk_bf16,
        )
        assert exp_bf16.z.dtype == jnp.bfloat16
        assert bias_bf16.dtype == jnp.bfloat16
        fp32_struct_z = jax.ShapeDtypeStruct(exp_bf16.z.shape, jnp.float32)
        pair_z_from_fp32 = eqx.filter_eval_shape(
            lambda m, ez: m.diffusion_module.diffusion_conditioning.prepare_pair(structural_batch, ez),
            model,
            fp32_struct_z,
        )
        assert pair_z_from_fp32.dtype == jnp.bfloat16
        conf_bf16_preds = eqx.filter_eval_shape(
            lambda m, t: m.confidence_head(
                t.s_inputs,
                t.s,
                t.z,
                jnp.zeros((n_tok, 3), jnp.float32),
                residue_batch["atom_to_token_idx"],
                tokatom,
                trimul_kernel="xla",
                triattn_kernel="xla",
            ),
            model,
            trunk_bf16,
        )
        assert conf_bf16_preds.pae is not None
        assert conf_bf16_preds.pae.dtype == jnp.bfloat16
        assert conf_bf16_preds.pde is not None
        assert conf_bf16_preds.pde.dtype == jnp.bfloat16
        assert conf_bf16_preds.plddt is not None
        assert conf_bf16_preds.plddt.dtype == jnp.float32

    # Window-chunked AtomAttentionEncoder.prepare_cache, row-chunked initial_pair/_recycle_pair_z, and ConfidenceHead.
    from mufold.models.opendde.model.opendde import _recycle_pair_z
    from mufold.nn.alphafold3.confidence import prepare_summary_inputs

    s_init0 = model.embed_inputs(residue_batch, n_tok).s_init
    zi_full = model.initial_pair(s_init0, residue_batch)
    zi_chk = model.initial_pair(s_init0, residue_batch, row_chunk=2)
    np.testing.assert_allclose(np.asarray(zi_chk), np.asarray(zi_full), atol=1e-6)
    z_cyc_in = jnp.asarray(rng.normal(0.0, 0.5, zi_full.shape), jnp.float32)
    np.testing.assert_allclose(
        np.asarray(
            _recycle_pair_z(zi_full, z_cyc_in, model.layernorm_z_cycle, model.linear_no_bias_z_cycle, row_chunk=2)
        ),
        np.asarray(_recycle_pair_z(zi_full, z_cyc_in, model.layernorm_z_cycle, model.linear_no_bias_z_cycle)),
        atol=1e-6,
    )

    pair_z_f32 = jnp.asarray(rng.normal(0.0, 0.5, (n_struct, n_struct, 8)), jnp.float32)
    aae = model.diffusion_module.atom_attention_encoder
    cache_args = tuple(structural_batch[k] for k in (*atom_keys, "atom_to_token_idx"))
    p_full, c_full = aae.prepare_cache(*cache_args, z=pair_z_f32, window_chunk=64)
    p_chk, c_chk = aae.prepare_cache(*cache_args, z=pair_z_f32, window_chunk=1)
    np.testing.assert_allclose(np.asarray(p_chk), np.asarray(p_full), atol=1e-6)
    np.testing.assert_allclose(np.asarray(c_chk), np.asarray(c_full), atol=1e-6)

    ch = model.confidence_head
    ch_args = (
        jnp.asarray(rng.normal(0.0, 0.5, (n_tok, 73)), jnp.float32),
        jnp.asarray(rng.normal(0.0, 0.5, (n_tok, 32)), jnp.float32),
        jnp.asarray(rng.normal(0.0, 0.5, (n_tok, n_tok, 32)), jnp.float32),
        jnp.asarray(rng.normal(0.0, 3.0, (n_tok, 3)), jnp.float32),
        residue_batch["atom_to_token_idx"],
        tokatom,
    )
    cp_full = ch(*ch_args, trimul_kernel="xla", triattn_kernel="xla", row_chunk=64)
    cp_chk = ch(*ch_args, trimul_kernel="xla", triattn_kernel="xla", row_chunk=2)
    for attr in ("plddt", "pae", "pde", "resolved"):
        np.testing.assert_allclose(
            np.asarray(getattr(cp_chk, attr)), np.asarray(getattr(cp_full, attr)), atol=1e-5, rtol=1e-5
        )
    assert cp_full.pae is not None
    assert cp_full.pde is not None
    assert cp_full.plddt is not None
    _, _, bf16_scores = prepare_summary_inputs(
        distogram=d_ref,
        plddt=cp_full.plddt[None],
        pae=cp_full.pae[None].astype(jnp.bfloat16),
        pde=cp_full.pde[None].astype(jnp.bfloat16),
        coords=c_ref,
        asym_id=np.zeros(n_tok, np.int32),
        contact_mask=np.ones(d_ref.shape[-1], bool),
    )
    assert len(bf16_scores) == 1

    # Verify split_expand calls call_consuming(args_list) across expand_init, refine_cond, sample, and confidence.
    consumed_sizes: list[int] = []
    orig_execs = od_inf._executables

    def wrapped_execs(*a, **kw):
        stages = list(orig_execs(*a, **kw))
        for idx in (1, 2, 3, 4):
            orig_stage = stages[idx]

            class ConsumingStage:
                def __init__(self, fn):
                    self._fn = fn

                def __call__(self, *args):
                    return self._fn(*args)

                def call_consuming(self, args_list: list):
                    consumed_sizes.append(len(args_list))
                    copied = tuple(args_list)
                    args_list.clear()
                    return self._fn(*copied)

            stages[idx] = ConsumingStage(orig_stage)
        return tuple(stages)

    monkeypatch.setattr(od_inf, "_executables", wrapped_execs)
    c_cons, _, _, _ = od_inf._forward(
        model,
        residue_batch,
        structural,
        structural_batch,
        None,
        None,
        rep_atoms,
        tokatom,
        KEY,
        n_token=n_tok,
        n_cycle=1,
        sampler=sampler,
        role_pairs=(0, 1, 2, 3),
        trimul_kernel="xla",
        triattn_kernel="xla",
        precision="fp32",
    )
    assert consumed_sizes == [3, 5, 6, 8]
    np.testing.assert_allclose(np.asarray(c_cons), np.asarray(c_ref), atol=1e-5, rtol=1e-5)


# --------------------------------------------------------------------------------------
# Phase E: bioemu2
# --------------------------------------------------------------------------------------


def test_bioemu2_row_chunked_and_otf_relpos_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    from mufold.models.bioemu2.config import tiny_config
    from mufold.models.bioemu2.data import Job, Protein, features_for_job
    from mufold.models.bioemu2.model import BioEmu2
    from mufold.models.bioemu2.model.bioemu2 import DistogramModule
    from mufold.models.bioemu2.model.diffusion import PairwiseConditioning as Be2PairwiseConditioning
    from mufold.models.bioemu2.model.layers import FusedRelativePositionEncoder
    from mufold.models.bioemu2.model.trunk import ContactConditioning, MethodConditioning
    from mufold.models.bioemu2.predict import compilation_cache, predict

    cfg = tiny_config()
    n = 11
    rng = np.random.default_rng(41)
    feats = {
        "asym_id": jnp.asarray([0] * 5 + [1] * (n - 5), jnp.int32),
        "entity_id": jnp.asarray([0] * 5 + [1] * (n - 5), jnp.int32),
        "residue_index": jnp.concatenate([jnp.arange(5), jnp.arange(n - 5)]).astype(jnp.int32),
        "sym_id": jnp.zeros((n,), jnp.int32),
        "token_pad_mask": jnp.ones((n,), jnp.bool_),
        "contact_conditioning": jnp.asarray(rng.uniform(0.0, 1.0, (n, n, 5)), jnp.float32),
        "contact_threshold": jnp.asarray(rng.uniform(4.0, 20.0, (n, n)), jnp.float32),
        "method_feature": jnp.full((n,), 4, jnp.int32),
    }
    z = jnp.asarray(rng.normal(0.0, 1.0, (n, n, cfg.token_z)), jnp.float32)

    rel = _init_random(FusedRelativePositionEncoder(cfg.token_z, key=KEY, r_max=cfg.r_max, s_max=cfg.s_max), seed=42)
    rel_full = rel(feats, row_chunk=64)
    np.testing.assert_array_equal(np.asarray(rel(feats, row_chunk=3)), np.asarray(rel_full))
    np.testing.assert_array_equal(np.asarray(rel.row_slice(feats, 2, 4)), np.asarray(rel_full[2:6]))

    cc = _init_random(ContactConditioning(cfg.token_z, key=KEY), seed=43)
    np.testing.assert_allclose(np.asarray(cc(feats, row_chunk=3)), np.asarray(cc(feats, row_chunk=64)), atol=1e-6)

    mc = _init_random(MethodConditioning(cfg.token_s, cfg.token_z, key=KEY, embed_into_pairs=True), seed=44)
    s_full, zm_full = mc(feats, row_chunk=64)
    s_chk, zm_chk = mc(feats, row_chunk=3)
    np.testing.assert_array_equal(np.asarray(s_chk), np.asarray(s_full))
    np.testing.assert_array_equal(np.asarray(zm_chk), np.asarray(zm_full))

    disto = _init_random(DistogramModule(cfg.token_z, cfg.num_bins_distogram, key=KEY), seed=45)
    np.testing.assert_array_equal(np.asarray(disto(z, row_chunk=3)), np.asarray(disto(z, row_chunk=64)))

    pw = _init_random(Be2PairwiseConditioning(cfg, key=KEY), seed=46)
    pw_ref = pw(z, rel_full, row_chunk=64)
    pw_otf = pw(z, None, rel_pos_slice=lambda i0, sz: rel.row_slice(feats, i0, sz), row_chunk=3)
    np.testing.assert_allclose(np.asarray(pw_otf), np.asarray(pw_ref), atol=1e-6)

    # Full BioEmu2 static context (relpos=None) + predict with distogram offload parity.
    model = _init_random(BioEmu2(cfg, key=KEY), seed=47)
    job = Job("be2_parity", [Protein("GW", ids="A"), Protein("DC", ids="B")])
    jfeats = features_for_job(job, window_size=cfg.atoms_per_window_queries)
    dev_feats = jax.tree.map(jnp.asarray, jfeats.features)
    trunk = model.trunk(dev_feats, recycling_steps=0, kernel="xla")
    ctx_ref = model.compute_static_context(dev_feats, trunk)
    trunk_no_rel = eqx.tree_at(lambda t: t.relative_position_encoding, trunk, None)
    ctx_otf = model.compute_static_context(dev_feats, trunk_no_rel)
    np.testing.assert_allclose(np.asarray(ctx_otf.z), np.asarray(ctx_ref.z), atol=1e-6)

    compilation_cache.clear()
    monkeypatch.setenv("MUFOLD_OFFLOAD_DISTOGRAM_ABOVE", "9999")
    res_ref = predict(model, job, key=7, sampling_steps=2, num_samples=1, kernel="xla", precision="fp32")
    compilation_cache.clear()
    monkeypatch.setenv("MUFOLD_OFFLOAD_DISTOGRAM_ABOVE", "0")
    res_off = predict(model, job, key=7, sampling_steps=2, num_samples=1, kernel="xla", precision="fp32")
    np.testing.assert_allclose(np.asarray(res_off.coordinates), np.asarray(res_ref.coordinates), atol=1e-6)
    np.testing.assert_allclose(np.asarray(res_off.distogram_logits), np.asarray(res_ref.distogram_logits), atol=1e-6)

    # Row-chunked z_recycle, recomputed z_init, in-place OPM, uint8 contact_conditioning, and bf16 pair carry gating.
    from mufold.models.bioemu2.model.trunk import OuterProductMeanVanilla
    from mufold.models.bioemu2.model.trunk import _recycle_pair as be2_recycle_pair
    from mufold.models.bioemu2.predict import _inputs as be2_inputs

    _, _, dev_in_feats, *_ = be2_inputs(model, job, sampling_steps=2, kernel="xla", precision="fp32")
    assert dev_in_feats["contact_conditioning"].dtype == jnp.uint8
    cc_oh = np.zeros((n, n, 5), dtype=np.uint8)
    cc_oh[:, :, 0] = 1
    cc_oh[0, 1] = [0, 0, 1, 0, 0]
    np.testing.assert_allclose(
        np.asarray(cc(feats | {"contact_conditioning": jnp.asarray(cc_oh)}, row_chunk=3)),
        np.asarray(cc(feats | {"contact_conditioning": jnp.asarray(cc_oh, jnp.float32)}, row_chunk=64)),
        atol=1e-6,
    )

    monkeypatch.setenv("MUFOLD_RECOMPUTE_Z_INIT_ABOVE", "9999")
    tr_mat = model.trunk(dev_feats, recycling_steps=1, kernel="xla")
    monkeypatch.setenv("MUFOLD_RECOMPUTE_Z_INIT_ABOVE", "0")
    tr_rec = model.trunk(dev_feats, recycling_steps=1, kernel="xla")
    np.testing.assert_allclose(np.asarray(tr_rec.single), np.asarray(tr_mat.single), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(tr_rec.pair), np.asarray(tr_mat.pair), atol=1e-5, rtol=1e-5)

    opm_be2 = _init_random(OuterProductMeanVanilla(cfg.msa_s, 16, cfg.token_z, key=KEY), seed=48)
    m_be2 = jnp.asarray(rng.normal(0.0, 0.5, (3, n, cfg.msa_s)), jnp.float32)
    mk_be2 = jnp.ones((3, n), jnp.bool_)
    np.testing.assert_allclose(
        np.asarray(opm_be2(m_be2, mk_be2, z_acc=z, row_chunk=3)),
        np.asarray(z + opm_be2(m_be2, mk_be2, row_chunk=64)),
        atol=1e-5,
    )

    seq = model.sequence_embedder
    z_a = jnp.asarray(rng.normal(0.0, 1.0, (n, n, cfg.token_z)), jnp.float32)
    z_b = jnp.asarray(rng.normal(0.0, 1.0, (n, n, cfg.token_z)), jnp.float32)
    rec_full = be2_recycle_pair(z_a, z_b, seq.z_norm, seq.z_recycle, row_chunk=64)
    rec_chk = be2_recycle_pair(z_a, z_b, seq.z_norm, seq.z_recycle, row_chunk=3)
    rec_otf = be2_recycle_pair(
        None,
        z_b,
        seq.z_norm,
        seq.z_recycle,
        init_pair_slab=lambda i0, sz: jax.lax.dynamic_slice_in_dim(z_a, i0, sz, axis=0),
        row_chunk=3,
    )
    np.testing.assert_allclose(np.asarray(rec_chk), np.asarray(rec_full), atol=1e-6)
    np.testing.assert_allclose(np.asarray(rec_otf), np.asarray(rec_full), atol=1e-6)

    with autocast(jnp.bfloat16):
        monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "9999")
        out_fp32 = eqx.filter_eval_shape(lambda m: m.trunk(dev_feats, recycling_steps=1, kernel="xla"), model)
        assert out_fp32.pair.dtype == jnp.float32

        monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "0")
        out_bf16 = eqx.filter_eval_shape(lambda m: m.trunk(dev_feats, recycling_steps=1, kernel="xla"), model)
        assert out_bf16.pair.dtype == jnp.bfloat16
        assert out_bf16.relative_position_encoding is None

        out_fp32_res = eqx.filter_eval_shape(
            lambda m: m.trunk(dev_feats, recycling_steps=1, kernel="xla", fp32_residuals=True), model
        )
        assert out_fp32_res.pair.dtype == jnp.float32
