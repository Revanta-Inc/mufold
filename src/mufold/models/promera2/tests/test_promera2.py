import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax
from safetensors.numpy import save_file

from mufold.convert import load_weights, tree_keys
from mufold.design import BinderTargetIPSAE, BinderTargetPAE, EvaluationOptions, IPTMLoss, batch_value_and_grad
from mufold.job import Assembly, Ligand, Protein
from mufold.models.promera2 import CATALOG, features_for_job, load_model, predict
from mufold.models.promera2.config import promera2_config
from mufold.models.promera2.convert import convert_all, convert_checkpoint
from mufold.models.promera2.data.esmc import (
    ESMC_CLS_TOKEN_ID,
    ESMC_EOS_TOKEN_ID,
    ESMC_MASK_TOKEN_ID,
    ESMC_PAD_TOKEN_ID,
    ESMC_SEQUENCE_TOKEN_IDS,
    featurize_esmc_input,
)
from mufold.models.promera2.data.features import build_structure, pad_features
from mufold.models.promera2.design import Promera2DesignLoss
from mufold.models.promera2.design_features import Promera2DesignFeatures
from mufold.models.promera2.model import Promera2Model
from mufold.models.promera2.model.rope import apply_atom_3d_rope, build_atom_3d_rope, masked_3d_rope
from mufold.models.promera2.model.transformers import AtomTransformer, DiffusionTransformer, RoPEPair
from mufold.models.promera2.tests._tiny import needs_store, small_templates, tiny_config, tiny_model
from mufold.nn.atoms import single_to_keys
from mufold.tests._helpers import randomize_tree

_ = small_templates  # pytest fixture imported from promera


def test_full_model_has_exact_1756_checkpoint_keys():
    shape = eqx.filter_eval_shape(Promera2Model, promera2_config(), key=jax.random.key(0))
    keys = dict(tree_keys(shape))
    assert len(keys) == 1756
    assert keys["input_embedder.anti_epitope_embedding.weight"].shape == (2, 384)
    assert keys["esmc_pair_embedder.language_model.base_z_combine"].shape == (81,)
    assert keys["esmc_pair_embedder.language_model.base_z_linear.1.weight"].shape == (256, 2560)
    assert keys["pairformer_module.layers.0.transition_z.fc12.weight"].shape == (2048, 256)
    assert keys["pairformer_module.layers.47.transition_z.fc3.weight"].shape == (256, 1024)
    assert keys["structure_module.score_model.single_conditioner.single_embed.weight"].shape == (768, 454)
    assert keys["structure_module.score_model.token_transformer.layers.0.adaln.s_affine.weight"].shape == (1536, 768)
    assert keys["structure_module.score_model.token_transformer.layers.0.adaln.s_scale_bias"].shape == (768,)
    assert keys["structure_module.score_model.token_transformer.layers.0.pair_bias_attn.proj_qkvg.weight"].shape == (
        3072,
        768,
    )
    assert keys["structure_module.score_model.token_transformer.layers.0.transition.input_projection.weight"].shape == (
        3072,
        768,
    )
    assert keys["trunk_confidence_module.to_pae_logits.weight"].shape == (64, 256)
    assert keys["sm_confidence_module.to_pae_logits.weight"].shape == (64, 256)
    assert keys["sm_confidence_module.dist_bin_pairwise_embed.weight"].shape == (64, 256)
    assert not any("tri_att" in k for k in keys)
    assert not any("s_init" in k or "s_recycle" in k for k in keys)
    assert not any("to_plddt" in k or "to_pde" in k for k in keys)


def test_3d_rope_translation_invariance_and_masking():
    key = jax.random.key(0)
    k1, k2, k3 = jax.random.split(key, 3)
    pos = jax.random.normal(k1, (2, 16, 3), dtype=jnp.float32) * 5.0
    mask = jnp.ones((2, 16), dtype=bool).at[:, 12:].set(False)
    cos, sin = masked_3d_rope(
        pos,
        mask,
        head_dim=32,
        spatial_pairs_per_axis=4,
        spatial_base_frequency=100.0,
        spatial_frequency_scale=100.53096491487338,
    )
    np.testing.assert_allclose(np.asarray(cos[:, 12:]), 1.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(sin[:, 12:]), 0.0, atol=0.0)

    # Constant shift on valid positions leaves centered RoPE unchanged (modulo FP32 cancellation at high frequency).
    shift = jnp.array([0.25, -0.5, 0.375], dtype=jnp.float32)
    cos2, sin2 = masked_3d_rope(
        pos + shift,
        mask,
        head_dim=32,
        spatial_pairs_per_axis=4,
        spatial_base_frequency=100.0,
        spatial_frequency_scale=100.53096491487338,
    )
    np.testing.assert_allclose(np.asarray(cos2), np.asarray(cos), atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(np.asarray(sin2), np.asarray(sin), atol=2e-4, rtol=2e-4)

    # Rotation preserves Euclidean norm and inner products on valid queries/keys.
    q = jax.random.normal(k2, (2, 16, 4, 32), dtype=jnp.float32)
    k = jax.random.normal(k3, (2, 16, 4, 32), dtype=jnp.float32)
    q_rot = apply_atom_3d_rope(q, cos, sin)
    k_rot = apply_atom_3d_rope(k, cos, sin)
    np.testing.assert_allclose(
        np.asarray(jnp.linalg.norm(q_rot, axis=-1)), np.asarray(jnp.linalg.norm(q, axis=-1)), atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(np.asarray(q_rot[:, 12:]), np.asarray(q[:, 12:]), atol=0.0)
    np.testing.assert_allclose(np.asarray(k_rot[:, 12:]), np.asarray(k[:, 12:]), atol=0.0)

    with pytest.raises(ValueError, match="even head_dim"):
        build_atom_3d_rope(pos, 15, spatial_pairs_per_axis=2, spatial_base_frequency=100.0, spatial_frequency_scale=1.0)


def test_convert_checkpoint_and_convert_all_shard_and_reload(tmp_path):
    model = tiny_model(esmc=False)
    raw_dir = tmp_path / "upstream"
    raw_path = raw_dir / CATALOG["promera2_score_a52k"].upstream_file
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: np.asarray(v) for k, v in tree_keys(model)}, str(raw_path))

    limit = 64 * 1024  # force multiple small shards (< 512 MiB contract scales identically)
    dest = tmp_path / "sharded" / "promera2_tiny.safetensors"
    index_path = convert_checkpoint(raw_path, dest, max_shard_bytes=limit, verify=True)

    assert index_path.name == "promera2_tiny.safetensors.index.json"
    index = json.loads(index_path.read_text())
    assert index["metadata"]["format"] == "promera2-jax/v1"
    shards = sorted(set(index["weight_map"].values()))
    assert len(shards) >= 2
    assert all((index_path.parent / shard).stat().st_size <= limit for shard in shards)

    reloaded = load_model(index_path, config=tiny_config(), esmc=None, stacked=False, cache=False).result()
    for (k_orig, v_orig), (k_new, v_new) in zip(tree_keys(model), tree_keys(reloaded), strict=True):
        assert k_orig == k_new
        np.testing.assert_array_equal(np.asarray(v_orig), np.asarray(v_new))

    # Reload via raw load_weights verifies unstacked/exact leaf roundtrip.
    shape = eqx.filter_eval_shape(Promera2Model, tiny_config(), key=jax.random.key(0))
    direct = load_weights(shape, index_path)
    assert len(list(tree_keys(direct))) == len(list(tree_keys(model)))

    # convert_all dispatches from a local mirror and rejects unknown checkpoint names.
    dest_dir = tmp_path / "all_out"
    written = convert_all(
        dest_dir, source_root=raw_dir, names=("promera2_score_a52k",), max_shard_bytes=limit, verify=False
    )
    assert list(written) == ["promera2_score_a52k"]
    assert written["promera2_score_a52k"] == dest_dir / "promera2_score_a52k.safetensors.index.json"
    with pytest.raises(ValueError, match="unknown promera2 checkpoint"):
        convert_all(dest_dir, source_root=raw_dir, names=("unknown_ckpt",))


def test_diffusion_transformers_use_fused_hpf_kernels_and_match_reference(monkeypatch):
    from mufold.models.promera2.model import transformers as tr_mod

    # 1. Packed token transformer: folded conditioning + hpf_dt_pre_attn + hpf_dt_post_attn_ffn_0 + pair_bias_projection
    k = jax.random.split(jax.random.key(7), 8)
    tok = randomize_tree(
        DiffusionTransformer(
            depth=2, heads=4, dim=64, dim_single_cond=64, dim_pairwise=16, packed_projection=True, key=k[0]
        ),
        k[1],
        scale=0.1,
    )
    S, M = 2, 12
    a = jax.random.normal(k[2], (S, M, 64), jnp.float32)
    s = jax.random.normal(k[3], (1, M, 64), jnp.float32)
    z = jax.random.normal(k[4], (M, M, 16), jnp.float32)
    mask = (jnp.arange(M) < 9).astype(jnp.float32)
    pos = jax.random.normal(k[5], (S, M, 3), jnp.float32)
    cos, sin = masked_3d_rope(
        pos,
        jnp.broadcast_to(mask.astype(bool)[None], (S, M)),
        head_dim=16,
        spatial_pairs_per_axis=2,
        spatial_base_frequency=100.0,
        spatial_frequency_scale=1.0,
    )
    rope = RoPEPair(cos, sin, cos, sin)

    pbp_calls = 0
    orig_pbp = hpf_jax.pair_bias_projection

    def spy_pbp(*args, **kwargs):
        nonlocal pbp_calls
        pbp_calls += 1
        return orig_pbp(*args, **kwargs)

    monkeypatch.setattr(hpf_jax, "pair_bias_projection", spy_pbp)
    biases = hpf_jax.prepare_attention_bias(tok.pair_biases(z), mask[None, None, None, :], neg_inf=-1e6)
    assert pbp_calls == 2

    dt_calls = {"pre": 0, "post": 0}
    orig_pre, orig_post = tr_mod.hpf_dt_pre_attn, tr_mod.hpf_dt_post_attn_ffn_0

    def spy_pre(*args, **kwargs):
        dt_calls["pre"] += 1
        return orig_pre(*args, **kwargs)

    def spy_post(*args, **kwargs):
        dt_calls["post"] += 1
        return orig_post(*args, **kwargs)

    monkeypatch.setattr(tr_mod, "hpf_dt_pre_attn", spy_pre)
    monkeypatch.setattr(tr_mod, "hpf_dt_post_attn_ffn_0", spy_post)

    got_tok = tok(a, s, biases, mask, rope, bias_includes_mask=True)
    assert dt_calls == {"pre": 1, "post": 1}
    ref_tok = a.astype(jnp.float32)
    for i, layer in enumerate(tok.layers):
        ref_tok = layer(ref_tok, s, biases[i], mask, rope, bias_includes_mask=True)
    np.testing.assert_allclose(np.asarray(got_tok), np.asarray(ref_tok), atol=1e-5, rtol=1e-5)

    # 2. AtomTransformer: hpf_dt_pre_attn + windowed_biased_attention + hpf_dt_post_attn_ffn_0
    W, H, N = 8, 16, 24
    atom_tr = randomize_tree(
        AtomTransformer(W, H, dim=64, dim_single_cond=64, dim_pairwise=16, depth=2, heads=2, key=k[6]),
        k[7],
        scale=0.1,
    )
    q = jax.random.normal(jax.random.key(11), (S, N, 64), jnp.float32)
    c_atom = jax.random.normal(jax.random.key(12), (N, 64), jnp.float32)
    p = jax.random.normal(jax.random.key(13), (N // W, W, H, 16), jnp.float32)
    atom_mask = (jnp.arange(N) < 20).astype(jnp.float32)
    atom_pos = jax.random.normal(jax.random.key(14), (S, N, 3), jnp.float32)
    atom_rope = masked_3d_rope(
        atom_pos,
        jnp.broadcast_to(atom_mask.astype(bool)[None], (S, N)),
        head_dim=32,
        spatial_pairs_per_axis=4,
        spatial_base_frequency=100.0,
        spatial_frequency_scale=1.0,
    )
    atom_biases = atom_tr.pair_biases(p)
    raw_conds = atom_tr.conditions(c_atom, apply_sigmoid=False)
    sig_conds = atom_tr.conditions(c_atom, apply_sigmoid=True)

    ref_atom = q.reshape(S, N // W, W, 64).astype(jnp.float32)
    mask_w = atom_mask.reshape(N // W, W)

    def to_keys(x):
        return single_to_keys(x.reshape(*x.shape[:-3], N, x.shape[-1]), W, H)

    win_rope = RoPEPair(
        atom_rope[0].reshape(S, N // W, W, 16),
        atom_rope[1].reshape(S, N // W, W, 16),
        single_to_keys(atom_rope[0], W, H),
        single_to_keys(atom_rope[1], W, H),
    )
    for i, layer in enumerate(atom_tr.diffusion_transformer.layers):
        c_i = jax.tree.map(lambda x, idx=i: x[idx], sig_conds)
        ref_atom = layer(ref_atom, None, atom_biases[i], mask_w, win_rope, to_keys, c_i)
    ref_atom = ref_atom.reshape(S, N, 64)

    monkeypatch.setattr(hpf_jax, "supports_windowed_biased_attention", lambda _dt, _hd: False)
    got_non_wba = atom_tr(q, None, atom_biases, atom_mask, atom_rope, raw_conds, conditions_are_logits=True)
    np.testing.assert_allclose(np.asarray(got_non_wba[:, :20]), np.asarray(ref_atom[:, :20]), atol=1e-5, rtol=1e-5)

    wba_calls = 0
    orig_wba = hpf_jax.windowed_biased_attention

    def spy_wba(*args, **kwargs):
        nonlocal wba_calls
        wba_calls += 1
        return orig_wba(*args, **kwargs)

    dt_calls["pre"] = dt_calls["post"] = 0
    monkeypatch.setattr(hpf_jax, "supports_windowed_biased_attention", lambda _dt, _hd: True)
    monkeypatch.setattr(hpf_jax, "windowed_biased_attention", spy_wba)
    got_wba = atom_tr(q, None, atom_biases, atom_mask, atom_rope, raw_conds, conditions_are_logits=True)
    assert wba_calls == 1
    assert dt_calls == {"pre": 1, "post": 1}
    np.testing.assert_allclose(np.asarray(got_wba[:, :20]), np.asarray(ref_atom[:, :20]), atol=1e-5, rtol=1e-5)


def test_esmc_featurization_anti_epitopes_and_lm_padding(small_templates):
    del small_templates
    asm = Assembly((Protein("ACXDE", ids="A"), Protein("FG", ids="B")))
    built = features_for_job(asm, rng=np.random.RandomState(0), epitopes={"A": [1]}, anti_epitopes={"B": [2]})
    expected_ids = [
        ESMC_CLS_TOKEN_ID,
        ESMC_SEQUENCE_TOKEN_IDS["A"],
        ESMC_SEQUENCE_TOKEN_IDS["C"],
        ESMC_MASK_TOKEN_ID,  # X -> <mask>
        ESMC_SEQUENCE_TOKEN_IDS["D"],
        ESMC_SEQUENCE_TOKEN_IDS["E"],
        ESMC_EOS_TOKEN_ID,
        ESMC_CLS_TOKEN_ID,
        ESMC_SEQUENCE_TOKEN_IDS["F"],
        ESMC_SEQUENCE_TOKEN_IDS["G"],
        ESMC_EOS_TOKEN_ID,
    ]
    assert built.features["esmc_input_ids"].tolist() == expected_ids
    assert built.features["esmc_sequence_id"].tolist() == [0] * 7 + [1] * 4
    assert built.features["esmc_crop_to_input"].tolist() == [1, 2, 3, 4, 5, 8, 9]
    assert built.features["is_epitope"].tolist() == [1, 0, 0, 0, 0, 0, 0]
    assert built.features["is_anti_epitope"].tolist() == [0, 0, 0, 0, 0, 0, 1]

    # Long-chain windowing leaves tokens outside max_sequence_length unmapped (-1).
    long_asm = Assembly((Protein("ACDEFGHIKL", ids="A"),))
    long_tokens = {
        "restype": np.zeros(10, dtype=np.int64),
        "asym_id": np.zeros(10, dtype=np.int64),
        "is_protein": np.ones(10, dtype=bool),
        "residue_index": np.arange(1, 11, dtype=np.int64),
    }
    windowed = featurize_esmc_input(build_structure(long_asm), long_tokens, max_sequence_length=4)
    assert len(windowed["esmc_input_ids"]) == 6  # <cls> + 4 residues + <eos>
    assert (windowed["esmc_crop_to_input"] >= 0).sum() == 4
    assert (windowed["esmc_crop_to_input"] == -1).sum() == 6

    padded = pad_features(built.features, tokens=12, atoms=64, lm_length=16)
    assert padded["esmc_input_ids"].shape == (16,)
    assert np.all(padded["esmc_input_ids"][11:] == ESMC_PAD_TOKEN_ID)
    assert np.all(padded["esmc_sequence_id"][11:] == -1)
    assert np.all(padded["esmc_crop_to_input"][7:] == -1)

    # Pre-padded LM features must bucket from array length, never shrinking down to real-token count.
    from dataclasses import replace

    from mufold.models.promera2.inference import _prepare_lm_args

    pre_padded = replace(built, features=pad_features(built.features, tokens=12, atoms=64, lm_length=128))
    assert pre_padded.lm_pad_length == 128
    ids, seq_id, tok_idx, _ = _prepare_lm_args(pre_padded)
    assert ids.shape == (128,)
    assert seq_id.shape == (128,)
    assert tok_idx.shape == (12,)


@needs_store
def test_esmc_ligand_only_and_predict_validation():
    lig_job = features_for_job(Assembly((Ligand(smiles="CCO", ids="L"),)), rng=np.random.RandomState(0))
    assert lig_job.features["esmc_input_ids"].tolist() == [ESMC_CLS_TOKEN_ID, ESMC_EOS_TOKEN_ID]
    assert np.all(lig_job.features["esmc_crop_to_input"] == -1)

    fold_only = tiny_model(esmc=False)
    with pytest.raises(ValueError, match="no ESM-C"):
        predict(fold_only, lig_job, kernel="xla", precision="fp32")
    with pytest.raises(ValueError, match="lm_hidden_states must have shape"):
        predict(
            fold_only,
            lig_job,
            lm_hidden_states=np.zeros((1, 1, 1), dtype=np.float32),
            kernel="xla",
            precision="fp32",
        )


@needs_store
def test_design_trunk_confidence_skips_sampling_and_requires_esmc(monkeypatch):
    from mufold.soft import rounded

    asm = Assembly((Protein("DC", ids="T", unpaired_msa=""), Protein("WWW", ids="B", unpaired_msa="")))
    built = features_for_job(asm, rng=np.random.RandomState(0))
    # Defaults match upstream Promera-2: soft restype with grad, detached hard argmax alignment/profile/ESM-C.
    df = Promera2DesignFeatures(
        built.features,
        np.arange(2, 5),
        atom_names=built.host["ref_atom_name"],
    )
    assert df.straight_through == frozenset()
    assert df.detached == frozenset({"alignment", "profile"})
    p = jax.nn.softmax(jax.random.normal(jax.random.key(3), (3, 20)), axis=-1)
    plain_df = Promera2DesignFeatures(
        built.features, np.arange(2, 5), atom_names=built.host["ref_atom_name"], detached=()
    )
    out, out_soft, out_hard = df(p), plain_df(p), plain_df(rounded(p))
    np.testing.assert_allclose(np.asarray(out["restype_probabilities"]), np.asarray(out_soft["restype_probabilities"]))
    np.testing.assert_allclose(np.asarray(out["msa_probabilities"]), np.asarray(out_hard["msa_probabilities"]))
    np.testing.assert_allclose(np.asarray(out["profile"]), np.asarray(out_hard["profile"]))
    for key_name, expect_zero in (("restype_probabilities", False), ("msa_probabilities", True), ("profile", True)):
        w = jax.random.normal(jax.random.key(4), out[key_name].shape)
        g = jax.grad(lambda q, k=key_name, wt=w: (df(q)[k] * wt).sum())(p)
        if expect_zero:
            np.testing.assert_array_equal(np.asarray(g), 0.0)
        else:
            assert float(jnp.linalg.norm(g)) > 0.0
    with pytest.raises(ValueError, match="both straight_through and detached"):
        Promera2DesignFeatures(
            built.features,
            np.arange(2, 5),
            atom_names=built.host["ref_atom_name"],
            straight_through=("profile",),
            detached=("profile",),
        )
    with pytest.raises(ValueError, match="unknown sequence inputs"):
        Promera2DesignFeatures(
            built.features, np.arange(2, 5), atom_names=built.host["ref_atom_name"], detached=("atoms",)
        )

    with pytest.raises(ValueError, match="ESM-C"):
        Promera2DesignLoss(tiny_model(esmc=False), df, output_loss=IPTMLoss())

    loss = Promera2DesignLoss(
        tiny_model(esmc=True),
        df,
        output_loss=IPTMLoss() + BinderTargetPAE() + BinderTargetIPSAE(),
        confidence_source="trunk",
        lm_input="hard",
        augment_geometry=False,
        kernel="xla",
        trunk_precision="fp32",
        evaluation=EvaluationOptions(recycling_steps=0, sampling_steps=2, num_samples=1, batch_size=1),
    )

    def fail_sample(*args, **kwargs):
        raise AssertionError("trunk-only PAE design must not run diffusion sampling")

    monkeypatch.setattr(Promera2DesignLoss, "sample", fail_sample)
    x = jnp.broadcast_to(jnp.full((1, 3, 20), 1.0 / 20.0, dtype=jnp.float32), (1, 3, 20))
    (vals, _), grads = batch_value_and_grad(loss, x, jax.random.split(jax.random.key(0), 1))
    assert np.isfinite(np.asarray(vals)).all()
    assert np.isfinite(np.asarray(grads)).all()
    assert float(jnp.linalg.norm(grads)) > 0.0
