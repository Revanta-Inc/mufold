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
from mufold.models.esmc.tokenizer import EsmcTokenizer
from mufold.models.promera.data.features import build_structure
from mufold.models.promera2 import CATALOG, features_for_job, load_model, predict
from mufold.models.promera2.config import RoPEConfig, promera2_config
from mufold.models.promera2.convert import convert_all, convert_checkpoint
from mufold.models.promera2.data import pad_features
from mufold.models.promera2.data.features import esmc_features
from mufold.models.promera2.design import Promera2DesignLoss
from mufold.models.promera2.design_features import Promera2DesignFeatures
from mufold.models.promera2.model import Promera2Model, transformers
from mufold.models.promera2.model.rope import hpf_apply_3d_rope, rope_3d
from mufold.models.promera2.model.transformers import AtomTransformer, DiffusionTransformer, PackedAdaLN
from mufold.models.promera2.tests._tiny import needs_store, small_templates, tiny_config, tiny_model
from mufold.nn.atoms import single_to_keys
from mufold.nn.norm import layer_norm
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
    k1, k2 = jax.random.split(jax.random.key(0))
    pos = jax.random.normal(k1, (2, 16, 3), dtype=jnp.float32) * 5.0
    mask = jnp.ones((2, 16), dtype=bool).at[:, 12:].set(False)
    cfg = RoPEConfig(4, 100.0, 100.53096491487338)
    cos, sin = rope_3d(pos, mask, 32, cfg)
    np.testing.assert_array_equal(np.asarray(cos[:, 12:]), 1.0)
    np.testing.assert_array_equal(np.asarray(sin[:, 12:]), 0.0)

    # A shift cancels in the centering, up to the rounding that the highest frequencies amplify.
    shifted = rope_3d(pos + jnp.array([0.25, -0.5, 0.375], dtype=jnp.float32), mask, 32, cfg)
    np.testing.assert_allclose(np.asarray(shifted), np.asarray((cos, sin)), atol=2e-4, rtol=2e-4)

    q = jax.random.normal(k2, (2, 16, 4, 32), dtype=jnp.float32)
    rotated = hpf_apply_3d_rope(q, cos, sin)
    norms = [np.asarray(jnp.linalg.norm(x, axis=-1)) for x in (rotated, q)]
    np.testing.assert_allclose(*norms, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(np.asarray(rotated[:, 12:]), np.asarray(q[:, 12:]))


def test_convert_checkpoint_and_convert_all_shard_and_reload(tmp_path):
    model = tiny_model(esmc=False)
    raw_dir = tmp_path / "upstream"
    raw_path = raw_dir / CATALOG["promera2_score_a52k"].upstream_file
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: np.asarray(v) for k, v in tree_keys(model)}, str(raw_path))

    limit = 64 * 1024  # force multiple small shards (< 512 MiB contract scales identically)
    dest = tmp_path / "sharded" / "promera2_tiny.safetensors"
    index_path = convert_checkpoint(raw_path, dest, max_shard_bytes=limit)

    assert index_path.name == "promera2_tiny.safetensors.index.json"
    index = json.loads(index_path.read_text())
    assert index["metadata"]["format"] == "promera2-jax/v1"
    shards = sorted(set(index["weight_map"].values()))
    assert len(shards) >= 2
    assert all((index_path.parent / shard).stat().st_size <= limit for shard in shards)

    reloaded = load_model(
        index_path, config=tiny_config(), esmc=None, stacked=False, precision="fp32", cache=False
    ).result()
    for (k_orig, v_orig), (k_new, v_new) in zip(tree_keys(model), tree_keys(reloaded), strict=True):
        assert k_orig == k_new
        np.testing.assert_array_equal(np.asarray(v_orig), np.asarray(v_new))

    # Reload via raw load_weights verifies unstacked/exact leaf roundtrip.
    shape = eqx.filter_eval_shape(Promera2Model, tiny_config(), key=jax.random.key(0))
    direct = load_weights(shape, index_path)
    assert len(list(tree_keys(direct))) == len(list(tree_keys(model)))

    # convert_all dispatches from a local mirror and rejects unknown checkpoint names.
    dest_dir = tmp_path / "all_out"
    written = convert_all(dest_dir, ["promera2_score_a52k"], source=raw_dir, max_shard_bytes=limit)
    assert list(written) == ["promera2_score_a52k"]
    assert written["promera2_score_a52k"] == dest_dir / "promera2_score_a52k.safetensors.index.json"
    with pytest.raises(ValueError, match="unknown promera2 checkpoint"):
        convert_all(dest_dir, ["unknown_ckpt"], source=raw_dir)


def _reference_block(layer, a, s, bias, key_mask, rope, to_keys=lambda x: x):
    """One transformer block written out with plain matrix products."""

    def modulate(adaln, x):
        cond = adaln.s_norm(s)
        if isinstance(adaln, PackedAdaLN):
            scale, shift = jnp.split(adaln.s_affine(cond), 2, axis=-1)
            scale = scale + adaln.s_scale_bias
        else:
            scale, shift = adaln.s_scale(cond), adaln.s_bias(cond)
        return jax.nn.sigmoid(scale) * layer_norm(x, None, None) + shift

    attn, transition = layer.pair_bias_attn, layer.transition
    x = modulate(layer.adaln, a)
    if isinstance(attn, transformers.PackedAttention):
        q, k, v, g = jnp.split(attn.proj_qkvg(x), 4, axis=-1)
        q = q + attn.proj_q_bias
    else:
        q, k, v, g = attn.proj_q(x), attn.proj_k(x), attn.proj_v(x), attn.proj_g(x)
    q, k, v = (y.reshape(*y.shape[:-1], attn.num_heads, -1) for y in (q, k, v))
    (q_cos, q_sin), (k_cos, k_sin) = rope, map(to_keys, rope)
    q, k = hpf_apply_3d_rope(q, q_cos, q_sin), hpf_apply_3d_rope(to_keys(k), k_cos, k_sin)
    logits = jnp.einsum("...qhd,...khd->...hqk", q, k) / q.shape[-1] ** 0.5 + bias
    weights = jax.nn.softmax(jnp.where(key_mask[..., None, None, :], logits, -1e6), axis=-1)
    out = jnp.einsum("...hqk,...khd->...qhd", weights, to_keys(v)).reshape(a.shape)
    a = a + jax.nn.sigmoid(layer.output_projection[0](s)) * attn.proj_o(jax.nn.sigmoid(g) * out)
    up = transition.input_projection or transition.swish_gate[0]
    value, gate = jnp.split(up(modulate(transition.adaln, a)), 2, axis=-1)
    return a + jax.nn.sigmoid(transition.output_projection[0](s)) * transition.b_to_a(jax.nn.silu(gate) * value)


def _count_calls(monkeypatch, owner, name):
    calls = []
    original = getattr(owner, name)
    monkeypatch.setattr(owner, name, lambda *args, **kwargs: calls.append(name) or original(*args, **kwargs))
    return calls


def test_token_transformer_fuses_and_matches_reference(monkeypatch):
    k = jax.random.split(jax.random.key(7), 6)
    S, M = 2, 12
    model = randomize_tree(DiffusionTransformer(2, 4, 64, 64, 16, packed=True, key=k[0]), k[1], scale=0.1)
    a, s = jax.random.normal(k[2], (S, M, 64)), jax.random.normal(k[3], (1, M, 64))
    mask = jnp.arange(M) < 9
    rope = rope_3d(jax.random.normal(k[5], (S, M, 3)), mask, 16, RoPEConfig(2, 100.0, 1.0))

    projections = _count_calls(monkeypatch, hpf_jax, "pair_bias_projection")
    biases = model.pair_biases(jax.random.normal(k[4], (M, M, 16)))
    assert len(projections) == 1  # one scan over the layers
    masked = hpf_jax.prepare_attention_bias(biases, mask[None, None, None, :], neg_inf=-1e6)

    pre, post = (_count_calls(monkeypatch, transformers, f"hpf_dt_{n}") for n in ("pre_attn", "post_attn_ffn_0"))
    got = model(a, s, masked, rope)
    assert (len(pre), len(post)) == (1, 1)

    want = a
    for layer, bias in zip(model.layers, biases, strict=True):
        want = _reference_block(layer, want, s, bias, mask, rope)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=2e-5, rtol=2e-5)
    given = model(a, None, masked, rope, model.conditions(s))
    np.testing.assert_allclose(np.asarray(given), np.asarray(got), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("windowed_kernel", [False, True])
def test_atom_transformer_fuses_and_matches_reference(monkeypatch, windowed_kernel):
    k = jax.random.split(jax.random.key(11), 6)
    S, N, W, H = 2, 24, 8, 16
    model = randomize_tree(
        AtomTransformer(W, H, dim=64, dim_single_cond=64, dim_pairwise=16, depth=2, heads=2, key=k[0]), k[1], scale=0.1
    )
    q, c = jax.random.normal(k[2], (S, N, 64)), jax.random.normal(k[3], (N, 64))
    mask = jnp.arange(N) < 20
    rope = rope_3d(jax.random.normal(k[4], (S, N, 3)), mask, 32, RoPEConfig(4, 100.0, 1.0))
    biases = model.pair_biases(jax.random.normal(k[5], (N // W, W, H, 16)))

    kernel = _count_calls(monkeypatch, hpf_jax, "windowed_biased_attention")
    monkeypatch.setattr(hpf_jax, "supports_windowed_biased_attention", lambda _dtype, _head_dim: windowed_kernel)
    got = model(q, biases, mask.astype(jnp.float32), rope, model.conditions(c))
    assert len(kernel) == windowed_kernel

    def windows(x):
        return x.reshape(*x.shape[:-2], N // W, W, x.shape[-1])

    def to_keys(x):  # [S, K, W, ...] -> [S, K, H, ...]
        return single_to_keys(x.reshape(S, N, -1), W, H).reshape(S, N // W, H, *x.shape[3:])

    key_mask = single_to_keys(mask[:, None].astype(jnp.float32), W, H)[..., 0] > 0
    want, window_rope = windows(q), tuple(map(windows, rope))
    for layer, bias in zip(model.diffusion_transformer.layers, biases, strict=True):
        want = _reference_block(layer, want, windows(c), bias, key_mask, window_rope, to_keys)
    want = want.reshape(S, N, 64)
    np.testing.assert_allclose(np.asarray(got[:, :20]), np.asarray(want[:, :20]), atol=2e-5, rtol=2e-5)


def test_esmc_featurization_anti_epitopes_and_lm_padding(small_templates):
    del small_templates
    asm = Assembly((Protein("ACXDE", ids="A"), Protein("FG", ids="B")))
    built = features_for_job(asm, rng=np.random.RandomState(0), epitopes={"A": [1]}, anti_epitopes={"B": [2]})
    tokens = ["<cls>", *"AC", "<mask>", *"DE", "<eos>", "<cls>", *"FG", "<eos>"]  # X -> <mask>
    assert built.features["esmc_input_ids"].tolist() == EsmcTokenizer().convert_tokens_to_ids(tokens)
    assert built.features["esmc_sequence_id"].tolist() == [0] * 7 + [1] * 4
    assert built.features["esmc_crop_to_input"].tolist() == [1, 2, 3, 4, 5, 8, 9]
    assert built.features["is_epitope"].tolist() == [1, 0, 0, 0, 0, 0, 0]
    assert built.features["is_anti_epitope"].tolist() == [0, 0, 0, 0, 0, 0, 1]

    # Residues past the limit are left out.
    long_tokens = {"restype": np.zeros(10), "asym_id": np.zeros(10), "residue_index": np.arange(1, 11)}
    long = esmc_features(build_structure(Assembly((Protein("ACDEFGHIKL", ids="A"),))), long_tokens, max_residues=4)
    assert len(long["esmc_input_ids"]) == 6  # <cls> + 4 residues + <eos>
    assert long["esmc_crop_to_input"].tolist() == [1, 2, 3, 4, *[-1] * 6]

    padded = pad_features(built.features, tokens=12, atoms=64, lm_length=16)
    assert padded["esmc_input_ids"].shape == (16,)
    assert np.all(padded["esmc_input_ids"][11:] == EsmcTokenizer.pad_token_id)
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
    assert lig_job.features["esmc_input_ids"].tolist() == EsmcTokenizer().encode("")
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
