import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert.load import cast_projections, load_weights_async, tree_keys
from mufold.models.boltz2.config import (
    AffinityConfig,
    Boltz2Config,
    ConfidenceConfig,
    DiffusionConfig,
    Dims,
    EmbedderConfig,
    MSAConfig,
    PairformerConfig,
    ScoreModelConfig,
    TemplateConfig,
)
from mufold.models.boltz2.inference import _cast_boltz2_projections, _check_weight_precision, prepare
from mufold.models.boltz2.model.boltz2 import Boltz2
from mufold.models.boltz2.sampler import sample
from mufold.nn.conditioning import FourierEmbedding
from mufold.nn.linear import Linear
from mufold.nn.precision import autocast
from mufold.nn.scan import Stacked
from mufold.nn.transition import PackedTransition


def _toy_config(*, use_templates: bool = True, affinity: bool = False) -> Boltz2Config:
    pf = PairformerConfig(num_blocks=2, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2)
    return Boltz2Config(
        dims=Dims(atom_s=16, atom_z=4, token_s=16, token_z=8, atoms_per_window_queries=4, atoms_per_window_keys=8),
        embedder=EmbedderConfig(atom_encoder_depth=2, atom_encoder_heads=2),
        msa=MSAConfig(msa_s=8, msa_blocks=2, pairwise_head_width=4, pairwise_num_heads=2),
        pairformer=pf,
        use_templates=use_templates,
        template=TemplateConfig(template_dim=8, template_blocks=2),
        score_model=ScoreModelConfig(
            dim_fourier=16,
            atom_encoder_depth=2,
            atom_encoder_heads=2,
            token_transformer_depth=2,
            token_transformer_heads=2,
            atom_decoder_depth=2,
            atom_decoder_heads=2,
            conditioning_transition_layers=1,
        ),
        predict_bfactor=not affinity,
        confidence=ConfidenceConfig(pairformer=pf),
        affinity=AffinityConfig(pairformer_blocks=(2, 2)) if affinity else None,
    )


def _toy_model(cfg: Boltz2Config) -> Boltz2:
    shape = eqx.filter_eval_shape(Boltz2, cfg, key=jax.random.key(0))
    rng = np.random.default_rng(0)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x,
        shape,
    )


def _toy_feats(n_tokens: int = 4, atoms_per_token: int = 2, n_msa: int = 2) -> dict[str, jax.Array]:
    n_atoms = n_tokens * atoms_per_token
    rng = np.random.default_rng(1)
    atom_to_token = np.repeat(np.arange(n_tokens, dtype=np.int32), atoms_per_token)
    res_type = np.zeros((n_tokens, 33), dtype=np.float32)
    res_type[np.arange(n_tokens), 0] = 1.0
    return {
        "ref_pos": jnp.asarray(rng.normal(size=(n_atoms, 3)).astype(np.float32)),
        "ref_charge": jnp.zeros((n_atoms,), dtype=jnp.float32),
        "ref_element": jnp.zeros((n_atoms, 128), dtype=jnp.float32),
        "ref_atom_name_chars": jnp.zeros((n_atoms, 4, 64), dtype=jnp.float32),
        "ref_space_uid": jnp.zeros((n_atoms,), dtype=jnp.int32),
        "atom_pad_mask": jnp.ones((n_atoms,), dtype=jnp.float32),
        "atom_to_token": jnp.asarray(atom_to_token),
        "token_pad_mask": jnp.ones((n_tokens,), dtype=jnp.float32),
        "token_to_rep_atom": jnp.arange(0, n_atoms, atoms_per_token, dtype=jnp.int32),
        "res_type": jnp.asarray(res_type),
        "profile": jnp.asarray(res_type),
        "deletion_mean": jnp.zeros((n_tokens,), dtype=jnp.float32),
        "method_feature": jnp.zeros((n_tokens,), dtype=jnp.int32),
        "modified": jnp.zeros((n_tokens,), dtype=jnp.int32),
        "cyclic_period": jnp.zeros((n_tokens,), dtype=jnp.int32),
        "mol_type": jnp.zeros((n_tokens,), dtype=jnp.int32),
        "asym_id": jnp.zeros((n_tokens,), dtype=jnp.int32),
        "residue_index": jnp.arange(n_tokens, dtype=jnp.int32),
        "entity_id": jnp.zeros((n_tokens,), dtype=jnp.int32),
        "token_index": jnp.arange(n_tokens, dtype=jnp.int32),
        "sym_id": jnp.zeros((n_tokens,), dtype=jnp.int32),
        "token_bonds": jnp.zeros((n_tokens, n_tokens, 1), dtype=jnp.float32),
        "type_bonds": jnp.zeros((n_tokens, n_tokens), dtype=jnp.int32),
        "contact_conditioning": jnp.zeros((n_tokens, n_tokens, 5), dtype=jnp.float32),
        "contact_threshold": jnp.zeros((n_tokens, n_tokens), dtype=jnp.float32),
        "msa": jnp.zeros((n_msa, n_tokens), dtype=jnp.int32),
        "msa_mask": jnp.ones((n_msa, n_tokens), dtype=jnp.float32),
        "has_deletion": jnp.zeros((n_msa, n_tokens), dtype=jnp.float32),
        "deletion_value": jnp.zeros((n_msa, n_tokens), dtype=jnp.float32),
        "msa_paired": jnp.zeros((n_msa, n_tokens), dtype=jnp.float32),
        "frames_idx": jnp.zeros((n_tokens, 3), dtype=jnp.int32),
        "conf_chain_ids": jnp.zeros((1,), dtype=jnp.int32),
        "conf_frame_atom": jnp.zeros((n_tokens,), dtype=jnp.int32),
        "conf_frame_index": jnp.arange(n_tokens, dtype=jnp.int32),
        "conf_frame_key": jnp.full((n_tokens,), -1, dtype=jnp.int32),
    }


def test_cast_projections_respects_precision_fourier_and_skip(on_cpu) -> None:
    k1, k2, k3, k4 = jax.random.split(jax.random.key(0), 4)
    default_lin = Linear(4, 4, key=k1)
    explicit_lin = Linear(4, 4, key=k2, precision=jnp.float32)
    fp32_fourier = FourierEmbedding(4, fp32_phase=True, key=k3)
    cast_fourier = FourierEmbedding(4, fp32_phase=False, key=k4)

    c_def, c_exp, c_f32, c_cast = cast_projections(
        (default_lin, explicit_lin, fp32_fourier, cast_fourier),
        jnp.bfloat16,
        skip=lambda x: x is cast_fourier,
    )
    assert c_def.weight.dtype == jnp.bfloat16
    assert c_exp.weight.dtype == jnp.float32
    assert c_f32.proj.weight.dtype == jnp.float32
    assert c_cast.proj.weight.dtype == jnp.float32

    assert cast_projections(cast_fourier, jnp.bfloat16).proj.weight.dtype == jnp.bfloat16


def test_prepare_bf16_casts_only_autocast_projections_and_loads_via_tensorferry(on_cpu) -> None:
    cfg = _toy_config(use_templates=True)
    toy = _toy_model(cfg)
    weights = {k: np.asarray(v) for k, v in tree_keys(toy)}
    shape = eqx.filter_eval_shape(Boltz2, cfg, key=jax.random.key(0))

    pending = load_weights_async(shape, weights, prepare=lambda m: prepare(m, dtype=jnp.bfloat16))
    loaded = pending.result()
    assert all(
        jax.tree.leaves(
            jax.tree.map(
                lambda a, b: a.dtype == b.dtype,
                eqx.filter(pending.shape, lambda x: isinstance(x, jax.ShapeDtypeStruct)),
                eqx.filter(loaded, eqx.is_array),
            )
        )
    )

    assert isinstance(loaded.pairformer_module.layers, Stacked)
    assert isinstance(loaded.pairformer_module.layers.params.transition_z, PackedTransition)
    assert isinstance(loaded.msa_module.layers, Stacked)
    in_atom = loaded.input_embedder.atom_attention_encoder.atom_encoder.diffusion_transformer.layers
    assert isinstance(in_atom, Stacked)

    pf = loaded.pairformer_module.layers.params
    sm = loaded.structure_module.score_model
    enc_p = sm.atom_attention_encoder.atom_encoder.diffusion_transformer.layers.params
    dec_p = sm.atom_attention_decoder.atom_decoder.diffusion_transformer.layers.params
    assert loaded.template_module is not None
    assert loaded.bfactor_module is not None

    bf16_leaves = {
        "in_atom.proj_q": in_atom.params.pair_bias_attn.proj_q.weight,
        "pf.tri_mul_out": pf.tri_mul_out.p_in.weight,
        "pf.tri_att_start": pf.tri_att_start.mha.linear_q.weight,
        "pf.transition_z.fc12": pf.transition_z.fc12_weight,
        "pf.transition_z.fc3": pf.transition_z.fc3.weight,
        "msa.pwa.proj_m": loaded.msa_module.layers.params.pair_weighted_averaging.proj_m.weight,
        "dc.atom_enc_proj_z": loaded.diffusion_conditioning.atom_enc_proj_z.params[1].weight,
        "dc.atom_dec_proj_z": loaded.diffusion_conditioning.atom_dec_proj_z.params[1].weight,
        "dc.token_trans_proj_z": loaded.diffusion_conditioning.token_trans_proj_z.params[1].weight,
        "sm.token_tr.proj_q": sm.token_transformer.layers.params.pair_bias_attn.proj_q.weight,
        "sm.token_tr.adaln": sm.token_transformer.layers.params.adaln.s_scale.weight,
        "sm.enc.proj_q": enc_p.pair_bias_attn.proj_q.weight,
        "sm.enc.b_to_a": enc_p.transition.b_to_a.weight,
        "sm.dec.proj_q": dec_p.pair_bias_attn.proj_q.weight,
        "sm.dec.b_to_a": dec_p.transition.b_to_a.weight,
        "contact.encoder": loaded.contact_conditioning.encoder.weight,
        "tpl.z_proj": loaded.template_module.z_proj.weight,
        "tpl.pairformer": loaded.template_module.pairformer.layers.params.tri_mul_out.p_in.weight,
        "bfactor": loaded.bfactor_module.bfactor.weight,
        "conf.plddt": loaded.confidence_module.confidence_heads.to_plddt_logits.weight,
        "conf.pf.pair": loaded.confidence_module.pairformer_stack.layers.params.tri_mul_out.p_in.weight,
    }
    fp32_leaves = {
        "pf.norm_in": pf.tri_mul_out.norm_in.weight,
        "pf.transition_z.norm": pf.transition_z.norm.weight,
        "pf.single.proj_q": pf.attention.proj_q.weight,
        "pf.single.transition_s": pf.transition_s.fc12_weight,
        "msa.pwa.norm_m": loaded.msa_module.layers.params.pair_weighted_averaging.norm_m.weight,
        "dc.atom_enc_proj_z.norm": loaded.diffusion_conditioning.atom_enc_proj_z.params[0].weight,
        "dc.atom_encoder": loaded.diffusion_conditioning.atom_encoder.embed_atom_features.weight,
        "in.atom_encoder": loaded.input_embedder.atom_encoder.embed_atom_features.weight,
        "sm.single_cond": sm.single_conditioner.single_embed.weight,
        "sm.dec.a_to_q": sm.atom_attention_decoder.a_to_q_trans.weight,
        "sm.dec.pos_upd": sm.atom_attention_decoder.atom_feat_to_atom_pos_update[1].weight,
        "sm.enc.adaln": enc_p.adaln.s_scale.weight,
        "sm.enc.out_proj": enc_p.output_projection[0].weight,
        "sm.dec.adaln": dec_p.adaln.s_scale.weight,
        "sm.dec.out_proj": dec_p.output_projection[0].weight,
        "contact.fourier": loaded.contact_conditioning.fourier_embedding.proj.weight,
        "tpl.a_proj": loaded.template_module.a_proj.weight,
        "distogram": loaded.distogram_module.distogram.weight,
        "conf.pf.single": loaded.confidence_module.pairformer_stack.layers.params.attention.proj_q.weight,
    }
    for name, arr in bf16_leaves.items():
        assert arr.dtype == jnp.bfloat16, name
    for name, arr in fp32_leaves.items():
        assert arr.dtype == jnp.float32, name

    # Unstacked casting path (stacked=False) matches the same pair/single and hoisted-atom split.
    unstacked = _cast_boltz2_projections(toy, jnp.bfloat16)
    assert isinstance(unstacked.pairformer_module.layers, list)
    assert unstacked.pairformer_module.layers[0].tri_mul_out.p_in.weight.dtype == jnp.bfloat16
    assert unstacked.pairformer_module.layers[0].attention.proj_q.weight.dtype == jnp.float32
    u_enc_layers = (
        unstacked.structure_module.score_model.atom_attention_encoder.atom_encoder.diffusion_transformer.layers
    )
    assert isinstance(u_enc_layers, list)
    assert u_enc_layers[0].pair_bias_attn.proj_q.weight.dtype == jnp.bfloat16
    assert u_enc_layers[0].adaln.s_scale.weight.dtype == jnp.float32

    # Affinity models keep input_embedder and affinity heads in fp32 because affinity() runs outside autocast.
    aff_model = prepare(_toy_model(_toy_config(use_templates=False, affinity=True)), dtype=jnp.bfloat16)
    assert aff_model.input_embedder.res_type_encoding.weight.dtype == jnp.float32
    assert aff_model.affinity_module1 is not None
    aff_layers = aff_model.affinity_module1.pairformer_stack.layers
    assert isinstance(aff_layers, Stacked)
    assert aff_layers.params.tri_mul_out.p_in.weight.dtype == jnp.float32

    # Requesting fp32 or fp16 against bf16-loaded weights raises a clear error.
    _check_weight_precision(loaded, "bf16")
    with pytest.raises(ValueError, match="loaded in bfloat16"):
        _check_weight_precision(loaded, "fp32")
    with pytest.raises(ValueError, match="loaded in bfloat16"):
        _check_weight_precision(loaded, "fp16")


def test_prepare_bf16_matches_fp32_under_bf16_autocast(on_cpu) -> None:
    cfg = _toy_config(use_templates=False)
    toy = _toy_model(cfg)
    model_fp32 = prepare(toy)
    model_bf16 = prepare(toy, dtype=jnp.bfloat16)
    feats = _toy_feats()
    diff_cfg = DiffusionConfig()

    def run_all(m: Boltz2):
        with autocast(jnp.bfloat16):
            trunk = m.trunk(feats, recycling_steps=1, templates=False, kernel="xla", padded=True)
            ctx = m.score_context(feats, trunk)
            coords = sample(m.structure_module, ctx, diff_cfg, num_samples=2, num_steps=2, key=jax.random.key(3))
            conf = m.confidence(feats, trunk, coords, kernel="xla", padded=True)
        return trunk, coords, conf["plddt"], conf["pae"]

    ref_trunk, ref_coords, ref_plddt, ref_pae = eqx.filter_jit(run_all)(model_fp32)
    got_trunk, got_coords, got_plddt, got_pae = eqx.filter_jit(run_all)(model_bf16)

    for field in ("s_inputs", "s", "z", "pdistogram"):
        np.testing.assert_allclose(
            np.asarray(getattr(got_trunk, field)),
            np.asarray(getattr(ref_trunk, field)),
            rtol=1e-5,
            atol=1e-5,
        )
    np.testing.assert_allclose(np.asarray(got_coords), np.asarray(ref_coords), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(got_plddt), np.asarray(ref_plddt), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(got_pae), np.asarray(ref_pae), rtol=1e-5, atol=1e-5)
