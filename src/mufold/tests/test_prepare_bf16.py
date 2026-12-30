import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert import check_weight_precision, load_prepare
from mufold.nn.scan import Grouped, Stacked
from mufold.sampling import hoisted_draws


@pytest.mark.parametrize("key", [jax.random.key(0), jax.random.PRNGKey(0)])
@pytest.mark.parametrize("with_step_key", [False, True])
def test_hoisted_draws_supports_typed_and_legacy_keys(key, with_step_key: bool) -> None:
    init_noise, loop_inputs, draw = hoisted_draws(key, 4, (2, 8, 3), with_step_key=with_step_key)
    assert init_noise.shape == (2, 8, 3)
    assert init_noise.dtype == jnp.float32
    step_keys, rotations, translations = loop_inputs
    assert rotations.shape == (4, 2, 3, 3)
    assert translations.shape == (4, 2, 3)
    np.testing.assert_allclose(np.asarray(jnp.linalg.det(rotations)), 1.0, atol=1e-5)

    step0 = draw((step_keys[0], rotations[0], translations[0]))
    assert step0.noise.shape == (2, 8, 3)
    assert (step0.key is not None) == with_step_key


def test_hoisted_draws_keep_every_samples_noise_when_padding_appends_atoms() -> None:
    def noise(atoms: int) -> tuple[np.ndarray, np.ndarray]:
        init_noise, (step_keys, rotations, translations), draw = hoisted_draws(jax.random.key(0), 2, (3, atoms, 3))
        return np.asarray(init_noise), np.asarray(draw((step_keys[1], rotations[1], translations[1])).noise)

    for real, padded in zip(noise(8), noise(13), strict=True):
        np.testing.assert_array_equal(padded[:, :8], real)


def test_protenix2_and_mol1_prepare_bf16(on_cpu) -> None:
    from mufold.models.mol1.config import mol1_base
    from mufold.models.protenix2.config import protenix_v2
    from mufold.models.protenix2.inference import prepare
    from mufold.models.protenix2.model.protenix import Protenix

    p2_shape = eqx.filter_eval_shape(Protenix, protenix_v2(), key=jax.random.key(0))
    p2 = eqx.filter_eval_shape(prepare, p2_shape, dtype=jnp.bfloat16)
    assert isinstance(p2.pairformer_stack.blocks, Stacked)
    assert p2.pairformer_stack.blocks.params.tri_mul_out.linear_a_p.weight.dtype == jnp.bfloat16
    assert p2.pairformer_stack.blocks.params.attention_pair_bias.attention.linear_q.weight.dtype == jnp.float32
    diff_attn = p2.diffusion_module.diffusion_transformer.blocks.params.attention_pair_bias
    assert diff_attn.attention.linear_q.weight.dtype == jnp.bfloat16
    # Explicit fp32 boundaries: distogram, confidence PAE/PDE, embedders, DiffusionConditioning, atom enc/dec.
    assert p2.distogram_head.linear.weight.dtype == jnp.float32
    assert p2.confidence_head.linear_no_bias_pae.weight.dtype == jnp.float32
    assert p2.confidence_head.linear_no_bias_pde.weight.dtype == jnp.float32
    assert p2.confidence_head.pairformer_stack.blocks.params.tri_mul_out.linear_a_p.weight.dtype == jnp.bfloat16
    assert p2.input_embedder.atom_attention_encoder.linear_no_bias_f.weight.dtype == jnp.float32
    assert p2.diffusion_module.diffusion_conditioning.linear_no_bias_s.weight.dtype == jnp.float32
    assert p2.diffusion_module.diffusion_conditioning.transition_s1.linear_no_bias_a.weight.dtype == jnp.float32
    assert p2.diffusion_module.atom_attention_encoder.linear_no_bias_f.weight.dtype == jnp.float32
    assert p2.diffusion_module.atom_attention_decoder.linear_no_bias_a.weight.dtype == jnp.float32
    with pytest.raises(ValueError, match="loaded in bfloat16"):
        check_weight_precision(p2, "fp32")

    # Mol-1 mixes PairMixerBlock + PairformerBlock (Grouped) while keeping single-track weights fp32.
    mol_shape = eqx.filter_eval_shape(Protenix, mol1_base(), key=jax.random.key(0))
    mol = eqx.filter_eval_shape(prepare, mol_shape, dtype=jnp.bfloat16)
    assert isinstance(mol.pairformer_stack.blocks, Grouped)
    pf_group = mol.pairformer_stack.blocks.groups[-1]
    assert pf_group.params.tri_mul_out.linear_a_p.weight.dtype == jnp.bfloat16
    assert pf_group.params.attention_pair_bias.attention.linear_q.weight.dtype == jnp.float32
    assert pf_group.params.single_transition.linear_no_bias_a.weight.dtype == jnp.float32
    assert mol.linear_no_bias_s.weight.dtype == jnp.float32


def test_opendde_prepare_bf16(on_cpu) -> None:
    from mufold.models.opendde.config import opendde_v2
    from mufold.models.opendde.inference import prepare
    from mufold.models.opendde.model.opendde import OpenDDE

    od_shape = eqx.filter_eval_shape(OpenDDE, opendde_v2(), key=jax.random.key(0))
    model = eqx.filter_eval_shape(prepare, od_shape, dtype=jnp.bfloat16)
    assert isinstance(model.pairformer_stack.blocks, Stacked)
    assert model.pairformer_stack.blocks.params.tri_mul_out.linear_a_p.weight.dtype == jnp.bfloat16
    assert model.structural_token_refiner.blocks.params.tri_mul_out.linear_a_p.weight.dtype == jnp.bfloat16
    assert model.distogram_head.linear.weight.dtype == jnp.float32
    assert model.confidence_head.linear_no_bias_pae.weight.dtype == jnp.float32
    assert model.constraint_embedder is not None
    assert model.constraint_embedder.distance_z_embedder.weight.dtype == jnp.float32


def test_esmfold2_prepare_bf16(on_cpu) -> None:
    from mufold.models.esmfold2.config import esmfold2, esmfold2_experimental
    from mufold.models.esmfold2.inference import prepare
    from mufold.models.esmfold2.model.experimental import ESMFold2Experimental
    from mufold.models.esmfold2.model.release import ESMFold2

    for cls, cfg in ((ESMFold2, esmfold2()), (ESMFold2Experimental, esmfold2_experimental())):
        shape = eqx.filter_eval_shape(lambda c=cls, cf=cfg: c(cf, key=jax.random.key(0)))
        model = eqx.filter_eval_shape(prepare, shape, dtype=jnp.bfloat16)
        assert isinstance(model.folding_trunk.blocks, Stacked)
        assert model.folding_trunk.blocks.params.tri_mul_out._engine.proj_emit.weight.dtype == jnp.bfloat16
        assert model.structure_head.diffusion_module.atom_decoder.token_to_atom_linear.weight.dtype == jnp.bfloat16
        assert model.structure_head.diffusion_module.atom_decoder.output_linear.weight.dtype == jnp.float32
        assert model.inputs_embedder.atom_attention_encoder.atom_to_token_linear.weight.dtype == jnp.float32
        assert model.z_init_1.weight.dtype == jnp.float32
        assert model.rel_pos.embed.weight.dtype == jnp.float32
        assert model.distogram_head.weight.dtype == jnp.float32
        assert model.confidence_head is not None
        conf_blocks = model.confidence_head.folding_trunk.blocks
        assert conf_blocks.params.tri_mul_out._engine.proj_emit.weight.dtype == jnp.bfloat16
        assert model.confidence_head.pae_head.weight.dtype == jnp.float32
        assert model.confidence_head.s_to_z.weight.dtype == jnp.float32


def test_promera_rfd4_bioemu2_nesso1_prepare_bf16(on_cpu) -> None:
    from mufold.models.bioemu2.config import PREVIEW_CONFIG
    from mufold.models.bioemu2.model import BioEmu2
    from mufold.models.bioemu2.predict import prepare as prepare_bioemu2
    from mufold.models.nesso1.config import nesso1
    from mufold.models.nesso1.inference import prepare as prepare_nesso1
    from mufold.models.nesso1.model.nesso1 import Nesso1
    from mufold.models.promera.config import promera_2606
    from mufold.models.promera.inference import prepare as prepare_promera
    from mufold.models.promera.model import PromeraModel
    from mufold.models.rfd4.config import rfd4_release
    from mufold.models.rfd4.inference import prepare as prepare_rfd4
    from mufold.models.rfd4.model import RFD4

    # Promera
    pm_shape = eqx.filter_eval_shape(PromeraModel, promera_2606(), key=jax.random.key(0))
    pm = eqx.filter_eval_shape(prepare_promera, pm_shape, dtype=jnp.bfloat16)
    assert pm.pairformer_module.layers.params.tri_mul_out.p_in.weight.dtype == jnp.bfloat16
    assert pm.pairformer_module.layers.params.attention.proj_q.weight.dtype == jnp.float32
    assert pm.distogram_module.distogram.weight.dtype == jnp.float32
    score = pm.structure_module.score_model
    assert score.single_conditioner.single_embed.weight.dtype == jnp.float32
    assert score.atom_attention_encoder.embed_atom_features.weight.dtype == jnp.float32
    assert (
        score.atom_attention_encoder.atom_encoder.diffusion_transformer.layers.params.pair_bias_attn.proj_z[
            1
        ].weight.dtype
        == jnp.float32
    )
    assert score.atom_attention_encoder.r_to_q_trans.weight.dtype == jnp.float32
    assert score.atom_attention_decoder.a_to_q_trans.weight.dtype == jnp.float32
    assert score.atom_attention_decoder.atom_feat_to_atom_pos_update[1].weight.dtype == jnp.float32
    assert score.token_transformer.layers.params.pair_bias_attn.proj_q.weight.dtype == jnp.bfloat16
    pm_fp32_sampler = eqx.filter_eval_shape(
        prepare_promera, pm_shape, dtype=jnp.bfloat16, skip=lambda n: isinstance(n, type(pm_shape.structure_module))
    )
    fp32_score = pm_fp32_sampler.structure_module.score_model
    assert fp32_score.token_transformer.layers.params.pair_bias_attn.proj_q.weight.dtype == jnp.float32

    # RFD4 (stacked/scanned and unstacked)
    rfd_shape = eqx.filter_eval_shape(RFD4, rfd4_release(), key=jax.random.key(0))
    rfd_scan = eqx.filter_eval_shape(prepare_rfd4, rfd_shape, stacked=True, dtype=jnp.bfloat16)
    assert isinstance(rfd_scan.nn.transformer_layers, Stacked)
    assert rfd_scan.nn.transformer_layers.params.mhba.adaln.to_beta.weight.dtype == jnp.bfloat16
    rfd_plain = eqx.filter_eval_shape(prepare_rfd4, rfd_shape, stacked=False, dtype=jnp.bfloat16)
    assert rfd_plain.nn.transformer_layers[0].mhba.adaln.to_beta.weight.dtype == jnp.bfloat16

    # BioEmu-2 (custom FourierEmbedding stays fp32; structure_module skip supported)
    be_shape = eqx.filter_eval_shape(BioEmu2, PREVIEW_CONFIG, key=jax.random.key(0))
    be = eqx.filter_eval_shape(
        prepare_bioemu2, be_shape, dtype=jnp.bfloat16, skip=lambda n: isinstance(n, type(be_shape.structure_module))
    )
    assert be.sequence_embedder.pairmixer_module.layers.params.tri_mul_out.p_in.weight.dtype == jnp.bfloat16
    assert be.sequence_embedder.contact_conditioning.fourier_embedding.proj.weight.dtype == jnp.float32
    assert be.distogram_module.distogram.weight.dtype == jnp.float32
    assert be.structure_module.r_token_to_a.weight.dtype == jnp.float32

    # Nesso-1 (Pairformer bf16; AtomEncoder & AffinityModule fp32)
    ns_shape = eqx.filter_eval_shape(lambda k: Nesso1(nesso1(), key=k), jax.random.key(0))
    ns = eqx.filter_eval_shape(prepare_nesso1, ns_shape, dtype=jnp.bfloat16)
    assert ns.pairformer_module.layers.params.tri_mul_out.p_in.weight.dtype == jnp.bfloat16
    assert ns.input_embedder.atom_encoder.embed_atom_features.weight.dtype == jnp.float32
    assert ns.affinity_module.pairformer_stack.layers.params.tri_mul_out.p_in.weight.dtype == jnp.float32
    assert ns.affinity_module2.pairformer_stack.layers.params.tri_mul_out.p_in.weight.dtype == jnp.float32

    # Promera-2 (pair-only trunk with packed fc12; fp32 distogram, PAE heads, embedders, optional fp32 sampler)
    from mufold.models.promera2.config import promera2_config
    from mufold.models.promera2.inference import prepare as prepare_promera2
    from mufold.models.promera2.model import Promera2Model

    p2m_shape = eqx.filter_eval_shape(Promera2Model, promera2_config(), key=jax.random.key(0))
    p2m = eqx.filter_eval_shape(prepare_promera2, p2m_shape, dtype=jnp.bfloat16)
    assert isinstance(p2m.pairformer_module.layers, Stacked)
    assert p2m.pairformer_module.layers.params.tri_mul_out.p_in.weight.dtype == jnp.bfloat16
    assert p2m.pairformer_module.layers.params.transition_z.fc12.weight.dtype == jnp.bfloat16
    assert p2m.distogram_module.distogram.weight.dtype == jnp.float32
    assert p2m.trunk_confidence_module.to_pae_logits.weight.dtype == jnp.float32
    assert p2m.sm_confidence_module.to_pae_logits.weight.dtype == jnp.float32
    assert p2m.sm_confidence_module.pairformer_stack.layers.params.transition_z.fc12.weight.dtype == jnp.bfloat16
    p2m_score = p2m.structure_module.score_model
    assert p2m_score.single_conditioner.single_embed.weight.dtype == jnp.float32
    assert p2m_score.atom_attention_encoder.embed_atom_features.weight.dtype == jnp.float32
    assert p2m_score.atom_attention_encoder.r_to_q_trans.weight.dtype == jnp.float32
    assert p2m_score.atom_attention_decoder.a_to_q_trans.weight.dtype == jnp.float32
    assert p2m_score.atom_attention_decoder.atom_feat_to_atom_pos_update[1].weight.dtype == jnp.float32
    assert p2m_score.token_transformer.layers.params.pair_bias_attn.proj_qkvg.weight.dtype == jnp.bfloat16
    p2m_fp32_sampler = eqx.filter_eval_shape(
        prepare_promera2,
        p2m_shape,
        dtype=jnp.bfloat16,
        skip=lambda n: isinstance(n, type(p2m_shape.structure_module)),
    )
    assert (
        p2m_fp32_sampler.structure_module.score_model.token_transformer.layers.params.pair_bias_attn.proj_qkvg.weight.dtype
        == jnp.float32
    )

    # load_prepare helper respects stacked=False + precision="fp32" -> None
    assert load_prepare(prepare_rfd4, stacked=False, precision="fp32") is None
