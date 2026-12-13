"""Fixture-free synthetic tests for ``Boltz2Stages`` boundaries, streaming, and gradient parity."""

import json
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from biotite.structure import Atom
from biotite.structure import array as atom_array

from mufold.design import BinderTargetContact
from mufold.models.boltz2.config import (
    AffinityConfig,
    Boltz2Config,
    ConfidenceConfig,
    Dims,
    EmbedderConfig,
    MSAConfig,
    PairformerConfig,
    ScoreModelConfig,
    TemplateConfig,
)
from mufold.models.boltz2.data import const
from mufold.models.boltz2.data.features import JobFeatures
from mufold.models.boltz2.design import BoltzDesignLoss
from mufold.models.boltz2.model.boltz2 import Boltz2
from mufold.models.boltz2.stages import Boltz2Stages
from mufold.padding import PadTo
from mufold.stages import StageExecutorCache, get_model_stages_cls


def _synthetic_model(*, with_affinity: bool = False) -> Boltz2:
    cfg = Boltz2Config(
        dims=Dims(atom_s=16, atom_z=4, token_s=16, token_z=8, atoms_per_window_queries=8, atoms_per_window_keys=16),
        embedder=EmbedderConfig(atom_encoder_depth=1, atom_encoder_heads=2),
        msa=MSAConfig(msa_s=8, msa_blocks=1, pairwise_head_width=4, pairwise_num_heads=2),
        pairformer=PairformerConfig(num_blocks=2, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2),
        template=TemplateConfig(template_dim=8, template_blocks=1),
        score_model=ScoreModelConfig(
            dim_fourier=16,
            atom_encoder_depth=1,
            atom_encoder_heads=2,
            token_transformer_depth=1,
            token_transformer_heads=2,
            atom_decoder_depth=1,
            atom_decoder_heads=2,
            conditioning_transition_layers=1,
        ),
        confidence=ConfidenceConfig(
            pairformer=PairformerConfig(num_blocks=1, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2)
        ),
        use_templates=False,
        affinity=AffinityConfig(pairformer_blocks=(1, 1)) if with_affinity else None,
    )
    shape = eqx.filter_eval_shape(Boltz2, cfg, key=jax.random.key(0))
    rng = np.random.default_rng(7)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0.0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x,
        shape,
    )


def _synthetic_job() -> JobFeatures:
    """8-token (2 chains x 4 residues), 32-atom (N, CA, C, O per token) synthetic ``JobFeatures``."""
    n_tok, n_atoms, n_msa = 8, 32, 2
    asym = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    msa = np.array([[2, 3, 4, 5, 6, 7, 8, 9], [2, 4, 4, 6, 7, 7, 9, 8]], dtype=np.int32)
    res_type = np.eye(const.num_tokens, dtype=np.float32)[msa[0]]
    profile = np.eye(const.num_tokens, dtype=np.float32)[msa].mean(axis=0)
    cc = np.zeros((n_tok, n_tok, len(const.contact_conditioning_info)), dtype=np.float32)
    cc[..., 0] = 1.0

    atoms = []
    ref_pos = np.zeros((n_atoms, 3), dtype=np.float32)
    ref_el = np.zeros((n_atoms, 128), dtype=np.float32)
    bb_feat = np.zeros((n_atoms, 5), dtype=np.float32)
    offsets = (
        ("N", "N", 7, (-1.2, 0.5, 0.0)),
        ("CA", "C", 6, (0.0, 0.0, 0.0)),
        ("C", "C", 6, (1.2, 0.5, 0.0)),
        ("O", "O", 8, (1.5, 1.6, 0.0)),
    )
    for t in range(n_tok):
        base = np.array([3.8 * (t % 4), 6.0 * (t // 4), 0.3 * t], dtype=np.float32)
        for k, (aname, elem, z_num, off) in enumerate(offsets):
            idx = 4 * t + k
            coord = base + np.array(off, dtype=np.float32)
            ref_pos[idx] = coord
            ref_el[idx, z_num] = 1.0
            bb_feat[idx, const.protein_backbone_atom_index[aname] + 1] = 1.0
            atoms.append(
                Atom(
                    coord,
                    chain_id="A" if t < 4 else "B",
                    res_id=(t % 4) + 1,
                    res_name="ALA",
                    atom_name=aname,
                    element=elem,
                    hetero=False,
                )
            )
    arr = atom_array(atoms)
    arr.set_annotation("mol_type", np.full(n_atoms, "protein"))
    tok_idx = np.arange(n_tok, dtype=np.int32)
    feats: dict[str, np.ndarray] = {
        "token_index": tok_idx,
        "residue_index": np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int32),
        "asym_id": asym,
        "entity_id": asym.copy(),
        "sym_id": np.zeros(n_tok, dtype=np.int32),
        "mol_type": np.full(n_tok, const.chain_type_ids["PROTEIN"], dtype=np.int32),
        "res_type": res_type,
        "token_bonds": np.zeros((n_tok, n_tok, 1), dtype=np.float32),
        "type_bonds": np.zeros((n_tok, n_tok), dtype=np.int32),
        "token_pad_mask": np.ones(n_tok, dtype=np.float32),
        "contact_conditioning": cc,
        "contact_threshold": np.zeros((n_tok, n_tok), dtype=np.float32),
        "method_feature": np.zeros(n_tok, dtype=np.int32),
        "modified": np.zeros(n_tok, dtype=np.int32),
        "cyclic_period": np.zeros(n_tok, dtype=np.float32),
        "ref_pos": ref_pos,
        "atom_pad_mask": np.ones(n_atoms, dtype=np.float32),
        "atom_to_token": np.repeat(tok_idx, 4),
        "token_to_rep_atom": tok_idx * 4 + 1,
        "ref_charge": np.zeros(n_atoms, dtype=np.float32),
        "ref_element": ref_el,
        "ref_atom_name_chars": np.zeros((n_atoms, 4, 64), dtype=np.float32),
        "ref_space_uid": np.repeat(tok_idx, 4),
        "atom_backbone_feat": bb_feat,
        "frames_idx": np.stack([tok_idx * 4, tok_idx * 4 + 1, tok_idx * 4 + 2], axis=-1),
        "msa": msa,
        "msa_mask": np.ones((n_msa, n_tok), dtype=np.float32),
        "msa_paired": np.ones((n_msa, n_tok), dtype=np.float32),
        "has_deletion": np.zeros((n_msa, n_tok), dtype=np.float32),
        "deletion_value": np.zeros((n_msa, n_tok), dtype=np.float32),
        "deletion_mean": np.zeros(n_tok, dtype=np.float32),
        "profile": profile,
        "template_mask": np.zeros((1, n_tok), dtype=np.float32),
        "affinity_token_mask": np.zeros(n_tok, dtype=np.float32),
        "profile_affinity": profile.copy(),
        "deletion_mean_affinity": np.zeros(n_tok, dtype=np.float32),
        "affinity_mw": np.array([250.0], dtype=np.float32),
    }
    return JobFeatures("synth", feats, arr, cast(Any, None))


@pytest.fixture(scope="module")
def model() -> Boltz2:
    return _synthetic_model()


@pytest.fixture(scope="module")
def job() -> JobFeatures:
    return _synthetic_job()


def test_specs_metadata_initial_handles_and_sample(model: Boltz2, job: JobFeatures) -> None:
    assert get_model_stages_cls("boltz2") is Boltz2Stages
    stages = Boltz2Stages(model, job, precision="fp32", kernel="xla")
    specs = stages.stages()
    assert set(specs) == {
        "embed",
        "embed_sequence",
        "trunk_step",
        "distogram",
        "prepare_diffusion",
        "denoise",
        "sample",
        "confidence",
    }
    assert json.loads(json.dumps({k: v.document() for k, v in specs.items()}))["trunk_step"]["deterministic"] is True
    assert specs["confidence"].arg_map["coords"].differentiable is False

    aff_stages = Boltz2Stages(_synthetic_model(with_affinity=True), job, precision="fp32", kernel="xla")
    assert "affinity" in aff_stages.stages()
    aff_init = aff_stages.initial_handles()
    aff_out = StageExecutorCache().run_fwd_fast(
        aff_stages,
        "affinity",
        {
            "s": aff_init["s_init"],
            "z": aff_init["z_init"],
            "embedded": aff_init["embedded"],
            "coords": jnp.zeros((1, 32, 3), jnp.float32),
        },
    )
    assert aff_out["affinity_pred_value"].dtype == jnp.float32
    assert aff_out["affinity_probability_binary"].dtype == jnp.float32

    meta = stages.metadata()
    assert set(meta) == {
        "distogram_bins",
        "distogram_boundaries",
        "token_mask",
        "asym_id",
        "residue_index",
        "entity_id",
        "atom_to_token",
        "distogram_atom",
    }
    assert (meta["distogram_bins"].shape, meta["distogram_boundaries"].shape) == ((64,), (63,))

    cache = StageExecutorCache()
    init = stages.initial_handles(cache=cache)
    assert set(init) == {"s_init", "z_init", "embedded"}
    sampled = cache.run_fwd_fast(
        stages,
        "sample",
        {"s": init["s_init"], "z": init["z_init"], "embedded": init["embedded"], "key": jax.random.key(9)},
        params={"num_samples": 1, "steps": 2},
    )
    assert (sampled["coords"].shape, sampled["coords"].dtype) == ((1, 32, 3), jnp.float32)

    # PadTo metadata exposes uniform padded lengths across all token-axis arrays.
    p_meta = Boltz2Stages(model, job, precision="fp32", kernel="xla", pad_to=PadTo(tokens=12, atoms=64)).metadata()
    for key_name in ("token_mask", "asym_id", "residue_index", "entity_id", "distogram_atom"):
        assert p_meta[key_name].shape == (12,), key_name
    assert int(p_meta["token_mask"].sum()) == 8
    assert np.all(p_meta["distogram_atom"][8:] == -1)
    assert p_meta["atom_to_token"].shape == (64,)
    assert np.all(p_meta["atom_to_token"][32:] == -1)

    # Cross-binding reuse: two bindings share 1 compiled embed/trunk executable with isolated handles.
    shared = StageExecutorCache()
    s_fold = Boltz2Stages(model, job, precision="fp32", kernel="xla", binding="fold")
    s_conf = Boltz2Stages(model, job, precision="fp32", kernel="xla", binding="conf")
    emb_fold = shared.run_fwd_fast(s_fold, "embed", {})["embedded"]
    emb_conf = shared.run_fwd_fast(s_conf, "embed", {})["embedded"]
    assert shared.compile_count == 1
    assert (emb_fold.binding, emb_conf.binding) == ("fold", "conf")
    shared.run_fwd_fast(s_fold, "trunk_step", {"embedded": emb_fold})
    shared.run_fwd_fast(s_conf, "trunk_step", {"embedded": emb_conf})
    assert shared.compile_count == 2
    with pytest.raises(ValueError, match="cross-binding"):
        shared.run_fwd_fast(s_conf, "trunk_step", {"embedded": emb_fold})
    assert shared.compile_count == 2


def test_bf16_precision_boundaries_and_confidence_streaming(
    model: Boltz2, job: JobFeatures, monkeypatch: pytest.MonkeyPatch
) -> None:
    stages = Boltz2Stages(model, job, precision="bf16", kernel="xla")
    cache = StageExecutorCache()
    emb = cache.run_fwd_fast(stages, "embed", {})
    assert (emb["s_inputs"].dtype, emb["s_init"].dtype, emb["z_init"].dtype) == (
        jnp.float32,
        jnp.float32,
        jnp.bfloat16,
    )

    probs = jax.nn.softmax(jax.random.normal(jax.random.key(1), (4, 20)), axis=-1)
    emb_seq = cache.run_fwd_fast(stages, "embed_sequence", {"res_probs": probs}, params={"rows": (0, 1, 2, 3)})
    assert (emb_seq["s_init"].dtype, emb_seq["z_init"].dtype) == (jnp.float32, jnp.bfloat16)

    t_fast = cache.run_fwd_fast(stages, "trunk_step", {"embedded": emb_seq["embedded"]})
    t_res, _ = cache.run_fwd_with_res(stages, "trunk_step", {"embedded": emb_seq["embedded"]})
    for t_out in (t_fast, t_res):
        assert (t_out["s"].dtype, t_out["z"].dtype) == (jnp.float32, jnp.bfloat16)
        assert (t_out["distogram_logits"].shape, t_out["distogram_logits"].dtype) == ((8, 8, 64), jnp.float32)

    diff_ctx = cache.run_fwd_fast(
        stages, "prepare_diffusion", {"s": t_fast["s"], "z": t_fast["z"], "embedded": emb_seq["embedded"]}
    )["diff_ctx"]
    denoised = cache.run_fwd_fast(
        stages,
        "denoise",
        {"diff_ctx": diff_ctx, "x_noisy": jnp.ones((1, 32, 3), jnp.float32), "sigma": jnp.array([1.0], jnp.float32)},
    )
    assert denoised["x_denoised"].dtype == jnp.float32

    coords = 3.0 * jax.random.normal(jax.random.key(2), (2, 32, 3))
    conf_args = {"s": t_fast["s"], "z": t_fast["z"], "embedded": emb_seq["embedded"], "coords": coords}
    conf_plain = cache.run_fwd_fast(stages, "confidence", conf_args)
    assert all(v.dtype == jnp.float32 for v in conf_plain.values())
    monkeypatch.setenv("MUFOLD_STREAM_CONFIDENCE_ABOVE", "4")
    conf_stream = cache.run_fwd_fast(stages, "confidence", conf_args)
    for k in conf_plain:
        np.testing.assert_allclose(conf_stream[k], conf_plain[k], atol=1e-5, rtol=1e-5)


def test_gradient_parity_boltz_design_denoise_and_remat(model: Boltz2, job: JobFeatures) -> None:
    stages = Boltz2Stages(model, job, precision="fp32", kernel="xla")
    cache = StageExecutorCache()
    binder_rows = np.array([0, 1, 2, 3], dtype=np.int32)
    probs = jax.nn.softmax(jax.random.normal(jax.random.key(3), (4, 20)), axis=-1)
    coords = 4.0 * jax.random.normal(jax.random.key(4), (1, 32, 3))

    # 1. Chained stages: embed_sequence -> trunk_step -> distogram + confidence vs BoltzDesignLoss.
    emb_out, h_emb = cache.run_fwd_with_res(
        stages,
        "embed_sequence",
        {"res_probs": probs},
        params={"rows": tuple(binder_rows.tolist()), "straight_through": ("profile",)},
    )
    trunk_out, h_trunk = cache.run_fwd_with_res(
        stages, "trunk_step", {"embedded": emb_out["embedded"]}, params={"recycles": 1, "remat": True}
    )
    disto_out, h_disto = cache.run_fwd_with_res(stages, "distogram", {"z": trunk_out["z"]})
    conf_args = {
        "s": trunk_out["s"],
        "z": trunk_out["z"],
        "embedded": emb_out["embedded"],
        "coords": coords,
        "distogram_logits": disto_out["distogram_logits"],
    }
    conf_out, h_conf = cache.run_fwd_with_res(
        stages, "confidence", conf_args, params={"keep_logits": True, "remat": True}
    )

    ct_disto = jax.random.normal(jax.random.key(5), disto_out["distogram_logits"].shape)
    ct_plddt = jax.random.normal(jax.random.key(6), conf_out["plddt_token"].shape)
    ct_pae = jax.random.normal(jax.random.key(7), conf_out["pae"].shape)

    g_conf = cache.run_bwd_from_res(h_conf, {"plddt_token": ct_plddt, "pae": ct_pae})
    g_disto = cache.run_bwd_from_res(h_disto, {"distogram_logits": ct_disto + g_conf["distogram_logits"]})
    g_trunk = cache.run_bwd_from_res(h_trunk, {"s": g_conf["s"], "z": g_conf["z"] + g_disto["z"]})
    g_emb = cache.run_bwd_from_res(h_emb, {"embedded": jax.tree.map(jnp.add, g_trunk["embedded"], g_conf["embedded"])})

    design = BoltzDesignLoss(
        model,
        job.features,
        binder_rows,
        output_loss=BinderTargetContact(),
        recycling_steps=0,
        kernel="xla",
        trunk_precision="fp32",
        remat=True,
        straight_through=("profile",),
    )

    def ref_loss(p: jax.Array) -> jax.Array:
        feats, trunk = design.trunk(p, key=jax.random.key(0))
        conf = model.confidence(feats, trunk, coords, kernel="xla", remat=True, padded=False, keep_pair_logits=True)
        return jnp.sum(trunk.pdistogram * ct_disto) + jnp.sum(conf["plddt"] * ct_plddt) + jnp.sum(conf["pae"] * ct_pae)

    np.testing.assert_allclose(g_emb["res_probs"], jax.grad(ref_loss)(probs), atol=1e-4, rtol=1e-4)

    # 2. trunk_step remat_vjp matches fwd_with_res + bwd_from_res; absent optional output raises ValueError.
    g_trunk_remat = cache.run_remat_vjp(
        stages,
        "trunk_step",
        {"embedded": emb_out["embedded"]},
        {"s": g_conf["s"], "z": g_conf["z"] + g_disto["z"]},
        params={"recycles": 1, "remat": True},
    )
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5),
        g_trunk_remat["embedded"],
        g_trunk["embedded"],
    )
    with pytest.raises(ValueError, match="absent"):
        cache.run_remat_vjp(
            stages,
            "confidence",
            {"s": trunk_out["s"], "z": trunk_out["z"], "embedded": emb_out["embedded"], "coords": coords},
            {"plddt_logits": jnp.ones((1, 8, 50), jnp.float32)},
            params={"keep_logits": False, "remat": True},
        )

    # 3. prepare_diffusion -> denoise VJP chaining back to (x_noisy, sigma, s, z) matches monolithic jax.grad.
    diff_out, h_prep = cache.run_fwd_with_res(
        stages, "prepare_diffusion", {"s": trunk_out["s"], "z": trunk_out["z"], "embedded": emb_out["embedded"]}
    )
    x_noisy = jax.random.normal(jax.random.key(8), (2, 32, 3))
    sigma = jnp.array([1.2, 2.5], jnp.float32)
    ct_x = jax.random.normal(jax.random.key(9), x_noisy.shape)
    _, h_den = cache.run_fwd_with_res(
        stages, "denoise", {"diff_ctx": diff_out["diff_ctx"], "x_noisy": x_noisy, "sigma": sigma}
    )
    g_den = cache.run_bwd_from_res(h_den, {"x_denoised": ct_x})
    g_prep = cache.run_bwd_from_res(h_prep, {"diff_ctx": g_den["diff_ctx"]})

    prep_fn, den_fn = stages.stage_callable("prepare_diffusion"), stages.stage_callable("denoise")

    def ref_den_chain(s_in: jax.Array, z_in: jax.Array, xn: jax.Array, sg: jax.Array) -> jax.Array:
        ctx = prep_fn({"s": s_in, "z": z_in, "embedded": emb_out["embedded"]})["diff_ctx"]
        return jnp.sum(den_fn({"diff_ctx": ctx, "x_noisy": xn, "sigma": sg})["x_denoised"] * ct_x)

    gs_ref, gz_ref, gx_ref, gsg_ref = jax.grad(ref_den_chain, argnums=(0, 1, 2, 3))(
        trunk_out["s"], trunk_out["z"], x_noisy, sigma
    )
    np.testing.assert_allclose(g_den["x_noisy"], gx_ref, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_den["sigma"], gsg_ref, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_prep["s"], gs_ref, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(g_prep["z"], gz_ref, atol=1e-4, rtol=1e-4)
