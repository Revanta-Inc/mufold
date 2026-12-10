from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Job, Protein
from mufold.design import BinderTargetContact, BinderTargetPAE, IPTMLoss, PLDDTLoss, WithinBinderContact
from mufold.design.optimizers import batch_value_and_grad
from mufold.models.esmfold2 import _inference_stages as stages_mod
from mufold.models.esmfold2 import inference as inference_mod
from mufold.models.esmfold2.data import features_for_job
from mufold.models.esmfold2.design import ESMFold2DesignLoss
from mufold.models.esmfold2.inference import SamplerConfig, predict, prepare
from mufold.models.esmfold2.model.heads import intra_token_index
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.models.esmfold2.tests._fixtures import CCD_STORE, random_lm_states, tiny_model
from mufold.nn.precision import autocast


@pytest.fixture(scope="module")
def job():
    if not CCD_STORE.exists():
        pytest.skip("no CCD store")
    return features_for_job(Job("pair", [Protein("MKTAYIAKQRQ"), Protein("GSHSAKVLTG")]), ccd=CCD_STORE)


@pytest.mark.parametrize("kind", ["experimental", "release"])
def test_a_stacked_esmc_predicts_what_the_unrolled_one_does(kind, job):
    model = tiny_model(kind, esmc=True)
    kwargs: dict[str, Any] = {
        "sampler": SamplerConfig(num_steps=3, num_samples=1),
        "recycling_steps": 1,
        "lm_dropout": None,
    }
    a = predict(model, job, key=jax.random.key(1), **kwargs)
    b = predict(prepare(model), job, key=jax.random.key(1), **kwargs)
    np.testing.assert_allclose(np.asarray(b.distogram_logits), np.asarray(a.distogram_logits), atol=1e-4, rtol=1e-4)
    deviation = float(jnp.abs(b.coords - a.coords).max() / jnp.abs(a.coords).max())
    assert deviation < 5e-4, deviation


def trunk_inputs(model, job, key):
    f = {k: jnp.asarray(v) for k, v in job.features.items()}
    draws = model.draw_trunk(key, job.n_token, msa_depth=f["msa"].shape[0], num_loops=2)
    return f, model.embed_inputs(f), random_lm_states(job.n_token), draws


@pytest.mark.parametrize("kind", ["experimental", "release"])
@pytest.mark.parametrize("fp32_residuals", [False, True])
def test_the_bf16_trunk_runs_in_bfloat16_and_follows_float32(kind, fp32_residuals, job):
    model = tiny_model(kind)
    f, inputs, hidden, draws = trunk_inputs(model, job, jax.random.key(2))

    def trunk(precision):
        return model.trunk_with_state(
            f,
            inputs,
            hidden,
            draws,
            num_loops=2,
            kernel="xla",
            precision=precision,
            fp32_residuals=fp32_residuals and precision == "bf16",
        )

    jaxpr = {p: str(jax.make_jaxpr(lambda p=p: trunk(p))()) for p in ("fp32", "bf16")}
    assert "bf16[" not in jaxpr["fp32"]
    assert jaxpr["bf16"].count("bf16[") > 100
    (z32, _), (z16, state16) = trunk("fp32"), trunk("bf16")
    assert z16.dtype == state16.z.dtype == jnp.float32
    assert np.isfinite(np.asarray(z16)).all()
    assert not np.array_equal(np.asarray(z16), np.asarray(z32))
    is_bf16_rounded = np.array_equal(
        np.asarray(state16.z), np.asarray(state16.z.astype(jnp.bfloat16).astype(jnp.float32))
    )
    assert is_bf16_rounded is (not fp32_residuals)
    relative = float(jnp.abs(z16 - z32).max() / jnp.abs(z32).max())
    assert relative < 5e-2, relative


def test_bf16_leaves_the_structure_head_and_confidence_readouts_float32(job):
    model = tiny_model("experimental", esmc=True)
    result = predict(
        model,
        job,
        key=jax.random.key(1),
        sampler=SamplerConfig(num_steps=3, num_samples=1),
        recycling_steps=1,
        precision="bf16",
    )
    assert result.coords.dtype == jnp.float32
    assert result.confidence.plddt_atom.dtype == jnp.float32
    assert result.confidence.plddt_token.dtype == jnp.float32
    assert np.isfinite(np.asarray(result.coords)).all()


def test_the_gradient_of_a_bf16_trunk_points_where_the_float32_one_does(job):
    model = tiny_model("experimental")
    f, inputs, hidden, draws = trunk_inputs(model, job, jax.random.key(2))

    def loss(h, precision):
        z = model.trunk(f, inputs, h, draws, num_loops=2, kernel="xla", precision=precision)
        return jnp.sum(jnp.sin(model.distogram(z)))

    g32 = jax.grad(lambda h: loss(h, "fp32"))(hidden)
    g16 = jax.grad(lambda h: loss(h, "bf16"))(hidden)
    cosine = float(jnp.vdot(g32, g16) / (jnp.linalg.norm(g32) * jnp.linalg.norm(g16)))
    assert cosine > 0.98, cosine


@pytest.mark.slow
@pytest.mark.parametrize("objective", ["contact", "confidence"])
def test_bf16_trunk_gives_design_the_same_step_on_the_released_weights(objective, weights_root):
    model = fx_.released_model(weights_root)
    binder = 24
    features = fx_.released_binder(weights_root, binder, "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQ")
    terms = (
        BinderTargetContact() + WithinBinderContact()
        if objective == "contact"
        else PLDDTLoss() + BinderTargetPAE() + IPTMLoss()
    )
    x = jax.nn.softmax(jax.random.normal(jax.random.key(0), (1, binder, 20)) * 2)
    keys = jax.random.split(jax.random.key(100), 1)
    steps = {}
    for precision in ("fp32", "bf16"):
        loss = ESMFold2DesignLoss(
            model,
            features,
            output_loss=terms,
            kernel="xla",
            trunk_precision=precision,
            recycling_steps=1,
            sampling_steps=2,
        )
        (value, _), grad = batch_value_and_grad(loss, x, keys)
        steps[precision] = (float(value[0]), np.asarray(grad[0] - grad[0].mean(-1, keepdims=True)))
    (l32, g32), (l16, g16) = steps["fp32"], steps["bf16"]
    assert np.isfinite(g16).all()
    assert abs(l16 - l32) / abs(l32) < 5e-3
    cosine = float((g32 * g16).sum() / (np.linalg.norm(g32) * np.linalg.norm(g16)))
    assert cosine > (0.97 if objective == "contact" else 0.99), cosine


def _synthetic_features(n_tokens: int = 9, n_atoms: int = 32, msa_rows: int = 2) -> dict[str, jax.Array]:
    atom_to_token = np.minimum(np.arange(n_atoms, dtype=np.int32) // 3, n_tokens - 1)
    atom_mask = np.arange(n_atoms) < (n_tokens * 3)
    rep_idx = np.arange(n_tokens, dtype=np.int32) * 3
    return {
        "token_index": jnp.arange(n_tokens, dtype=jnp.int32),
        "residue_index": jnp.arange(n_tokens, dtype=jnp.int32),
        "asym_id": jnp.zeros(n_tokens, dtype=jnp.int32),
        "sym_id": jnp.zeros(n_tokens, dtype=jnp.int32),
        "entity_id": jnp.zeros(n_tokens, dtype=jnp.int32),
        "res_type": jnp.full((n_tokens,), 5, dtype=jnp.int32),
        "token_bonds": jnp.zeros((n_tokens, n_tokens, 1), dtype=jnp.float32),
        "token_attention_mask": jnp.ones(n_tokens, dtype=jnp.bool_),
        "ref_pos": jax.random.normal(jax.random.key(11), (n_atoms, 3)),
        "ref_element": jnp.full((n_atoms,), 6, dtype=jnp.int32),
        "ref_charge": jnp.zeros(n_atoms, dtype=jnp.float32),
        "ref_atom_name_chars": jnp.zeros((n_atoms, 4), dtype=jnp.int32),
        "ref_space_uid": jnp.asarray(atom_to_token),
        "atom_attention_mask": jnp.asarray(atom_mask),
        "atom_to_token": jnp.asarray(atom_to_token),
        "distogram_atom_idx": jnp.asarray(rep_idx),
        "msa": jnp.full((msa_rows, n_tokens), 5, dtype=jnp.int32),
        "has_deletion": jnp.zeros((msa_rows, n_tokens), dtype=jnp.float32),
        "deletion_value": jnp.zeros((msa_rows, n_tokens), dtype=jnp.float32),
        "msa_attention_mask": jnp.ones((msa_rows, n_tokens), dtype=jnp.bool_),
        "deletion_mean": jnp.zeros(n_tokens, dtype=jnp.float32),
    }


def test_large_n_eviction_is_unconditional_and_small_n_checks_vram_headroom(monkeypatch):
    evicted_batches: list[int] = []
    graphs_evicted: list[int] = []
    fake_hpf = SimpleNamespace(
        evict_cached_arrays=lambda leaves: evicted_batches.append(len(leaves)),
        mem_info=lambda: (80 << 30, 96 << 30),
    )
    monkeypatch.setattr(inference_mod, "load_highpairformer", lambda: fake_hpf)
    monkeypatch.setattr(stages_mod.hpf_jax, "active_kernel_backend", lambda: None, raising=False)
    monkeypatch.setattr(stages_mod.hpf_jax, "evict_stage_graphs", lambda: graphs_evicted.append(1), raising=False)
    tree = {"w": jnp.ones((4, 4))}

    # Normal N <= BF16_PAIR_ABOVE (2048): stays resident.
    assert not stages_mod._release_device_weights(tree, needed_bytes=10 << 30, n_tokens=746)
    assert evicted_batches == []
    assert graphs_evicted == []

    # Lowered MUFOLD_EVICT_ESMC_ABOVE still respects free VRAM headroom when N <= BF16_PAIR_ABOVE.
    monkeypatch.setenv("MUFOLD_EVICT_ESMC_ABOVE", "512")
    assert not stages_mod._release_device_weights(tree, needed_bytes=10 << 30, n_tokens=746)
    assert stages_mod._release_device_weights(tree, needed_bytes=90 << 30, n_tokens=746)
    assert evicted_batches == [1]
    assert graphs_evicted == []

    # Above BF16_PAIR_ABOVE: unconditionally evicts weights AND stage graphs regardless of free VRAM.
    assert stages_mod._release_device_weights(tree, needed_bytes=1 << 20, n_tokens=4096)
    assert evicted_batches == [1, 1]
    assert graphs_evicted == [1]


@pytest.mark.parametrize(("kind", "disable_msa"), [("release", False), ("release", True), ("experimental", False)])
def test_large_n_inplace_and_host_carry_paths_match_on_device_bf16(kind, disable_msa, monkeypatch):
    model = tiny_model(kind, disable_msa_features=disable_msa)
    if disable_msa:
        model = model.__class__(
            model.config.evolve(msa_encoder=model.config.msa_encoder.__class__(enabled=False)), key=jax.random.key(0)
        )
    n_tokens = 9
    f = _synthetic_features(n_tokens=n_tokens, n_atoms=32, msa_rows=1 if disable_msa else 2)
    if disable_msa:
        for k in ("msa", "has_deletion", "deletion_value", "msa_attention_mask"):
            f.pop(k)
    hidden = random_lm_states(n_tokens).astype(jnp.bfloat16)

    for var in ("MUFOLD_BF16_PAIR_ABOVE", "MUFOLD_RECOMPUTE_LM_Z_ABOVE", "MUFOLD_RECOMPUTE_Z_INIT_ABOVE"):
        monkeypatch.setenv(var, "4")

    inputs = model.embed_inputs(f, retain_encodings=False, retain_z_init=False, pair_dtype=jnp.bfloat16)
    draws = model.draw_trunk(
        jax.random.key(7),
        n_tokens,
        msa_depth=f["msa"].shape[0] if "msa" in f else None,
        num_loops=1,
        lm_dropout=0.3,
        init_dtype=jnp.bfloat16,
    )
    if kind == "release":
        assert draws.parcae_init is not None
        assert draws.parcae_init.dtype == jnp.bfloat16
    else:
        assert draws.lm_dropout_keep is None
        assert draws.lm_dropout_keys is not None

    # On-device bf16 (HOST_PARCAE_CARRY_ABOVE not triggered) vs 1x host-slab carry (HOST_PARCAE_CARRY_ABOVE=4).
    monkeypatch.setenv("MUFOLD_HOST_PARCAE_CARRY_ABOVE", "99999")
    z_on_dev = model.trunk(f, inputs, hidden, draws, num_loops=1, lm_dropout=0.3, kernel="xla", precision="bf16")
    z_with_state, state = model.trunk_with_state(
        f, inputs, hidden, draws, num_loops=1, lm_dropout=0.3, kernel="xla", precision="bf16"
    )
    assert z_on_dev.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(z_on_dev, np.float32), np.asarray(z_with_state, np.float32))
    assert state.z.dtype == jnp.bfloat16

    monkeypatch.setenv("MUFOLD_HOST_PARCAE_CARRY_ABOVE", "4")
    z_host_carry = model.trunk(f, inputs, hidden, draws, num_loops=1, lm_dropout=0.3, kernel="xla", precision="bf16")
    np.testing.assert_array_equal(np.asarray(z_host_carry, np.float32), np.asarray(z_on_dev, np.float32))

    # Exercise in-place DiffusionConditioning.pair and 1x in-place ConfidenceHead + compact bf16 logits.
    rel_slice = lambda i0, sz: model.rel_pos_encoding_slice(f, i0, sz)  # noqa: E731
    bonds_slice = lambda i0, sz: model.token_bonds_encoding_slice(f, i0, sz)  # noqa: E731
    with autocast(jnp.bfloat16):
        z_cond_in_place = model.structure_head.diffusion_module.conditioning.pair(
            z_on_dev, rel_pos_slice=rel_slice, row_chunk=4
        )
        z_cond_unchunked = model.structure_head.diffusion_module.conditioning.pair(
            z_on_dev, rel_pos_slice=rel_slice, row_chunk=64
        )
    z_cond_fp32 = model.structure_head.diffusion_module.conditioning.pair(
        z_on_dev.astype(jnp.float32), rel_pos_slice=rel_slice, row_chunk=4
    )
    assert z_cond_in_place.dtype == jnp.bfloat16
    np.testing.assert_allclose(
        np.asarray(z_cond_in_place, np.float32), np.asarray(z_cond_unchunked, np.float32), rtol=2e-2, atol=4e-2
    )
    np.testing.assert_allclose(np.asarray(z_cond_in_place, np.float32), np.asarray(z_cond_fp32), rtol=5e-2, atol=5e-2)

    head = model.confidence_head
    assert head is not None
    intra = jnp.asarray(intra_token_index(np.asarray(f["atom_to_token"])))
    monkeypatch.setenv("MUFOLD_HOST_PARCAE_CARRY_ABOVE", "99999")
    conf_dev = head(
        inputs.s_inputs,
        z_on_dev,
        f["ref_pos"],
        f["distogram_atom_idx"],
        inputs.token_mask,
        f["atom_to_token"],
        intra,
        rel_pos_slice=rel_slice,
        bonds_slice=bonds_slice,
        kernel="xla",
        trunk_dtype=jnp.bfloat16,
        keep_logits=True,
        compute_tm_expected=True,
    )
    monkeypatch.setenv("MUFOLD_HOST_PARCAE_CARRY_ABOVE", "4")
    conf_host = head(
        inputs.s_inputs,
        z_on_dev,
        f["ref_pos"],
        f["distogram_atom_idx"],
        inputs.token_mask,
        f["atom_to_token"],
        intra,
        rel_pos_slice=rel_slice,
        bonds_slice=bonds_slice,
        kernel="xla",
        trunk_dtype=jnp.bfloat16,
        keep_logits=True,
        compute_tm_expected=True,
    )
    assert conf_host["pae_logits"].dtype == jnp.bfloat16
    assert conf_host["pae"].dtype == jnp.float32
    assert conf_host["tm_expected"].dtype == jnp.float32
    for key_name in conf_dev:
        np.testing.assert_array_equal(
            np.asarray(conf_host[key_name], np.float32), np.asarray(conf_dev[key_name], np.float32)
        )
