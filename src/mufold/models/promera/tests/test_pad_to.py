from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

import mufold.models.promera.inference as predict_module
from mufold import Assembly, Ligand, PadTo, Protein
from mufold.design import PairContacts
from mufold.models.promera.config import (
    Dims,
    InferenceConfig,
    MSAConfig,
    PairformerConfig,
    PromeraConfig,
    ScoreModelConfig,
)
from mufold.models.promera.data import DistanceConditioning, JobFeatures, features_for_job, pad_features
from mufold.models.promera.inference import precompile, predict, steered_predict
from mufold.models.promera.model import PromeraModel
from mufold.models.promera.sampler import sample_diffusion
from mufold.sampling import SamplerDraws
from mufold.steering import SteeringConfig
from mufold.tests.test_stages import patch_fake_stages
from mufold.weights import repo_path

CCD = repo_path("promera", "ccd_ideal.npz")
pytestmark = pytest.mark.skipif(not exists(CCD), reason="no weights/promera/ccd_ideal.npz")

A3M = ">query\nMKTAYIAK\n>a\nMKTAYLAK\n>b\nMRTAYIAK\n"
TOLERANCE = 1e-4


@pytest.fixture(scope="module")
def tiny_model() -> PromeraModel:
    cfg = PromeraConfig(
        dims=Dims(atom_s=16, atom_z=4, token_s=16, token_z=8),
        input_embedder_atom_encoder_depth=0,
        input_embedder_atom_encoder_heads=2,
        msa=MSAConfig(msa_s=8, msa_blocks=1, pairwise_head_width=4, pairwise_num_heads=2),
        pairformer=PairformerConfig(num_blocks=1, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2),
        confidence_pairformer=PairformerConfig(num_blocks=1, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2),
        contact_pairformer=PairformerConfig(num_blocks=1, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2),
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
    )
    shape = eqx.filter_eval_shape(PromeraModel, cfg, key=jax.random.key(0))
    rng = np.random.default_rng(7)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x, shape
    )


@pytest.fixture(scope="module")
def job():
    spec = Assembly(
        (Protein("MKTAYIAK", ids="A", unpaired_msa=A3M), Protein("GSHM", ids="B"), Ligand("ATP", ids="C")),
        name="padded",
    )
    return features_for_job(spec, rng=np.random.RandomState(0))


def _relative(a: jax.Array | np.ndarray, b: jax.Array | np.ndarray) -> float:
    a_np, b_np = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a_np - b_np).max() / max(float(np.abs(b_np).max()), 1e-6))


def _draws_for(n_atom: int, pad_atoms: int = 0) -> SamplerDraws:
    keys = jax.random.split(jax.random.key(9), 4)
    init = jax.random.normal(keys[0], (2, n_atom, 3))
    noise = jax.random.normal(keys[1], (2, 3, n_atom, 3))
    rotation = jnp.broadcast_to(jnp.eye(3), (2, 3, 3, 3))
    translation = jax.random.normal(keys[2], (2, 3, 3))
    pad = ((0, 0), (0, pad_atoms), (0, 0))
    return SamplerDraws(
        jnp.pad(init, pad),
        jnp.pad(noise, ((0, 0), *pad)),
        rotation,
        translation,
    )


def _run_stages(
    model: PromeraModel,
    features: dict[str, np.ndarray],
    draws: SamplerDraws,
    *,
    masked_centering: bool = True,
    break_masks: bool = False,
) -> dict[str, jax.Array]:
    feats = {k: jnp.asarray(v) for k, v in features.items()}
    if break_masks:
        feats = feats | {
            "token_pad_mask": jnp.ones_like(feats["token_pad_mask"]),
            "atom_pad_mask": jnp.ones_like(feats["atom_pad_mask"]),
            "msa_mask": jnp.ones_like(feats["msa_mask"]),
        }
    trunk = eqx.filter_jit(lambda m, f: m.pairformer_forward(f, 2, key=jax.random.key(0), kernel="xla"))(model, feats)
    cfg = InferenceConfig(recycling_steps=1, diffusion_steps=3, diffusion_samples=2)
    score = model.structure_module.score_model
    ctx = eqx.filter_jit(lambda m, f, t: score.context(f, t.s_inputs, t.s, t.z, t.relpos, 2))(model, feats, trunk)
    coords = eqx.filter_jit(
        lambda m, f, c: sample_diffusion(
            m.structure_module,
            f,
            c,
            cfg.diffusion,
            num_samples=2,
            num_steps=3,
            key=jax.random.key(0),
            masked_centering=masked_centering,
            draws=draws,
        )
    )(model, feats, ctx)
    conf = eqx.filter_jit(lambda m, f, t, x: jax.lax.map(lambda s: m.sm_confidence_module(f, t, s, kernel="xla"), x))(
        model, feats, trunk, coords
    )
    contact = eqx.filter_jit(lambda m, f, t, x: jax.lax.map(lambda s: m.contact_module(f, t, s, kernel="xla"), x))(
        model, feats, trunk, coords
    )
    return {
        "s": trunk.s,
        "z": trunk.z,
        "distogram_logits": trunk.distogram_logits,
        "coords": coords,
        "plddt": conf["plddt"],
        "pae": conf["pae"],
        "pde": conf["pde"],
        "contact_logits": contact["contact_logits"],
        "pred_dist": contact["pred_dist"],
    }


def test_pad_features_grows_every_axis_and_rejects_bad_targets(job) -> None:
    n, a, m = job.n_token, job.n_allocated_atom, job.features["msa"].shape[0]
    padded = pad_features(job.features, tokens=n + 7, atoms=a + 64, msa_rows=m + 5)
    assert len(padded["token_index"]) == n + 7
    assert len(padded["ref_pos"]) == a + 64
    assert padded["msa"].shape == (m + 5, n + 7)
    assert padded["token_pad_mask"][:n].all()
    assert not padded["token_pad_mask"][n:].any()
    assert np.array_equal(padded["atom_pad_mask"][:a], job.features["atom_pad_mask"])
    assert not padded["atom_pad_mask"][a:].any()
    assert not padded["msa_mask"][m:].any()
    assert not padded["msa_mask"][:, n:].any()

    cond_job = features_for_job(
        Assembly((Protein("ACDEF", ids="A"),), name="cond"),
        rng=np.random.RandomState(0),
        conditioning=DistanceConditioning(np.zeros((5, 3), np.float32), np.ones(5, bool)),
    )
    cond_padded = pad_features(cond_job.features, tokens=9, atoms=cond_job.n_allocated_atom + 32)
    assert cond_padded["distogram_emb"].shape == (9, 9)
    assert cond_padded["distogram_mask"].shape == (9, 9)
    assert not cond_padded["distogram_mask"][5:].any()
    assert not cond_padded["distogram_mask"][:, 5:].any()

    with pytest.raises(ValueError, match="multiple of 32"):
        pad_features(job.features, tokens=n, atoms=a + 1)
    with pytest.raises(ValueError, match="cannot pad"):
        pad_features(job.features, tokens=n - 1, atoms=a)
    with pytest.raises(ValueError, match="classify it"):
        pad_features(job.features | {"unknown": np.zeros(n)}, tokens=n, atoms=a)


def test_padded_job_gives_the_unpadded_outputs(tiny_model, job) -> None:
    n, a_alloc, a_real, m = job.n_token, job.n_allocated_atom, job.n_atom, job.features["msa"].shape[0]
    pt, pa, pm = 9, 64, 5
    padded = pad_features(job.features, tokens=n + pt, atoms=a_alloc + pa, msa_rows=m + pm)
    plain = _run_stages(tiny_model, job.features, _draws_for(a_alloc))
    grown = _run_stages(tiny_model, padded, _draws_for(a_alloc, pa))

    assert _relative(grown["s"][:n], plain["s"]) < TOLERANCE
    assert _relative(grown["z"][:n, :n], plain["z"]) < TOLERANCE
    assert _relative(grown["distogram_logits"][:n, :n], plain["distogram_logits"]) < TOLERANCE
    assert _relative(grown["coords"][:, :a_real], plain["coords"][:, :a_real]) < TOLERANCE
    assert _relative(grown["plddt"][:, :n], plain["plddt"]) < TOLERANCE
    assert _relative(grown["pae"][:, :n, :n], plain["pae"]) < TOLERANCE
    assert _relative(grown["pde"][:, :n, :n], plain["pde"]) < TOLERANCE
    assert _relative(grown["contact_logits"][:, :n, :n], plain["contact_logits"]) < TOLERANCE
    assert _relative(grown["pred_dist"][:, :n, :n], plain["pred_dist"]) < TOLERANCE


def test_breaking_the_masks_changes_the_outputs(tiny_model, job) -> None:
    n, a_alloc, m = job.n_token, job.n_allocated_atom, job.features["msa"].shape[0]
    padded = pad_features(job.features, tokens=n + 9, atoms=a_alloc + 64, msa_rows=m + 3)
    plain = _run_stages(tiny_model, job.features, _draws_for(a_alloc))
    broken = _run_stages(tiny_model, padded, _draws_for(a_alloc, 64), break_masks=True)
    assert _relative(broken["z"][:n, :n], plain["z"]) > 1e-3


def test_masked_centering_keeps_rollout_invariant_to_atom_padding(tiny_model, job) -> None:
    n, a_alloc, a_real = job.n_token, job.n_allocated_atom, job.n_atom
    padded = pad_features(job.features, tokens=n, atoms=a_alloc + 64)
    base_draws = _draws_for(a_alloc)
    extra_init = jax.random.normal(jax.random.key(42), (2, 64, 3))
    extra_noise = jax.random.normal(jax.random.key(43), (2, 3, 64, 3))
    noisy_draws = SamplerDraws(
        jnp.concatenate([base_draws.init_noise, extra_init], axis=1),
        jnp.concatenate([base_draws.noise, extra_noise], axis=2),
        base_draws.rotation,
        base_draws.translation,
    )
    masked_plain = _run_stages(tiny_model, job.features, base_draws, masked_centering=True)
    masked_padded = _run_stages(tiny_model, padded, noisy_draws, masked_centering=True)
    assert _relative(masked_padded["coords"][:, :a_real], masked_plain["coords"][:, :a_real]) < TOLERANCE

    unmasked_plain = _run_stages(tiny_model, job.features, base_draws, masked_centering=False)
    unmasked_padded = _run_stages(tiny_model, padded, noisy_draws, masked_centering=False)
    assert _relative(unmasked_padded["coords"][:, :a_real], unmasked_plain["coords"][:, :a_real]) > 1e-2


def test_predict_with_pad_to_cuts_back_and_shares_compiled_stages(tiny_model, job, monkeypatch) -> None:
    small = features_for_job(Assembly((Protein("ACDEF", ids="A"),), name="small"), rng=np.random.RandomState(1))
    pad = PadTo.fit([small, job])
    pad = replace(pad, tokens=pad.tokens + 4, atoms=pad.atoms + 32)
    cfg = InferenceConfig(recycling_steps=0, diffusion_steps=2, diffusion_samples=2)

    predict_module.compilation_cache.clear()
    precompile(
        eqx.filter_eval_shape(lambda: tiny_model),
        small,
        cfg=cfg,
        kernel="xla",
        precision="fp32",
        pad_to=pad,
    )
    before = len(predict_module.compilation_cache)
    assert before == 1

    for item in (small, job):
        result = predict(tiny_model, item, cfg=cfg, kernel="xla", precision="fp32", pad_to=pad)
        assert result.coords.shape == (2, item.n_atom, 3)
        assert result.distogram_logits.shape[:2] == (item.n_token, item.n_token)
        assert result.confidence.plddt_token.shape == (2, item.n_token)
        assert result.confidence.pae.shape == (2, item.n_token, item.n_token)
        assert np.isfinite(result.coords).all()
    assert len(predict_module.compilation_cache) == before
    patch_fake_stages(monkeypatch, predict_module, "_compiled", pos=1)
    res = predict(tiny_model, job, cfg=cfg, kernel="xla", precision="fp32", keep_confidence_logits=True, pad_to=pad)
    assert isinstance(res.coords, np.ndarray)
    assert isinstance(res.distogram_logits, np.ndarray)
    assert isinstance(res.confidence.plddt_logits, np.ndarray)
    assert res.coords.shape == (2, job.n_atom, 3)
    assert res.distogram_logits.shape[:2] == (job.n_token, job.n_token)
    assert res.confidence.pae is not None
    assert res.confidence.pae.shape == (2, job.n_token, job.n_token)


def test_steered_predict_with_pad_to_matches_unpadded_steering(tiny_model, job) -> None:
    objective = PairContacts([[0, 5]], cutoff=6.0)
    steer_cfg = SteeringConfig(steps=2, lr=0.05, release=1)
    inf_cfg = InferenceConfig(recycling_steps=0, diffusion_steps=2, diffusion_samples=1)
    pad = PadTo(
        tokens=job.n_token + 6,
        atoms=job.n_allocated_atom + 64,
        msa_rows=job.features["msa"].shape[0] + 3,
    )
    plain, plain_report = steered_predict(
        tiny_model, job, objective=objective, config=steer_cfg, cfg=inf_cfg, kernel="xla", precision="fp32"
    )
    padded, padded_report = steered_predict(
        tiny_model, job, objective=objective, config=steer_cfg, cfg=inf_cfg, kernel="xla", precision="fp32", pad_to=pad
    )
    assert padded.coords.shape == plain.coords.shape
    assert padded.distogram_logits.shape == plain.distogram_logits.shape
    assert padded_report.loss_at_zero_offset == pytest.approx(plain_report.loss_at_zero_offset, abs=1e-4)
    assert padded_report.loss_before_release == pytest.approx(plain_report.loss_before_release, abs=1e-4)
    assert padded_report.loss_after_release == pytest.approx(plain_report.loss_after_release, abs=1e-4)


def test_non_prefix_masks_compact_outputs_and_metadata(tiny_model, monkeypatch) -> None:
    base = features_for_job(Assembly((Protein("AA", ids="A"),), name="np"), rng=np.random.RandomState(2))
    padded = dict(pad_features(base.features, tokens=4, atoms=base.n_allocated_atom + 32))
    # Insert an interior False token at index 1 and an interior False atom at index 1.
    tok_mask = np.array([True, False, True, False])
    atom_mask = padded["atom_pad_mask"].copy()
    atom_to_tok = np.where(padded["atom_to_token"] == 1, 2, padded["atom_to_token"])
    atom_mask[1] = False
    atom_mask[base.n_atom] = True
    atom_to_tok[base.n_atom] = 0
    padded["token_pad_mask"] = tok_mask
    padded["atom_pad_mask"] = atom_mask
    padded["atom_to_token"] = atom_to_tok
    padded["frames_mask"] = np.array([1, 0, 1, 0], dtype=np.int32)
    padded["token_to_rep_atom"] = np.array([0, 0, int(np.flatnonzero(atom_to_tok == 2)[0]), 0], dtype=np.int32)
    gapped = JobFeatures("np", padded, base.atom_array, base.structure, base.host, components=base.components)

    stats = patch_fake_stages(monkeypatch, predict_module, "_compiled", pos=1)
    cfg = InferenceConfig(recycling_steps=0, diffusion_steps=2, diffusion_samples=2)
    pad = PadTo(tokens=6, atoms=gapped.n_allocated_atom + 32)
    res = predict(tiny_model, gapped, cfg=cfg, kernel="xla", precision="fp32", keep_confidence_logits=True, pad_to=pad)
    dist = res.distogram_distribution
    assert stats["slice_views"] > 0
    assert res.coords.shape == (2, base.n_atom, 3)
    assert res.distogram_logits.shape[:2] == (2, 2)
    assert res.confidence.pae is not None
    assert res.confidence.pae.shape == (2, 2, 2)
    assert res.confidence.plddt_logits is not None
    assert res.confidence.plddt_logits.shape[:2] == (2, 2)
    assert res.confidence.pae_logits is not None
    assert res.confidence.pae_logits.shape[:3] == (2, 2, 2)
    assert dist.token_mask.tolist() == [True, True]
    assert dist.atom_token is not None
    assert int(dist.atom_token.max()) == 1
    assert len(res.samples()) == 2
    assert res.samples()[0].n_atom == base.n_atom
