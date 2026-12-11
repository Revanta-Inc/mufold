from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from biotite.structure import AtomArray

from mufold import Job, Ligand, Protein
from mufold.models.protenix2.data import JobFeatures, features_for_job, pad_features
from mufold.models.protenix2.inference import PadTo, predict
from mufold.models.protenix2.inputs import model_inputs, representative_atoms
from mufold.models.protenix2.model.protenix import TrunkDraws, TrunkOutputs, draw_trunk
from mufold.models.protenix2.tests._tiny import needs_store, tiny_model
from mufold.nn.alphafold3.embedders import recycle_pair
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.nn.precision import autocast
from mufold.sampling import SamplerDraws
from mufold.tests.test_stages import patch_fake_stages

pytestmark = pytest.mark.usefixtures("on_cpu")

KERNELS: dict[str, Any] = {"trimul_kernel": "xla", "triattn_kernel": "xla"}
A3M = ">query\nMKTAYIAKQRQ\n>a\nMKTAYLAKQRQ\n>b\nMRTAYIAKQ-Q\n>c\nMKSAYIAKQRA\n"
TOLERANCE = 1e-5


@pytest.fixture(scope="module")
def job():
    if needs_store.mark.args[0]:
        pytest.skip(needs_store.mark.kwargs["reason"])
    spec = Job("padded", (Protein("MKTAYIAKQRQ", unpaired_msa=A3M), Protein("GSHMEELL"), Ligand("ATP")))
    return features_for_job(spec, rng=np.random.default_rng(0))


def relative(a: jax.Array | np.ndarray, b: jax.Array | np.ndarray) -> float:
    return float(jnp.abs(a - b).max() / jnp.abs(b).max())


def run(features: dict, rows: np.ndarray, draws: SamplerDraws, *, break_masks: bool = False) -> dict:
    model, batch = tiny_model(), model_inputs(features)
    if break_masks:
        everything = {"token_mask": jnp.ones_like(batch["token_mask"]), "atom_mask": jnp.ones_like(batch["atom_mask"])}
        batch = batch | everything
    trunk_draws = TrunkDraws(jnp.asarray(rows), jnp.asarray(False))
    trunk = eqx.filter_jit(lambda m, b: m.embed_trunk(b, trunk_draws, **KERNELS))(model, batch)
    config = SamplerConfig(num_steps=4, num_samples=2)
    coords = eqx.filter_jit(
        lambda m, b, t: m.sample_coordinates(b, t, key=jax.random.key(0), config=config, draws=draws)
    )(model, batch, trunk)
    confidence = eqx.filter_jit(lambda m, b, t, x: m.confidence(b, t, x, **KERNELS))(model, batch, trunk, coords)
    return {"z": trunk.z, "s": trunk.s, "coords": coords, "pae": confidence.pae, "plddt": confidence.plddt}


def draws_for(n_atom: int, pad_atoms: int = 0) -> SamplerDraws:
    keys = jax.random.split(jax.random.key(3), 4)
    init = jax.random.normal(keys[0], (2, n_atom, 3))
    noise = jax.random.normal(keys[1], (2, 4, n_atom, 3))
    rotation = jnp.broadcast_to(jnp.eye(3), (2, 4, 3, 3))
    translation = jax.random.normal(keys[2], (2, 4, 3))
    pad = ((0, 0), (0, pad_atoms), (0, 0))
    return SamplerDraws(
        jnp.pad(init, pad),
        jnp.pad(noise, ((0, 0), *pad)),
        rotation,
        translation,
    )


def test_padded_job_gives_the_unpadded_outputs(job) -> None:
    n, a, m = job.n_token, job.n_atom, job.features["msa"].shape[0]
    pt, pa, pm = 7, 41, 3
    padded = pad_features(job.features, tokens=n + pt, atoms=a + pa, msa_rows=m + pm)
    rows = np.ones((2, m), bool)
    plain = run(job.features, rows, draws_for(a))
    grown = run(padded, np.pad(rows, ((0, 0), (0, pm))), draws_for(a, pa))
    assert relative(grown["z"][:n, :n], plain["z"]) < TOLERANCE
    assert relative(grown["s"][:n], plain["s"]) < TOLERANCE
    assert relative(grown["coords"][:, :a], plain["coords"]) < TOLERANCE
    assert relative(grown["pae"][:, :n, :n], plain["pae"]) < TOLERANCE
    assert relative(grown["plddt"][:, :a], plain["plddt"]) < TOLERANCE


def test_breaking_the_masks_changes_the_outputs(job) -> None:
    n, a, m = job.n_token, job.n_atom, job.features["msa"].shape[0]
    padded = pad_features(job.features, tokens=n + 7, atoms=a + 41, msa_rows=m)
    rows = np.ones((2, m), bool)
    plain = run(job.features, rows, draws_for(a))
    broken = run(padded, rows, draws_for(a, 41), break_masks=True)
    assert relative(broken["z"][:n, :n], plain["z"]) > 1e-3


def test_padded_rows_are_never_drawn(job) -> None:
    m = job.features["msa"].shape[0]
    padded = pad_features(job.features, tokens=job.n_token, atoms=job.n_atom, msa_rows=m + 20)
    valid = jnp.asarray(padded["msa_row_mask"])
    rows = draw_trunk(jax.random.key(0), tiny_model().config, valid, n_cycle=64).msa_rows
    assert not bool(rows[:, m:].any())
    assert bool(rows[:, :m].any(axis=1).all())


def test_predict_with_pad_to_cuts_back_to_the_jobs_size(job) -> None:
    pad = PadTo(tokens=job.n_token + 5, atoms=job.n_atom + 20, msa_rows=8)
    options: dict[str, Any] = {
        "precision": "fp32",
        "sampler": SamplerConfig(num_steps=3, num_samples=2),
        "recycling_steps": 1,
        "msa_sampling": False,
        "mc_dropout": False,
    }
    plain = predict(tiny_model(), job, key=jax.random.key(0), **options, **KERNELS)
    padded = predict(tiny_model(), job, key=jax.random.key(0), pad_to=pad, **options, **KERNELS)
    assert padded.coords.shape == plain.coords.shape
    assert padded.confidence.pae is not None
    assert plain.confidence.pae is not None
    assert padded.confidence.pae.shape == plain.confidence.pae.shape
    assert padded.confidence.plddt_atom is not None
    assert plain.confidence.plddt_atom is not None
    assert padded.confidence.plddt_atom.shape == plain.confidence.plddt_atom.shape
    assert padded.confidence.plddt_token is not None
    assert plain.confidence.plddt_token is not None
    assert padded.confidence.plddt_token.shape == plain.confidence.plddt_token.shape
    assert relative(padded.distogram_logits, plain.distogram_logits) < TOLERANCE


def test_folding_identical_template_slots_keeps_the_trunk(job) -> None:
    from mufold.nn.alphafold3.template import fold_template_slots

    folded, multiplicity = fold_template_slots(job.features)
    assert multiplicity.tolist() == [1.0, 3.0]
    assert folded["template_aatype"].shape[0] == 2
    model = tiny_model()
    draws = TrunkDraws(jnp.ones((2, job.features["msa"].shape[0]), bool), jnp.asarray(False))
    trunk = eqx.filter_jit(lambda m, b: m.embed_trunk(b, draws, **KERNELS))
    plain = trunk(model, model_inputs(job.features))
    fewer = trunk(model, model_inputs(job.features, fold_templates=True))
    assert relative(fewer.z, plain.z) < TOLERANCE
    assert relative(fewer.s, plain.s) < TOLERANCE


def test_model_inputs_abstract_matches_concrete(job) -> None:
    for fold in (False, True):
        concrete = model_inputs(job.features, fold_templates=fold)
        abstract = model_inputs(job.features, fold_templates=fold, abstract=True)
        assert set(abstract) == set(concrete)
        for k in concrete:
            assert (abstract[k].shape, abstract[k].dtype) == (concrete[k].shape, concrete[k].dtype), k
        assert concrete["msa"].dtype == jnp.int8
        assert concrete["template_distogram"].dtype == jnp.uint8


def test_fake_cuda_non_prefix_and_9k_scaling(monkeypatch) -> None:
    n_tok, n_atom = 4, 5
    atom_to_token = np.array([0, 1, 0, 2, 3], dtype=np.int32)
    token_idx = np.arange(n_tok, dtype=np.int32)
    features: dict[str, Any] = {
        "asym_id": np.zeros(n_tok, dtype=np.int32),
        "entity_id": np.zeros(n_tok, dtype=np.int32),
        "sym_id": np.zeros(n_tok, dtype=np.int32),
        "token_index": token_idx,
        "residue_index": token_idx,
        "restype": np.zeros((n_tok, 32), dtype=np.float32),
        "profile": np.zeros((n_tok, 32), dtype=np.float32),
        "deletion_mean": np.zeros(n_tok, dtype=np.float32),
        "token_bonds": np.zeros((n_tok, n_tok), dtype=np.float32),
        "has_frame": np.ones(n_tok, dtype=np.int32),
        "token_mask": np.array([True, False, True, False]),
        "msa": np.zeros((2, n_tok), dtype=np.int8),
        "has_deletion": np.zeros((2, n_tok), dtype=np.float32),
        "deletion_value": np.zeros((2, n_tok), dtype=np.float32),
        "msa_row_mask": np.ones(2, dtype=bool),
        "template_pseudo_beta_mask": np.zeros((1, n_tok, n_tok), dtype=np.float32),
        "template_backbone_frame_mask": np.zeros((1, n_tok, n_tok), dtype=np.float32),
        "template_aatype": np.zeros((1, n_tok), dtype=np.int32),
        "template_unit_vector": np.zeros((1, n_tok, n_tok, 3), dtype=np.float32),
        "template_distogram": np.zeros((1, n_tok, n_tok, 39), dtype=np.uint8),
        "atom_to_tokatom_idx": np.zeros(n_atom, dtype=np.int32),
        "is_ligand": np.zeros(n_atom, dtype=np.int32),
        "ref_charge": np.zeros(n_atom, dtype=np.float32),
        "ref_pos": np.zeros((n_atom, 3), dtype=np.float32),
        "ref_element": np.zeros((n_atom, 128), dtype=np.float32),
        "ref_atom_name_chars": np.zeros((n_atom, 256), dtype=np.float32),
        "ref_space_uid": atom_to_token,
        "atom_to_token_idx": atom_to_token,
        "ref_mask": np.ones(n_atom, dtype=np.float32),
        "distogram_rep_atom_mask": np.array([1, 1, 0, 1, 1], dtype=np.int32),
        "atom_mask": np.array([True, False, True, True, False]),
    }
    assert representative_atoms(features).tolist() == [0, 0, 3, 0]

    model = tiny_model()
    batch = model_inputs(features)
    # Compute unchunked baselines before lowering MUFOLD_BF16_PAIR_ABOVE.
    s_in = jax.random.normal(jax.random.key(1), (n_tok, model.config.c_s))
    init_ref = model.initial_pair(s_in, batch)
    z0 = jnp.ones((n_tok, n_tok, model.config.c_z), jnp.bfloat16)
    z1 = jax.random.normal(jax.random.key(3), (n_tok, n_tok, model.config.c_z), jnp.bfloat16)
    dropout_mask = jax.random.bernoulli(jax.random.key(4), 0.6, z0.shape)
    ln, lin = model.layernorm_z_cycle, model.linear_no_bias_z_cycle
    with autocast(jnp.bfloat16):
        rec_ref = recycle_pair(z0, z1, ln, lin, dropout_mask=dropout_mask, mc_dropout=True, dropout_rate=0.4)
        # Non-in-place chunked path (fp32 z_init) matches unchunked promoted dtype even for rectangular z.
        rect_ref = recycle_pair(z0[:3].astype(jnp.float32), z1[:3], ln, lin)
        rect_got = recycle_pair(z0[:3].astype(jnp.float32), z1[:3], ln, lin, row_chunk=2)
    assert rect_got.dtype == jnp.float32
    assert rect_ref.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(rect_got, np.float32), np.asarray(rect_ref, np.float32), atol=1e-5)

    stats = patch_fake_stages(monkeypatch, predict, "_executables")
    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "1")
    monkeypatch.setenv("MUFOLD_STREAM_CONFIDENCE_ABOVE", "0")
    out = predict(
        model,
        JobFeatures("fake", features, AtomArray(3)),
        precision="fp32",
        keep_confidence_logits=True,
        sampler=SamplerConfig(1, 2),
        **KERNELS,
    )
    assert stats["calls"] == [1, 1, 2]
    assert stats["slice_views"] > 0
    assert isinstance(out.coords, np.ndarray)
    assert isinstance(out.distogram_logits, np.ndarray)
    assert isinstance(out.confidence.pae_logits, np.ndarray)
    assert out.coords.shape == (2, 3, 3)
    assert out.distogram_logits.shape[:2] == (2, 2)
    assert out.confidence.pae_logits.shape[:3] == (2, 2, 2)
    np.testing.assert_array_equal(out.distogram_distribution.atom_token, [0, 0, 1])

    np.testing.assert_allclose(model.initial_pair(s_in, batch, row_chunk=2), init_ref, atol=1e-5)
    draws = draw_trunk(
        jax.random.key(0), model.config, batch["msa_row_mask"], n_cycle=1, mc_dropout=True, msa_sampling=False
    )

    def _forbid(name: str) -> Any:
        def _fail(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError(name)

        return _fail

    with autocast(jnp.bfloat16):
        got = recycle_pair(z0, z1, ln, lin, dropout_mask=dropout_mask, mc_dropout=True, dropout_rate=0.4, row_chunk=2)
        key_drop = recycle_pair(
            z0, z1, ln, lin, dropout_key=jax.random.key(5), mc_dropout=True, dropout_rate=0.4, row_chunk=2
        )
        no_drop = recycle_pair(
            z0, z1, ln, lin, dropout_key=jax.random.key(5), mc_dropout=False, dropout_rate=0.4, row_chunk=2
        )
        z_bf = jax.eval_shape(lambda: model.embed_trunk(batch, draws, n_cycle=1, fp32_residuals=False, **KERNELS)).z
        z_fp = jax.eval_shape(lambda: model.embed_trunk(batch, draws, n_cycle=1, fp32_residuals=True, **KERNELS)).z
        trunk = TrunkOutputs(jnp.zeros((n_tok, model.config.c_s_inputs)), jnp.zeros((n_tok, model.config.c_s)), z0)
        monkeypatch.setattr(jax.lax, "map", _forbid("lax.map"))
        jax.eval_shape(lambda: model.confidence(batch, trunk, jnp.zeros((1, n_atom, 3)), keep_logits=False, **KERNELS))

    assert got.dtype == jnp.bfloat16
    assert key_drop.dtype == jnp.bfloat16
    assert z_bf.dtype == jnp.bfloat16
    assert z_fp.dtype == jnp.float32
    assert jnp.isfinite(key_drop).all()
    assert not np.array_equal(np.asarray(key_drop), np.asarray(no_drop))
    np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(rec_ref, np.float32), atol=1e-3)

    monkeypatch.setattr(jax.random, "bernoulli", _forbid("bernoulli"))
    np.testing.assert_array_equal(
        np.asarray(recycle_pair(z0, z1, ln, lin, dropout_key=jax.random.key(5), mc_dropout=None, dropout_rate=0.4)),
        np.asarray(recycle_pair(z0, z1, ln, lin, dropout_key=jax.random.key(5), mc_dropout=True, dropout_rate=0.0)),
    )
