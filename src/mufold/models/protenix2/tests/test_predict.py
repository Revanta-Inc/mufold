import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax
from tensorferry import exists

from mufold import Assembly, Ligand, Protein
from mufold.models.protenix2.data import features_for_job
from mufold.models.protenix2.data.ccd import CONFORMER_STORE
from mufold.models.protenix2.inference import FoldOptions, _bind_stages, load_model, predict
from mufold.models.protenix2.inputs import model_inputs
from mufold.models.protenix2.model.protenix import TrunkOutputs, draw_trunk
from mufold.nn.alphafold3.confidence import ReducedAf3Confidence
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.nn.precision import autocast
from mufold.weights import path as weights_path


def _store_available() -> bool:
    try:
        return bool(exists(weights_path(*CONFORMER_STORE)))
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _store_available(),
    reason="no conformer store under $MUFOLD_WEIGHTS/protenix2/: run mufold.models.protenix2.convert.conformers",
)
FAST: FoldOptions = {
    "precision": "fp32",
    "sampler": SamplerConfig(num_steps=4, num_samples=3),
    "recycling_steps": 1,
    "trimul_kernel": "xla",
    "triattn_kernel": "xla",
}


def _model():
    from mufold.models.protenix2.tests._tiny import tiny_model

    return tiny_model()


@pytest.fixture(scope="module")
def job():
    return features_for_job(
        Assembly((Protein("MKTAYIAKQRQ"), Protein("GSHMEELL"), Ligand("ATP"))), rng=np.random.default_rng(0)
    )


def test_a_free_amino_acid_is_a_ligand_token() -> None:
    job = features_for_job(Assembly((Protein("MKTAY"), Ligand("GLY"))), rng=np.random.default_rng(0))
    assert np.asarray(job.features["is_protein"])[job.atom_array.chain_id == "B"].all()
    opts: FoldOptions = {**FAST, "sampler": SamplerConfig(num_steps=2, num_samples=1)}
    assert predict(_model(), job, key=jax.random.key(4), **opts).samples()[0].token_mol_type.tolist() == [
        "protein"
    ] * 5 + ["ligand"]


def test_deterministic_trunk_ignores_the_key(job) -> None:
    opts: FoldOptions = {**FAST, "msa_sampling": False, "mc_dropout": False}
    a = predict(_model(), job, key=jax.random.key(1), **opts)
    b = predict(_model(), job, key=jax.random.key(2), **opts)
    np.testing.assert_array_equal(np.asarray(a.distogram_logits), np.asarray(b.distogram_logits))


def test_released_model_folds_a_peptide_confidently() -> None:
    try:
        has_ckpt = bool(exists(weights_path("protenix2", "protenix-v2.safetensors.index.json")))
    except Exception:
        has_ckpt = False
    if not has_ckpt:
        pytest.skip("no converted protenix-v2 checkpoint under $MUFOLD_WEIGHTS/protenix2/")
    job = features_for_job(Assembly((Protein("AEAAAKEAAAKEAAAKA"),)), rng=np.random.default_rng(0))
    out = predict(
        load_model(), job, key=jax.random.key(0), sampler=SamplerConfig(num_steps=20, num_samples=2), recycling_steps=2
    )
    ca = np.asarray(out.coords)[:, job.atom_array.atom_name == "CA"]
    assert np.isfinite(ca).all()
    assert np.abs(np.linalg.norm(np.diff(ca, axis=1), axis=-1) - 3.8).max() < 0.5
    assert out.confidence.plddt_atom is not None
    assert 0.4 < float(out.confidence.plddt_atom.mean()) <= 1.0


@pytest.mark.skipif(jax.default_backend() == "cpu" and not hpf_jax.is_stage_backend(), reason="requires GPU inference")
def test_bf16_prediction_is_finite(job) -> None:
    out = predict(_model(), job, key=jax.random.key(0), **{**FAST, "precision": "bf16"})
    assert out.coords.dtype == out.distogram_logits.dtype == np.float32
    assert np.isfinite(np.asarray(out.coords)).all()
    assert np.isfinite(np.asarray(out.distogram_logits)).all()


def test_bf16_trunk_keeps_streams_float32_with_bf16_matmuls(job, monkeypatch) -> None:
    model, batch = _model(), model_inputs(job.features)
    draws = draw_trunk(
        jax.random.key(0), model.config, batch["msa_row_mask"], n_cycle=2, mc_dropout=False, msa_sampling=False
    )

    def run():
        with autocast(jnp.bfloat16):
            return model.embed_trunk(batch, draws, n_cycle=2, trimul_kernel="xla", triattn_kernel="xla")

    out = jax.eval_shape(run)
    assert out.s_inputs.dtype == out.s.dtype == out.z.dtype == jnp.float32
    assert "bf16[" in str(jax.make_jaxpr(run)())

    params, static = eqx.partition(model, eqx.is_array)
    statics = {
        "sampler": SamplerConfig(num_steps=2, num_samples=1),
        "trimul_kernel": "xla",
        "triattn_kernel": "xla",
        "precision": "bf16",
        "padded": False,
        "keep_logits": False,
        "n_cycle": 1,
        "mc_dropout": False,
        "msa_sampling": False,
    }
    trunk_fn, _, _ = _bind_stages(static, statics)
    assert jax.eval_shape(lambda: trunk_fn(params, batch, jax.random.key(0))[0].z).dtype == jnp.float32
    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "0")
    assert jax.eval_shape(lambda: trunk_fn(params, batch, jax.random.key(0))[0].z).dtype == jnp.bfloat16


def test_confidence_fused_reduction_matches_kept_logits_and_skips_resolved(job) -> None:
    model, opts = _model(), {**FAST, "sampler": SamplerConfig(num_steps=2, num_samples=2)}
    reduced_out = predict(model, job, key=jax.random.key(5), keep_confidence_logits=False, **opts)
    kept_out = predict(model, job, key=jax.random.key(5), keep_confidence_logits=True, **opts)
    assert reduced_out.confidence.pae_logits is None
    assert kept_out.confidence.pae_logits is not None
    assert kept_out.confidence.resolved_logits is not None
    for field in ("plddt_atom", "plddt_token", "pae", "pde", "ptm", "iptm", "chain_ptm", "chain_pair_iptm"):
        np.testing.assert_allclose(
            getattr(reduced_out.confidence, field), getattr(kept_out.confidence, field), rtol=1e-5, atol=1e-5
        )

    batch = model_inputs(job.features)
    n_tok = int(batch["asym_id"].shape[0])
    trunk = TrunkOutputs(
        jnp.zeros((n_tok, model.config.c_s_inputs), jnp.float32),
        jnp.zeros((n_tok, model.config.c_s), jnp.float32),
        jnp.zeros((n_tok, n_tok, model.config.c_z), jnp.float32),
    )
    coords = jnp.zeros((2, int(batch["atom_to_token_idx"].shape[0]), 3), jnp.float32)

    def conf():
        return model.confidence(batch, trunk, coords, trimul_kernel="xla", triattn_kernel="xla", keep_logits=False)

    assert isinstance(jax.eval_shape(conf), ReducedAf3Confidence)
    assert f"f32[2,{n_tok},{n_tok},64]" not in str(jax.make_jaxpr(conf)())
