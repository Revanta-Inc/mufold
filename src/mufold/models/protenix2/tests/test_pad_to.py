from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Job, Ligand, Protein
from mufold.models.protenix2.data import features_for_job, pad_features
from mufold.models.protenix2.inference import PadTo, predict
from mufold.models.protenix2.inputs import model_inputs
from mufold.models.protenix2.model.protenix import TrunkDraws, draw_trunk
from mufold.models.protenix2.tests._tiny import needs_store, tiny_model
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.sampling import SamplerDraws

pytestmark = [needs_store, pytest.mark.usefixtures("on_cpu")]

KERNELS: dict[str, Any] = {"trimul_kernel": "xla", "triattn_kernel": "xla"}
A3M = ">query\nMKTAYIAKQRQ\n>a\nMKTAYLAKQRQ\n>b\nMRTAYIAKQ-Q\n>c\nMKSAYIAKQRA\n"
TOLERANCE = 1e-5


@pytest.fixture(scope="module")
def job():
    spec = Job("padded", (Protein("MKTAYIAKQRQ", unpaired_msa=A3M), Protein("GSHMEELL"), Ligand("ATP")))
    return features_for_job(spec, rng=np.random.default_rng(0))


def relative(a: jax.Array, b: jax.Array) -> float:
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
