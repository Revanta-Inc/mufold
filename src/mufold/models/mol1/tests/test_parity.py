import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import DNA, RNA, Assembly, Ligand, Protein
from mufold.alphabet import AMINO_ACIDS
from mufold.convert.load import load_weights
from mufold.design import BinderTargetContact
from mufold.design.optimizers import batch_value_and_grad
from mufold.design.validation import check_directional_derivatives, tangent_direction
from mufold.models.mol1.data import features_for_job
from mufold.models.mol1.design import MolDesignFeatures, MolDesignLoss
from mufold.models.mol1.inference import load_model, predict, prepare
from mufold.models.mol1.model import Mol
from mufold.models.mol1.tests._fixtures import FIXTURES, TINY, needs_store
from mufold.models.protenix2.inputs import model_inputs
from mufold.models.protenix2.tests.test_model import check, features, run, trunk_draws
from mufold.nn.alphafold3.pairformer import PairformerStack, PairMixerBlock
from mufold.nn.precision import autocast
from mufold.tests._fixtures import compare, inputs, load, weights
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.tests._helpers import soft_probabilities

pytestmark = pytest.mark.parity
KEY = jax.random.key(0)


def _job(raw):
    entities = []
    for entry in raw["sequences"]:
        kind, fields = next(iter(entry.items()))
        count = fields.get("count", 1)
        if kind == "proteinChain":
            entities.append(Protein(fields["sequence"], copies=count, unpaired_msa=fields.get("unpairedMsa")))
        elif kind == "dnaSequence":
            entities.append(DNA(fields["sequence"], copies=count))
        elif kind == "rnaSequence":
            entities.append(RNA(fields["sequence"], copies=count))
        else:
            entities.append(Ligand(fields["ligand"].removeprefix("CCD_"), copies=count))
    return Assembly(tuple(entities))


def _tiny_model(*, stacked=True):
    return load_weights(
        eqx.filter_eval_shape(Mol, TINY, key=KEY),
        weights(FIXTURES.load_fixture("model", "peptide")),
        prepare=prepare if stacked else None,
    )


@needs_store
@FIXTURES.needs("pipeline")
@pytest.mark.parametrize("name", ["peptide", "complex", "nucleic"])
def test_features_match_reference(name):
    fx = FIXTURES.load_fixture("pipeline", name)
    job = features_for_job(_job(json.loads(str(fx["job"]))), ref_pos_augment=False)
    port_only = {"token_mask", "atom_mask", "msa_row_mask", "cyclic_period"}
    for key in job.features.keys() - port_only:
        np.testing.assert_array_equal(job.features[key], fx[f"f.{key}"], err_msg=key)
    for key in ("chain_id", "res_id", "res_name", "atom_name", "element"):
        np.testing.assert_array_equal(getattr(job.atom_array, key), fx[f"atoms.{key}"], err_msg=key)


@needs_store
def test_design_templates_use_the_jobs_ccd():
    job = features_for_job(Assembly((Protein("MKTAY"),)), ref_pos_augment=False)
    probabilities = jax.nn.one_hot(np.array([AMINO_ACIDS.index(aa) for aa in "MKTAY"]), 20)
    batch = MolDesignFeatures(job, np.arange(5))(probabilities)
    np.testing.assert_allclose(
        np.asarray(batch["ref_pos"])[np.asarray(batch["atom_mask"])], job.features["ref_pos"], atol=1e-6
    )


@FIXTURES.needs("modules")
@pytest.mark.parametrize("name", FIXTURES.names("modules"))
def test_pairmixer_modules_match_reference(name):
    fx = FIXTURES.load_fixture("modules", name)
    x = inputs(fx)
    s = x.get("s")
    widths = {"key": KEY, "n_heads": 4, "c_z": 64, "c_s": 0 if s is None else 48}
    if "config" in fx:
        n_blocks, n_pairmixer, c_z_pairmixer, c_z_pairformer = map(int, fx["config"])
        module = PairformerStack(
            **widths,
            hidden_scale_up=True,
            n_blocks=n_blocks,
            n_pairmixer_blocks=n_pairmixer,
            c_z_pairmixer=c_z_pairmixer,
            c_z_pairformer=c_z_pairformer,
        )
    else:
        module = PairMixerBlock(**widths, hidden_scale_up=name.endswith("_1"))
    got = load(module, fx)(s, x["z"], x["mask"])
    compare({k: v for k, v in zip("sz", got, strict=True) if v is not None}, fx, atol=2e-5, rtol=0)


@FIXTURES.needs("model")
@pytest.mark.parametrize("stacked", [False, True])
def test_whole_model_matches_reference(stacked):
    fx = FIXTURES.load_fixture("model", "peptide")
    FIXTURES.assert_not_vacuous("model")
    check(run(_tiny_model(stacked=stacked), fx, TINY.n_cycle), fx, tolerance=2e-4)


@FIXTURES.needs("model")
def test_mixed_precision_keeps_the_trunk_in_float32():
    fx = FIXTURES.load_fixture("model", "peptide")
    batch = model_inputs(features(fx))
    with autocast(jnp.bfloat16):
        shape = eqx.filter_eval_shape(
            lambda m: m.embed_trunk(batch, trunk_draws(fx), n_cycle=2, trimul_kernel="xla", triattn_kernel="xla"),
            prepare(Mol(TINY, key=KEY)),
        )
    assert shape.s_inputs.dtype == shape.s.dtype == shape.z.dtype == jnp.float32


@needs_store
@FIXTURES.needs("model")
def test_mc_dropout_runs_only_when_asked_for():
    model = _tiny_model()
    job = features_for_job(Assembly((Protein("MKTAY"),)), ref_pos_augment=False)
    default, off, on = (
        predict(
            model, job, recycling_steps=1, sampling_steps=1, num_samples=1, precision="fp32", **options
        ).distogram_logits
        for options in ({}, {"mc_dropout": False}, {"mc_dropout": True})
    )
    np.testing.assert_array_equal(default, off)
    assert not np.allclose(on, off)


@needs_store
@FIXTURES.needs("model")
def test_design_gradient_on_the_active_backend_matches_finite_differences():
    x, keys = soft_probabilities("WARCK")[None], jax.random.split(jax.random.key(2), 1)
    job = features_for_job(
        Assembly((Protein("DCEN", ids="T"), Protein("GGGGG", ids="B"), Ligand("ATP", ids="L"))), ref_pos_augment=False
    )
    with jax.default_device(None):
        loss = MolDesignLoss(
            _tiny_model(),
            MolDesignFeatures(job, np.arange(4, 9), straight_through=()),
            output_loss=BinderTargetContact(contact_distance=20.0),
            recycling_steps=1,
            stop_recycling_gradient=False,
            trunk_precision="fp32",
        )
        grad = batch_value_and_grad(loss, x, keys)[1]
        check_directional_derivatives(
            lambda p: batch_value_and_grad(loss, p, keys)[0][0][0],
            x,
            grad,
            tangent_direction(grad),
            epsilons=(0.01, 0.003),
            rtol=0.01,
        )


@FIXTURES.needs("real")
@pytest.mark.slow
def test_released_checkpoint_matches_reference():
    from tensorferry import exists

    from mufold.weights import path as weights_path

    source = weights_path("mol1", "mol-1-base.safetensors.index.json")
    if not exists(source):
        pytest.skip("convert mol-1-base.pt under $MUFOLD_WEIGHTS/mol1/ first")
    model = load_model(source).result()
    fx = FIXTURES.load_fixture("real", "complex")
    check(run(model, fx, n_cycle=2), fx, tolerance=2e-4)
