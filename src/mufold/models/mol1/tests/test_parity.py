import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import DNA, RNA, Assembly, Ligand, Protein
from mufold.convert.load import load_weights
from mufold.models.mol1.data import features_for_job
from mufold.models.mol1.inference import load_model, prepare
from mufold.models.mol1.model import Mol
from mufold.models.mol1.tests._fixtures import FIXTURES, TINY
from mufold.models.protenix2.inputs import model_inputs
from mufold.models.protenix2.tests.test_model import check, features, run, trunk_draws
from mufold.nn.precision import autocast
from mufold.tests._fixtures import weights

pytestmark = [pytest.mark.parity, pytest.mark.usefixtures("on_cpu")]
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
    return Assembly(tuple(entities), name=raw["name"])


@FIXTURES.needs("pipeline")
@pytest.mark.parametrize("name", ["peptide", "complex", "nucleic"])
def test_features_match_reference(name):
    fx = FIXTURES.load_fixture("pipeline", name)
    job = features_for_job(_job(json.loads(str(fx["job"]))), ref_pos_augment=False)
    for key, value in job.features.items():
        if key in {"token_mask", "atom_mask", "msa_row_mask", "entity_mol_type"}:
            continue
        np.testing.assert_array_equal(value, fx[f"f.{key}"], err_msg=key)
    for key in ("chain_id", "res_id", "res_name", "atom_name", "element"):
        np.testing.assert_array_equal(getattr(job.atom_array, key), fx[f"atoms.{key}"], err_msg=key)


@FIXTURES.needs("pipeline")
def test_design_templates_use_the_jobs_ccd():
    from mufold.alphabet import AMINO_ACIDS
    from mufold.models.mol1.design import MolDesignFeatures
    from mufold.models.protenix2.data import features_for_job as protenix_features
    from mufold.models.protenix2.data.ccd import component

    job = Assembly((Protein("MKTAY"),), name="design")
    mol = features_for_job(job, ref_pos_augment=False)
    protenix = protenix_features(job, ref_pos_augment=False)
    assert (mol.conformer_namespace, protenix.conformer_namespace) == ("mol1", "protenix2")
    assert component("MET", namespace="mol1") is not component("MET", namespace="protenix2")
    features = MolDesignFeatures(mol, np.arange(5))
    probabilities = jax.nn.one_hot(np.array([AMINO_ACIDS.index(aa) for aa in "MKTAY"]), 20)
    batch = features(probabilities)
    np.testing.assert_allclose(
        np.asarray(batch["ref_pos"])[np.asarray(batch["atom_mask"])], mol.features["ref_pos"], atol=1e-6
    )


@FIXTURES.needs("model")
@pytest.mark.parametrize("stacked", [False, True])
def test_whole_model_matches_reference(stacked):
    fx = FIXTURES.load_fixture("model", "peptide")
    FIXTURES.assert_not_vacuous("model")
    model = load_weights(
        eqx.filter_eval_shape(Mol, TINY, key=KEY),
        weights(fx),
        prepare=prepare if stacked else None,
    )
    check(run(model, fx, TINY.n_cycle), fx, tolerance=2e-4)


@FIXTURES.needs("model")
def test_mixed_precision_keeps_single_stream_in_float32():
    fx = FIXTURES.load_fixture("model", "peptide")
    model = prepare(Mol(TINY, key=KEY))
    batch = model_inputs(features(fx))
    with autocast(jnp.bfloat16):
        shape = eqx.filter_eval_shape(
            lambda m: m.embed_trunk(batch, trunk_draws(fx), n_cycle=2, trimul_kernel="xla", triattn_kernel="xla"),
            model,
        )
    assert shape.s_inputs.dtype == shape.s.dtype == jnp.float32
    assert shape.z.dtype == jnp.bfloat16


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
