import functools
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold import Assembly, Ligand, Protein
from mufold.models.opendde.data.ccd import get_component
from mufold.models.opendde.data.pipeline import features_for_job
from mufold.models.opendde.inference import Prediction, _confidence_stage
from mufold.models.opendde.model.opendde import TrunkOutputs
from mufold.models.opendde.summary import (
    contact_probabilities,
    rank_samples,
    summarize_sample,
)
from mufold.models.opendde.tests._fixtures import fixture_path
from mufold.nn.alphafold3.confidence import build_af3_confidence_outputs
from mufold.nn.alphafold3.heads import ConfidencePredictions
from mufold.weights import repo_path

WEIGHTS = repo_path("opendde", "opendde.safetensors.index.json")
N_SAMPLE = 3
JOB = Assembly((Protein("MKTAYIAKQR"), Protein("GSHMLE"), Ligand("EDO")), name="pipeline")


def _store_available() -> bool:
    try:
        return get_component("ALA") is not None
    except FileNotFoundError:
        return False


needs_store = pytest.mark.skipif(not _store_available(), reason="no converted conformer store")


@functools.cache
def _ref() -> np.lib.npyio.NpzFile:
    return np.load(fixture_path("pipeline", "confidence.npz"))


def _written() -> Path:
    return fixture_path("pipeline", "output")


def _summary(i: int):
    ref = _ref()
    return summarize_sample(
        plddt_logits=ref["head_out::plddt"][i],
        pae_logits=ref["head_out::pae"][i],
        pde_logits=ref["head_out::pde"][i],
        contact_probs=ref["contact_probs"],
        coords=ref["head_in::x_pred_coords"][i],
        asym_id=ref["summary_in::asym_id"],
        has_frame=ref["summary_in::has_frame"],
        atom_to_token_idx=ref["summary_in::atom_to_token_idx"],
        is_ligand=ref["summary_in::is_ligand"],
        num_recycles=1,
    )


def _reference_order() -> np.ndarray:
    scores = [float(_ref()[f"summary::{i}::ranking_score"]) for i in range(N_SAMPLE)]
    return np.argsort(scores)[::-1]


@pytest.mark.parametrize("sample", range(N_SAMPLE))
def test_summary_matches_reference(sample):
    ours = _summary(sample).to_json()
    for key, value in ours.items():
        np.testing.assert_allclose(
            np.asarray(value, np.float64),
            _ref()[f"summary::{sample}::{key}"].astype(np.float64),
            rtol=1e-5,
            atol=1e-6,
            err_msg=key,
        )


def test_summary_json_keys_match_reference_files():
    reference = json.loads((_written() / "pipeline_summary_confidence_sample_0.json").read_text())
    assert list(_summary(0).to_json()) == list(reference)


def test_ranking_matches_reference_file_order():
    ranked = rank_samples([_summary(i) for i in range(N_SAMPLE)])
    np.testing.assert_array_equal(ranked, _reference_order())
    for rank, sample in enumerate(ranked):
        written = json.loads((_written() / f"pipeline_summary_confidence_sample_{rank}.json").read_text())
        assert written["ranking_score"] == pytest.approx(_summary(sample).ranking_score, rel=1e-6)


def test_contact_probabilities_are_a_distogram_mass():
    logits = np.random.default_rng(0).normal(size=(4, 4, 96)).astype(np.float32)
    contact = contact_probabilities(logits)
    assert contact.shape == (4, 4)
    assert ((contact >= 0) & (contact <= 1)).all()
    first = np.full((1, 1, 96), -1e4, np.float32)
    first[..., 0] = 0
    assert contact_probabilities(first)[0, 0] == pytest.approx(1.0)


def _distogram_with_contacts(contact: np.ndarray) -> np.ndarray:
    logits = np.full((*contact.shape, 96), -1e4, np.float32)
    with np.errstate(divide="ignore"):
        logits[..., 0] = np.maximum(np.log(contact), -1e4)
        logits[..., -1] = np.maximum(np.log1p(-contact), -1e4)
    return logits


def _prediction() -> Prediction:
    ref = _ref()
    summaries = tuple(_summary(i) for i in range(N_SAMPLE))
    raw = ConfidencePredictions(
        plddt=jnp.asarray(ref["head_out::plddt"]),
        pae=jnp.asarray(ref["head_out::pae"]),
        pde=jnp.asarray(ref["head_out::pde"]),
        resolved=jnp.asarray(ref["head_out::resolved"]),
    )
    return Prediction(
        name="pipeline",
        coords=jnp.asarray(ref["head_in::x_pred_coords"]),
        confidence=build_af3_confidence_outputs(
            summaries, ref["summary_in::atom_to_token_idx"], len(ref["summary_in::asym_id"]), raw
        ),
        distogram_logits=jnp.asarray(_distogram_with_contacts(ref["contact_probs"])),
        summaries=summaries,
    )


def test_prediction_plddt_matches_reference_atom_plddt():
    pred = _prediction()
    plddt = np.asarray(pred.confidence.plddt_atom)
    for i in range(N_SAMPLE):
        np.testing.assert_allclose(plddt[i], _ref()[f"full::{i}::atom_plddt"], atol=1e-6)
        assert pred.summaries[i].plddt == pytest.approx(float(plddt[i].mean()))


@needs_store
def test_terminal_oxt_is_rebuilt_from_reference_geometry():
    from scipy.spatial.transform import Rotation

    from mufold.models.opendde.postprocess import repair_terminal_oxt

    atoms = features_for_job(JOB, msa_depth=0).atom_array.copy()
    chain = atoms.chain_id == "A"
    last = chain & (atoms.res_id == atoms.res_id[chain].max())
    oxt = int(np.flatnonzero(last & (atoms.atom_name == "OXT"))[0])
    rotation = Rotation.from_rotvec([0.3, -1.1, 0.7]).as_matrix()
    placed = atoms.get_annotation("ref_pos")[last] @ rotation.T + np.array([4.0, -2.0, 7.0])
    atoms.coord[last] = placed
    expected = atoms.coord[oxt].copy()

    atoms.coord[oxt] += 20.0
    assert repair_terminal_oxt(atoms) == 1
    np.testing.assert_allclose(atoms.coord[oxt], expected, atol=1e-4)
    assert repair_terminal_oxt(atoms) == 0


@pytest.mark.slow
@pytest.mark.skipif(not exists(WEIGHTS), reason=f"no converted checkpoint at {WEIGHTS}")
def test_confidence_stage_scores_every_sample_like_the_reference():
    from mufold.convert import load_weights
    from mufold.models.opendde.config import opendde_v1
    from mufold.models.opendde.model.opendde import OpenDDE

    ref = _ref()
    shape = eqx.filter_eval_shape(OpenDDE, opendde_v1(), key=jax.random.key(0))
    model = load_weights(shape, WEIGHTS)
    trunk = TrunkOutputs(
        s_inputs=jnp.asarray(ref["head_in::s_inputs"]),
        s=jnp.asarray(ref["head_in::s_trunk"]),
        z=jnp.asarray(ref["head_in::z_trunk"]),
    )
    out = _confidence_stage(
        model,
        trunk,
        jnp.asarray(ref["head_in::x_pred_coords"]),
        jnp.asarray(np.flatnonzero(ref["head_in::distogram_rep_atom_mask"])),
        jnp.asarray(ref["head_in::atom_to_token_idx"]),
        jnp.asarray(ref["head_in::atom_to_tokatom_idx"]),
        trimul_kernel="xla",
        triattn_kernel="xla",
    )
    for name in ("plddt", "pae", "pde", "resolved"):
        ours = np.asarray(getattr(out, name))
        assert ours.shape[0] == N_SAMPLE
        np.testing.assert_allclose(ours, ref[f"head_out::{name}"], rtol=1e-5, atol=1e-5, err_msg=name)
