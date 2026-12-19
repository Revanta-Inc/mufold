import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold import Assembly, Ligand, Protein
from mufold.models.protenix2.data import features_for_job
from mufold.models.protenix2.data.ccd import CONFORMER_STORE
from mufold.models.protenix2.design_features import ProtenixDesignFeatures, build_atom_templates
from mufold.models.protenix2.inputs import model_inputs
from mufold.tests._helpers import one_hot_sequence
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


def test_protenix2_ligand_and_msa_model_inputs_parity() -> None:
    msa = ">q\nMKTAYIAKQ\n>a\nMKTAYLAKQ\n>b\nMRTAYIAK-\n"
    base = features_for_job(Assembly((Protein("MKTAYIAKQ", unpaired_msa=msa), Protein("WWWG"), Ligand("ATP"))), False)
    native = features_for_job(Assembly((Protein("MKTAYIAKQ", unpaired_msa=msa), Protein("AGCW"), Ligand("ATP"))), False)
    rows = np.flatnonzero(np.asarray(base.features["asym_id"]) == 1)
    features = ProtenixDesignFeatures(base, rows, templates=build_atom_templates())
    designed = features(jnp.asarray(one_hot_sequence("AGCW")))
    reference = model_inputs(native.features)
    assert designed["ref_pos"].shape[0] >= native.n_atom
    np.testing.assert_allclose(np.asarray(designed["ref_pos"])[: native.n_atom], np.asarray(reference["ref_pos"]))
    np.testing.assert_array_equal(np.asarray(designed["msa"].argmax(-1)), np.asarray(reference["msa"]))
