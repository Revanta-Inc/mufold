import numpy as np
import pytest

from mufold import Assembly, Modification, Protein
from mufold.models.promera.data import features_for_job
from mufold.models.promera.data.ccd import ResidueTemplate


@pytest.fixture
def features(monkeypatch):
    def template(code, keep_leaving):
        return ResidueTemplate(
            code=code,
            atom_name=np.array(["N", "CA", "C", "CB"]),
            symbol=np.array(["N", "C", "C", "C"]),
            atomic_number=np.array([7, 6, 6, 6]),
            charge=np.zeros(4, dtype=int),
            n_hydrogens=np.zeros(4, dtype=int),
            coord=np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 1, 0]], dtype=float),
            bonds=np.zeros((0, 2), dtype=int),
        )

    monkeypatch.setattr("mufold.models.promera.data.structure.residue_template", template)

    def build(*entries, epitopes=None):
        return features_for_job(Assembly(entries, name="epitope"), epitopes=epitopes, rng=np.random.RandomState(7))

    return build


def test_epitopes_use_chain_local_one_based_positions(features):
    baseline = features(Protein("XX", ids="B"), Protein("AGEL", ids="T")).features
    built = features(Protein("XX", ids="B"), Protein("AGEL", ids="T"), epitopes={"T": [1, 3, 3]})
    actual = built.features
    np.testing.assert_array_equal(np.flatnonzero(actual["is_epitope"]), [2, 4])
    np.testing.assert_array_equal(actual["is_epitope"], built.host["is_epitope"])
    for key in baseline.keys() - {"is_epitope"}:
        np.testing.assert_array_equal(actual[key], baseline[key], err_msg=key)
    assert not baseline["is_epitope"].any()
    assert (
        not features(Protein("XX", ids="B"), Protein("AGEL", ids="T"), epitopes={"T": []}).features["is_epitope"].any()
    )


def test_atomized_residue_flags_all_its_tokens_without_changing_other_chains(features):
    built = features(
        Protein("XG", ids="M", modifications=[Modification(1, "SEP")]),
        Protein("AE", ids="T"),
        epitopes={"M": [1], "T": [2]},
    )
    host = built.host
    first_residue = (host["asym_id_"] == "M") & (host["residue_index"] == 1)
    assert first_residue.sum() > 1
    expected = first_residue | ((host["asym_id_"] == "T") & (host["residue_index"] == 2))
    np.testing.assert_array_equal(built.features["is_epitope"].astype(bool), expected)


def test_per_chain_epitopes_select_target_copies(features):
    built = features(Protein("AG", ids=["T1", "T2"]), epitopes={"T1": [2], "T2": [2]})
    flagged = built.host["is_epitope"].astype(bool)
    np.testing.assert_array_equal(flagged, built.host["residue_index"] == 2)
    assert flagged.sum() == 2


@pytest.mark.parametrize("epitope", [[0], [3], [1.5], [True]])
def test_invalid_epitope_selection_raises(features, epitope):
    with pytest.raises(ValueError, match="epitope"):
        features(Protein("AG", ids="T"), epitopes={"T": epitope})


def test_unknown_epitope_chain_raises(features):
    with pytest.raises(ValueError, match="unknown chain"):
        features(Protein("AG", ids="T"), epitopes={"Z": [1]})
