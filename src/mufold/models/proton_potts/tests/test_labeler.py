from typing import cast

import numpy as np
import pytest

from mufold import AtomArray
from mufold.models.proton_potts import TOKENS, from_atom_array
from mufold.models.proton_potts.convert_labeler import convert
from mufold.models.proton_potts.label_features import FeatureTable
from mufold.models.proton_potts.label_weights import CATEGORIES, OPERATING_POINTS
from mufold.models.proton_potts.labeler import ProtonLabeler, TreeEnsemble, discretize, encode
from mufold.tests._helpers import synthetic_backbone_atoms


def stumps(splits, bias=0.0, logistic=False, columns=("f0", "f1"), n_categorical=0):
    feature, threshold, left, right, value, mask = ([] for _ in range(6))
    for k, (f, t, left_value, right_value, *bits) in enumerate(splits):
        feature += [f, 0, 0]
        threshold += [t, 0, 0]
        mask += [*(bits or [0]), 0, 0]
        left += [3 * k + 1, 3 * k + 1, 3 * k + 2]
        right += [3 * k + 2, 3 * k + 1, 3 * k + 2]
        value += [0.0, left_value, right_value]
    return TreeEnsemble(
        feature=np.array(feature),
        threshold=np.array(threshold),
        left=np.array(left),
        right=np.array(right),
        value=np.array(value),
        cat_mask=np.array(mask, np.uint32),
        roots=3 * np.arange(len(splits)),
        bias=bias,
        logistic=logistic,
        columns=columns,
        n_categorical=n_categorical,
        medians=np.zeros(len(columns) - n_categorical),
    )


def table(**columns):
    n = len(next(iter(columns.values())))
    return FeatureTable("his", np.full(n, "A"), np.arange(n), np.full(n, ""), np.full(n, "HIS"), columns)


def test_leaf_values_sum_through_an_optional_logistic_link():
    forest = stumps([(0, 0.5, 0.1, 0.4), (1, 1.0, 0.3, 0.0)])
    np.testing.assert_allclose(forest.predict(np.array([[0.5, 0.0], [0.6, 2.0]])), [0.1 + 0.3, 0.4 + 0.0])
    boosted = stumps([(0, 0.5, -1.0, 2.0), (1, 0.5, 0.5, -0.5)], bias=-0.4, logistic=True)
    margin = np.array([-1.0 + 0.5, 2.0 - 0.5]) - 0.4
    np.testing.assert_allclose(boosted.predict(np.array([[0.0, 0.0], [1.0, 1.0]])), 1 / (1 + np.exp(-margin)))


def test_inputs_are_rounded_to_float32_before_splitting():
    cut = float(np.nextafter(np.float32(0.1), np.float32(-1)))
    assert stumps([(0, cut, 1.0, 0.0)]).predict(np.array([[0.0999999945, 0.0]]))[0] == 1.0


def test_categorical_splits_test_membership_in_the_code_set():
    model = stumps([(0, 0.0, 1.0, 0.0, 0b1010)], columns=("seq-2",), n_categorical=1)
    np.testing.assert_array_equal(model.predict(np.array([[0.0], [1.0], [2.0], [3.0], [8.0]])), [0, 1, 0, 1, 0])


def test_encode_pins_categorical_codes_and_imputes_missing_numerics():
    model = stumps([(0, 0.0, 0.0, 1.0)], columns=("seq-2", "dens4"), n_categorical=1)._replace(medians=np.array([7.0]))
    full = table(**{"seq-2": np.array(CATEGORIES["seq-2"][:-1], object), "dens4": np.arange(8.0)})
    np.testing.assert_array_equal(encode(full, model)[:, 0], np.arange(8))
    partial = table(**{"seq-2": np.array(["polar", "acidic", "other"], object), "dens4": np.array([1.0, np.nan, 2.0])})
    np.testing.assert_array_equal(encode(partial, model), [[7, 1], [0, 7], [8, 2]])


@pytest.mark.parametrize(
    ("p", "sd", "metal", "stem", "expected"),
    [
        (0.9, 0.0, False, "HIS", "HIS-P"),
        (0.29, 0.0, False, "HIS", "HIS-S"),
        (0.30, 0.0, False, "HIS", "HIS-P"),
        (0.9, 0.21, False, "HIS", "HIS-A"),
        (0.9, 0.20, False, "HIS", "HIS-P"),
        (0.0, 0.0, True, "HIS", "HIS-A"),
        (0.5, 0.0, False, "ASP", "ASP-P"),
        (0.05, 0.0, False, "GLU", "GLU-D"),
    ],
)
def test_discretization_rule(p, sd, metal, stem, expected):
    assert discretize(p, sd, metal, stem, *OPERATING_POINTS["his" if stem == "HIS" else "acid"]) == expected


def test_labels_count_selenomethionine_and_keep_plain_names_without_side_chain_atoms():
    atoms = synthetic_backbone_atoms("MHD", chain_id="A")
    histidine = atoms.res_name == "HIS"
    atoms.atom_name[histidine] = ["N", "CA", "C", "NE2", "ND1"]
    atoms.res_name[atoms.res_name == "MET"] = "MSE"
    crowded = stumps([(0, 12.0, 0.0, 1.0)], columns=("dens8",))
    labeler = ProtonLabeler({"his": (crowded,)})
    assert [call.token for call in labeler.label(atoms)] == ["HIS-P"]
    inp = from_atom_array(atoms, labeler=labeler)
    assert [TOKENS[i] for i in inp.features.sequence] == ["MET", "HIS-P", "ASP"]


def test_conversion_checks_pickle_digests_before_unpickling(tmp_path):
    (tmp_path / "his").mkdir()
    (tmp_path / "his/fold1.pkl").write_bytes(b"cos\nsystem\n(S'echo unsafe'\ntR.")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        convert(tmp_path, tmp_path / "labeler.safetensors")


def test_input_rejects_tokens_together_with_a_labeler():
    with pytest.raises(ValueError, match="either tokens or a labeler"):
        from_atom_array(AtomArray(1), tokens=["ALA"], labeler=cast("ProtonLabeler", object()))
