import json
from typing import Any

import numpy as np
import pytest

from mufold import DNA, Assembly, Ligand, Protein
from mufold.models.esmfold2.data import constants as const
from mufold.models.esmfold2.data import features_for_job
from mufold.models.esmfold2.data.ccd import Ccd
from mufold.models.esmfold2.data.msa import Alignment, alignment_from_a3m, construct_paired_msa, entry_alignment
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.models.esmfold2.tests._jobs import ccd_fixture, job_from_spec  # noqa: F401

AREA = "msa_features"
MSA_KEYS = ("msa", "deletion_value", "has_deletion", "deletion_mean", "msa_attention_mask")
REFERENCE_KEYS = ("msa", "deletion_value", "has_deletion")
TOL: dict[str, Any] = {"atol": 1e-6, "rtol": 1e-6}
GAP = const.MSA_GAP_TOKEN_ID

pytestmark = fx_.needs(AREA)

CASES = fx_.names(AREA)


def spec_of(fx: dict[str, np.ndarray]) -> dict:
    return json.loads(str(fx["spec"]))


def ref_features(fx: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k.removeprefix("feat."): v for k, v in fx.items() if k.startswith("feat.")}


def port(name: str, ccd: Ccd) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    fx = fx_.load_fixture(AREA, name)
    spec = spec_of(fx)
    assert spec["kind"] == "job"
    cleaned = {
        **spec,
        "sequences": [
            {k: v for k, v in entry.items() if k != "unpaired_msa"} if entry["type"] == "rna" else entry
            for entry in spec["sequences"]
        ],
    }
    return features_for_job(job_from_spec(cleaned), ccd=ccd).features, ref_features(fx), spec


def alignment_of(text: str | None) -> Alignment | None:
    return None if text is None else alignment_from_a3m(text)


def construct(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], dict]:
    fx = fx_.load_fixture(AREA, name)
    spec = spec_of(fx)
    assert spec["kind"] == "construct"
    msa, counts, filled = construct_paired_msa(
        [alignment_of(t) for t in spec["msas"]],
        [np.array(q, np.int64) for q in spec["query"]],
        np.array(spec["asym_id"], np.int64),
        np.array(spec["residue_index"], np.int64),
        **spec.get("caps", {}),
    )
    return msa, counts, filled, fx, spec


JOBS = [n for n in CASES if not n.startswith("construct")]
CONSTRUCTS = [n for n in CASES if n.startswith("construct")]


def assert_matches_reference(got: dict[str, np.ndarray], want: dict[str, np.ndarray]) -> None:
    assert set(want) >= set(MSA_KEYS)
    for key in MSA_KEYS:
        have, expected = got[key], want[key]
        assert have.shape == expected.shape, f"{key}: {have.shape} != {expected.shape}"
        assert have.dtype == expected.dtype, f"{key}: {have.dtype} != {expected.dtype}"
    for key in REFERENCE_KEYS:
        if want[key].dtype.kind == "f":
            np.testing.assert_allclose(got[key], want[key], **TOL, err_msg=key)
        else:
            np.testing.assert_array_equal(got[key], want[key], err_msg=key)
    np.testing.assert_array_equal(got["res_type"], want["res_type"])
    mask = got["msa_attention_mask"]
    assert want["msa_attention_mask"].all()
    rows, tokens = np.nonzero(~mask)
    assert (rows > 0).all()
    assert (got["mol_type"][tokens] == const.MOL_TYPE_PROTEIN).all()
    assert (want["msa"][rows, tokens] == GAP).all()
    assert (want["deletion_value"][rows, tokens] == 0).all()
    kept = np.where(mask, want["deletion_value"], 0).sum(axis=0, dtype=np.float64) / mask.sum(axis=0)
    np.testing.assert_allclose(got["deletion_mean"], kept, **TOL, err_msg="deletion_mean")


@pytest.mark.parametrize("name", JOBS)
def test_msa_features_match_the_reference(name, ccd):
    got, want, _ = port(name, ccd)
    assert_matches_reference(got, want)


@pytest.mark.parametrize("name", CONSTRUCTS)
def test_construct_paired_msa_matches_the_reference(name):
    msa, counts, _, fx, _ = construct(name)
    assert msa.dtype == fx["out.msa"].dtype
    assert counts.dtype == fx["out.deletions"].dtype
    np.testing.assert_array_equal(msa, fx["out.msa"])
    np.testing.assert_array_equal(counts, fx["out.deletions"])


def test_entry_alignment_maps_paired_and_unpaired_rows_onto_one_alignment():
    unpaired = ">q\nACDE\n>u1 key=5\nAC-E\n>u2\nAAAA\n"
    paired = ">q\nACDE\n>UniRef100_X_1/\tstuff\nAcCDE\n>UniRef100_Y_2/ key=9\nA-DE\n>UniRef100_Z\nACDD\n"
    entry = Protein(sequence="ACDE", unpaired_msa=unpaired, paired_msa=paired)
    alignment = entry_alignment(entry)
    assert alignment is not None
    assert alignment.depth == 6
    assert alignment.width == 4
    assert alignment.taxonomy.tolist() == [-1, 1, 9, -1, 5, -1]
    assert alignment.deletions[1].tolist() == [0, 1, 0, 0]
    letters = {const.PROTEIN_RESIDUE_TO_RES_TYPE[k]: v for k, v in {"ALA": "A", "CYS": "C", "ASP": "D"}.items()}
    assert [letters[x] for x in alignment.res_type[0][:3]] == ["A", "C", "D"]
    alignment = entry_alignment(Protein(sequence="ACDE", unpaired_msa=unpaired))
    assert alignment is not None
    assert alignment.taxonomy.tolist() == [-1, 5, -1]
    assert entry_alignment(Protein(sequence="ACDE")) is None
    alignment = entry_alignment(Protein(sequence="ACDE", unpaired_msa=""))
    assert alignment is not None
    assert alignment.depth == 0
    alignment = entry_alignment(Protein(sequence="ACDE", paired_msa=paired))
    assert alignment is not None
    assert alignment.taxonomy.tolist() == [-1, 1, 9, -1]


def paired(chain: str, query: str, *rows: tuple[str, str]) -> Protein:
    return Protein(query, ids=chain, paired_msa="".join(f">{h}\n{seq}\n" for h, seq in [("q", query), *rows]))


def test_unkeyed_paired_rows_pair_by_row_number_and_never_with_a_taxonomy_id():
    job = Assembly(
        [
            paired("A", "ACDE", ("r", "AAAA"), ("r", "----"), ("r", "CCCC")),
            paired("B", "KLMN", ("r", "KKKK"), ("r", "LLLL"), ("r", "MMMM")),
            paired("C", "GGGG", ("UniRef100_X_3", "SSSS"), ("UniRef100_Y_1", "TTTT")),
        ]
    )
    f = features_for_job(job).features
    letter = {const.PROTEIN_RESIDUE_TO_RES_TYPE[k]: v for k, v in const.PROTEIN_3TO1.items()} | {GAP: "-"}
    rows = [
        "".join(letter[int(row[np.flatnonzero(f["asym_id"] == c)[0]])] for c in range(3)) for row in f["msa"].tolist()
    ]
    assert rows == ["AKG", "AKS", "CMT", "-L-"]


def test_alignment_of_the_wrong_width_is_refused(ccd):
    job = Assembly([Protein(sequence="ACDE", unpaired_msa=">q\nACD\n")])
    with pytest.raises(ValueError, match="3 columns but its sequence has 4"):
        features_for_job(job, ccd=ccd)
    broken = Assembly([Protein(sequence="AC:DE", unpaired_msa=">q\nAC:D\n")])
    with pytest.raises(ValueError, match="4 columns but its sequence has 5"):
        features_for_job(broken, ccd=ccd)


@pytest.mark.parametrize(
    ("text", "message"),
    [(">q\nACDE\n>r\nACD\n", "match-column count mismatch"), (">q\nAC\u00c9E\n", "must be ASCII")],
)
def test_unreadable_alignments_are_refused(text, message):
    with pytest.raises(ValueError, match=message):
        alignment_from_a3m(text)


PAIRING_ROWS = [(0, 0, 0), (1, 1, 1), (5, 5, 2), (2, 2, 4), (3, 2, 5), (4, 3, -1), (4, 4, -1), (7, 6, 3), (6, -1, -1)]


def test_rows_a_protein_chain_does_not_have_are_masked(ccd):
    job = Assembly(
        [
            Protein(sequence="ACDE", ids="A", unpaired_msa=">q\nACDE\n>r1\nAC-E\n>r2\nGCDE\n>r3\n----\n"),
            Protein(sequence="GGGG", ids="B"),
            Protein(sequence="KLMN", ids="C", unpaired_msa=">q\nKLMN\n>r1\nKlLMN\n"),
            DNA(sequence="ACGT", ids="D"),
        ],
    )
    f = features_for_job(job, ccd=ccd).features
    chain = {c: f["asym_id"] == i for i, c in enumerate("ABCD")}
    mask = f["msa_attention_mask"]
    assert mask.shape[0] == 4
    assert mask[:, chain["A"]].all()
    assert (f["msa"][3, chain["A"]] == GAP).all()
    assert mask[0, chain["B"]].all()
    assert not mask[1:, chain["B"]].any()
    assert mask[:2, chain["C"]].all()
    assert not mask[2:, chain["C"]].any()
    assert mask[:, chain["D"]].all()
    assert (f["msa"][1:, chain["D"]] == GAP).all()
    one = np.float32(np.pi / 2) * np.arctan(np.float32(1) / np.float32(3))
    np.testing.assert_allclose(f["deletion_mean"][chain["C"]], [0, one / 2, 0, 0], **TOL)
    assert (f["deletion_mean"][chain["B"] | chain["D"]] == 0).all()


def test_construct_marks_the_cells_it_fills():
    msa, _, filled, _, spec = construct("construct_pairing")
    asym = np.array(spec["asym_id"])
    expected = np.zeros_like(filled)
    for r, picked in enumerate(PAIRING_ROWS):
        for chain, row in enumerate(picked):
            expected[r, asym == chain] = row < 0
    np.testing.assert_array_equal(filled, expected)
    assert (msa[filled] == GAP).all()
    assert not construct("construct_wrap")[2].any()


def test_jobs_without_alignments_include_query_only_msa_features(ccd):
    job = Assembly([Protein(sequence="MKVLAAGIVG"), Ligand(ccd="ATP")])
    f = features_for_job(job, ccd=ccd).features
    assert set(MSA_KEYS) <= set(f)
    np.testing.assert_array_equal(f["msa"], f["res_type"][None])
    np.testing.assert_array_equal(f["msa_attention_mask"], np.ones_like(f["msa"], dtype=bool))
    for key in ("deletion_value", "has_deletion", "deletion_mean"):
        np.testing.assert_array_equal(f[key], 0)


def test_msa_max_rows_caps_the_depth(ccd):
    rows = "".join(f">r{i}\nACDE\n" for i in range(50))
    job = Assembly([Protein(sequence="ACDE", unpaired_msa=">q\nACDE\n" + rows)])
    assert features_for_job(job, ccd=ccd).features["msa"].shape[0] == 51
    assert features_for_job(job, ccd=ccd, msa_max_rows=20).features["msa"].shape[0] == 20
