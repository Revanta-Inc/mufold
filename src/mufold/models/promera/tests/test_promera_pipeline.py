import gzip
import hashlib
import json

import numpy as np
import pytest
from tensorferry import exists

from mufold import DNA, RNA, Assembly, Bond, Ligand, Modification, Protein
from mufold.models.promera.data.features import features_for_job
from mufold.models.promera.data.msa import MSA, pair_msas
from mufold.models.promera.tests._fixtures import fixture_path, needs
from mufold.weights import repo_path

AREA = "promera/pipeline"
CCD = repo_path("promera", "ccd_ideal.npz")

pytestmark = needs(AREA)

PROT = "MKTAYIANQRQISFVKSHFSRQ"


def a3m(sequence):
    stem = hashlib.sha256((sequence + "\n").encode()).hexdigest()
    directory = fixture_path(AREA, "msa")
    if (path := directory / f"{stem}.a3m.gz").exists():
        return gzip.decompress(path.read_bytes()).decode()
    if (path := directory / f"{stem}.a3m").exists():
        return path.read_text()
    return None


def jobs():
    return {
        "complex": Assembly(
            (
                Protein(PROT, ids=("A1", "A2"), unpaired_msa=a3m(PROT)),
                Protein("GSXWEDLN", ids="B1", modifications=(Modification(3, "SEP"),), unpaired_msa=a3m("GSXWEDLN")),
                RNA("ACGUN", ids="C1", unpaired_msa=a3m("ACGUN")),
                DNA("ACGTN", ids="D1"),
                Ligand("ATP", ids="E1"),
                Ligand("ZN", ids="F1"),
                Ligand(("NAG", "NAG"), ids="G1", branched=True),
                Protein("MXGX", ids="H1", modifications=(Modification(2, "MSE"),), unpaired_msa=""),
            ),
            bonds=(
                Bond(("A1", 8, "ND2"), ("G1", 1, "C1")),
                Bond(("G1", 1, "O4"), ("G1", 2, "C1")),
                Bond(("A1", 1, "SD"), ("B1", 2, "OG")),
                Bond(("A1", 1, "XX"), ("E1", 1, "PG")),
            ),
        ),
        "paired": Assembly(
            (
                Protein(PROT, ids="A1", unpaired_msa=a3m(PROT)),
                Protein("GSXWEDLN", ids="B1", modifications=(Modification(3, "SEP"),), unpaired_msa=a3m("GSXWEDLN")),
            ),
        ),
    }


NOT_PORTED = {"token_pos", "token_pos_mask", "entity_id_"}

needs_ccd = pytest.mark.skipif(not exists(CCD), reason="no weights/promera/ccd_ideal.npz")


@needs_ccd
@pytest.mark.parametrize("tag", ["complex", "paired"])
def test_features_match_tinyprot(tag, monkeypatch):
    monkeypatch.setenv("PROMERA_CCD", str(CCD))
    expected = dict(np.load(fixture_path(AREA, f"{tag}.npz")))
    taxa = json.loads(fixture_path(AREA, "taxa.json").read_text())
    host = features_for_job(
        jobs()[tag], rng=np.random.RandomState(0), taxonomy=lambda uniref: taxa.get(uniref, -1)
    ).host
    assert set(expected) - NOT_PORTED <= set(host), set(expected) - set(host)
    for key in sorted(set(expected) - NOT_PORTED):
        got, want = np.asarray(host[key]), expected[key]
        if want.dtype == np.float64 and got.dtype == np.float32:
            want = want.astype(got.dtype)
        assert got.shape == want.shape, key
        if key == "deletion_value":
            np.testing.assert_allclose(got, want, rtol=np.finfo(np.float32).eps)
        else:
            np.testing.assert_array_equal(got, want, err_msg=key)


@pytest.mark.parametrize("limits", [(8192, 16384), (3, 6)])
@pytest.mark.parametrize("case", ["three", "none"])
def test_pairing_matches_tinyprot(case, limits):
    taxa = json.loads(fixture_path(AREA, "pairing_cases.json").read_text())[case]
    msas = {
        chain: MSA(np.zeros((len(t), 1), str), np.zeros((len(t), 1), int), np.array(t)) for chain, t in taxa.items()
    }
    rows, paired = pair_msas(msas, *limits)
    expected = np.load(fixture_path(AREA, "pairing.npz"))
    tag = f"{case}_{limits[0]}_{limits[1]}"
    np.testing.assert_array_equal(rows, expected[f"{tag}.rows"])
    np.testing.assert_array_equal(paired, expected[f"{tag}.paired"])
