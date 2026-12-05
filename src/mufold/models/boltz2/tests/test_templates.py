import json
from pathlib import Path

import numpy as np
import pytest
from biotite.structure.io import pdbx

from mufold.models.boltz2.data.templates import (
    Template,
    dummy_template_features,
    global_alignment_score,
    local_alignments,
    read_template_chains,
    template_features,
    template_records,
)
from mufold.models.boltz2.tests._fixtures import needs

FIXTURES = Path(__file__).parent / "fixtures" / "templates"
pytestmark = needs("templates")
CASES = ("search", "matched", "partial")
FRAME_ATOL = 1e-6


@pytest.fixture(scope="module")
def ref() -> dict[str, np.ndarray]:
    with np.load(FIXTURES / "cases.npz") as f:
        return {k: f[k] for k in f.files}


def job(ref: dict[str, np.ndarray], case: str):
    p = f"in.{case}."
    names, asyms = map(str, ref[p + "chain_names"]), map(int, ref[p + "chain_asym"])
    chain_asym = dict(zip(names, asyms, strict=True))
    proteins, seqs = map(str, ref[p + "protein_names"]), map(str, ref[p + "protein_seqs"])
    sequences = dict(zip(proteins, seqs, strict=True))
    templates = [
        Template(
            FIXTURES / t["cif"],
            chain_id=t.get("chain_id"),
            template_id=t.get("template_id"),
            force=t.get("force", False),
            threshold=t.get("threshold"),
        )
        for t in json.loads(str(ref[p + "templates"]))
    ]
    return ref[p + "token_asym_id"], ref[p + "token_res_idx"], chain_asym, sequences, templates


def test_alignments_match_biopython():
    with np.load(FIXTURES / "alignments.npz") as f:
        cases = json.loads(str(f["cases"]))
    assert sum(len(c["local"]) > 1 for c in cases) > 20
    for c in cases:
        assert global_alignment_score(c["q"], c["s"]) == c["global"], c
        assert [list(a) for a in local_alignments(c["q"], c["s"])] == c["local"], c


@pytest.mark.parametrize("name", ["tmpl_7eow.cif", "tmpl_b.cif"])
def test_template_chains_match_reference(ref, name):
    chains = read_template_chains(FIXTURES / f"{name}.gz")
    names = sorted({k.split(".")[-2] for k in ref if k.startswith(f"ref.tmpl.{name}.")})
    assert list(chains) == names
    for chain_name, chain in chains.items():
        p = f"ref.tmpl.{name}.{chain_name}."
        assert chain.sequence == str(ref[f"ref.seq.{name}.{chain_name}"])
        np.testing.assert_array_equal(chain.res_type, ref[p + "res_type"])
        np.testing.assert_array_equal(chain.frame_mask, ref[p + "frame_mask"])
        np.testing.assert_array_equal(chain.cb_mask, ref[p + "cb_mask"])
        np.testing.assert_array_equal(chain.ca, ref[p + "ca"])
        np.testing.assert_array_equal(chain.cb, ref[p + "cb"])
        np.testing.assert_array_equal(chain.frame_t, ref[p + "frame_t"])
        np.testing.assert_allclose(chain.frame_rot, ref[p + "frame_rot"], rtol=0, atol=FRAME_ATOL)


@pytest.mark.parametrize("case", CASES)
def test_template_records_match_reference(ref, case):
    _, _, _, sequences, templates = job(ref, case)
    want = json.loads(str(ref[f"ref.{case}.records"]))
    got = []
    for i, t in enumerate(templates):
        chains = read_template_chains(t.structure)
        got += template_records(
            t.resolved_name(i),
            sequences,
            chains,
            chain_id=t.chain_id,
            template_id=t.template_id,
            force=t.force,
            threshold=t.threshold,
        )
    # Reference chain order follows set iteration.
    key = lambda r: (r[0], r[1])  # noqa: E731
    got_rows = [[r.name, r.query_chain, r.query_st, r.query_en, r.template_chain,
                 r.template_st, r.template_en, r.force, r.threshold] for r in got]  # fmt: skip
    assert sorted(got_rows, key=key) == sorted(want, key=key)


@pytest.mark.parametrize("case", CASES)
def test_template_features_match_reference(ref, case):
    got = template_features(*job(ref, case))
    prefix = f"out.{case}."
    want = {k.removeprefix(prefix): v for k, v in ref.items() if k.startswith(prefix)}
    assert list(got) == list(want)
    for k, w in want.items():
        g = got[k]
        assert g.shape == w.shape, (k, g.shape, w.shape)
        assert g.dtype == w.dtype, (k, g.dtype, w.dtype)
        if k == "template_frame_rot":
            np.testing.assert_allclose(g, w, rtol=0, atol=FRAME_ATOL, err_msg=k)
        else:
            np.testing.assert_array_equal(g, w, err_msg=k)


def test_dummy_template_features_match_reference(ref):
    got = dummy_template_features(7)
    want = {k.removeprefix("out.dummy."): v for k, v in ref.items() if k.startswith("out.dummy.")}
    assert list(got)[: len(want)] == list(want)
    for k, w in want.items():
        assert got[k].shape == w.shape, k
        assert got[k].dtype == w.dtype, k
        np.testing.assert_array_equal(got[k], w, err_msg=k)
    np.testing.assert_array_equal(got["template_force"], [False])
    np.testing.assert_array_equal(got["template_force_threshold"], [np.inf])
    assert template_features(np.zeros(7), np.arange(7), {"A": 0}, {"A": "ACDEFGH"}, [])["template_mask"].shape == (1, 7)


def test_atom_array_template_equals_file():
    path = FIXTURES / "tmpl_b.cif.gz"
    import gzip
    import io

    with gzip.open(path, "rt") as handle:
        cif = pdbx.CIFFile.read(io.StringIO(handle.read()))
    atoms = pdbx.get_structure(cif, model=1, use_author_fields=False)
    from_file = read_template_chains(path)["C"]
    from_array = read_template_chains(atoms)["C"]
    assert from_array.sequence == from_file.sequence
    for field in ("res_type", "frame_rot", "frame_t", "frame_mask", "ca", "cb", "cb_mask"):
        np.testing.assert_array_equal(getattr(from_array, field), getattr(from_file, field))
    assert Template(atoms).resolved_name(3) == "template_3"


def test_template_input_validation(ref):
    chains = read_template_chains(FIXTURES / "tmpl_b.cif.gz")
    seqs = {"A": "EVQLVESGGG"}
    with pytest.raises(ValueError, match="threshold"):
        template_records("t", seqs, chains, force=True)
    with pytest.raises(ValueError, match="length"):
        template_records("t", seqs, chains, chain_id=["A"], template_id=["C", "C"])
    with pytest.raises(ValueError, match="protein chains"):
        template_records("t", seqs, chains, chain_id="B")
    with pytest.raises(ValueError, match="template chain"):
        template_records("t", seqs, chains, template_id="A")
    t = Template(FIXTURES / "tmpl_b.cif.gz")
    with pytest.raises(ValueError, match="unique"):
        template_features(np.zeros(10), np.arange(10), {"A": 0}, seqs, [t, t])
