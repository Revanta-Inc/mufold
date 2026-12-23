import io
import json

import numpy as np
import pytest

from mufold import Assembly, Ligand
from mufold import cif as pdbx
from mufold.atom_array import get_residue_starts
from mufold.cif import cif_file
from mufold.models.esmfold2.data import JobFeatures, features_for_job
from mufold.models.esmfold2.data import constants as const
from mufold.models.esmfold2.data.ccd import Ccd
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.models.esmfold2.tests._jobs import ccd_fixture, comparable_tokens, job_from_spec  # noqa: F401

AREA = "pipeline"

pytestmark = fx_.needs(AREA)

DROPPED_KEYS = {"pocket_feature", "gt_coords", "is_resolved", "frames_idx", "disto_cond", "disto_cond_mask"}


def load(name: str, ccd: Ccd) -> tuple[JobFeatures, dict[str, np.ndarray]]:
    fx = fx_.load_fixture(AREA, name)
    return features_for_job(job_from_spec(json.loads(str(fx["spec"]))), ccd=ccd), fx


def ref(fx: dict[str, np.ndarray], name: str) -> np.ndarray:
    return fx[f"feat.{name}"]


JOBS = fx_.names(AREA)


@pytest.mark.parametrize("name", JOBS)
def test_features_match_the_reference(name, ccd):
    got, fx = load(name, ccd)
    keep = comparable_tokens(json.loads(str(fx["spec"])), got.features["asym_id"])
    produced = set(got.features)
    wanted = {k.removeprefix("feat.") for k in fx if k.startswith("feat.")} - DROPPED_KEYS
    assert produced == wanted
    for key in sorted(produced):
        want, have = ref(fx, key), got.features[key]
        assert have.shape == want.shape, f"{key}: {have.shape} != {want.shape}"
        if key in {"msa", "deletion_value", "deletion_mean", "has_deletion", "profile"}:
            axis = 0 if key == "profile" else -1
            want, have = np.compress(keep, want, axis), np.compress(keep, have, axis)
        assert have.dtype == want.dtype, f"{key}: {have.dtype} != {want.dtype}"
        if np.issubdtype(have.dtype, np.floating) and key in {"deletion_value", "deletion_mean"}:
            # NumPy and Torch arctan can differ by one float32 ulp.
            np.testing.assert_allclose(have, want, atol=1e-6, rtol=1e-6, err_msg=key)
        else:
            np.testing.assert_array_equal(have, want, err_msg=key)


@pytest.mark.parametrize("name", JOBS)
def test_chains_and_tokens_match_the_reference(name, ccd):
    got, fx = load(name, ccd)
    assert [c.chain_id for c in got.chains] == fx["chains.chain_id"].tolist()
    assert [c.entity_id for c in got.chains] == fx["chains.entity_id"].tolist()
    assert [c.copy_index for c in got.chains] == fx["chains.sym_id"].tolist()
    n_tokens = [int(np.count_nonzero(ref(fx, "asym_id") == i)) for i in range(len(got.chains))]
    assert n_tokens == fx["chains.n_tokens"].tolist()
    assert [t.residue_name for t in got.tokens] == fx["tok.residue_name"].tolist()
    assert [t.atom_start for t in got.tokens] == fx["tok.atom_start"].tolist()
    assert [t.atom_count for t in got.tokens] == fx["tok.atom_count"].tolist()


@pytest.mark.parametrize("name", JOBS)
def test_atom_array_agrees_with_the_features(name, ccd):
    got, fx = load(name, ccd)
    atoms, n = got.atom_array, got.n_atom
    assert n == int(ref(fx, "atom_attention_mask").sum())
    names = ["".join(chr(c + 32) for c in row if c) for row in ref(fx, "ref_atom_name_chars")[:n]]
    assert atoms.atom_name.tolist() == names
    symbol_of = {z: symbol for symbol, z in const.ELEMENT_TO_ATOMIC_NUM.items()}
    symbols = np.array([symbol_of.get(int(z), "X") for z in ref(fx, "ref_element")[:n]])
    known = ref(fx, "ref_element")[:n] > 0
    assert (atoms.element[known] == symbols[known]).all()
    np.testing.assert_array_equal(atoms.get_annotation("token_index"), ref(fx, "atom_to_token")[:n])
    asym = ref(fx, "asym_id")[ref(fx, "atom_to_token")[:n]]
    assert atoms.chain_id.tolist() == [fx["chains.chain_id"][a] for a in asym]
    assert atoms.get_annotation("mol_type").tolist() == [
        ("protein", "dna", "rna", "ligand")[m] for m in ref(fx, "mol_type")[ref(fx, "atom_to_token")[:n]]
    ]


def test_constants_match_the_reference():
    path = fx_.FIXTURES / AREA / "store" / "constants.json"
    if not path.exists():
        pytest.skip(fx_.missing(AREA))
    table = json.loads(path.read_text())

    def key(k):
        return "|".join(k) if isinstance(k, tuple) else str(k)

    for name, value in table.items():
        mine = getattr(const, name, None)
        if mine is None:
            continue
        if isinstance(mine, dict):
            mine = {key(k): v for k, v in mine.items()}
        assert mine == value, name
    assert {"PROTEIN_HEAVY_ATOMS", "CHARGED_ATOMS", "ELEMENT_TO_ATOMIC_NUM", "ESM_PROTEIN_VOCAB"} <= set(table)


def test_multi_component_ligand_residues_and_entities_survive_cif_roundtrip(ccd):
    job = Assembly(
        [
            Ligand(ccd=["NAG", "NAG"], ids="A"),
            Ligand(ccd=["NAG", "BMA"], ids="B"),
            Ligand(ccd=["NAG", "BMA"], ids="C"),
        ],
    )
    atoms = features_for_job(job, ccd=ccd).atom_array
    cif = cif_file(atoms, name="glycans")
    read = pdbx.get_structure(
        pdbx.CIFFile.read(io.StringIO(cif.serialize())), model=1, extra_fields=["label_entity_id"]
    )
    starts = get_residue_starts(read)
    assert read.chain_id[starts].tolist() == ["A", "A", "B", "B", "C", "C"]
    assert read.res_id[starts].tolist() == [1, 2, 1, 2, 1, 2]
    assert read.res_name[starts].tolist() == ["NAG", "NAG", "NAG", "BMA", "NAG", "BMA"]
    assert read.label_entity_id[starts].tolist() == ["1", "1", "2", "2", "2", "2"]
    assert cif.block["entity"]["id"].as_array().tolist() == ["1", "2"]
    for annotation in ("chain_id", "res_id", "res_name", "atom_name"):
        np.testing.assert_array_equal(read.get_annotation(annotation), atoms.get_annotation(annotation))
