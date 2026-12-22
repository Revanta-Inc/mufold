import io
import json
from types import SimpleNamespace
from typing import Any, cast

import jax.numpy as jnp
import numpy as np
import pytest

from mufold import ConfidenceOutputs
from mufold import cif as pdbx
from mufold.api import write_result
from mufold.atom_array import AtomArray, BondList
from mufold.distributions import DistanceDistribution
from mufold.output import write_distogram, write_prediction
from mufold.prediction import Sample, StructurePrediction, make_sample


def atoms() -> AtomArray:
    array = AtomArray(6)
    array.chain_id = np.array(["A", "A", "A", "B", "B", "B"])
    array.res_id = np.array([1, 1, 2, 1, 1, 1])
    array.res_name = np.array(["GLY", "GLY", "ALA", "ATP", "ATP", "ATP"])
    array.atom_name = np.array(["N", "CA", "N", "PG", "O1G", "O2G"])
    array.element = np.array(["N", "C", "N", "P", "O", "O"])
    return array


ATOM_TOKEN = np.array([0, 0, 1, 2, 3, 4])
MOL_TYPE = ["protein", "protein", "ligand", "ligand", "ligand"]


def sample(**overrides) -> Sample:
    arguments: dict[str, Any] = {
        "index": 1,
        "atoms": atoms(),
        "coords": np.arange(18, dtype=np.float32).reshape(6, 3),
        "atom_token": ATOM_TOKEN,
        "token_mol_type": MOL_TYPE,
        "plddt_atom": np.array([0.2, 0.4, 0.9, 0.1, 0.3, 0.5]),
        "pae": np.ones((5, 5)),
        "ptm": 0.7,
        "iptm": 0.6,
    }
    return make_sample(**(arguments | overrides))


def test_the_token_layout_is_read_off_the_atoms():
    s = sample()
    assert s.token_chain_id.tolist() == ["A", "A", "B", "B", "B"]
    assert s.token_res_id.tolist() == [1, 2, 1, 1, 1]
    assert s.chain_ids == ("A", "B")
    assert (s.n_atom, s.n_token) == (6, 5)


def test_per_atom_plddt_gives_token_means_and_per_token_plddt_gives_every_atom_its_token():
    per_atom = sample()
    assert per_atom.plddt_token is not None
    np.testing.assert_allclose(per_atom.plddt_token, [0.3, 0.9, 0.1, 0.3, 0.5], rtol=1e-6)
    per_token = sample(plddt_atom=None, plddt_token=np.array([0.3, 0.9, 0.1, 0.3, 0.5]))
    assert per_token.plddt_atom is not None
    np.testing.assert_allclose(per_token.plddt_atom, [0.3, 0.3, 0.9, 0.1, 0.3, 0.5], rtol=1e-6)
    assert ConfidenceOutputs(plddt_token=np.zeros((1, 5))).plddt_atom is None


def test_binary_export_can_omit_npz(tmp_path):
    s = sample(index=0, ranking_score=0.85)
    prediction = SimpleNamespace(samples=lambda: [s], ranking=np.array([0]), metadata={})
    manifest = write_prediction(cast(StructurePrediction, prediction), tmp_path, save_arrays=False, binary=True)
    files = manifest.samples[0]
    assert not list(tmp_path.glob("*.npz"))
    record = json.loads(manifest.path.read_text())["samples"][0]
    assert record["confidence"] is None
    assert record["structure"] == files.structure.name == "sample_0.bcif"
    assert pdbx.BinaryCIFFile.read(files.structure).block["atom_site"]["id"].as_array(int).size == s.n_atom
    assert "ranking_score" not in json.loads(files.summary.read_text())


def test_the_atoms_are_a_copy_at_the_samples_coordinates_with_plddt_as_b_factor():
    source = atoms()
    s = sample(atoms=source)
    np.testing.assert_array_equal(s.atoms.coord, np.arange(18).reshape(6, 3))
    np.testing.assert_allclose(s.atoms.b_factor, [20, 40, 90, 10, 30, 50], rtol=1e-6)
    assert "b_factor" not in source.get_annotation_categories()


def test_mol_type_and_hetero_follow_the_tokens_entity_kind_whatever_the_ports_annotations():
    source = atoms()
    source.set_annotation("mol_type", np.array(["protein"] * 3 + ["nonpolymer"] * 3))
    source.hetero = np.array([False, False, True, False, False, False])
    s = sample(atoms=source)
    assert s.atoms.get_annotation("mol_type").tolist() == ["protein"] * 3 + ["ligand"] * 3
    assert s.atoms.hetero.tolist() == [False] * 3 + [True] * 3


def test_iptm_is_none_for_one_chain():
    assert sample().iptm == pytest.approx(0.6)
    one_chain = atoms()[:3]
    s = sample(
        atoms=one_chain,
        coords=np.zeros((3, 3)),
        atom_token=ATOM_TOKEN[:3],
        token_mol_type=MOL_TYPE[:2],
        plddt_atom=np.full(3, 0.5),
        pae=None,
    )
    assert s.iptm is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"coords": np.zeros((5, 3))}, "6 atoms"),
        ({"atom_token": np.array([0, 0, 1, 2, 3, 7])}, "outside the 5 tokens"),
        ({"token_mol_type": ["protein", "protein", "ligand", "ligand", "water"]}, "unknown molecule types"),
        ({"token_mol_type": [*MOL_TYPE, "ligand"]}, "have no atoms"),
        ({"pae": np.ones((4, 4))}, "PAE of shape"),
        ({"plddt_token": np.full(5, 1.5)}, r"\[0, 1\]"),
    ],
)
def test_inconsistent_arrays_are_refused(overrides, message):
    with pytest.raises(ValueError, match=message):
        sample(**overrides)


def test_export_preserves_ranked_samples_arrays_and_native_metadata(tmp_path):
    bonded = atoms()
    bonded.bonds = BondList(len(bonded), np.array([[2, 3, 1]]))
    samples = [
        sample(atoms=bonded, index=0, pde=np.full((5, 5), 2.0), summary={"chain_ptm": np.array([0.7, 0.6])}),
        sample(index=1, coords=np.arange(18).reshape(6, 3) + 20, pae=None),
    ]
    prediction = SimpleNamespace(
        samples=lambda: samples, ranking=np.array([1, 0]), metadata={"affinity": np.float32(0.8)}
    )
    manifest = write_prediction(cast(StructurePrediction, prediction), tmp_path, name="complex")
    records = json.loads(manifest.path.read_text())
    assert records["version"] == 2
    assert records["metadata"]["affinity"] == pytest.approx(0.8)
    assert [item["sample_index"] for item in records["samples"]] == [1, 0]
    assert [item.index for item in manifest.samples] == [1, 0]
    for files in manifest.samples:
        original = samples[files.index]
        assert original.plddt_atom is not None
        read = pdbx.get_structure(
            pdbx.CIFFile.read(files.structure), model=1, extra_fields=["b_factor"], include_bonds=True
        )
        np.testing.assert_allclose(read.coord, original.atoms.coord, atol=1e-3)
        np.testing.assert_allclose(read.b_factor, 100.0 * original.plddt_atom, atol=1e-3)
        assert files.confidence is not None
        with np.load(files.confidence, allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["atom_token"], original.atom_token)
            np.testing.assert_array_equal(arrays["plddt_atom"], original.plddt_atom)
            np.testing.assert_array_equal(arrays["plddt_token"], original.plddt_token)
            np.testing.assert_array_equal(arrays["token_mol_type"], original.token_mol_type)
            for name in ("pae", "pde"):
                if getattr(original, name) is None:
                    assert name not in arrays
                else:
                    np.testing.assert_array_equal(arrays[name], getattr(original, name))
        summary = json.loads(files.summary.read_text())
        assert (summary["sample_index"], summary["rank"]) == (files.index, files.rank)
        assert summary["plddt"] == pytest.approx(100.0 * float(original.plddt_atom.mean()))
        assert summary["chains"] == {
            chain: {"plddt": pytest.approx(100.0 * value)} for chain, value in (original.chain_plddt or {}).items()
        }
        if files.index == 0:
            np.testing.assert_allclose(summary["native"]["chain_ptm"], [0.7, 0.6])
            assert read.bonds is not None
            assert [2, 3, 1] in read.bonds.as_array().tolist()


def test_write_distogram_roundtrips_path_buffer_and_bfloat16(tmp_path):
    values = jnp.arange(36, dtype=jnp.bfloat16).reshape(3, 3, 4)
    dist = DistanceDistribution(
        values,
        bins=np.array([2.0, 6.0, 10.0, 14.0], dtype=np.float32),
        boundaries=np.array([4.0, 8.0, 12.0], dtype=np.float32),
        token_mask=np.array([True, True, False]),
        token_index=np.array([0, 1, 2]),
        atom_token=np.array([0, 0, 1, 2]),
        asym_id=np.array([0, 0, 1]),
    )
    assert dist.probabilities.dtype == jnp.float32
    path = tmp_path / "distogram.npz"
    write_distogram(dist, path)
    with np.load(path, allow_pickle=False) as loaded:
        assert loaded["logits"].dtype == np.float32
        np.testing.assert_allclose(loaded["logits"], np.asarray(values, dtype=np.float32))
        assert "representation" not in loaded
        np.testing.assert_array_equal(loaded["bins"], [2.0, 6.0, 10.0, 14.0])
        np.testing.assert_array_equal(loaded["boundaries"], [4.0, 8.0, 12.0])
        np.testing.assert_array_equal(loaded["token_mask"], [True, True, False])
        np.testing.assert_array_equal(loaded["token_index"], [0, 1, 2])
        np.testing.assert_array_equal(loaded["atom_token"], [0, 0, 1, 2])
        np.testing.assert_array_equal(loaded["asym_id"], [0, 0, 1])

    minimal = DistanceDistribution(np.zeros((2, 2, 3), dtype=np.float32))
    buf = io.BytesIO()
    write_distogram(minimal, buf)
    buf.seek(0)
    with np.load(buf, allow_pickle=False) as loaded:
        assert "representation" not in loaded
        np.testing.assert_allclose(loaded["logits"], minimal.logits)
        for absent in ("bins", "boundaries", "atom_token", "asym_id"):
            assert absent not in loaded


def test_write_result_exports_distogram_probabilities(tmp_path):
    dist = DistanceDistribution(np.log(np.array([[[1.0, 3.0]]])))
    prediction = SimpleNamespace(samples=list, ranking=[], distogram_distribution=dist)
    result = write_result(prediction, tmp_path, name="test", output={"include_distogram": True}, base=tmp_path)
    with np.load(tmp_path / result["distogram"]["url"]) as arrays:
        np.testing.assert_allclose(arrays["probabilities"], [[[0.25, 0.75]]], rtol=1e-6)
        assert "logits" not in arrays
