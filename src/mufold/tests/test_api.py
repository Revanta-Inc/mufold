from pathlib import Path

import biotite.structure as struc
import numpy as np
import pytest
from biotite.structure.io.pdb import PDBFile

from mufold import Assembly, Job
from mufold.api import file_path, file_uri, prepare_prediction
from mufold.job import DNA, RNA, Ligand, Protein, resolved_chain_ids


def test_assembly_component_ids():
    component = Protein("AA", ids="X")
    assembly = Assembly(components=[component])
    assert assembly == Job("assembly", sequences=[component])
    for key in ("ids", "chain_ids"):
        data = {"components": [{"kind": "protein", "sequence": "AA", key: ["X"]}]}
        assert prepare_prediction({"model": "boltz2", "assembly": data}, name="assembly").job == assembly


def test_prepare_prediction_resolves_worker_documents_with_file_ids(tmp_path: Path):
    (tmp_path / "msa-file").write_text(">query\nMKV\n")
    soft = np.full((3, 20), 0.05)
    np.savez(tmp_path / "soft-file", probabilities=soft)
    job_input = {
        "kind": "prediction",
        "model": "boltz2",
        "assembly": {
            "components": [
                {
                    "kind": "protein",
                    "sequence": "MKV",
                    "copies": 2,
                    "msa": {"unpaired": "msa-file"},
                    "soft_sequence": {"probabilities_file": "soft-file"},
                },
                {"kind": "dna", "sequence": "ACGT", "modifications": None},
                {"kind": "rna", "sequence": "ACGU"},
                {"kind": "ligand", "ccd_codes": ["ATP"]},
                {"kind": "ligand", "smiles": "[CH3:1]CO"},
            ],
            "bonds": [
                {
                    "atom1": {"chain_id": "A", "residue": 1, "atom_name": "SG"},
                    "atom2": {"chain_id": "F", "residue": 1, "atom_map": 1},
                }
            ],
        },
        "options": {"seed": 1},
    }
    files = {"msa-file": "msa-file", "soft-file": "soft-file.npz"}
    resolved = [["A", "B"], ["C"], ["D"], ["E"], ["F"]]

    prepared = prepare_prediction(
        job_input,
        name="job_1",
        resolve_file=lambda ref: tmp_path / files[ref],
        resolved_chains=[{"component_index": i, "chain_ids": ids} for i, ids in reversed(list(enumerate(resolved)))],
        resolved_options={"seed": 7, "sampling_steps": 20, "num_samples": None},
        resolved_soft_inputs={"atom_topology": "base_sequence"},
    )

    assert [type(entry) for entry in prepared.job.sequences] == [Protein, DNA, RNA, Ligand, Ligand]
    assert resolved_chain_ids(prepared.job) == [tuple(ids) for ids in resolved]
    assert prepared.job.sequences[0].unpaired_msa == ">query\nMKV\n"
    assert prepared.job.bonds[0].atom2 == ("F", 1, 1)
    # Server-resolved options win over the input's.
    assert (prepared.seed, prepared.sampling_steps, prepared.num_samples) == (7, 20, None)
    assert prepared.soft_inputs is not None
    assert prepared.soft_inputs.atom_topology == "base_sequence"
    assert [s.chain_id for s in prepared.soft_inputs.sequence] == ["A", "B"]

    job_input["assembly"]["bonds"][0]["atom2"]["atom_name"] = "C1"
    with pytest.raises(ValueError, match="exactly one"):
        prepare_prediction(job_input, name="job_1", resolve_file=lambda ref: tmp_path / files[ref])

    with pytest.raises(ValueError, match="each assembly component exactly once"):
        prepare_prediction(job_input, name="job_1", resolved_chains=[{"component_index": 0, "chain_ids": ["A"]}])


def test_prepare_prediction_assigns_chains_and_reads_file_uris_without_server_resolution(tmp_path: Path):
    msa = tmp_path / "my alignments" / "query.a3m"
    msa.parent.mkdir()
    msa.write_text(">query\nMKV\n")
    assert file_path(file_uri(msa)) == msa.resolve()
    assert file_uri(msa, tmp_path) == "my%20alignments/query.a3m"
    assert file_path("my%20alignments/query.a3m", tmp_path) == tmp_path / "my alignments" / "query.a3m"
    assert file_path(file_uri(msa), tmp_path) == msa.resolve()
    for ref in ("file://", "file:query.a3m", "file://query.a3m", "https://example.com/query.a3m", "/query.a3m"):
        with pytest.raises(ValueError, match="file:// URI"):
            file_path(ref, tmp_path)
    with pytest.raises(ValueError, match="file:// URI"):
        file_path("query.a3m")
    job_input = {
        "model": "boltz2",
        "options": {"seed": None},
        "assembly": {
            "components": [
                {"kind": "protein", "sequence": "GG", "templates": None},
                {
                    "kind": "protein",
                    "sequence": "MKV",
                    "copies": 2,
                    "msa": {"paired": file_uri(msa)},
                    "soft_sequence": {"probabilities": np.full((3, 20), 0.05).tolist()},
                },
            ]
        },
    }

    prepared = prepare_prediction(job_input, name="r-local")

    assert resolved_chain_ids(prepared.job) == [("A",), ("B", "C")]
    assert prepared.job.sequences[1].paired_msa == ">query\nMKV\n"
    assert prepared.seed == 0
    assert prepared.soft_inputs is not None
    # Soft sequences follow the chain IDs mufold assigns to their component.
    assert [s.chain_id for s in prepared.soft_inputs.sequence] == ["B", "C"]
    assert prepared.soft_inputs.atom_topology == "argmax"


def test_prepare_prediction_requires_template_file_extensions(tmp_path: Path):
    component = {"kind": "protein", "sequence": "GG", "templates": [{"file": "upload-1", "template_chain_id": "A"}]}
    with pytest.raises(ValueError, match="'upload-1' must be named"):
        prepare_prediction(
            {"model": "boltz2", "assembly": {"components": [component]}},
            name="job_1",
            resolve_file=lambda ref: tmp_path / ref,
        )


def test_prepare_prediction_maps_one_based_template_positions(tmp_path: Path):
    atoms = struc.AtomArray(4)
    atoms.chain_id = np.array(["A"] * 4)
    atoms.res_id = np.array([10, 10, 11, 11])
    atoms.res_name = np.array(["GLY"] * 4)
    atoms.atom_name = np.array(["N", "CA", "N", "CA"])
    atoms.element = np.array(["N", "C", "N", "C"])
    atoms.coord = np.zeros((4, 3), np.float32)
    pdb = PDBFile()
    pdb.set_structure(atoms)
    pdb.write(str(tmp_path / "model.pdb"))
    (tmp_path / "model.pdb.tmp").write_bytes((tmp_path / "model.pdb").read_bytes())
    residue_map = [{"template_residue": 10, "position": 1}, {"template_residue": 11, "position": 2}]

    def job_input(file: str) -> dict:
        template = {"file": file, "template_chain_id": "A", "residue_map": residue_map}
        return {
            "model": "boltz2",
            "assembly": {"components": [{"kind": "protein", "sequence": "GG", "templates": [template]}]},
        }

    prepared = prepare_prediction(job_input("model.pdb"), name="job_1", resolve_file=lambda ref: tmp_path / ref)
    entry = prepared.job.sequences[0]
    assert isinstance(entry, Protein)
    assert dict(entry.templates[0].residue_map or {}) == {10: 0, 11: 1}
    with pytest.raises(ValueError, match=r"'model\.pdb\.tmp' must be named"):
        prepare_prediction(job_input("model.pdb.tmp"), name="job_1", resolve_file=lambda ref: tmp_path / ref)
