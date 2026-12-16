"""Mu Fold request and result compatibility. No model downloads required."""

import json
import os
import subprocess
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from mufold import (
    MSA,
    Assembly,
    AtomRef,
    Bond,
    Job,
    JobInput,
    Ligand,
    Modification,
    PredictionJobInput,
    PredictionOptions,
    Protein,
    TrajectoryJobInput,
    predict,
)
from mufold.api import prepare_assembly, prepare_prediction
from mufold.schema import PredictionSample


def test_mapped_assembly_roundtrip():
    marked = "[CH3:9]C"
    ligand = Ligand(smiles=marked, chain_ids="L")
    bond = Bond(("A", 1, "CA"), AtomRef(chain_id="L", residue=1, atom_map=9))
    assembly = Assembly(components=[Protein("A"), ligand], bonds=[bond])
    request = PredictionJobInput(model="boltz2", assembly=assembly)
    doc = request.document()
    assert doc["assembly"]["components"][1]["smiles"] == marked
    assert doc["assembly"]["bonds"][0]["atom2"] == {"chain_id": "L", "residue": 1, "atom_map": 9}
    assert prepare_prediction(request).assembly.named_bonds({"L": ["C1", "C2"]}) == ((("A", 1, "CA"), ("L", 1, "C1")),)
    assert replace(ligand, copies=1).input_smiles == marked
    assert Job("legacy", assembly.components, [bond]).document() == assembly.document()
    assert request.output.structure_format == "mmcif"
    assert "num_samples" not in doc["options"]


@pytest.mark.parametrize("selector", [{}, {"atom_name": "CA", "atom_map": 1}, {"atom_map": True}, {"atom_map": 1.5}])
def test_invalid_selectors_rejected_by_both_parsers(selector):
    atom = {"chain_id": "A", "residue": 1, **selector}
    assembly = {"components": [{"kind": "protein", "sequence": "A"}], "bonds": [{"atom1": atom, "atom2": atom}]}
    with pytest.raises(ValueError, match="atom_map"):
        prepare_assembly(assembly)
    with pytest.raises(ValidationError):
        PredictionJobInput(model="boltz2", assembly=assembly)


def test_file_refs_and_literal_codes(tmp_path):
    text = ">query\nA\n"
    local = Assembly(
        [
            Protein("A", msa=MSA(unpaired=text), modifications=[Modification(1, ccd_code="CCD_A")]),
            Ligand(ccd_codes=["CCD_A_B", "X-2"], branched=True),
        ]
    )
    changed = replace(local.components[0], chain_ids=("X",), msa=MSA(unpaired=""))
    assert changed.ids == ("X",)
    assert changed.unpaired_msa == ""
    path = tmp_path / "msa.a3m"
    path.write_text(text)
    doc = local.document(file_ref=lambda value: path.as_uri())
    restored = prepare_assembly(doc)
    assert restored.components == local.components
    assert restored.components[1].ccd_codes == ("CCD_A_B", "X-2")
    assert restored.components[0].modifications[0].ccd_code == "CCD_A"


def test_custom_components_and_soft_sequences_survive_preparation():
    request = PredictionJobInput.model_validate(
        {
            "model": "boltz2",
            "assembly": {
                "components": [
                    {"kind": "protein", "sequence": "A", "copies": 2, "soft_sequence": {"probabilities": [{"A": 1.0}]}},
                    {"kind": "ligand", "ccd_codes": ["X-1"]},
                ],
                "custom_components": [{"ccd_code": "X-1", "smiles": "CC"}],
            },
            "options": {"atom_topology": "base_sequence"},
            "output": {"include_distogram": True},
        }
    )
    prepared = prepare_prediction(request)
    assert prepared.assembly.components[1].custom_components == prepared.assembly.custom_components
    assert prepared.assembly.custom_components[0].code == "X-1"
    assert prepared.soft_inputs.atom_topology == "base_sequence"
    assert [row.chain_id for row in prepared.soft_inputs.sequence] == ["A", "B"]
    assert request.document()["output"]["include_distogram"] is True


def test_trajectory_and_prediction_are_distinct():
    trajectory = {
        "kind": "trajectory",
        "model": "bioemu2",
        "assembly": {"components": [{"kind": "protein", "sequence": "A"}]},
        "start": {"job": "job-" + "0" * 26},
        "options": {"num_frames": 2},
    }
    parsed = TypeAdapter(JobInput).validate_python(trajectory)
    assert isinstance(parsed, TrajectoryJobInput)
    assert parsed.start.sample == 0
    with pytest.raises(ValueError, match="prediction input"):
        prepare_prediction(trajectory)
    with pytest.raises(ValidationError):
        TrajectoryJobInput.model_validate({**trajectory, "options": {"num_samples": 1}})


def test_legacy_sample():
    legacy = PredictionSample.model_validate(
        {
            "rank": 0,
            "plddt": 84,
            "chains": {"A": {"plddt": 82}},
            "chain_pairs": {"A": {"B": {"min_pae": 4}}},
            "structure": {"url": "local.cif"},
        }
    )
    assert (legacy.mean_plddt, legacy.chain_plddt, legacy.chain_pair_min_pae) == (84, {"A": 82}, {"A": {"B": 4}})


def test_model_dispatch(monkeypatch):
    request = PredictionJobInput(
        model="boltz2", assembly=Assembly([Protein("A")]), options=PredictionOptions(seed=10, num_samples=3)
    )
    monkeypatch.setattr("mufold.cli.models.start_load", lambda spec, **kw: nullcontext(spec))
    monkeypatch.setattr("mufold.cli.models.run_predict", lambda spec, assembly, **kw: (spec.spec, assembly, kw))
    model, assembly, kwargs = predict(request)
    assert model == request.model
    assert assembly.components == (Protein("A"),)
    assert (kwargs["key"], kwargs["num_samples"]) == (10, 3)


@pytest.mark.skipif("MU_FOLD_CONTRACTS" not in os.environ, reason="set MU_FOLD_CONTRACTS to services/fold/contracts")
def test_zod_roundtrip():
    """Exercise the contracts in an adjacent mubb checkout without making it a dependency."""
    contracts = Path(os.environ["MU_FOLD_CONTRACTS"]).resolve()
    script = """
        import {foldJobSchemas as schemas} from "./jobs.ts";
        import {readFileSync} from "node:fs";
        const docs = JSON.parse(readFileSync(0, "utf8"));
        console.log(JSON.stringify(docs.map(([kind, doc]) => [kind, schemas[kind].parse(doc)])));
    """

    def parse(docs):
        return json.loads(
            subprocess.check_output(
                ["node", "--input-type=module", "-e", script],
                cwd=contracts,
                text=True,
                input=json.dumps(docs),
            )
        )

    docs = [
        [
            "PredictionJobInput",
            {
                "kind": "prediction",
                "model": "boltz2",
                "assembly": {"components": [{"kind": "protein", "sequence": "A"}]},
                "options": {},
                "output": {},
            },
        ],
        [
            "PredictionSample",
            {
                "rank": 0,
                "mean_plddt": 90,
                "chain_plddt": {"A": 90},
                "chain_pair_min_pae": {"A": {"A": 0.5}},
                "structure": {"id": "f-" + "0" * 26, "url": "https://example.org/test.cif"},
            },
        ],
    ]
    # The trajectory and atom-map contracts can be checked independently while the branches converge.
    if "TrajectoryJobInput" in (contracts / "jobs.ts").read_text():
        docs.append(
            [
                "TrajectoryJobInput",
                {
                    "kind": "trajectory",
                    "model": "bioemu2",
                    "assembly": {"components": [{"kind": "protein", "sequence": "A"}]},
                    "start": {"job": "job-" + "0" * 26},
                    "options": {"num_frames": 3},
                    "output": {},
                },
            ]
        )
    if "atom_map:" in (contracts / "assembly.ts").read_text():
        docs.append(
            [
                "PredictionJobInput",
                {
                    "kind": "prediction",
                    "model": "boltz2",
                    "assembly": {
                        "components": [
                            {"kind": "protein", "sequence": "A", "chain_ids": ["A"]},
                            {"kind": "ligand", "smiles": "[CH3:9]C", "chain_ids": ["L"]},
                        ],
                        "bonds": [
                            {
                                "atom1": {"chain_id": "A", "residue": 1, "atom_name": "CA"},
                                "atom2": {"chain_id": "L", "residue": 1, "atom_map": 9},
                            }
                        ],
                    },
                    "options": {},
                    "output": {},
                },
            ]
        )
    validated = parse(docs)
    models = {
        "PredictionJobInput": PredictionJobInput,
        "TrajectoryJobInput": TrajectoryJobInput,
        "PredictionSample": PredictionSample,
    }
    emitted = [[kind, models[kind].model_validate(doc).document()] for kind, doc in validated]
    assert parse(emitted) == validated
