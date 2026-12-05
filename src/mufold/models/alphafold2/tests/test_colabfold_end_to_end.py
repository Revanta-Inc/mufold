import json
import os
from pathlib import Path

import numpy as np
import pytest
from tensorferry import exists, join

from mufold.models.alphafold2.colabfold.scores import rank_models
from mufold.weights import repo_path

pytestmark = pytest.mark.slow

FIXTURES = Path(__file__).parent / "fixtures" / "colabfold"
WEIGHTS = repo_path("alphafold2")
ALL_MODELS = bool(os.environ.get("ALPHAFOLD2_COLABFOLD_ALL_MODELS"))
CASES = [
    "cf_monomer_single",
    "cf_monomer_msa",
    "cf_multimer_single",
    "cf_multimer_template",
    "cf_multimer_msa",
    "cf_multimer_genie3_msa",
]
POSITION_ATOL = 1e-4


def _case(name: str) -> tuple[dict, dict]:
    path = FIXTURES / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"{path.name} not captured")
    with np.load(path) as data:
        return json.loads(str(data["meta"])), {k: data[k] for k in data.files if k != "meta"}


def _inputs(name: str, meta: dict, data: dict) -> dict:
    from mufold.msa_server import ChainAlignments

    query = meta["queries"][0]
    kwargs: dict = {"seed": meta["config"]["random_seed"]}
    if "mmseqs" in meta:
        mmseqs = meta["mmseqs"]
        kwargs["msas"] = {s: ChainAlignments(mmseqs["unpaired"][s], mmseqs["paired"][s]) for s in query[1]}
    elif query[2] is not None:
        kwargs["msas"] = query[2][0] if isinstance(query[1], list) else query[2]
    if name == "cf_multimer_msa":
        kwargs["max_msa"] = (32, 64)
    if name == "cf_monomer_msa":
        kwargs["max_msa"] = (16, 48)
    if "template_cif" in meta:
        import io

        from biotite.structure.io import pdbx

        from mufold.models.alphafold2.data.templates import template_features

        structure = pdbx.get_structure(pdbx.CIFFile.read(io.StringIO(meta["template_cif"])), 1)
        target = query[1][1]
        kwargs["templates"] = [None, template_features(target, structure, "A")]
    return kwargs


@pytest.mark.parametrize("name", CASES)
def test_prediction_matches_colabfold(name: str, on_cpu):
    from mufold.models.alphafold2.inference import load_model, predict

    meta, data = _case(name)
    cfg = meta["config"]
    kind = "ptm" if cfg["model_type"] == "alphafold2_ptm" else "multimer_v3"
    indices = range(len(meta["tags"])) if ALL_MODELS or kind == "ptm" else [0]
    sequences = meta["queries"][0][1]
    kwargs = _inputs(name, meta, data)
    confidences = []
    for i in indices:
        tag = meta["tags"][i]
        number = int(tag.split("_model_")[1].split("_")[0])
        file = f"params_model_{number}_{kind}.safetensors"
        if not exists(join(WEIGHTS, file)):
            pytest.skip(f"{file} not converted")
        model = load_model(
            f"model_{number}_{kind}",
            WEIGHTS,
            profile="colabfold",
            recycling_steps=cfg["num_recycles"],
            calc_extra_ptm=cfg["calc_extra_ptm"],
        )
        pred = predict(model, sequences, **kwargs)
        expected = meta["models"][i]
        assert pred.num_recycles == expected["recycles"], tag
        assert [p["tol"] for p in pred.extra["passes"]] == [p["tol"] for p in expected["passes"]]
        for key in ("plddt", "predicted_aligned_error", "ptm", "iptm", "ranking_confidence"):
            if f"model{i}:{key}" in data:
                np.testing.assert_array_equal(pred.confidence[key], data[f"model{i}:{key}"], err_msg=f"{tag} {key}")
        np.testing.assert_allclose(
            pred.result["structure_module"]["final_atom_positions"],
            data[f"model{i}:structure_module/final_atom_positions"],
            atol=POSITION_ATOL,
            rtol=0,
        )
        scores = next(v for k, v in meta["scores"].items() if k.endswith(tag))
        assert pred.extra["scores"] == scores, tag
        confidences.append(pred.confidence["ranking_confidence"])
    if len(confidences) == len(meta["tags"]):
        order = rank_models(confidences)
        assert [f"rank_{n + 1:03d}_{meta['tags'][i]}" for n, i in enumerate(order)] == meta["ranking"]
