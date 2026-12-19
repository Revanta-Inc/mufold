import io
import json
import os
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists, join

from mufold.models.alphafold2 import nn as afnn
from mufold.models.alphafold2.colabfold.scores import rank_models
from mufold.models.alphafold2.confidence import compute_plddt
from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.model.alphafold import AlphaFold, AlphaFoldMultimer
from mufold.models.alphafold2.nn import load_params
from mufold.weights import repo_path

pytestmark = pytest.mark.slow

FIXTURES = Path(__file__).parent / "fixtures" / "end_to_end"
COLABFOLD_FIXTURES = Path(__file__).parent / "fixtures" / "colabfold"
WEIGHTS = repo_path("alphafold2")
DEFAULT_CHUNK_BUDGET = 1 << 25
ALL_MODELS = bool(os.environ.get("ALPHAFOLD2_COLABFOLD_ALL_MODELS"))

TOLERANCE = {
    "monomer": (1e-3, 1e-5, 1e-2),
    "multimer": (1e-5, 1e-6, 1e-4),
}
COMPARED = (
    "structure_module/final_atom_mask",
    "predicted_lddt/logits",
    "distogram/logits",
    "predicted_aligned_error/logits",
    "experimentally_resolved/logits",
    "representations/msa_first_row",
    "representations/pair",
    "representations/single",
    "representations/structure_module",
)
MONOMER_CASES = (
    "monomer_model_3_ptm_r0",
    "monomer_model_3_ptm",
    "monomer_model_1_ptm_template",
    "monomer_model_5_deep",
)
MULTIMER_CASES = (
    "multimer_model_1_multimer_v3_fp32_r0",
    "multimer_model_1_multimer_v3_fp32",
)
COLABFOLD_CASES = (
    "cf_monomer_single",
    "cf_monomer_msa",
    "cf_multimer_single",
    "cf_multimer_template",
    "cf_multimer_msa",
    "cf_multimer_genie3_msa",
)
COLABFOLD_POSITION_ATOL = 1e-4


def _load(name: str) -> tuple[dict, dict, dict]:
    path = FIXTURES / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"{path.name} not captured")
    with np.load(path) as data:
        meta = json.loads(str(data["meta"]))
        batch = {k[6:]: data[k] for k in data.files if k.startswith("batch:")}
        out = {k[4:]: data[k] for k in data.files if k.startswith("out:")}
    return meta, batch, out


def _model(meta: dict):
    weights = join(WEIGHTS, f"params_{meta['model']}.safetensors")
    if not exists(weights):
        pytest.skip(f"{weights} not converted (python -m mufold.models.alphafold2.convert)")
    overrides = {k: v for k, v in meta["overrides"].items() if k.startswith("model.")}
    cfg = model_config(meta["model"]).replace(overrides).model
    cls = AlphaFoldMultimer if "multimer" in meta["model"] else AlphaFold
    shaped = eqx.filter_eval_shape(lambda k: cls(cfg, key=k), jax.random.key(0))
    return load_params(shaped, weights)


def _get(tree: dict, path: str) -> np.ndarray:
    for part in path.split("/"):
        tree = tree[part]
    return np.asarray(tree, dtype=np.float64)


def _compare(result: dict, out: dict, tolerance: tuple[float, float, float]) -> None:
    pos_atol, rtol, atol = tolerance
    np.testing.assert_allclose(
        _get(result, "structure_module/final_atom_positions"),
        out["structure_module/final_atom_positions"],
        atol=pos_atol,
        rtol=0,
        err_msg="final_atom_positions",
    )
    for path in COMPARED:
        if path in out:
            np.testing.assert_allclose(_get(result, path), out[path], rtol=rtol, atol=atol, err_msg=path)
    plddt = float(np.mean(compute_plddt(result["predicted_lddt"]["logits"])))
    assert plddt == pytest.approx(float(np.mean(out["confidence/plddt"])), abs=1e-3)


@pytest.mark.parametrize(
    ("mode", "name"),
    [("monomer", n) for n in MONOMER_CASES] + [("multimer", n) for n in MULTIMER_CASES],
)
def test_matches_reference(mode: str, name: str, on_cpu):
    meta, batch, out = _load(name)
    model = _model(meta)
    params, static = eqx.partition(model, eqx.is_array)
    jbatch = {k: jnp.asarray(v) for k, v in batch.items()}
    if mode == "monomer":
        run = jax.jit(lambda p, b: eqx.combine(p, static)(b, return_representations=True))
        result = run(params, jbatch)
    else:
        run = jax.jit(lambda p, b, r: eqx.combine(p, static)(b, r, return_representations=True))
        result = run(params, jbatch, jax.random.PRNGKey(meta["seed"]))
        assert int(result["num_recycles"]) == int(out["num_recycles"])
    _compare(result, out, TOLERANCE[mode])


def _kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    rot = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    return float(np.sqrt(np.mean(np.sum((a @ rot - b) ** 2, axis=-1))))


def _relative_error(result: dict, out: dict, path: str) -> float:
    ref = out[path]
    return float(np.linalg.norm(_get(result, path) - ref) / np.linalg.norm(ref))


def test_multimer_bf16_at_the_default_chunk_budget(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(afnn, "CHUNK_BUDGET_BYTES", DEFAULT_CHUNK_BUDGET)
    meta, batch, out = _load("multimer_model_1_multimer_v3")
    n_msa, n_res = batch["msa"].shape
    assert afnn.chunk_size(n_res, n_msa * n_msa * 4) is not None
    model = _model(meta)
    params, static = eqx.partition(model, eqx.is_array)
    run = jax.jit(lambda p, b, r: eqx.combine(p, static)(b, r, return_representations=True))
    result = run(params, {k: jnp.asarray(v) for k, v in batch.items()}, jax.random.PRNGKey(meta["seed"]))
    assert int(result["num_recycles"]) == int(out["num_recycles"])
    atoms = out["structure_module/final_atom_mask"] > 0
    positions = _get(result, "structure_module/final_atom_positions")[atoms]
    assert _kabsch_rmsd(positions, out["structure_module/final_atom_positions"][atoms]) < 1.0
    plddt = float(np.mean(compute_plddt(result["predicted_lddt"]["logits"])))
    assert plddt == pytest.approx(float(np.mean(out["confidence/plddt"])), abs=0.5)
    assert _relative_error(result, out, "representations/pair") < 0.10
    assert _relative_error(result, out, "distogram/logits") < 0.04
    assert _relative_error(result, out, "predicted_aligned_error/logits") < 0.05


@pytest.mark.parametrize("name", MONOMER_CASES)
def test_monomer_pipeline_reproduces_the_network_input(name: str):
    from mufold.models.alphafold2.data.monomer import process_features

    path = FIXTURES / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"{path.name} not captured")
    with np.load(path) as data:
        meta = json.loads(str(data["meta"]))
        raw = {k[4:]: data[k] for k in data.files if k.startswith("raw:")}
        batch = {k[6:]: data[k] for k in data.files if k.startswith("batch:")}
    raw.setdefault("template_domain_names", np.array([b""] * len(raw["template_aatype"]), object))
    cfg = model_config(meta["model"]).replace(meta["overrides"])
    out = process_features(raw, cfg, random_seed=meta["seed"], pad=True, tf_threads=meta.get("tf_threads", 10))
    assert set(out) == set(batch)
    for key in sorted(set(out) - {"random_crop_to_size_seed"}):
        np.testing.assert_array_equal(out[key], batch[key], err_msg=key)


def _colabfold_case(name: str) -> tuple[dict, dict]:
    path = COLABFOLD_FIXTURES / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"{path.name} not captured")
    with np.load(path) as data:
        return json.loads(str(data["meta"])), {k: data[k] for k in data.files if k != "meta"}


def _colabfold_inputs(name: str, meta: dict) -> dict:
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
        from mufold import cif as pdbx
        from mufold.models.alphafold2.data.templates import template_features

        structure = pdbx.get_structure(pdbx.CIFFile.read(io.StringIO(meta["template_cif"])), 1)
        kwargs["templates"] = [None, template_features(query[1][1], structure, "A")]
    return kwargs


@pytest.mark.parametrize("name", COLABFOLD_CASES)
def test_prediction_matches_colabfold(name: str, on_cpu):
    from mufold.models.alphafold2.inference import load_model, predict

    meta, data = _colabfold_case(name)
    cfg = meta["config"]
    kind = "ptm" if cfg["model_type"] == "alphafold2_ptm" else "multimer_v3"
    indices = range(len(meta["tags"])) if ALL_MODELS or kind == "ptm" else [0]
    sequences = meta["queries"][0][1]
    kwargs = _colabfold_inputs(name, meta)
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
        assert pred.confidence is not None
        if f"model{i}:plddt" in data:
            np.testing.assert_array_equal(
                pred.confidence.plddt_token[0],
                np.asarray(data[f"model{i}:plddt"], np.float32) / np.float32(100.0),
                err_msg=f"{tag} plddt",
            )
        for key, attr in (
            ("predicted_aligned_error", "pae"),
            ("ptm", "ptm"),
            ("iptm", "iptm"),
            ("ranking_confidence", "ranking_score"),
        ):
            if f"model{i}:{key}" in data:
                np.testing.assert_array_equal(
                    getattr(pred.confidence, attr)[0],
                    np.asarray(data[f"model{i}:{key}"], np.float32),
                    err_msg=f"{tag} {key}",
                )
        np.testing.assert_allclose(
            pred.result["structure_module"]["final_atom_positions"],
            data[f"model{i}:structure_module/final_atom_positions"],
            atol=COLABFOLD_POSITION_ATOL,
            rtol=0,
        )
        scores = next(v for k, v in meta["scores"].items() if k.endswith(tag))
        assert pred.extra["scores"] == scores, tag
        confidences.append(float(pred.confidence.ranking_score[0]))
    if len(confidences) == len(meta["tags"]):
        order = rank_models(confidences)
        assert [f"rank_{n + 1:03d}_{meta['tags'][i]}" for n, i in enumerate(order)] == meta["ranking"]
