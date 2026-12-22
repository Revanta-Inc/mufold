import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import join

from mufold.models.alphafold2 import nn as afnn
from mufold.models.alphafold2.confidence import compute_plddt
from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.data.monomer import process_features
from mufold.models.alphafold2.inference import load_model, predict
from mufold.models.alphafold2.model.alphafold import AlphaFold, AlphaFoldMultimer
from mufold.models.alphafold2.nn import load_params
from mufold.models.alphafold2.tests.parity import read_npz
from mufold.models.alphafold2.tests.test_colabfold import (
    ALL_CASES,
    WEIGHTS,
    load_case,
    model_result,
    require_weights,
    scores_of,
    template_of,
)
from mufold.msa_server import ChainAlignments

pytestmark = pytest.mark.slow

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
TEMPLATE_CASE = "monomer_model_1_ptm_template"
MONOMER_CASES = ("monomer_model_3_ptm_r0", "monomer_model_3_ptm", "monomer_model_5_deep", TEMPLATE_CASE)
MULTIMER_CASES = ("multimer_model_1_multimer_v3_fp32_r0", "multimer_model_1_multimer_v3_fp32")


def _get(tree: dict, path: str) -> np.ndarray:
    for part in path.split("/"):
        tree = tree[part]
    return np.asarray(tree, dtype=np.float64)


def _run(name: str) -> tuple[dict, dict[str, np.ndarray], dict]:
    groups, meta = read_npz("end_to_end", name)
    require_weights(meta["model"])
    overrides = {k: v for k, v in meta["overrides"].items() if k.startswith("model.")}
    cfg = model_config(meta["model"]).replace(overrides).model
    multimer = "multimer" in meta["model"]
    cls = AlphaFoldMultimer if multimer else AlphaFold
    shaped = eqx.filter_eval_shape(lambda k: cls(cfg, key=k), jax.random.key(0))
    params, static = eqx.partition(
        load_params(shaped, join(WEIGHTS, f"params_{meta['model']}.safetensors")), eqx.is_array
    )
    args = [{k: jnp.asarray(v) for k, v in groups["batch"].items()}]
    if multimer:
        args.append(jax.random.PRNGKey(meta["seed"]))
    result = jax.jit(lambda p, *a: eqx.combine(p, static)(*a, return_representations=True))(params, *args)
    if multimer:
        assert int(result["num_recycles"]) == int(groups["out"]["num_recycles"])
    return result, groups["out"], groups["batch"]


def _aligned(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x, y = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(x.T @ y)
    return x @ u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt + b.mean(0)


def _rmsd(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((_aligned(a, b) - b) ** 2, axis=-1))))


def _relative_error(result: dict, out: dict, path: str) -> float:
    return float(np.linalg.norm(_get(result, path) - out[path]) / np.linalg.norm(out[path]))


def _plddt_error(result: dict, out: dict) -> float:
    return abs(float(np.mean(compute_plddt(result["predicted_lddt"]["logits"])) - np.mean(out["confidence/plddt"])))


@pytest.mark.parametrize("name", [*MONOMER_CASES, *MULTIMER_CASES])
def test_matches_reference(name: str, on_cpu):
    result, out, _ = _run(name)
    atoms = out["structure_module/final_atom_mask"] > 0
    positions = _get(result, "structure_module/final_atom_positions")[atoms]
    expected = out["structure_module/final_atom_positions"][atoms]
    if name == TEMPLATE_CASE:
        # This input amplifies rounding: 1e-5 A of noise on the template coordinates moves the output by 0.09 A.
        np.testing.assert_allclose(_aligned(positions, expected), expected, atol=0.15, rtol=0)
        for path in set(COMPARED) & set(out):
            assert _relative_error(result, out, path) < 0.01, path
        assert _plddt_error(result, out) < 0.1
        return
    np.testing.assert_allclose(positions, expected, atol=3e-4, rtol=0)
    for path in set(COMPARED) & set(out):
        np.testing.assert_allclose(_get(result, path), out[path], rtol=1e-5, atol=6e-4, err_msg=path)
    assert _plddt_error(result, out) < 1e-4


def test_multimer_bf16_at_the_default_chunk_budget(monkeypatch: pytest.MonkeyPatch, on_cpu):
    monkeypatch.setattr(afnn, "CHUNK_BUDGET_BYTES", 1 << 25)
    result, out, batch = _run("multimer_model_1_multimer_v3")
    n_msa, n_res = batch["msa"].shape
    assert afnn.chunk_size(n_res, n_msa * n_msa * 4) is not None
    atoms = out["structure_module/final_atom_mask"] > 0
    expected = out["structure_module/final_atom_positions"][atoms]
    assert _rmsd(_get(result, "structure_module/final_atom_positions")[atoms], expected) < 1.0
    assert _plddt_error(result, out) < 0.5
    assert _relative_error(result, out, "representations/pair") < 0.10
    assert _relative_error(result, out, "distogram/logits") < 0.04
    assert _relative_error(result, out, "predicted_aligned_error/logits") < 0.05


@pytest.mark.parametrize("name", MONOMER_CASES)
def test_monomer_pipeline_reproduces_the_network_input(name: str):
    groups, meta = read_npz("end_to_end", name)
    raw, batch = groups["raw"], groups["batch"]
    raw.setdefault("template_domain_names", np.array([b""] * len(raw["template_aatype"]), object))
    cfg = model_config(meta["model"]).replace(meta["overrides"])
    out = process_features(raw, cfg, random_seed=meta["seed"], pad=True, tf_threads=meta.get("tf_threads", 10))
    assert set(out) == set(batch)
    for key in sorted(set(out) - {"random_crop_to_size_seed"}):
        np.testing.assert_array_equal(out[key], batch[key], err_msg=key)


def _colabfold_inputs(name: str, meta: dict) -> dict:
    _, sequences, a3m = meta["queries"][0][:3]
    kwargs: dict = {"seed": meta["config"]["random_seed"]}
    if "mmseqs" in meta:
        unpaired, paired = meta["mmseqs"]["unpaired"], meta["mmseqs"]["paired"]
        kwargs["msas"] = {s: ChainAlignments(unpaired[s], paired[s]) for s in sequences}
    elif a3m is not None:
        kwargs["msas"] = a3m[0] if isinstance(sequences, list) else a3m
    if name in ("cf_multimer_msa", "cf_monomer_msa"):
        kwargs["max_msa"] = (32, 64) if name == "cf_multimer_msa" else (16, 48)
    if "template_cif" in meta:
        kwargs["templates"] = [None, template_of(meta)]
    return kwargs


# ColabFold ran in bf16, so its rounding sets these. The two cases without an RMSD do not settle: the reference itself
# still moves by 0.3 to 1 A in its last two passes.
COLABFOLD_TOLERANCE = {"plddt": 2.0, "pae": 1.0, "ptm": 0.02, "iptm": 0.01, "ranking_confidence": 0.5}
COLABFOLD_RMSD = {"cf_monomer_msa": 0.2, "cf_monomer_single": 0.1, "cf_multimer_msa": 1.2, "cf_multimer_template": 0.6}


@pytest.mark.parametrize("name", ALL_CASES)
def test_prediction_matches_colabfold(name: str, on_cpu):
    meta, groups = load_case(name)
    cfg, sequences = meta["config"], meta["queries"][0][1]
    kind = "multimer_v3" if "multimer" in name else "ptm"
    for i, tag in enumerate(meta["tags"][:1] if kind == "multimer_v3" else meta["tags"]):
        model = f"model_{tag.split('_model_')[1].split('_')[0]}_{kind}"
        require_weights(model)
        loaded = load_model(
            model,
            WEIGHTS,
            profile="colabfold",
            recycling_steps=cfg["num_recycles"],
            calc_extra_ptm=cfg["calc_extra_ptm"],
        )
        pred = predict(loaded, sequences, **_colabfold_inputs(name, meta))
        expected, confidence = model_result(groups, i), pred.confidence
        assert confidence is not None
        actual = {
            "plddt": confidence.plddt_token * 100,
            "pae": confidence.pae,
            "ptm": confidence.ptm,
            "iptm": confidence.iptm,
            "ranking_confidence": confidence.ranking_score,
        }
        expected["pae"] = expected.get("predicted_aligned_error")
        errors = {
            k: float(np.abs(v[0] - np.asarray(expected[k], np.float32)).mean())
            for k, v in actual.items()
            if v is not None and expected.get(k) is not None
        }
        assert {k: v for k, v in errors.items() if v > COLABFOLD_TOLERANCE[k]} == {}, tag
        first, first_expected = pred.extra["passes"][0], meta["models"][i]["passes"][0]
        assert first["tol"] == pytest.approx(first_expected["tol"], rel=0.02), tag
        assert first["mean_plddt"] == pytest.approx(first_expected["mean_plddt"], abs=0.5), tag
        assert set(pred.extra["scores"]) == set(scores_of(meta, i)), tag
        if name in COLABFOLD_RMSD:
            assert pred.num_recycles == meta["models"][i]["recycles"], tag
            atoms = pred.result["structure_module"]["final_atom_mask"] > 0
            want = expected["structure_module"]["final_atom_positions"][atoms]
            got = pred.result["structure_module"]["final_atom_positions"][atoms]
            assert _rmsd(got, want) < COLABFOLD_RMSD[name], tag
