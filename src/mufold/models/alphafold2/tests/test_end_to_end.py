import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists, join

from mufold.models.alphafold2 import nn as afnn
from mufold.models.alphafold2.confidence import compute_plddt
from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.model.alphafold import AlphaFold, AlphaFoldMultimer
from mufold.models.alphafold2.nn import load_params
from mufold.weights import repo_path

pytestmark = pytest.mark.slow

FIXTURES = Path(__file__).parent / "fixtures" / "end_to_end"
WEIGHTS = repo_path("alphafold2")

# Use the shipped chunk budget regardless of environment overrides.
DEFAULT_CHUNK_BUDGET = 1 << 25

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
    "name",
    [
        "monomer_model_3_ptm_r0",
        "monomer_model_3_ptm",
        "monomer_model_1_ptm_template",
        "monomer_model_5_deep",
    ],
)
def test_monomer_matches_reference(name: str, on_cpu):
    meta, batch, out = _load(name)
    model = _model(meta)
    params, static = eqx.partition(model, eqx.is_array)
    run = jax.jit(lambda p, b: eqx.combine(p, static)(b, return_representations=True))
    result = run(params, {k: jnp.asarray(v) for k, v in batch.items()})
    _compare(result, out, TOLERANCE["monomer"])


@pytest.mark.parametrize(
    "name",
    [
        "multimer_model_1_multimer_v3_fp32_r0",
        "multimer_model_1_multimer_v3_fp32",
    ],
)
def test_multimer_matches_reference(name: str, on_cpu):
    meta, batch, out = _load(name)
    model = _model(meta)
    params, static = eqx.partition(model, eqx.is_array)
    run = jax.jit(lambda p, b, r: eqx.combine(p, static)(b, r, return_representations=True))
    result = run(params, {k: jnp.asarray(v) for k, v in batch.items()}, jax.random.PRNGKey(meta["seed"]))
    assert int(result["num_recycles"]) == int(out["num_recycles"])
    _compare(result, out, TOLERANCE["multimer"])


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


@pytest.mark.parametrize(
    "name",
    [
        "monomer_model_3_ptm_r0",
        "monomer_model_3_ptm",
        "monomer_model_1_ptm_template",
        "monomer_model_5_deep",
    ],
)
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
