"""Regression tests for the TESK2 WT BioEmu2 equilibrium ensemble benchmark."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import biotite.structure as struc
import numpy as np
import pytest

from mufold.cif import write_bcif
from mufold_bench._store import ENSEMBLE_TABLE, upsert_parquet
from mufold_bench.accuracy._parsing import _AA3_TO_1
from mufold_bench.accuracy.ensemble import (
    TESK2_WT,
    EnsembleManifest,
    ensemble_record_to_rows,
    evaluate_ensemble_gates,
    extract_construct_ca,
    main,
    render_ensemble_report,
    score_ca_sample,
    score_upstream_ensemble,
    summarize_ensemble,
)

_AA1_TO_3 = {v: k for k, v in _AA3_TO_1.items() if k != "MSE"}


def _rotation_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    u = axis / np.linalg.norm(axis)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    ux, uy, uz = u
    k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return c * np.eye(3) + s * k + (1.0 - c) * np.outer(u, u)


def _synthetic_tesk2_ca(seed: int = 7) -> np.ndarray:
    n = len(TESK2_WT.sequence)
    t = np.linspace(0.0, 24.0 * math.pi, n)
    coords = np.stack([18.0 * np.cos(t), 18.0 * np.sin(t), 1.6 * np.arange(n)], axis=-1)
    return coords + np.random.default_rng(seed).normal(scale=0.35, size=(n, 3))


def _ca_to_atom_array(ca_coords: np.ndarray, *, first_resid: int) -> struc.AtomArray:
    n = len(TESK2_WT.sequence)
    arr = struc.AtomArray(n)
    arr.coord = ca_coords.astype(np.float32)
    arr.chain_id = np.full(n, "A", dtype="U4")
    arr.res_id = np.arange(first_resid, first_resid + n, dtype=np.int64)
    arr.ins_code = np.full(n, "", dtype="U1")
    arr.res_name = np.array([_AA1_TO_3[ch] for ch in TESK2_WT.sequence], dtype="U3")
    arr.hetero = np.zeros(n, dtype=bool)
    arr.atom_name = np.full(n, "CA", dtype="U4")
    arr.element = np.full(n, "C", dtype="U2")
    anns = (
        ("entity_id", np.full(n, "1", dtype="U4")),
        ("mol_type", np.full(n, "protein", dtype="U8")),
        ("label_asym_id", np.full(n, "A", dtype="U4")),
        ("label_seq_id", arr.res_id.copy()),
    )
    for k, v in anns:
        arr.set_annotation(k, v)
    return arr


def _make_record(
    plug_rmsds: list[float],
    *,
    engine: str = "mufold",
    seed: int = 20261210,
    batch_size: int = 16,
    core_rmsd: float = 1.2,
    max_clashes: int = 0,
    all_finite: bool = True,
) -> dict[str, Any]:
    n = len(plug_rmsds)
    clashes = [max_clashes] + [0] * (n - 1) if n else []
    finite = [all_finite] + [True] * (n - 1) if n else []
    return {
        "engine": engine, "model": "bioemu2", "target": "tesk2_wt", "precision": "bf16",
        "sampler_precision": "bf16", "seed": seed, "batch_size": batch_size, "num_samples": n, "wall_s": 12.3,
        **summarize_ensemble(plug_rmsds, [core_rmsd] * n, clashes, finite),
    }


def test_kabsch_core_alignment_and_plug_rmsd_math() -> None:
    ref_ca = _synthetic_tesk2_ca()
    R, t = _rotation_matrix(np.array([1.0, -2.0, 0.5]), 1.23), np.array([42.0, -17.5, 9.25])

    plug_r, core_r, finite = score_ca_sample(ref_ca, ref_ca @ R.T + t)
    assert finite
    assert core_r == pytest.approx(0.0, abs=1e-10)
    assert plug_r == pytest.approx(0.0, abs=1e-10)

    shifted = ref_ca.copy()
    shifted[TESK2_WT.plug_indices] += np.array([3.0, 4.0, 0.0])  # norm = 5.0 A
    plug_r2, core_r2, finite2 = score_ca_sample(ref_ca, shifted @ R.T + t)
    assert finite2
    assert core_r2 == pytest.approx(0.0, abs=1e-10)
    assert plug_r2 == pytest.approx(5.0, abs=1e-10)

    bad = (ref_ca @ R.T + t).copy()
    bad[10, 0] = float("nan")
    p_nan, c_nan, f_nan = score_ca_sample(ref_ca, bad)
    assert not f_nan
    assert math.isnan(p_nan)
    assert math.isnan(c_nan)
    summary = summarize_ensemble([1.0, p_nan], [0.5, c_nan], [0, 0], [True, False])
    assert summary["all_finite"] is False
    assert summary["closed_pct"] == pytest.approx(50.0)


def test_extract_ca_and_score_upstream_npz_and_bcif(tmp_path: Path) -> None:
    ref_ca = _synthetic_tesk2_ca()
    truth_rel = "ensemble/tesk2_wt/truth/tesk2_wt_afdb.bcif"
    truth_file = tmp_path / truth_rel
    truth_file.parent.mkdir(parents=True, exist_ok=True)
    write_bcif(_ca_to_atom_array(ref_ca, first_resid=49), truth_file, name="tesk2_wt_afdb")

    np.testing.assert_allclose(extract_construct_ca(truth_file), ref_ca, atol=1e-4)
    np.testing.assert_allclose(extract_construct_ca(_ca_to_atom_array(ref_ca, first_resid=1)), ref_ca, atol=1e-4)

    manifest = EnsembleManifest(1, "https://example.invalid", "mu-fold", "v1/accuracy", truth_rel, "", 100)
    closed_ca, open_ca = ref_ca.copy(), ref_ca.copy()
    closed_ca[TESK2_WT.plug_indices] += np.array([2.0, 0.0, 0.0])
    open_ca[TESK2_WT.plug_indices] += np.array([6.0, 0.0, 0.0])

    npz_path = tmp_path / "upstream.npz"
    np.savez(npz_path, ca_coords=np.stack([closed_ca, open_ca], axis=0))
    rec_npz = score_upstream_ensemble(npz_path, manifest, cache_dir=tmp_path, local_only=True)
    assert rec_npz["engine"] == "upstream"
    assert rec_npz["num_samples"] == 2
    assert rec_npz["closed_pct"] == pytest.approx(50.0)
    assert rec_npz["plug_rmsd_all"] == pytest.approx([2.0, 6.0], abs=1e-3)

    preds_dir = tmp_path / "frames"
    preds_dir.mkdir()
    write_bcif(_ca_to_atom_array(closed_ca, first_resid=1), preds_dir / "sample_0000.bcif", name="s0")
    write_bcif(_ca_to_atom_array(open_ca, first_resid=1), preds_dir / "sample_0001.bcif", name="s1")
    rec_dir = score_upstream_ensemble(preds_dir, manifest, cache_dir=tmp_path, local_only=True)
    assert rec_dir["closed_pct"] == pytest.approx(50.0)
    assert rec_dir["plug_rmsd_all"] == pytest.approx([2.0, 6.0], abs=1e-3)


def test_unpaired_gates_pass_and_fail() -> None:
    base_plug = [2.0] * 100 + [6.0] * 100
    base = _make_record(base_plug, engine="upstream", seed=1)

    is_paired, gates, _ = evaluate_ensemble_gates(base, _make_record([2.2] * 110 + [6.2] * 90, core_rmsd=1.4))
    assert not is_paired
    assert all(g.passed for g in gates)

    _, gates_cf, _ = evaluate_ensemble_gates(base, _make_record([2.0] * 130 + [6.0] * 70))
    assert not next(g for g in gates_cf if g.name == "Closed fraction parity").passed

    _, gates_mf, _ = evaluate_ensemble_gates(base, _make_record([2.0] * 100 + [9.0] * 100))
    assert not next(g for g in gates_mf if g.name == "Mean plug RMSD parity").passed

    _, gates_gf, _ = evaluate_ensemble_gates(base, _make_record(base_plug, core_rmsd=2.8, max_clashes=50))
    assert not next(g for g in gates_gf if g.name == "Core fold guard").passed
    assert not next(g for g in gates_gf if g.name == "Finite & clashes").passed


def test_paired_gates_auto_detect_pass_and_fail(tmp_path: Path) -> None:
    base_plug = [2.0] * 100 + [6.0] * 100
    base = _make_record(base_plug)

    cand_ok = _make_record([4.2] * 4 + [v + 0.05 for v in base_plug[4:]])
    is_paired, gates_ok, extras = evaluate_ensemble_gates(base, cand_ok)
    assert is_paired
    assert all(g.passed for g in gates_ok)
    assert extras["paired_crossings"] == 4

    cand_cross = _make_record([4.5] * 6 + [2.0] * 94 + [3.5] * 6 + [6.0] * 94)
    _, gates_cross, _ = evaluate_ensemble_gates(base, cand_cross)
    assert next(g for g in gates_cross if g.name == "Closed fraction shift").passed
    assert not next(g for g in gates_cross if g.name == "Paired cut crossings").passed

    cand_drift = _make_record([v + 0.35 for v in base_plug])
    _, gates_drift, _ = evaluate_ensemble_gates(base, cand_drift)
    assert not next(g for g in gates_drift if g.name == "Median paired |d plug RMSD|").passed

    base_pq, ok_pq, fail_pq = tmp_path / "base.parquet", tmp_path / "ok.parquet", tmp_path / "fail.parquet"
    out_md = tmp_path / "report.md"
    for p, rec in ((base_pq, base), (ok_pq, cand_ok), (fail_pq, cand_drift)):
        upsert_parquet(p, ensemble_record_to_rows(rec), ENSEMBLE_TABLE)

    md, passed = render_ensemble_report(base, cand_ok, baseline_label="fp32", candidate_label="bf16")
    assert passed
    assert "TESK2 WT Equilibrium Ensemble Report" in md
    assert main(["report", "--baseline", str(base_pq), "--candidate", str(ok_pq), "--out", str(out_md)]) == 0
    assert out_md.is_file()
    assert main(["report", "--baseline", str(base_pq), "--candidate", str(fail_pq), "--paired"]) == 1
