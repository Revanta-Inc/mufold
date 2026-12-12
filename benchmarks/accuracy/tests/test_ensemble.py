"""Regression tests for the TESK2 WT BioEmu2 equilibrium ensemble benchmark."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import biotite.structure as struc
import numpy as np
import pytest

from benchmarks.accuracy._parsing import _AA3_TO_1
from benchmarks.accuracy.ensemble import (
    DEFAULT_ENSEMBLE_MANIFEST_PATH,
    TESK2_WT,
    EnsembleManifest,
    evaluate_ensemble_gates,
    extract_construct_ca,
    load_ensemble_manifest,
    main,
    render_ensemble_report,
    score_ca_sample,
    score_upstream_ensemble,
    summarize_ensemble,
    verify_construct,
)
from mufold.cif import write_bcif

_AA1_TO_3: dict[str, str] = {v: k for k, v in _AA3_TO_1.items() if k != "MSE"}


def _rotation_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    u = axis / np.linalg.norm(axis)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    ux, uy, uz = u
    k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return c * np.eye(3) + s * k + (1.0 - c) * np.outer(u, u)


def _synthetic_tesk2_ca(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(TESK2_WT.sequence)
    t = np.linspace(0.0, 24.0 * math.pi, n)
    coords = np.stack([18.0 * np.cos(t), 18.0 * np.sin(t), 1.6 * np.arange(n)], axis=-1)
    return coords + rng.normal(scale=0.35, size=(n, 3))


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
    arr.set_annotation("entity_id", np.full(n, "1", dtype="U4"))
    arr.set_annotation("mol_type", np.full(n, "protein", dtype="U8"))
    arr.set_annotation("label_asym_id", np.full(n, "A", dtype="U4"))
    arr.set_annotation("label_seq_id", arr.res_id.copy())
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
    clashes = [0] * n
    if n > 0:
        clashes[0] = max_clashes
    finite = [True] * n
    if not all_finite and n > 0:
        finite[0] = False
    summary = summarize_ensemble(plug_rmsds, [core_rmsd] * n, clashes, finite)
    return {
        "engine": engine,
        "model": "bioemu2",
        "target": "tesk2_wt",
        "precision": "bf16",
        "sampler_precision": "bf16",
        "seed": seed,
        "batch_size": batch_size,
        "num_samples": n,
        "wall_s": 12.3,
        **summary,
    }


def test_construct_verification() -> None:
    verify_construct(TESK2_WT)
    assert len(TESK2_WT.sequence) == 372
    assert len(TESK2_WT.core_indices) == 225
    assert len(TESK2_WT.plug_indices) == 19
    assert TESK2_WT.plug_indices[0] == 350
    assert TESK2_WT.plug_indices[-1] == 368
    assert "".join(TESK2_WT.sequence[int(i)] for i in TESK2_WT.plug_indices) == "VNPFSARQDLMGGKIKFFD"
    manifest = load_ensemble_manifest(DEFAULT_ENSEMBLE_MANIFEST_PATH)
    assert manifest.target_id == "tesk2_wt"
    assert manifest.sequence == TESK2_WT.sequence
    assert manifest.truth_path in manifest.files_sha256
    assert manifest.msa_unpaired in manifest.files_sha256


def test_kabsch_core_alignment_and_plug_rmsd_math() -> None:
    ref_ca = _synthetic_tesk2_ca()
    R = _rotation_matrix(np.array([1.0, -2.0, 0.5]), 1.23)
    t = np.array([42.0, -17.5, 9.25])

    # 1. Exact rigid transform -> zero core RMSD and zero plug RMSD.
    rigid = ref_ca @ R.T + t
    plug_r, core_r, finite = score_ca_sample(ref_ca, rigid)
    assert finite is True
    assert core_r == pytest.approx(0.0, abs=1e-10)
    assert plug_r == pytest.approx(0.0, abs=1e-10)

    # 2. Known uniform plug shift in reference frame + rigid transform -> exact 5.0 A plug RMSD, 0.0 A core RMSD.
    shifted_ref = ref_ca.copy()
    shifted_ref[TESK2_WT.plug_indices] += np.array([3.0, 4.0, 0.0])  # norm = 5.0 A
    shifted_rigid = shifted_ref @ R.T + t
    plug_r2, core_r2, finite2 = score_ca_sample(ref_ca, shifted_rigid)
    assert finite2 is True
    assert core_r2 == pytest.approx(0.0, abs=1e-10)
    assert plug_r2 == pytest.approx(5.0, abs=1e-10)

    # 3. Non-finite coordinates propagate cleanly and never count as closed.
    bad = rigid.copy()
    bad[10, 0] = float("nan")
    plug_nan, core_nan, finite_nan = score_ca_sample(ref_ca, bad)
    assert finite_nan is False
    assert math.isnan(plug_nan)
    assert math.isnan(core_nan)
    summary = summarize_ensemble([1.0, plug_nan], [0.5, core_nan], [0, 0], [True, False])
    assert summary["all_finite"] is False
    assert summary["closed_pct"] == pytest.approx(50.0)


def test_extract_ca_and_score_upstream_npz_and_bcif(tmp_path: Path) -> None:
    ref_ca = _synthetic_tesk2_ca()
    truth_rel = "ensemble/tesk2_wt/truth/tesk2_wt_afdb.bcif"
    truth_file = tmp_path / truth_rel
    truth_file.parent.mkdir(parents=True, exist_ok=True)
    write_bcif(_ca_to_atom_array(ref_ca, first_resid=49), truth_file, name="tesk2_wt_afdb")

    # Verify UniProt (49..420) and 1-based (1..372) extraction both recover ref_ca identically.
    np.testing.assert_allclose(extract_construct_ca(truth_file), ref_ca, atol=1e-4)
    one_based = _ca_to_atom_array(ref_ca, first_resid=1)
    np.testing.assert_allclose(extract_construct_ca(one_based), ref_ca, atol=1e-4)

    manifest = EnsembleManifest(
        schema_version=1,
        target_id="tesk2_wt",
        uniprot_id="Q96S53",
        afdb_entry_id="AF-Q96S53-F1",
        afdb_latest_version=4,
        afdb_cif_url="https://example.invalid/Q96S53.cif",
        first_resid=49,
        last_resid=420,
        sequence=TESK2_WT.sequence,
        bundle_url="https://example.invalid",
        r2_bucket="mu-fold",
        r2_prefix="v1/accuracy",
        truth_path=truth_rel,
        msa_unpaired="",
        msa_depth_unpaired=100,
        files_sha256={truth_rel: hashlib.sha256(truth_file.read_bytes()).hexdigest()},
    )

    closed_ca = ref_ca.copy()
    closed_ca[TESK2_WT.plug_indices] += np.array([2.0, 0.0, 0.0])  # 2.0 A (< 4.0)
    open_ca = ref_ca.copy()
    open_ca[TESK2_WT.plug_indices] += np.array([6.0, 0.0, 0.0])  # 6.0 A (>= 4.0)

    # .npz scoring
    npz_path = tmp_path / "upstream.npz"
    np.savez(npz_path, ca_coords=np.stack([closed_ca, open_ca], axis=0))
    rec_npz = score_upstream_ensemble(npz_path, manifest, cache_dir=tmp_path, local_only=True)
    assert rec_npz["engine"] == "upstream"
    assert rec_npz["num_samples"] == 2
    assert rec_npz["closed_pct"] == pytest.approx(50.0)
    assert rec_npz["plug_rmsd_all"] == pytest.approx([2.0, 6.0], abs=1e-3)

    # .bcif directory scoring
    preds_dir = tmp_path / "frames"
    preds_dir.mkdir()
    write_bcif(_ca_to_atom_array(closed_ca, first_resid=1), preds_dir / "sample_0000.bcif", name="s0")
    write_bcif(_ca_to_atom_array(open_ca, first_resid=1), preds_dir / "sample_0001.bcif", name="s1")
    rec_dir = score_upstream_ensemble(preds_dir, manifest, cache_dir=tmp_path, local_only=True)
    assert rec_dir["closed_pct"] == pytest.approx(50.0)
    assert rec_dir["plug_rmsd_all"] == pytest.approx([2.0, 6.0], abs=1e-3)


def test_unpaired_gates_pass_and_fail() -> None:
    base_plug = [2.0] * 100 + [6.0] * 100  # 50% closed, mean 4.0 A
    base = _make_record(base_plug, engine="upstream", seed=1)

    # Pass: within 10 pp closed and 1.0 A mean plug, core <= 2.5 A, finite & clashes < 50.
    cand_ok = _make_record([2.2] * 110 + [6.2] * 90, engine="mufold", seed=20261210, core_rmsd=1.4)
    is_paired, gates, _ = evaluate_ensemble_gates(base, cand_ok)
    assert is_paired is False
    assert all(g.passed for g in gates)

    # Fail closed fraction parity (> 10 pp).
    cand_closed_fail = _make_record([2.0] * 130 + [6.0] * 70, engine="mufold", seed=20261210)
    _, gates_cf, _ = evaluate_ensemble_gates(base, cand_closed_fail)
    assert not next(g for g in gates_cf if g.name == "Closed fraction parity").passed

    # Fail mean plug RMSD parity (> 1.0 A).
    cand_mean_fail = _make_record([2.0] * 100 + [9.0] * 100, engine="mufold", seed=20261210)
    _, gates_mf, _ = evaluate_ensemble_gates(base, cand_mean_fail)
    assert not next(g for g in gates_mf if g.name == "Mean plug RMSD parity").passed

    # Fail core fold guard (> 2.5 A) and clashes (>= 50).
    cand_guard_fail = _make_record(base_plug, engine="mufold", core_rmsd=2.8, max_clashes=50)
    _, gates_gf, _ = evaluate_ensemble_gates(base, cand_guard_fail)
    assert not next(g for g in gates_gf if g.name == "Core fold guard").passed
    assert not next(g for g in gates_gf if g.name == "Finite & clashes").passed


def test_paired_gates_auto_detect_pass_and_fail(tmp_path: Path) -> None:
    base_plug = [2.0] * 100 + [6.0] * 100
    base = _make_record(base_plug, engine="mufold", seed=20261210, batch_size=16)

    # Pass: 4 crossings (2.0% <= 5%), closed shift 2.0 pp (<= 5 pp), median |d| = 0.05 A (<= 0.25 A).
    cand_plug_ok = [v + 0.05 for v in base_plug]
    for i in range(4):
        cand_plug_ok[i] = 4.2
    cand_ok = _make_record(cand_plug_ok, engine="mufold", seed=20261210, batch_size=16)
    is_paired, gates_ok, extras = evaluate_ensemble_gates(base, cand_ok)
    assert is_paired is True
    assert all(g.passed for g in gates_ok)
    assert extras["paired_crossings"] == 4

    # Fail paired cut crossings (12/200 = 6.0% > 5.0%), even with zero net closed-fraction shift!
    cand_plug_cross = list(base_plug)
    for i in range(6):
        cand_plug_cross[i] = 4.5  # closed -> open
        cand_plug_cross[100 + i] = 3.5  # open -> closed
    cand_cross = _make_record(cand_plug_cross, engine="mufold", seed=20261210, batch_size=16)
    _, gates_cross, _ = evaluate_ensemble_gates(base, cand_cross)
    assert next(g for g in gates_cross if g.name == "Closed fraction shift").passed
    assert not next(g for g in gates_cross if g.name == "Paired cut crossings").passed

    # Fail median paired |d plug RMSD| (> 0.25 A).
    cand_drift = _make_record([v + 0.35 for v in base_plug], engine="mufold", seed=20261210, batch_size=16)
    _, gates_drift, _ = evaluate_ensemble_gates(base, cand_drift)
    assert not next(g for g in gates_drift if g.name == "Median paired |d plug RMSD|").passed

    # CLI report exit codes: 0 on pass, 1 on fail.
    base_json = tmp_path / "base.json"
    ok_json = tmp_path / "ok.json"
    fail_json = tmp_path / "fail.json"
    out_md = tmp_path / "report.md"
    base_json.write_text(json.dumps(base), encoding="utf-8")
    ok_json.write_text(json.dumps(cand_ok), encoding="utf-8")
    fail_json.write_text(json.dumps(cand_drift), encoding="utf-8")

    md, passed = render_ensemble_report(base, cand_ok, baseline_label="fp32", candidate_label="bf16")
    assert passed is True
    assert "TESK2 WT Equilibrium Ensemble Report" in md
    assert main(["report", "--baseline", str(base_json), "--candidate", str(ok_json), "--out", str(out_md)]) == 0
    assert out_md.is_file()
    assert main(["report", "--baseline", str(base_json), "--candidate", str(fail_json), "--paired"]) == 1
