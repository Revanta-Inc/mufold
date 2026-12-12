"""Pure-CPU unit and integration tests for ``benchmarks.perf``."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchmarks.perf._accel import resolve_profile
from benchmarks.perf.gradients import ALL_GRADIENT_CASES, DESIGN_CASES, STEERING_CASES, resolve_gradient_cases
from benchmarks.perf.report import (
    detect_source_kind,
    load_perf_file,
    load_perf_payload,
    render_report,
)
from benchmarks.perf.report import (
    main as report_main,
)
from benchmarks.perf.run import (
    build_payload,
    extract_metrics,
    load_existing_records,
    save_perf_json,
)
from benchmarks.perf.targets import (
    ALL_DESIGN_TARGETS,
    ALL_MODELS,
    ALL_TARGETS,
    DEFAULT_BASELINE_PATH,
    DEFAULT_BINDER_SEQ_12,
    DEFAULT_MANIFEST_PATH,
    GRADIENT_MODELS,
    HBA_SEQ,
    HBB_SEQ,
    MODEL_SPECS,
    PROFILES,
    STEERING_PAIR_RESTRAINTS,
    TRYP_SEQ,
    UBQ_SEQ,
    PerfManifest,
    build_design_job,
    build_job,
    canonical_model_name,
    load_perf_manifest,
    resolve_design_target_names,
    resolve_gradient_model_names,
    resolve_model_names,
    resolve_msa_modes,
    resolve_profile_defaults,
    resolve_target_names,
    select_configs,
)
from mufold.job import Ligand, Protein


def _mufold_record(
    model: str,
    target: str,
    config: str,
    msa_mode: str,
    warm_wall_med_s: float,
    *,
    lm_med_s: float | None = None,
    trunk_med_s: float = 0.2,
    diff_med_s: float = 0.3,
    conf_med_s: float = 0.01,
    ptm: float = 0.92,
    iptm: float | None = None,
    plddt: float = 93.5,
) -> dict[str, Any]:
    return {
        "runner": "mufold",
        "model": model,
        "target": target,
        "config": config,
        "msa_mode": msa_mode,
        "precision": "bf16",
        "kernel": "highpairformer",
        "backend": "gpu",
        "hpf_backend": "cuda_rt",
        "device": "CUDA sm_120 (188 SMs, 96 GiB)",
        "git_sha": "abc1234",
        "timestamp": "2026-12-11T00:00:00+00:00",
        "warm_wall_med_s": warm_wall_med_s,
        "warm_wall_min_s": round(warm_wall_med_s * 0.98, 4),
        "lm_med_s": lm_med_s,
        "trunk_med_s": trunk_med_s,
        "diff_med_s": diff_med_s,
        "conf_med_s": conf_med_s,
        "ptm": ptm,
        "iptm": iptm,
        "plddt": plddt,
    }


def _full_default_arm_candidate(scale: float = 1.0) -> dict[str, Any]:
    """Synthetic mufold payload covering all 4 models x 3 targets (+ 5n for esmfold2/fast)."""
    baseline = load_perf_file(DEFAULT_BASELINE_PATH)
    by_key = {rec.match_key: rec for rec in baseline.records if "(default)" in rec.precision.lower()}
    records: list[dict[str, Any]] = []
    for model_name in ALL_MODELS:
        spec = MODEL_SPECS[model_name]
        for cfg in select_configs(spec, include_5n=True):
            for tname in ALL_TARGETS:
                if cfg.colabfold_est_5n_from is not None:
                    base_rec = by_key[(model_name, tname, cfg.colabfold_est_5n_from, spec.default_msa_mode)]
                    assert base_rec.est_5n_shared_trunk_s is not None
                    base_t = base_rec.est_5n_shared_trunk_s
                else:
                    base_rec = by_key[(model_name, tname, cfg.name, spec.default_msa_mode)]
                    base_t = base_rec.warm_wall_med_s
                records.append(
                    _mufold_record(
                        model_name,
                        tname,
                        cfg.name,
                        spec.default_msa_mode,
                        round(base_t * scale, 4),
                        lm_med_s=0.04 if spec.family == "esmfold2" else None,
                    )
                )
    return build_payload(
        records,
        env_info={
            "device": "CUDA sm_120 (188 SMs, 96 GiB)",
            "backend": "gpu",
            "hpf_backend": "cuda_rt",
            "git_sha": "deadbee",
        },
        precision="bf16",
        kernel="highpairformer",
        warmup=1,
        runs=3,
        seed=42,
        timestamp="2026-12-11T00:00:00+00:00",
    )


def _full_bf16_arm_candidate(scale: float = 1.0) -> dict[str, Any]:
    """Synthetic mufold payload matching all 4 models x 3 targets in colabfold's bf16 arm."""
    cases = [
        ("boltz2", "matched_3r_200s_5n", "msa", False),
        ("opendde2", "matched_9r_200s_5n", "msa", False),
        ("esmfold2", "matched_20r_200s_1n", "msa", False),
        ("esmfold2", "matched_20r_200s_5n", "msa", True),
        ("esmfold2:fast", "matched_20r_200s_1n", "seq", False),
        ("esmfold2:fast", "matched_20r_200s_5n", "seq", True),
    ]
    baseline = load_perf_file(DEFAULT_BASELINE_PATH)
    bf16_by_key = {rec.match_key: rec for rec in baseline.records if rec.precision.lower().startswith("bf16")}
    records: list[dict[str, Any]] = []
    for model_name, cfg_name, msa_mode, is_5n in cases:
        for tname in ALL_TARGETS:
            lookup_cfg = f"{cfg_name[:-3]}_1n" if is_5n else cfg_name
            # In colabfold_cuda_rtx6000.json, ef2.1-fast bf16 records are tagged msa_mode="msa" with msa_rows=null.
            base_rec = (
                bf16_by_key.get((model_name, tname, lookup_cfg, msa_mode))
                or bf16_by_key[(model_name, tname, lookup_cfg, "msa")]
            )
            base_t = base_rec.est_5n_shared_trunk_s if is_5n else base_rec.warm_wall_med_s
            assert base_t is not None
            records.append(
                _mufold_record(
                    model_name,
                    tname,
                    cfg_name,
                    msa_mode,
                    round(base_t * scale, 4),
                    lm_med_s=0.04 if model_name.startswith("esmfold2") else None,
                )
            )
    return build_payload(
        records,
        env_info={
            "device": "CUDA sm_120 (188 SMs, 96 GiB)",
            "backend": "gpu",
            "hpf_backend": "cuda_rt",
            "git_sha": "deadbee",
        },
        precision="bf16",
        kernel="highpairformer",
        warmup=1,
        runs=3,
        seed=42,
        timestamp="2026-12-11T00:00:00+00:00",
    )


def test_real_colabfold_baseline_parsing_and_detection():
    raw = json.loads(DEFAULT_BASELINE_PATH.read_text(encoding="utf-8"))
    assert len(raw) == 48
    assert detect_source_kind(raw) == "colabfold-cuda"
    # Even a boltz2-only slice must still be detected as colabfold-cuda.
    assert detect_source_kind([r for r in raw if r["model"] == "boltz2"]) == "colabfold-cuda"

    ds = load_perf_file(DEFAULT_BASELINE_PATH)
    assert ds.source_kind == "colabfold-cuda"
    assert len(ds.records) == 48
    assert {r.canonical_model for r in ds.records} == set(ALL_MODELS)
    assert {r.target for r in ds.records} == set(ALL_TARGETS)
    # Sampler timings for ef2.1/ef2.1-fast are normalized into diff_med_s.
    ef_recs = [r for r in ds.records if r.canonical_model == "esmfold2"]
    assert all(r.diff_med_s is not None and r.lm_med_s is not None for r in ef_recs)


def test_matching_against_colabfold_default_arm_all_models_and_est_5n():
    baseline = load_perf_file(DEFAULT_BASELINE_PATH)
    cand = load_perf_payload(_full_default_arm_candidate(scale=0.5))
    assert cand.source_kind == "mufold"

    report = render_report(cand, baseline, colabfold_precision="default")
    # 3 (boltz2) + 3 (opendde2) + 6 (esmfold2 1n+5n) + 6 (esmfold2:fast 1n+5n) = 18
    assert len(report.rows) == 18
    assert report.matched_count == 18
    assert report.baseline_kind == "colabfold-cuda"
    assert set(report.geomean_by_model) == set(ALL_MODELS)
    assert report.overall_geomean is not None
    assert math.isclose(report.overall_geomean, 2.0, rel_tol=1e-2)
    for model_name in ALL_MODELS:
        assert math.isclose(report.geomean_by_model[model_name], 2.0, rel_tol=1e-2)

    by_key = {(r.candidate.canonical_model, r.candidate.target, r.candidate.config): r for r in report.rows}
    # Verify exact est_5n_shared_trunk_s values from colabfold_cuda_rtx6000.json.
    ef_5n_ubq = by_key[("esmfold2", "ubq76", "matched_20r_200s_5n")]
    assert ef_5n_ubq.baseline_estimated_5n is True
    assert ef_5n_ubq.baseline_med_s == pytest.approx(0.9513)

    ef_fast_5n_hb = by_key[("esmfold2:fast", "hb746", "default_3r_200s_5n")]
    assert ef_fast_5n_hb.baseline_estimated_5n is True
    assert ef_fast_5n_hb.baseline_med_s == pytest.approx(2.7278)

    ef_1n_hb = by_key[("esmfold2", "hb746", "matched_20r_200s_1n")]
    assert ef_1n_hb.baseline_estimated_5n is False
    assert ef_1n_hb.baseline_med_s == pytest.approx(9.7501)

    md = report.markdown
    assert "| Model | Target | Config | mufold med (s) | Baseline med (s) | Speedup (base/cand) |" in md
    assert "LM / Trunk / Diff / Conf | pTM | pLDDT |" in md
    assert "(est 5n)" in md
    assert "## Speedup Summary (Geometric Mean)" in md
    assert "| **Overall** | **18** |" in md


def test_matching_against_colabfold_bf16_arm_all_models_and_est_5n():
    baseline = load_perf_file(DEFAULT_BASELINE_PATH)
    cand = load_perf_payload(_full_bf16_arm_candidate(scale=0.8))

    report = render_report(cand, baseline, colabfold_precision="bf16")
    assert len(report.rows) == 18
    assert report.matched_count == 18
    assert set(report.geomean_by_model) == set(ALL_MODELS)
    assert report.overall_geomean is not None
    assert math.isclose(report.overall_geomean, 1.25, rel_tol=1e-2)

    by_key = {(r.candidate.canonical_model, r.candidate.target, r.candidate.config): r for r in report.rows}
    assert by_key[("boltz2", "hb746", "matched_3r_200s_5n")].baseline_med_s == pytest.approx(6.8093)
    assert by_key[("opendde2", "hb746", "matched_9r_200s_5n")].baseline_med_s == pytest.approx(34.7432)
    assert by_key[("esmfold2", "hb746", "matched_20r_200s_1n")].baseline_med_s == pytest.approx(14.3184)
    assert by_key[("esmfold2", "hb746", "matched_20r_200s_5n")].baseline_med_s == pytest.approx(15.8552)
    assert by_key[("esmfold2", "hb746", "matched_20r_200s_5n")].baseline_estimated_5n is True
    # esmfold2:fast ran with msa_mode="seq" and matches bf16 baseline (msa_rows=null).
    assert by_key[("esmfold2:fast", "hb746", "matched_20r_200s_1n")].baseline_med_s == pytest.approx(6.5185)
    assert by_key[("esmfold2:fast", "hb746", "matched_20r_200s_5n")].baseline_med_s == pytest.approx(8.0593)
    assert by_key[("esmfold2:fast", "hb746", "matched_20r_200s_5n")].baseline_estimated_5n is True


def test_mufold_vs_mufold_comparison_and_geomean():
    base_records = [
        _mufold_record("boltz2", "ubq76", "matched_3r_200s_5n", "msa", 0.50),
        _mufold_record("boltz2", "hb746", "matched_3r_200s_5n", "msa", 6.00),
        _mufold_record("esmfold2", "ubq76", "matched_20r_200s_5n", "msa", 1.00, lm_med_s=0.04),
    ]
    cand_records = [
        _mufold_record("boltz2", "ubq76", "matched_3r_200s_5n", "msa", 0.25),  # 2.0x
        _mufold_record("boltz2", "hb746", "matched_3r_200s_5n", "msa", 3.00),  # 2.0x
        _mufold_record("esmfold2", "ubq76", "matched_20r_200s_5n", "msa", 0.50, lm_med_s=0.04),  # 2.0x
    ]
    # Bare list baseline must also be auto-detected as mufold.
    base_ds = load_perf_payload(base_records)
    cand_ds = load_perf_payload({"runner": "mufold", "records": cand_records})
    assert base_ds.source_kind == "mufold"
    assert cand_ds.source_kind == "mufold"

    report = render_report(cand_ds, base_ds)
    assert report.baseline_kind == "mufold"
    assert report.matched_count == 3
    assert all(not r.baseline_estimated_5n for r in report.rows)
    assert "(est 5n)" not in report.markdown
    assert report.overall_geomean == pytest.approx(2.0)
    assert report.geomean_by_model["boltz2"] == pytest.approx(2.0)
    assert report.geomean_by_model["esmfold2"] == pytest.approx(2.0)


def test_regression_gate_pass_fail_and_cli_exit_codes(tmp_path: Path):
    base_path = tmp_path / "base.json"
    fast_path = tmp_path / "cand_fast.json"
    slow_path = tmp_path / "cand_slow.json"
    md_out = tmp_path / "report.md"

    base_payload = _full_default_arm_candidate(scale=1.0)
    fast_payload = _full_default_arm_candidate(scale=1.03)  # +3% across all cases
    slow_payload = _full_default_arm_candidate(scale=1.0)
    # Slow down one specific case by +12%.
    slow_payload["records"][2]["warm_wall_med_s"] = round(slow_payload["records"][2]["warm_wall_med_s"] * 1.12, 4)

    save_perf_json(base_path, base_payload)
    save_perf_json(fast_path, fast_payload)
    save_perf_json(slow_path, slow_payload)

    rc_pass = report_main(
        [
            "--candidate",
            str(fast_path),
            "--baseline",
            str(base_path),
            "--max-regression-pct",
            "5.0",
            "--out",
            str(md_out),
        ]
    )
    assert rc_pass == 0
    assert md_out.is_file()
    text_pass = md_out.read_text(encoding="utf-8")
    assert "**PASS**" in text_pass or "PASS" in text_pass
    assert "## Regression Gate" in text_pass

    rc_fail = report_main(
        [
            "--candidate",
            str(slow_path),
            "--baseline",
            str(base_path),
            "--max-regression-pct",
            "5.0",
            "--out",
            str(md_out),
        ]
    )
    assert rc_fail == 1
    text_fail = md_out.read_text(encoding="utf-8")
    assert "**FAIL**" in text_fail
    assert "+12.0%" in text_fail

    # Also verify CLI against the real colabfold-cuda baseline with --colabfold-precision default.
    rc_cf = report_main(
        [
            "--candidate",
            str(fast_path),
            "--baseline",
            str(DEFAULT_BASELINE_PATH),
            "--colabfold-precision",
            "default",
            "--max-regression-pct",
            "5.0",
            "--out",
            str(md_out),
        ]
    )
    assert rc_cf == 0

    # Standalone mode without baseline succeeds with exit code 0.
    rc_standalone = report_main(["--candidate", str(fast_path), "--no-baseline", "--out", str(md_out)])
    assert rc_standalone == 0
    assert "no baseline" in md_out.read_text(encoding="utf-8")


def test_manifest_targets_and_frozen_msa_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = load_perf_manifest(DEFAULT_MANIFEST_PATH)
    assert manifest.r2_bucket == "mu-fold"
    assert manifest.r2_prefix == "v1/perf"
    assert set(manifest.files_sha256) == {
        "msas/ubq.a3m",
        "msas/tryp.a3m",
        "msas/hba.a3m",
        "msas/hba_paired.a3m",
        "msas/hbb.a3m",
        "msas/hbb_paired.a3m",
    }

    assert canonical_model_name("opendde_v2") == "opendde2"
    assert canonical_model_name("ef2.1") == "esmfold2"
    assert canonical_model_name("ef2.1-fast") == "esmfold2:fast"
    assert resolve_model_names("all") == ALL_MODELS
    assert resolve_model_names("boltz2,ef2.1-fast") == ("boltz2", "esmfold2:fast")
    assert resolve_target_names("all") == ALL_TARGETS
    assert MODEL_SPECS["boltz2"].uses_paired_msa is True
    assert MODEL_SPECS["opendde2"].uses_paired_msa is True
    assert MODEL_SPECS["esmfold2"].uses_paired_msa is False
    assert MODEL_SPECS["esmfold2:fast"].uses_paired_msa is False
    assert resolve_msa_modes(MODEL_SPECS["esmfold2:fast"], "default") == ("seq",)
    assert resolve_msa_modes(MODEL_SPECS["esmfold2"], "both") == ("msa", "seq")
    assert len(select_configs(MODEL_SPECS["esmfold2"], include_5n=False)) == 1
    assert len(select_configs(MODEL_SPECS["esmfold2"], include_5n=True)) == 2

    # Exact ligands: tryp227 uses ZN (not CA), hb746 uses 4x HEM.
    tryp_seq = build_job("tryp227", msa_mode="seq")
    assert isinstance(tryp_seq.sequences[0], Protein)
    assert tryp_seq.sequences[0].sequence == TRYP_SEQ
    assert isinstance(tryp_seq.sequences[1], Ligand)
    assert tryp_seq.sequences[1].ccd == ("ZN",)
    assert tryp_seq.sequences[1].ids == ("B",)

    hb_seq = build_job("hb746", msa_mode="seq")
    proteins = [e for e in hb_seq.sequences if isinstance(e, Protein)]
    ligands = [e for e in hb_seq.sequences if isinstance(e, Ligand)]
    assert [p.sequence for p in proteins] == [HBA_SEQ, HBB_SEQ]
    assert all(p.unpaired_msa is None and p.paired_msa is None for p in proteins)
    assert [(lig.ccd, lig.ids) for lig in ligands] == [(("HEM",), ("E", "F", "G", "H"))]

    # Frozen SHA-256 cache hit avoids network download and respects af3 vs ef2 pairing.
    fake_files = {
        "msas/ubq.a3m": f">q\n{UBQ_SEQ}\n",
        "msas/tryp.a3m": f">q\n{TRYP_SEQ}\n",
        "msas/hba.a3m": f">q\n{HBA_SEQ}\n",
        "msas/hba_paired.a3m": f">q\n{HBA_SEQ}\n>p\n{HBA_SEQ}\n",
        "msas/hbb.a3m": f">q\n{HBB_SEQ}\n",
        "msas/hbb_paired.a3m": f">q\n{HBB_SEQ}\n>p\n{HBB_SEQ}\n",
    }
    fake_manifest = PerfManifest(
        schema_version=1,
        bundle_url="https://example.invalid/v1/perf",
        r2_bucket="mu-fold",
        r2_prefix="v1/perf",
        files_sha256={k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in fake_files.items()},
    )
    for rel, content in fake_files.items():
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")

    def _fail_download(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("download_bundle_file should not be called on valid local cache hit")

    monkeypatch.setattr("benchmarks.perf.targets.download_bundle_file", _fail_download)

    hb_af3 = build_job("hb746", msa_mode="msa", include_paired=True, cache_dir=tmp_path, manifest=fake_manifest)
    af3_prots = [e for e in hb_af3.sequences if isinstance(e, Protein)]
    assert af3_prots[0].unpaired_msa == fake_files["msas/hba.a3m"]
    assert af3_prots[0].paired_msa == fake_files["msas/hba_paired.a3m"]
    assert af3_prots[1].unpaired_msa == fake_files["msas/hbb.a3m"]
    assert af3_prots[1].paired_msa == fake_files["msas/hbb_paired.a3m"]

    hb_ef2 = build_job("hb746", msa_mode="msa", include_paired=False, cache_dir=tmp_path, manifest=fake_manifest)
    ef2_prots = [e for e in hb_ef2.sequences if isinstance(e, Protein)]
    assert ef2_prots[0].unpaired_msa == fake_files["msas/hba.a3m"]
    assert ef2_prots[0].paired_msa is None
    assert ef2_prots[1].unpaired_msa == fake_files["msas/hbb.a3m"]
    assert ef2_prots[1].paired_msa is None

    # Corrupt file raises ValueError under local_only=True, and missing file raises FileNotFoundError.
    (tmp_path / "msas/ubq.a3m").write_text(">corrupt\nAAAA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_job("ubq76", msa_mode="msa", cache_dir=tmp_path, local_only=True, manifest=fake_manifest)

    (tmp_path / "msas/tryp.a3m").unlink()
    with pytest.raises(FileNotFoundError, match="missing frozen perf MSA"):
        build_job("tryp227", msa_mode="msa", cache_dir=tmp_path, local_only=True, manifest=fake_manifest)

    # Missing file triggers download_bundle_file when local_only=False.
    downloaded: list[str] = []

    def _fake_download(rel_key: str, dest: Path, **kwargs: Any) -> Path:
        downloaded.append(rel_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(fake_files[rel_key], encoding="utf-8")
        return dest

    monkeypatch.setattr("benchmarks.perf.targets.download_bundle_file", _fake_download)
    tryp_job = build_job("tryp227", msa_mode="msa", cache_dir=tmp_path, local_only=False, manifest=fake_manifest)
    assert downloaded == ["msas/tryp.a3m"]
    assert isinstance(tryp_job.sequences[0], Protein)
    assert tryp_job.sequences[0].unpaired_msa == fake_files["msas/tryp.a3m"]


def test_run_helpers_resume_and_extract_metrics(tmp_path: Path):
    @dataclass
    class _FakeSample:
        ptm: float | None
        iptm: float | None
        plddt_atom: np.ndarray | None
        plddt_token: np.ndarray | None

    class _FakePred:
        best = 0

        def samples(self) -> list[_FakeSample]:
            return [_FakeSample(0.91234, float("nan"), np.array([0.91, 0.95]), None)]

    ptm, iptm, plddt = extract_metrics(_FakePred())
    assert ptm == pytest.approx(0.9123)
    assert iptm is None
    assert plddt == pytest.approx(93.0)

    out_path = tmp_path / "perf.json"
    payload = _full_default_arm_candidate(scale=0.9)
    save_perf_json(out_path, payload)
    loaded = load_existing_records(out_path)
    assert len(loaded) == len(payload["records"])
    assert loaded[0]["model"] == "boltz2"


def _gradient_record(
    kind: str,
    model: str,
    target: str,
    tokens: int,
    case: str,
    warm_wall_med_s: float | None,
    *,
    compile_s: float | None = 5.0,
    peak_mem_mb: float | None = 4096.0,
    grad_norm: float | None = 0.5,
    status: str = "ok",
    profile: str = "apple",
) -> dict[str, Any]:
    return {
        "runner": "mufold",
        "kind": kind,
        "model": model,
        "target": target,
        "tokens": tokens,
        "profile": profile,
        "case": case,
        "config": case,
        "msa_mode": "msa",
        "precision": "bf16",
        "kernel": "highpairformer",
        "compile_s": compile_s,
        "warm_wall_runs_s": [] if warm_wall_med_s is None else [warm_wall_med_s],
        "warm_wall_med_s": warm_wall_med_s,
        "warm_wall_min_s": warm_wall_med_s,
        "peak_mem_mb": peak_mem_mb,
        "grad_norm": grad_norm,
        "finite": status == "ok",
        "status": status,
        "error": None if status == "ok" else "skipped in test",
        "seed": 42,
        "timestamp": "2026-12-11T00:00:00+00:00",
        "device": "Apple M1 Max (64 GiB, gen1)",
        "backend": "cpu",
        "hpf_backend": "mlx",
        "git_sha": "abc1234",
    }


def test_hardware_profiles_and_design_steering_targets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert resolve_profile("apple") == "apple"
    assert resolve_profile("gpu") == "gpu"
    monkeypatch.setattr("benchmarks.perf._accel.active_hpf_backend", lambda: "mlx")
    assert resolve_profile("auto") == "apple"
    monkeypatch.setattr("benchmarks.perf._accel.active_hpf_backend", lambda: "cuda_rt")
    monkeypatch.setattr("benchmarks.perf._accel.sys.platform", "linux")
    monkeypatch.setattr("benchmarks.perf._accel.platform.machine", lambda: "x86_64")
    assert resolve_profile("auto") == "gpu"

    apple = resolve_profile_defaults("apple")
    gpu = resolve_profile_defaults("gpu")
    assert apple == PROFILES["apple"]
    assert apple.inference_targets == ("ubq76", "tryp227")
    assert apple.inference_include_5n is False
    assert apple.design_targets == ("ubq76_b12",)
    assert apple.steering_targets == ("ubq76",)
    assert gpu.inference_targets == ("ubq76", "tryp227", "hb746")
    assert gpu.inference_include_5n is True
    assert gpu.design_targets == ("tryp227_b12",)
    assert gpu.steering_targets == ("tryp227", "hb746")

    assert resolve_gradient_model_names("all") == GRADIENT_MODELS
    assert resolve_gradient_model_names("boltz2,ef2.1-fast,bioemu2") == ("boltz2", "esmfold2:fast", "bioemu2")
    assert resolve_design_target_names("all") == ALL_DESIGN_TARGETS
    assert resolve_gradient_cases("all") == ALL_GRADIENT_CASES
    assert resolve_gradient_cases("design") == DESIGN_CASES
    assert resolve_gradient_cases("steering") == STEERING_CASES
    assert set(STEERING_PAIR_RESTRAINTS) == set(ALL_TARGETS)

    # Frozen MSA trimming + seq mode for design targets.
    ubq_a3m = "\n".join(f">seq{i}\n{UBQ_SEQ}" for i in range(5)) + "\n"
    dest = tmp_path / "msas/ubq.a3m"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(ubq_a3m, encoding="utf-8")
    fake_manifest = PerfManifest(
        schema_version=1,
        bundle_url="https://example.invalid/v1/perf",
        r2_bucket="mu-fold",
        r2_prefix="v1/perf",
        files_sha256={"msas/ubq.a3m": hashlib.sha256(ubq_a3m.encode("utf-8")).hexdigest()},
    )
    djob, dspec = build_design_job(
        "ubq76_b12", msa_mode="msa", max_msa_rows=3, cache_dir=tmp_path, local_only=True, manifest=fake_manifest
    )
    assert dspec.expected_tokens == 76 + len(DEFAULT_BINDER_SEQ_12)
    prots = [e for e in djob.sequences if isinstance(e, Protein)]
    assert len(prots) == 2
    assert prots[0].sequence == UBQ_SEQ
    assert prots[0].unpaired_msa is not None
    assert prots[0].unpaired_msa.count(">") == 3
    assert prots[1].sequence == DEFAULT_BINDER_SEQ_12
    assert prots[1].unpaired_msa is None

    djob_seq, _ = build_design_job("tryp227_b12", msa_mode="seq")
    assert isinstance(djob_seq.sequences[0], Protein)
    assert djob_seq.sequences[0].sequence == TRYP_SEQ
    assert djob_seq.sequences[0].unpaired_msa is None


def test_gradient_perf_report_and_regression_gate(tmp_path: Path):
    base_records = [
        _mufold_record("boltz2", "ubq76", "matched_3r_200s_5n", "msa", 12.0),
        _gradient_record("design", "boltz2", "ubq76_b12", 88, "design_trunk", 3.5),
        _gradient_record("design", "boltz2", "ubq76_b12", 88, "design_confidence", 3.8),
        _gradient_record("design", "boltz2", "ubq76_b12", 88, "design_diffusion", 4.1),
        _gradient_record("steering", "boltz2", "ubq76", 76, "steering_step", 5.0),
        _gradient_record("steering", "bioemu2", "ubq76", 0, "steering_step", None, status="skipped"),
    ]
    cand_fast = [
        _mufold_record("boltz2", "ubq76", "matched_3r_200s_5n", "msa", 11.5),
        _gradient_record("design", "boltz2", "ubq76_b12", 88, "design_trunk", 3.5),
        _gradient_record("design", "boltz2", "ubq76_b12", 88, "design_confidence", 3.8),
        _gradient_record("design", "boltz2", "ubq76_b12", 88, "design_diffusion", 4.1),
        _gradient_record("steering", "boltz2", "ubq76", 76, "steering_step", 2.5),  # 2x faster
        _gradient_record("steering", "bioemu2", "ubq76", 0, "steering_step", None, status="skipped"),
    ]
    cand_slow = list(cand_fast)
    cand_slow[4] = _gradient_record("steering", "boltz2", "ubq76", 76, "steering_step", 6.0)  # +20% slower

    env_info = {
        "device": "Apple M1 Max (64 GiB, gen1)",
        "backend": "cpu",
        "hpf_backend": "mlx",
        "profile": "apple",
        "git_sha": "deadbee",
    }
    base_payload = build_payload(
        base_records,
        env_info=env_info,
        precision="bf16",
        kernel="highpairformer",
        warmup=1,
        runs=2,
        seed=42,
        timestamp="2026-12-11T00:00:00+00:00",
    )
    fast_payload = build_payload(
        cand_fast,
        env_info=env_info,
        precision="bf16",
        kernel="highpairformer",
        warmup=1,
        runs=2,
        seed=42,
        timestamp="2026-12-11T00:00:00+00:00",
    )
    slow_payload = build_payload(
        cand_slow,
        env_info=env_info,
        precision="bf16",
        kernel="highpairformer",
        warmup=1,
        runs=2,
        seed=42,
        timestamp="2026-12-11T00:00:00+00:00",
    )

    assert detect_source_kind(base_payload) == "mufold"
    base_ds = load_perf_payload(base_payload)
    fast_ds = load_perf_payload(fast_payload)
    slow_ds = load_perf_payload(slow_payload)

    # Standalone gradient + inference rendering.
    standalone = render_report(fast_ds)
    assert "## Headline Comparison" in standalone.markdown
    assert "## Design & Steering Gradient Performance" in standalone.markdown
    assert (
        "| Model | Target | Tokens | Case | Compile (s) | Warm Step med (s) | Peak Mem (MiB) | Grad Norm | Status |"
        in standalone.markdown
    )
    assert "profile=`apple`" in standalone.markdown

    # Comparison against prior mufold baseline (with gradient regression gate).
    rep_pass = render_report(fast_ds, base_ds, max_regression_pct=5.0)
    assert rep_pass.passed is True
    assert len(rep_pass.rows) == 1
    assert len(rep_pass.gradient_rows) == 5
    assert rep_pass.matched_count == 5  # 1 inference + 4 ok gradient cases (skipped ignored)
    assert rep_pass.gradient_geomean is not None
    assert rep_pass.gradient_geomean > 1.15
    assert "Baseline med (s) | Speedup | Status |" in rep_pass.markdown

    rep_fail = render_report(slow_ds, base_ds, max_regression_pct=5.0)
    assert rep_fail.passed is False
    assert len(rep_fail.failures) == 1
    assert rep_fail.failures[0].kind == "steering"
    assert rep_fail.failures[0].config == "steering_step"
    assert "[steering]" in rep_fail.markdown

    # CLI exit codes for gradient-only regression gate.
    base_path = tmp_path / "grad_base.json"
    slow_path = tmp_path / "grad_slow.json"
    save_perf_json(base_path, base_payload)
    save_perf_json(slow_path, slow_payload)
    assert (
        report_main(["--candidate", str(slow_path), "--baseline", str(base_path), "--max-regression-pct", "5.0"]) == 1
    )
