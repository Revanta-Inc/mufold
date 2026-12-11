"""Pure-CPU unit and integration tests for ``mufold_bench.perf``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mufold.job import Ligand, Protein
from mufold_bench._store import PERF_GRADIENTS_TABLE, PERF_INFERENCE_TABLE, upsert_parquet
from mufold_bench.perf import _accel, gradients, report, run, targets

_ENV = {
    "device": "CUDA sm_120 (188 SMs, 96 GiB)", "backend": "gpu", "hpf_backend": "cuda_rt",
    "git_sha": "abc1234", "timestamp": "2026-12-11T00:00:00+00:00",
}


def _inf(model: str, target: str, config: str, msa_mode: str, wall_s: float, *, profile: str = "gpu") -> dict[str, Any]:
    return {
        **_ENV, "kind": "inference", "model": model, "target": target, "config": config, "msa_mode": msa_mode,
        "profile": profile, "warm_wall_med_s": wall_s, "warm_wall_min_s": round(wall_s * 0.98, 4),
        "trunk_med_s": 0.2, "diff_med_s": 0.3, "conf_med_s": 0.01, "ptm": 0.92, "plddt": 93.5,
    }


def _grad(model: str, target: str, case: str, wall_s: float | None, *, status: str = "ok") -> dict[str, Any]:
    return {
        **_ENV, "kind": "design", "model": model, "target": target, "tokens": 88, "profile": "apple",
        "case": case, "config": case, "msa_mode": "msa", "compile_s": 5.0,
        "warm_wall_runs_s": [] if wall_s is None else [wall_s], "warm_wall_med_s": wall_s,
        "warm_wall_min_s": wall_s, "peak_mem_mb": 4096.0, "grad_norm": 0.5, "finite": status == "ok",
        "status": status, "error": None if status == "ok" else "skipped",
    }


def _write_pq(path: Path, records: list[dict[str, Any]]) -> Path:
    for kind, table in (("inference", PERF_INFERENCE_TABLE), ("design", PERF_GRADIENTS_TABLE)):
        rows = [targets.perf_record_to_row(r)[1] for r in records if r.get("kind", "inference") == kind]
        if rows:
            upsert_parquet(path, rows, table)
    return path


def test_regression_gate_and_parquet_cli_exit_codes(tmp_path: Path):
    base_p, fast_p, slow_p, md_out = (
        tmp_path / "base.parquet", tmp_path / "fast.parquet", tmp_path / "slow.parquet", tmp_path / "report.md"
    )
    base = [
        _inf("boltz2", "ubq76", "matched_3r_200s_5n", "msa", 0.50),
        _inf("boltz2", "tryp227", "matched_3r_200s_5n", "msa", 1.20),
        _inf("boltz2", "hb746", "matched_3r_200s_5n", "msa", 6.00),
    ]
    fast = [{**r, "warm_wall_med_s": round(r["warm_wall_med_s"] * 1.03, 4)} for r in base]
    slow = [*base[:2], {**base[2], "warm_wall_med_s": round(base[2]["warm_wall_med_s"] * 1.12, 4)}]
    for p, recs in ((base_p, base), (fast_p, fast), (slow_p, slow)):
        _write_pq(p, recs)

    common = ["--baseline", str(base_p), "--max-regression-pct", "5.0", "--out", str(md_out)]
    assert report.main(["--candidate", str(fast_p), *common]) == 0
    assert "PASS" in md_out.read_text(encoding="utf-8")

    assert report.main(["--candidate", str(slow_p), *common]) == 1
    fail_text = md_out.read_text(encoding="utf-8")
    assert "**FAIL**" in fail_text
    assert "+12.0%" in fail_text

    assert report.main(["--candidate", str(fast_p), "--out", str(md_out)]) == 0
    assert "no baseline" in md_out.read_text(encoding="utf-8")


def test_targets_job_building_and_msa_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert targets.resolve_model_names("all") == targets.ALL_MODELS
    assert targets.resolve_model_names("Boltz2,esmfold2:fast") == ("boltz2", "esmfold2:fast")
    assert targets.resolve_msa_modes(targets.MODEL_SPECS["esmfold2:fast"], "default") == ("seq",)
    assert targets.resolve_msa_modes(targets.MODEL_SPECS["esmfold2"], "both") == ("msa", "seq")

    hb_seq = targets.build_job("hb746", msa_mode="seq")
    prots = [e for e in hb_seq.components if isinstance(e, Protein)]
    ligs = [e for e in hb_seq.components if isinstance(e, Ligand)]
    assert [p.sequence for p in prots] == [targets.HBA_SEQ, targets.HBB_SEQ]
    assert all(p.unpaired_msa is None and p.paired_msa is None for p in prots)
    assert [(lig.ccd, lig.ids) for lig in ligs] == [(("HEM",), ("E", "F", "G", "H"))]

    fake_files = {
        "msas/tryp.a3m": f">q\n{targets.TRYP_SEQ}\n",
        "msas/hba.a3m": f">q\n{targets.HBA_SEQ}\n",
        "msas/hba_paired.a3m": f">q\n{targets.HBA_SEQ}\n>p\n{targets.HBA_SEQ}\n",
        "msas/hbb.a3m": f">q\n{targets.HBB_SEQ}\n",
        "msas/hbb_paired.a3m": f">q\n{targets.HBB_SEQ}\n>p\n{targets.HBB_SEQ}\n",
    }
    for rel, content in fake_files.items():
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")

    monkeypatch.setattr(
        "mufold_bench.perf.targets.download_bundle_file",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected download on cache hit")),
    )
    hb_job = targets.build_job("hb746", include_paired=True, cache_dir=tmp_path)
    hb_p = [e for e in hb_job.components if isinstance(e, Protein)]
    assert (hb_p[0].unpaired_msa, hb_p[0].paired_msa) == (fake_files["msas/hba.a3m"], fake_files["msas/hba_paired.a3m"])
    hb_u_job = targets.build_job("hb746", include_paired=False, cache_dir=tmp_path)
    hb_u = [e for e in hb_u_job.components if isinstance(e, Protein)]
    assert hb_u[0].paired_msa is None
    assert hb_u[1].paired_msa is None

    (tmp_path / "msas/tryp.a3m").unlink()
    with pytest.raises(FileNotFoundError, match="missing frozen perf MSA"):
        targets.build_job("tryp227", cache_dir=tmp_path, local_only=True)

    downloaded: list[str] = []

    def _fake_dl(rel_key: str, dest: Path, **kwargs: Any) -> Path:
        downloaded.append(rel_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(fake_files[rel_key], encoding="utf-8")
        return dest

    monkeypatch.setattr("mufold_bench.perf.targets.download_bundle_file", _fake_dl)
    tryp_job = targets.build_job("tryp227", cache_dir=tmp_path, local_only=False)
    assert downloaded == ["msas/tryp.a3m"]
    assert isinstance(tryp_job.components[0], Protein)
    assert tryp_job.components[0].unpaired_msa == fake_files["msas/tryp.a3m"]


def test_run_resume_and_extract_metrics(tmp_path: Path):
    @dataclass
    class _Sample:
        ptm: float | None
        iptm: float | None
        plddt_atom: np.ndarray | None
        plddt_token: np.ndarray | None

    class _Pred:
        best = 0

        def samples(self) -> list[_Sample]:
            return [_Sample(0.91234, float("nan"), np.array([0.91, 0.95]), None)]

    assert run.extract_metrics(_Pred()) == (pytest.approx(0.9123), None, pytest.approx(93.0))

    out_dir = tmp_path / "perf_out"
    _write_pq(
        out_dir / PERF_INFERENCE_TABLE.filename,
        [
            _inf("boltz2", "ubq76", "matched_3r_200s_5n", "msa", 0.50),
            _inf("boltz2", "tryp227", "matched_3r_200s_5n", "msa", 1.20),
        ],
    )
    loaded = run.load_existing_records(out_dir)
    assert len(loaded) == 2
    assert loaded[0]["model"] == "boltz2"


def test_profiles_and_design_job_building(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("mufold_bench.perf._accel.active_hpf_backend", lambda: "mlx")
    assert _accel.resolve_profile("auto") == "apple"
    monkeypatch.setattr("mufold_bench.perf._accel.active_hpf_backend", lambda: "cuda_rt")
    monkeypatch.setattr("mufold_bench.perf._accel.sys.platform", "linux")
    monkeypatch.setattr("mufold_bench.perf._accel.platform.machine", lambda: "x86_64")
    assert _accel.resolve_profile("auto") == "gpu"
    assert gradients.resolve_gradient_cases("design") == gradients.ALL_GRADIENT_CASES

    dest = tmp_path / "msas/ubq.a3m"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(f">seq{i}\n{targets.UBQ_SEQ}" for i in range(5)) + "\n", encoding="utf-8")
    djob = targets.build_design_job("ubq76_b12", msa_mode="msa", max_msa_rows=3, cache_dir=tmp_path, local_only=True)
    prots = [e for e in djob.components if isinstance(e, Protein)]
    assert [p.sequence for p in prots] == [targets.UBQ_SEQ, targets.DEFAULT_BINDER_SEQ_12]
    assert prots[0].unpaired_msa is not None
    assert prots[0].unpaired_msa.count(">") == 3
    assert prots[1].unpaired_msa is None

    djob_seq = targets.build_design_job("tryp227_b12", msa_mode="seq")
    assert isinstance(djob_seq.components[0], Protein)
    assert djob_seq.components[0].unpaired_msa is None


def test_gradient_perf_report_and_regression_gate(tmp_path: Path):
    base = [
        _inf("boltz2", "ubq76", "matched_3r_200s_5n", "msa", 12.0, profile="apple"),
        _grad("boltz2", "ubq76_b12", "design_trunk", 3.5),
        _grad("boltz2", "ubq76_b12", "design_confidence", 3.8),
        _grad("boltz2", "ubq76_b12", "design_diffusion", 5.0),
        _grad("bioemu2", "ubq76_b12", "design_confidence", None, status="skipped"),
    ]
    fast = [
        _inf("boltz2", "ubq76", "matched_3r_200s_5n", "msa", 11.5, profile="apple"),
        *base[1:3],
        _grad("boltz2", "ubq76_b12", "design_diffusion", 2.5),
        base[4],
    ]
    slow = [*fast[:3], _grad("boltz2", "ubq76_b12", "design_diffusion", 6.0), fast[4]]

    base_ds, fast_ds, slow_ds = (
        report.load_perf_payload(base), report.load_perf_payload(fast), report.load_perf_payload(slow)
    )
    standalone = report.render_report(fast_ds)
    assert "## Headline Comparison" in standalone.markdown
    assert "## Gradient Performance (Compiled `value_and_grad` Step)" in standalone.markdown

    rep_pass = report.render_report(fast_ds, base_ds, max_regression_pct=5.0)
    assert rep_pass.passed is True
    assert rep_pass.matched_count == 4
    assert rep_pass.gradient_geomean is not None
    assert rep_pass.gradient_geomean > 1.2

    rep_fail = report.render_report(slow_ds, base_ds, max_regression_pct=5.0)
    assert rep_fail.passed is False
    assert len(rep_fail.failures) == 1
    assert rep_fail.failures[0]["kind"] == "design"
    assert rep_fail.failures[0]["config"] == "design_diffusion"
    assert "[design]" in rep_fail.markdown

    base_p, slow_p = tmp_path / "grad_base.parquet", tmp_path / "grad_slow.parquet"
    _write_pq(base_p, [r for r in base if r["kind"] == "design"])
    _write_pq(slow_p, [r for r in slow if r["kind"] == "design"])
    assert report.main(["--candidate", str(slow_p), "--baseline", str(base_p), "--max-regression-pct", "5.0"]) == 1
    assert len(report.load_perf_file(base_p, profile="apple").records) == 4
