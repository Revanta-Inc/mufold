"""Pure-CPU unit and integration tests for ``mufold_bench.perf``."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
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


_CFG = "matched_3r_200s_5n"
_INFERENCE = [_inf("boltz2", "ubq76", _CFG, "msa", 0.50), _inf("boltz2", "hb746", _CFG, "msa", 6.00)]
_DESIGN = [
    _grad("boltz2", "ubq76_b12", "design_trunk", 3.5),
    _grad("boltz2", "ubq76_b12", "design_diffusion", 5.0),
    _grad("bioemu2", "ubq76_b12", "design_confidence", None, status="skipped"),
]


@pytest.mark.parametrize(
    ("base", "changes", "rc", "text"),
    [
        (_INFERENCE, {"warm_wall_med_s": 6.18}, 0, "**PASS**"),
        (_INFERENCE, {"warm_wall_med_s": 6.72}, 1, "+12.0%"),
        (_INFERENCE, None, 1, "missing inference/boltz2/hb746"),
        (_INFERENCE, {"finite": False}, 1, "missing inference/boltz2/hb746"),
        (_DESIGN, {"warm_wall_med_s": 2.5}, 0, "**PASS**"),
        (_DESIGN, {"warm_wall_med_s": 6.0}, 1, "[design] `boltz2` / `ubq76_b12` / `design_diffusion`"),
        (_DESIGN, {"warm_wall_med_s": None, "status": "error"}, 1, "missing design/boltz2/ubq76_b12/design_diffusion"),
    ],
)
def test_regression_gate(tmp_path: Path, capsys, base: list[dict[str, Any]], changes, rc: int, text: str):
    cand = [base[0], *([] if changes is None else [{**base[1], **changes}]), *base[2:]]
    base_p, cand_p = _write_pq(tmp_path / "base.parquet", base), _write_pq(tmp_path / "cand.parquet", cand)
    argv = ["--candidate", str(cand_p), "--baseline", str(base_p), "--max-regression-pct", "5.0"]
    assert report.main(argv) == rc
    assert text in capsys.readouterr().out


def test_report_selects_one_run_and_summarizes_gradients(tmp_path: Path):
    pq = _write_pq(tmp_path / "perf.parquet", [*_INFERENCE, *({**r, "precision": "fp32"} for r in _INFERENCE)])
    with pytest.raises(ValueError, match=r"precision \(bf16, fp32\)"):
        report.load_perf_file(pq)
    assert len(report.load_perf_file(pq, precision="fp32").records) == 2

    base, fast = [*_INFERENCE, *_DESIGN], [*_INFERENCE, _DESIGN[0], {**_DESIGN[1], "warm_wall_med_s": 2.5}, _DESIGN[2]]
    rep = report.render_report(report.load_perf_payload(fast), report.load_perf_payload(base))
    assert rep.matched_count == 4
    assert rep.gradient_geomean == pytest.approx(2**0.5)
    assert "## Headline Comparison" in rep.markdown
    assert "## Gradient Performance (Compiled `value_and_grad` Step)" in rep.markdown


def test_targets_job_building_and_msa_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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


def test_extract_metrics():
    sample = SimpleNamespace(ptm=0.91234, iptm=float("nan"), plddt_atom=np.array([0.91, 0.95]), plddt_token=None)
    pred = SimpleNamespace(best=0, samples=lambda: [sample])
    assert run.extract_metrics(pred) == (pytest.approx(0.9123), None, pytest.approx(93.0))


@pytest.mark.parametrize(
    ("suite", "stored", "loads"),
    [
        (suite, stored, bool(stored))
        for suite in ("inference", "gradients")
        for stored in ({}, {"precision": "fp32"}, {"kernel": "xla"}, {"seed": 7})
    ]
    + [("gradients", {"status": "error"}, True)],
)
def test_resume_skips_only_finished_cases_of_the_same_run(tmp_path: Path, monkeypatch, suite: str, stored, loads: bool):
    def load(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("model loaded")

    env = {k: v for k, v in _ENV.items() if k != "timestamp"} | {"profile": "gpu"}
    monkeypatch.setattr(_accel, "runtime_info", lambda **_kw: env)
    monkeypatch.setattr(run, "start_load", load)
    monkeypatch.setattr(gradients._adapters, "open_design_model", load)
    arm = {"precision": "bf16", "kernel": "highpairformer", "seed": 42} | stored
    configs = [c.name for c in targets.MODEL_SPECS["boltz2"].configs]
    _write_pq(tmp_path / PERF_INFERENCE_TABLE.filename, [_inf("boltz2", "ubq76", c, "msa", 0.5) | arm for c in configs])
    design = _grad("boltz2", "ubq76_b12", "design_trunk", 3.5) | {"profile": "gpu"} | arm
    _write_pq(tmp_path / PERF_GRADIENTS_TABLE.filename, [design])

    kw: dict[str, Any] = {
        "suite": suite, "profile": "gpu", "models": "boltz2", "target_names": "ubq76", "gradient_models": "boltz2",
        "gradient_cases": "design_trunk", "design_targets": "ubq76_b12", "out_dir": tmp_path, "resume": True,
    }
    if loads:
        with pytest.raises(RuntimeError, match="model loaded"):
            run.run_benchmark(**kw)
    else:
        assert run.run_benchmark(**kw) == []


def test_profiles_and_design_job_building(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("mufold_bench.perf._accel.active_hpf_backend", lambda: "mlx")
    assert _accel.resolve_profile("auto") == "apple"
    monkeypatch.setattr("mufold_bench.perf._accel.active_hpf_backend", lambda: "cuda_rt")
    monkeypatch.setattr("mufold_bench.perf._accel.sys.platform", "linux")
    monkeypatch.setattr("mufold_bench.perf._accel.platform.machine", lambda: "x86_64")
    assert _accel.resolve_profile("auto") == "gpu"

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
