"""Unit tests for the Polars Parquet store, multi-hardware R2 merge/publish, and ``mufold bench`` CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mufold.cli.app import main as cli_main
from mufold_bench._r2 import R2Config
from mufold_bench._store import (
    ACCURACY_TABLE,
    ENSEMBLE_TABLE,
    PERF_INFERENCE_TABLE,
    publish_table,
    read_index,
    read_table,
    rows_to_df,
    upsert_parquet,
)
from mufold_bench.accuracy.ensemble import df_to_ensemble_records, ensemble_record_to_rows
from mufold_bench.accuracy.report import df_to_accuracy_records
from mufold_bench.accuracy.score import accuracy_record_to_rows


def _perf_row(device: str, hpf_backend: str, profile: str, warm_wall_med_s: float) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "runner": "mufold",
        "model": "boltz2",
        "target": "ubq76",
        "config": "matched_3r_200s_5n",
        "msa_mode": "msa",
        "precision": "bf16",
        "kernel": "highpairformer",
        "profile": profile,
        "device": device,
        "hpf_backend": hpf_backend,
        "warm_wall_med_s": warm_wall_med_s,
        "warm_wall_runs_s": [warm_wall_med_s],
    }


def test_upsert_parquet_deduplicates_and_merges_hardware(tmp_path: Path):
    pq = tmp_path / "perf_inference.parquet"
    rtx = _perf_row("RTX 6000", "cuda_rt", "gpu", 0.68)
    mlx = _perf_row("Apple M1 Max", "mlx", "apple", 12.06)

    upsert_parquet(pq, [rtx], PERF_INFERENCE_TABLE)
    upsert_parquet(pq, [mlx, {**rtx, "warm_wall_med_s": 0.62}], PERF_INFERENCE_TABLE)

    df = read_table(pq, table=PERF_INFERENCE_TABLE)
    assert df.height == 2
    assert {r["device"]: r["warm_wall_med_s"] for r in df.to_dicts()} == {"RTX 6000": 0.62, "Apple M1 Max": 12.06}


def test_publish_table_merges_remote_hardware_and_updates_index(monkeypatch):
    store: dict[str, bytes] = {}
    cfg = R2Config(endpoint="https://r2.invalid", access_key_id="k", secret_access_key="s", prefix="v1/benchmarks")

    monkeypatch.setattr("mufold_bench._store.r2_get_bytes_optional", lambda _c, key, *, client=None: store.get(key))
    monkeypatch.setattr(
        "mufold_bench._store.r2_put_bytes",
        lambda _c, key, data, *, content_type=None, client=None: store.__setitem__(key, data),
    )

    rtx_df = rows_to_df([_perf_row("RTX 6000", "cuda_rt", "gpu", 0.68)], PERF_INFERENCE_TABLE)
    mlx_df = rows_to_df([_perf_row("Apple M1 Max", "mlx", "apple", 12.06)], PERF_INFERENCE_TABLE)

    assert publish_table(PERF_INFERENCE_TABLE, rtx_df, release="v0.4.0", r2_cfg=cfg)["rows"] == 1
    meta2 = publish_table(PERF_INFERENCE_TABLE, mlx_df, release="v0.4.0", r2_cfg=cfg)
    assert meta2["rows"] == 2
    assert set(meta2["devices"]) == {"RTX 6000", "Apple M1 Max"}

    idx = read_index(r2_cfg=cfg)
    assert idx["latest"] == "v0.4.0"
    assert idx["releases"]["v0.4.0"]["tables"]["perf_inference"]["rows"] == 2


def test_parquet_roundtrip_and_bench_cli_report(tmp_path: Path, capsys):
    s0 = {"lddt_ca": 0.97, "tm_score": 0.96, "clash_count": 0, "finite_coords": True, "ptm": 0.91}
    s1 = {"lddt_ca": 0.98, "tm_score": 0.97, "clash_count": 0, "finite_coords": True, "ptm": 0.92}
    acc_rec = {
        "schema_version": 1,
        "status": "ok",
        "target_id": "1ubq",
        "pdb_id": "1UBQ",
        "category": "monomer",
        "tier": "anchor",
        "smoke": True,
        "num_tokens": 76,
        "model": "boltz2",
        "precision": "bf16",
        "kernel": "highpairformer",
        "scorer": "builtin",
        "seed": 42,
        "num_samples": 2,
        "wall_s": 1.2,
        "device": "RTX 6000",
        "hpf_backend": "cuda_rt",
        "top1": s0,
        "best5": s1,
        "samples": [s0, s1],
        "ranking": [0, 1],
    }
    ens_rec = {
        "schema_version": 1,
        "engine": "mufold",
        "model": "bioemu2",
        "target": "tesk2_wt",
        "precision": "fp32",
        "sampler_precision": "bf16",
        "kernel": "highpairformer",
        "seed": 20261210,
        "batch_size": 16,
        "num_samples": 3,
        "sampling_steps": 200,
        "closed_cutoff_a": 4.0,
        "plug_rmsd_all": [2.0, 2.5, 5.0],
        "core_rmsd_all": [1.1, 1.2, 1.3],
        "clashes_all": [0, 0, 1],
    }

    acc_pq, ens_pq = tmp_path / "accuracy.parquet", tmp_path / "ensemble.parquet"
    upsert_parquet(acc_pq, accuracy_record_to_rows(acc_rec, runner="mufold"), ACCURACY_TABLE)
    upsert_parquet(ens_pq, ensemble_record_to_rows(ens_rec), ENSEMBLE_TABLE)

    acc_df = read_table(acc_pq, table=ACCURACY_TABLE)
    rebuilt_acc = df_to_accuracy_records(acc_df)
    assert acc_df.height == 2
    assert len(rebuilt_acc) == 1
    assert rebuilt_acc[0]["top1"]["tm_score"] == 0.96
    assert rebuilt_acc[0]["best5"]["tm_score"] == 0.97

    ens_df = read_table(ens_pq, table=ENSEMBLE_TABLE)
    rebuilt_ens = df_to_ensemble_records(ens_df)
    assert ens_df.height == 3
    assert len(rebuilt_ens) == 1
    assert rebuilt_ens[0]["closed_pct"] == 66.67

    assert cli_main(["bench", "report", "accuracy", "--candidate", str(acc_pq), "--baseline", str(acc_pq)]) == 0
    assert "**PASS**" in capsys.readouterr().out
