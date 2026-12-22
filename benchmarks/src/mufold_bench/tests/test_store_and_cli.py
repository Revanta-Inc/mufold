"""Unit tests for the Polars Parquet store, multi-hardware R2 merge/publish, and record round trips."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mufold_bench._r2 import R2Config
from mufold_bench._store import (
    ACCURACY_TABLE,
    PERF_INFERENCE_TABLE,
    publish_table,
    read_index,
    read_table,
    rows_to_df,
    upsert_parquet,
)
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


def test_upsert_parquet_replaces_runs_and_merges_hardware(tmp_path: Path):
    pq = tmp_path / "perf_inference.parquet"
    rtx = _perf_row("RTX 6000", "cuda_rt", "gpu", 0.68)
    mlx = _perf_row("Apple M1 Max", "mlx", "apple", 12.06)

    upsert_parquet(pq, [rtx], PERF_INFERENCE_TABLE)
    upsert_parquet(pq, [mlx, {**rtx, "warm_wall_med_s": 0.62}], PERF_INFERENCE_TABLE)

    df = read_table(pq, table=PERF_INFERENCE_TABLE)
    assert df.height == 2
    assert {r["device"]: r["warm_wall_med_s"] for r in df.to_dicts()} == {"RTX 6000": 0.62, "Apple M1 Max": 12.06}

    acc, run = tmp_path / "accuracy.parquet", dict.fromkeys(ACCURACY_TABLE.run_cols, "x") | {"seed": 1}
    for n_samples in (3, 2):
        upsert_parquet(acc, [{**run, "sample_idx": i} for i in range(n_samples)], ACCURACY_TABLE)
    assert read_table(acc, table=ACCURACY_TABLE)["sample_idx"].to_list() == [0, 1]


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


def test_accuracy_rows_keep_top1_and_best_sample():
    samples = [
        {"lddt_ca": 0.97, "tm_score": tm, "ca_rmsd": 0.5, "clash_count": 0, "ptm": 0.91} for tm in (0.95, 0.96, 0.97)
    ]
    run = {"target_id": "1ubq", "category": "monomer", "tier": "anchor", "model": "boltz2", "precision": "bf16"}
    rows = accuracy_record_to_rows({**run, "seed": 42, "samples": samples, "ranking": [1, 0, 2]})
    [rec] = df_to_accuracy_records(rows_to_df(rows, ACCURACY_TABLE))
    assert (rec["top1"]["tm_score"], rec["best5"]["tm_score"]) == (0.96, 0.97)
