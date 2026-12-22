"""Polars Parquet storage, deduplicated upserts, R2 publishing, and runtime metadata."""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import json
import math
import os
import subprocess
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from mufold_bench import _r2
from mufold_bench._r2 import R2Config, r2_get_bytes_optional, r2_put_bytes

BENCH_URL_ENV, INDEX_KEY = "MUFOLD_BENCHMARKS_URL", "index.json"


def package_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for pkg in ("mufold", "highpairformer"):
        try:
            out[f"{pkg}_version"] = version(pkg)
        except PackageNotFoundError:
            out[f"{pkg}_version"] = "unknown"
    return out


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def collect_runtime_info() -> dict[str, str]:
    import jax
    from highpairformer import jax as hpf_jax

    devs = jax.local_devices()
    device = devs[0].device_kind if devs else "unknown"
    hpf = str(hpf_jax.active_backend() or "none")
    if hpf == "mlx":
        mx: Any = None
        with contextlib.suppress(ImportError):
            mx = importlib.import_module("mlx.core")
        if mx is not None:
            info: dict[str, Any] = {}
            for owner in (mx, getattr(mx, "metal", None)):
                if callable(fn := getattr(owner, "device_info", None)):
                    with contextlib.suppress(Exception):
                        if isinstance(res := fn(), dict) and res:
                            info = res
                            break
            mem = info.get("memory_size")
            parts = [f"{round(mem / (1024**3))} GiB"] if isinstance(mem, (int, float)) and mem > 0 else []
            with contextlib.suppress(Exception):
                if gen := getattr(hpf_jax.gpu_capabilities(), "generation", None):
                    parts.append(f"gen{gen}")
            name = str(info.get("device_name") or "Apple Silicon")
            device = f"{name} ({', '.join(parts)})" if parts else name
    elif hpf == "cuda_rt" and hasattr(hpf_jax, "gpu_capabilities"):
        with contextlib.suppress(Exception):
            if (caps := hpf_jax.gpu_capabilities()) is not None and getattr(caps, "sm_arch", None):
                device = f"CUDA sm_{caps.sm_arch} ({caps.sm_count} SMs, {round(caps.vram_bytes / (1024**3))} GiB)"
    return {
        **package_versions(),
        "git_sha": git_sha(),
        "jax_backend": str(jax.default_backend()),
        "hpf_backend": hpf,
        "device": str(device),
    }


def default_benchmarks_url(override: str | None = None) -> str:
    return (override if override is not None else os.environ.get(BENCH_URL_ENV, _r2.DEFAULT_BENCHMARKS_URL)).rstrip("/")


@dataclass(frozen=True, slots=True)
class TableSpec:
    name: str
    run_cols: tuple[str, ...]
    key_cols: tuple[str, ...]
    schema: Mapping[str, Any]

    @property
    def filename(self) -> str:
        return f"{self.name}.parquet"

    def run_key(self, row: Mapping[str, Any], *extra: str) -> tuple[Any, ...]:
        return tuple(row[c] for c in (*self.run_cols, *extra))


_DTYPES: dict[str, Any] = {"i": pl.Int64, "f": pl.Float64, "s": pl.String, "b": pl.Boolean, "lf": pl.List(pl.Float64)}
_COERCERS: dict[Any, Any] = {pl.Int64: int, pl.Boolean: bool, pl.String: str}


def _schema(spec: str, meta: Mapping[str, Any] = {}) -> dict[str, Any]:
    return {n: _DTYPES[k or "s"] for item in spec.split() for n, _, k in (item.partition(":"),)} | dict(meta)


def _table(name: str, keys: str, cols: str, meta: Mapping[str, Any]) -> TableSpec:
    """``keys`` lists the columns naming a run, then after ``|`` those naming a row within it."""
    run, _, row = keys.partition("|")
    return TableSpec(name, tuple(run.split()), (*run.split(), *row.split()), _schema(cols, meta))


_JAX_META = _schema("mufold_version highpairformer_version git_sha jax_backend hpf_backend device timestamp")
_PERF_META = _schema("mufold_version highpairformer_version git_sha backend hpf_backend device timestamp")
_GK = "device hpf_backend model target_id binder_length seed"
_GC = "schema_version:i model target_id binder_length:i seed:i"

ACCURACY_TABLE = _table(
    "accuracy",
    "device hpf_backend model precision target_id seed | sample_idx",
    "model precision hpf_backend device target_id category tier num_tokens:i seed:i sample_idx:i rank:i "
    "lddt_ca:f tm_score:f ca_rmsd:f dockq:f i_lddt:f ligand_rmsd:f lddt_pli:f clash_count:i ptm:f iptm:f mean_plddt:f",
    {},
)
ENSEMBLE_TABLE = _table(
    "ensemble",
    "engine device hpf_backend model target precision sampler_precision kernel seed | sample_idx",
    "schema_version:i engine model target mode sampler precision sampler_precision kernel seed:i batch_size:i "
    "num_samples:i sampling_steps:i msa_depth:i closed_cutoff_a:f sample_idx:i plug_rmsd:f core_rmsd:f clash_count:i "
    "finite:b closed:b wall_s:f trunk_s:f sample_s:f",
    _JAX_META,
)
GRADIENTS_FD_TABLE = _table(
    "gradients_fd",
    f"{_GK} | path",
    f"{_GC} path status passed:b error value:f grad_norm:f grad_jit_cosine:f grad_jit_rel_l2:f max_dir_rel_err:f "
    "dir_cosine:f dir_rel_l2:f wall_s:f",
    _JAX_META,
)
GRADIENTS_PARITY_TABLE = _table(
    "gradients_parity",
    f"{_GK} | path comparison",
    f"{_GC} path comparison status passed:b error cosine:f norm_ratio:f rel_l2:f max_abs:f finite:b cand_norm:f "
    "ref_norm:f cand_wall_s:f ref_wall_s:f wall_s:f",
    _JAX_META,
)
GRADIENTS_DESCENT_TABLE = _table(
    "gradients_descent",
    f"{_GK} | mode",
    f"{_GC} mode status passed:b error all_finite:b simplex_valid:b n_steps:i stepsize:f loss_init:f loss_final:f "
    "loss_min:f loss_delta:f loss_curve:lf wall_s:f",
    _JAX_META,
)
PERF_INFERENCE_TABLE = _table(
    "perf_inference",
    "device hpf_backend profile model target config msa_mode precision kernel",
    "schema_version:i runner model target config msa_mode recycles:i steps:i samples:i precision kernel seed:i profile "
    "tokens:i atoms:i load_s:f feat_ms:f warmup_wall_s:f warm_wall_runs_s:lf warm_wall_min_s:f warm_wall_med_s:f "
    "lm_med_s:f trunk_med_s:f diff_med_s:f conf_med_s:f peak_mem_mb:f ptm:f iptm:f plddt:f finite:b",
    _PERF_META,
)
PERF_GRADIENTS_TABLE = _table(
    "perf_gradients",
    "device hpf_backend profile model target case msa_mode precision kernel",
    "schema_version:i runner model target case msa_mode precision kernel seed:i profile tokens:i compile_s:f "
    "warm_wall_runs_s:lf warm_wall_med_s:f warm_wall_min_s:f peak_mem_mb:f grad_norm:f finite:b status error",
    _PERF_META,
)
PERF_LARGE_N_TABLE = _table(
    "perf_large_n",
    "device hpf_backend model size steps precision kernel",
    "schema_version:i runner model size:i status error config recycles:i steps:i samples:i precision kernel seed:i "
    "tokens:i atoms:i load_s:f feat_ms:f wall_s:f lm_s:f trunk_s:f diff_s:f conf_s:f peak_mem_mb:f ptm:f plddt:f",
    _PERF_META,
)
TABLES: dict[str, TableSpec] = {
    t.name: t
    for t in (
        ACCURACY_TABLE,
        ENSEMBLE_TABLE,
        GRADIENTS_FD_TABLE,
        GRADIENTS_PARITY_TABLE,
        GRADIENTS_DESCENT_TABLE,
        PERF_INFERENCE_TABLE,
        PERF_GRADIENTS_TABLE,
        PERF_LARGE_N_TABLE,
    )
}
BASELINE_TABLE_SPECS: dict[str, TableSpec] = {"accuracy_upstream": ACCURACY_TABLE}


def resolve_table_spec(name: str) -> TableSpec:
    stem = Path(name).stem.lower()
    if (spec := TABLES.get(stem) or BASELINE_TABLE_SPECS.get(stem)) is not None:
        return spec
    raise ValueError(f"unknown benchmark table {name!r}; expected one of: {', '.join(sorted(TABLES))}")


def meta_defaults(rec: Mapping[str, Any], *, env: Mapping[str, Any] = {}) -> dict[str, Any]:
    vers = package_versions()
    defaults: dict[str, Any] = {
        "schema_version": 1,
        "mufold_version": vers["mufold_version"],
        "highpairformer_version": vers["highpairformer_version"],
        "git_sha": "unknown",
        "jax_backend": "",
        "backend": "",
        "hpf_backend": "",
        "device": "",
        "timestamp": datetime.now(UTC).isoformat(),
    }
    return {k: rec.get(k) or env.get(k) or d for k, d in defaults.items()}


def _coerce_cell(val: Any, dtype: Any) -> Any:
    if val is None:
        return None
    if dtype == pl.Float64:
        return None if math.isnan(f := float(val)) else f
    if (fn := _COERCERS.get(dtype)) is not None:
        return fn(val)
    if dtype == pl.List(pl.Float64):
        return [float(x) for x in val] if isinstance(val, (list, tuple)) else None
    return val


def rows_to_df(rows: Sequence[Mapping[str, Any]], table: TableSpec) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(schema=table.schema)
    norm = [{c: _coerce_cell(r.get(c), dt) for c, dt in table.schema.items()} for r in rows]
    return pl.DataFrame(norm, schema=table.schema, strict=False)


def normalize_df(df: pl.DataFrame, table: TableSpec) -> pl.DataFrame:
    if df.is_empty() and not df.columns:
        return pl.DataFrame(schema=table.schema)
    cols = set(df.columns)
    return df.select(
        pl.col(c).cast(dt, strict=False).alias(c) if c in cols else pl.lit(None, dtype=dt).alias(c)
        for c, dt in table.schema.items()
    )


def merge_dfs(existing: pl.DataFrame | None, incoming: pl.DataFrame, table: TableSpec) -> pl.DataFrame:
    """Incoming rows replace every existing row of the same run, not only rows with the same key."""
    frames = [
        normalize_df(f, table).with_columns(incoming=pl.lit(new))
        for f, new in ((existing, False), (incoming, True))
        if f is not None and not f.is_empty()
    ]
    if not frames:
        return pl.DataFrame(schema=table.schema)
    kept = pl.concat(frames).filter(pl.col("incoming") | ~pl.col("incoming").any().over(table.run_cols))
    return kept.drop("incoming").unique(subset=table.key_cols, keep="last", maintain_order=True)


def write_parquet_atomic(df: pl.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp_dir:
        tmp = Path(tmp_dir) / path.name
        df.write_parquet(tmp, compression="zstd")
        tmp.replace(path)
    return path


def upsert_parquet(path: Path, incoming: pl.DataFrame | Sequence[Mapping[str, Any]], table: TableSpec) -> pl.DataFrame:
    inc_df = incoming if isinstance(incoming, pl.DataFrame) else rows_to_df(incoming, table)
    merged = merge_dfs(pl.read_parquet(path) if path.is_file() else None, inc_df, table)
    write_parquet_atomic(merged, path)
    return merged


def finished_runs(path: Path, table: TableSpec, *extra: str) -> Counter[tuple[Any, ...]]:
    """Rows per finished run, keyed by ``table.run_key(row, *extra)``; a run with an errored row is not finished."""
    if not path.is_file():
        return Counter()
    df, cols = read_table(path, table=table), [*table.run_cols, *extra]
    if "status" in df.columns:
        df = df.filter(~(pl.col("status") == "error").any().over(cols))
    return Counter(df.select(cols).iter_rows())


def resolve_source(ref: str | Path) -> tuple[str, str]:
    raw = str(ref)
    if raw.startswith(("http://", "https://")):
        return ("url", raw)
    if raw.startswith("r2:"):
        rel = raw.removeprefix("r2:").lstrip("/")
        return ("r2", rel if rel.endswith((".parquet", ".json")) else f"{rel}.parquet")
    return ("local", str(Path(raw).expanduser()))


def read_table(
    source: str | Path,
    *,
    table: TableSpec | None = None,
    base_url: str | None = None,
    r2_cfg: R2Config | None = None,
    client: httpx.Client | None = None,
) -> pl.DataFrame:
    kind, target = resolve_source(source)
    if kind == "local":
        df = pl.read_parquet(Path(target))
    else:
        url = target if kind == "url" else f"{default_benchmarks_url(base_url)}/{target}"
        cfg = r2_cfg or (_r2.try_load_r2_config(prefix=_r2.DEFAULT_BENCHMARKS_PREFIX) if kind == "r2" else None)
        with _r2._http_client(client, follow_redirects=True) as http:
            try:
                resp = http.get(url)
                resp.raise_for_status()
                data = resp.content
            except httpx.HTTPError:
                if kind == "r2" and cfg is not None:
                    data = _r2.r2_get_bytes(cfg, target, client=http)
                else:
                    raise
        df = pl.read_parquet(io.BytesIO(data))
    return normalize_df(df, table) if table is not None else df


def read_index(
    *, base_url: str | None = None, r2_cfg: R2Config | None = None, client: httpx.Client | None = None
) -> dict[str, Any]:
    empty: dict[str, Any] = {"schema_version": 1, "latest": None, "releases": {}, "baselines": {}}
    if r2_cfg is not None:
        raw = r2_get_bytes_optional(r2_cfg, INDEX_KEY, client=client)
        return json.loads(raw.decode("utf-8")) if raw is not None else empty
    with _r2._http_client(client, timeout=60.0, follow_redirects=True) as http:
        try:
            if (resp := http.get(f"{default_benchmarks_url(base_url)}/{INDEX_KEY}")).status_code == 200:
                return resp.json()
        except httpx.HTTPError:
            pass
        if (cfg := _r2.try_load_r2_config(prefix=_r2.DEFAULT_BENCHMARKS_PREFIX)) is not None and (
            raw := r2_get_bytes_optional(cfg, INDEX_KEY, client=http)
        ) is not None:
            return json.loads(raw.decode("utf-8"))
        return empty


def publish_table(
    table: TableSpec,
    df: pl.DataFrame,
    *,
    release: str | None = None,
    baseline_name: str | None = None,
    merge: bool = True,
    set_latest: bool = True,
    update_index: bool = True,
    env_file: Path | None = None,
    bucket: str = _r2.DEFAULT_BUCKET,
    prefix: str = _r2.DEFAULT_BENCHMARKS_PREFIX,
    base_url: str | None = None,
    r2_cfg: R2Config | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    if (release is None) == (baseline_name is None):
        raise ValueError("specify exactly one of release or baseline_name")
    cfg = r2_cfg or _r2.load_r2_config(env_file=env_file, bucket=bucket, prefix=prefix)
    pub_url = default_benchmarks_url(base_url)
    rel_key = f"releases/{release}/{table.filename}" if release is not None else f"baselines/{baseline_name}.parquet"

    with _r2._http_client(client, follow_redirects=True) as http:
        prev = r2_get_bytes_optional(cfg, rel_key, client=http) if merge else None
        merged = merge_dfs(pl.read_parquet(io.BytesIO(prev)) if prev else None, df, table)
        buf = io.BytesIO()
        merged.write_parquet(buf, compression="zstd")
        payload = buf.getvalue()
        r2_put_bytes(cfg, rel_key, payload, content_type="application/vnd.apache.parquet", client=http)

        meta: dict[str, Any] = {
            "key": rel_key,
            "url": f"{pub_url}/{rel_key}",
            "rows": int(merged.height),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
            "updated_at": datetime.now(UTC).isoformat(),
        }
        for col in ("model", "device", "profile", "precision"):
            if col in merged.columns and (
                vals := sorted({str(v) for v in merged[col].drop_nulls().unique().to_list() if str(v)})
            ):
                meta[f"{col}s"] = vals

        if update_index:
            index = read_index(base_url=pub_url, r2_cfg=cfg, client=http)
            index = {"schema_version": 1, "releases": {}, "baselines": {}, **index, "updated_at": meta["updated_at"]}
            if release is not None:
                entry = index["releases"].setdefault(release, {"tables": {}})
                entry.setdefault("tables", {})[table.name] = meta
                entry["updated_at"] = meta["updated_at"]
                if set_latest:
                    index["latest"] = release
            else:
                assert baseline_name is not None
                index["baselines"][baseline_name] = meta
            body = (json.dumps(index, indent=2, sort_keys=True) + "\n").encode("utf-8")
            r2_put_bytes(cfg, INDEX_KEY, body, content_type="application/json", client=http)
        return meta
