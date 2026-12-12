"""Compare ``mufold`` inference and gradient perf results against ``colabfold-cuda`` or prior ``mufold`` baselines."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from benchmarks.perf.targets import (
    COLABFOLD_TO_CANONICAL,
    DEFAULT_BASELINE_PATH,
    MODEL_SPECS,
    canonical_model_name,
)

type SourceKind = Literal["colabfold-cuda", "mufold"]
type ColabfoldPrecision = Literal["default", "bf16"]
type RecordKind = Literal["inference", "design", "steering"]

_COLABFOLD_ONLY_MODELS = frozenset(k for k, v in COLABFOLD_TO_CANONICAL.items() if k != v)


@dataclass(frozen=True, slots=True)
class PerfRecord:
    """Normalized performance benchmark record from either ``mufold`` or ``colabfold-cuda``."""

    canonical_model: str
    raw_model: str
    target: str
    config: str
    msa_mode: str
    precision: str
    warm_wall_med_s: float | None
    kind: RecordKind = "inference"
    case: str | None = None
    tokens: int | None = None
    profile: str | None = None
    compile_s: float | None = None
    peak_mem_mb: float | None = None
    grad_norm: float | None = None
    finite: bool | None = None
    status: str = "ok"
    error: str | None = None
    warm_wall_min_s: float | None = None
    est_5n_shared_trunk_s: float | None = None
    feat_ms: float | None = None
    lm_med_s: float | None = None
    trunk_med_s: float | None = None
    diff_med_s: float | None = None
    conf_med_s: float | None = None
    ptm: float | None = None
    iptm: float | None = None
    plddt: float | None = None

    @property
    def is_gradient(self) -> bool:
        return self.kind in ("design", "steering")

    @property
    def match_key(self) -> tuple[str, str, str, str]:
        return (self.canonical_model, self.target, self.config, self.msa_mode)

    @property
    def full_match_key(self) -> tuple[str, str, str, str, str]:
        return (self.kind, self.canonical_model, self.target, self.case or self.config, self.msa_mode)


@dataclass(frozen=True, slots=True)
class PerfDataset:
    """Parsed perf JSON payload with source detection and environment metadata."""

    source_kind: SourceKind
    records: tuple[PerfRecord, ...]
    metadata: Mapping[str, Any]
    path: Path | None = None


@dataclass(frozen=True, slots=True)
class ComparisonRow:
    """One candidate row paired with an optional baseline measurement."""

    candidate: PerfRecord
    baseline: PerfRecord | None
    baseline_med_s: float | None
    baseline_estimated_5n: bool
    speedup: float | None
    regression_pct: float | None


@dataclass(frozen=True, slots=True)
class RegressionFailure:
    """One matched row that slowed down beyond ``max_regression_pct``."""

    model: str
    target: str
    config: str
    msa_mode: str
    candidate_s: float
    baseline_s: float
    regression_pct: float
    baseline_estimated_5n: bool = False
    kind: RecordKind = "inference"


@dataclass(frozen=True, slots=True)
class PerfReport:
    """Rendered Markdown comparison report and optional regression gate verdict."""

    markdown: str
    rows: tuple[ComparisonRow, ...]
    gradient_rows: tuple[ComparisonRow, ...]
    geomean_by_model: Mapping[str, float]
    overall_geomean: float | None
    gradient_geomean: float | None
    baseline_kind: SourceKind | None
    failures: tuple[RegressionFailure, ...]
    max_regression_pct: float | None

    @property
    def matched_count(self) -> int:
        return sum(1 for row in (*self.rows, *self.gradient_rows) if row.baseline_med_s is not None)

    @property
    def passed(self) -> bool:
        if self.max_regression_pct is None:
            return True
        return self.matched_count > 0 and len(self.failures) == 0


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    f = float(value)
    return None if math.isnan(f) else f


def _opt_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def detect_source_kind(payload: Any) -> SourceKind:
    """Detect whether a parsed JSON payload comes from ``colabfold-cuda`` or ``mufold``."""
    if isinstance(payload, Mapping):
        runner = str(payload.get("runner", "")).strip().lower()
        if runner == "mufold":
            return "mufold"
        if runner in {"colabfold", "colabfold-cuda"}:
            return "colabfold-cuda"
        raw_records = payload.get("records", ())
    elif isinstance(payload, list):
        raw_records = payload
    else:
        raise ValueError(f"unsupported perf JSON top-level type: {type(payload).__name__}")

    has_mufold_marker = False
    has_colabfold_marker = False
    for rec in raw_records:
        if not isinstance(rec, Mapping):
            continue
        runner = str(rec.get("runner", "")).strip().lower()
        if runner == "mufold" or "kernel" in rec or "hpf_backend" in rec or "kind" in rec:
            has_mufold_marker = True
        raw_model = str(rec.get("model", "")).strip().lower()
        precision = str(rec.get("precision", "")).strip().lower()
        if (
            raw_model in _COLABFOLD_ONLY_MODELS
            or "server_load_s" in rec
            or "warm_total_med_s" in rec
            or "est_5n_shared_trunk_s" in rec
            or "no-fp8" in precision
            or "int8-" in precision
        ):
            has_colabfold_marker = True

    if has_colabfold_marker and not has_mufold_marker:
        return "colabfold-cuda"
    return "mufold"


def _parse_kind(raw: Mapping[str, Any]) -> RecordKind:
    val = str(raw.get("kind", "inference")).strip().lower()
    if val in ("design", "steering"):
        return val  # type: ignore[return-value]
    return "inference"


def _parse_record(raw: Mapping[str, Any], source_kind: SourceKind) -> PerfRecord:
    kind = _parse_kind(raw)
    raw_model = str(raw["model"]).strip()
    canonical = canonical_model_name(raw_model)
    target = str(raw["target"]).strip().lower()
    case_raw = raw.get("case")
    case = str(case_raw).strip() if case_raw is not None and str(case_raw).strip() else None
    config = str(raw.get("config") or case or "").strip()

    raw_msa = raw.get("msa_mode")
    if raw_msa is None or str(raw_msa).strip() == "":
        spec = MODEL_SPECS.get(canonical)
        if source_kind == "colabfold-cuda":
            msa_mode = "msa"
        else:
            msa_mode = spec.default_msa_mode if spec is not None else "msa"
    else:
        msa_mode = str(raw_msa).strip().lower()

    status = str(raw.get("status", "ok")).strip().lower()
    wall_med = _opt_float(raw.get("warm_wall_med_s"))
    if wall_med is None:
        wall_med = _opt_float(raw.get("warm_total_med_s"))
    if wall_med is None and kind == "inference":
        raise ValueError(f"record ({raw_model}, {target}, {config}) missing warm_wall_med_s")

    diff_med = _opt_float(raw.get("diff_med_s"))
    if diff_med is None:
        diff_med = _opt_float(raw.get("sampler_med_s"))

    finite_raw = raw.get("finite")
    finite = bool(finite_raw) if isinstance(finite_raw, bool) else None
    error_raw = raw.get("error")
    error = str(error_raw) if error_raw is not None else None
    profile_raw = raw.get("profile")
    profile = str(profile_raw) if profile_raw is not None else None

    return PerfRecord(
        canonical_model=canonical,
        raw_model=raw_model,
        target=target,
        config=config,
        msa_mode=msa_mode,
        precision=str(raw.get("precision", "")).strip(),
        warm_wall_med_s=wall_med,
        kind=kind,
        case=case,
        tokens=_opt_int(raw.get("tokens")),
        profile=profile,
        compile_s=_opt_float(raw.get("compile_s")),
        peak_mem_mb=_opt_float(raw.get("peak_mem_mb")),
        grad_norm=_opt_float(raw.get("grad_norm")),
        finite=finite,
        status=status,
        error=error,
        warm_wall_min_s=_opt_float(raw.get("warm_wall_min_s")),
        est_5n_shared_trunk_s=_opt_float(raw.get("est_5n_shared_trunk_s")),
        feat_ms=_opt_float(raw.get("feat_ms")),
        lm_med_s=_opt_float(raw.get("lm_med_s")),
        trunk_med_s=_opt_float(raw.get("trunk_med_s")),
        diff_med_s=diff_med,
        conf_med_s=_opt_float(raw.get("conf_med_s")),
        ptm=_opt_float(raw.get("ptm")),
        iptm=_opt_float(raw.get("iptm")),
        plddt=_opt_float(raw.get("plddt")),
    )


def load_perf_payload(payload: Any, *, path: Path | None = None) -> PerfDataset:
    """Parse an in-memory JSON payload (dict with ``records`` or bare list of records)."""
    source_kind = detect_source_kind(payload)
    if isinstance(payload, Mapping):
        raw_records = payload.get("records", ())
        metadata: dict[str, Any] = {k: v for k, v in payload.items() if k != "records"}
    elif isinstance(payload, list):
        raw_records = payload
        metadata = {}
        if raw_records and isinstance(raw_records[-1], Mapping):
            last = raw_records[-1]
            for key in ("device", "backend", "hpf_backend", "profile", "precision", "kernel", "git_sha", "timestamp"):
                if key in last:
                    metadata[key] = last[key]
    else:
        raise ValueError(f"unsupported perf JSON top-level type: {type(payload).__name__}")

    records = tuple(_parse_record(rec, source_kind) for rec in raw_records if isinstance(rec, Mapping))
    return PerfDataset(source_kind=source_kind, records=records, metadata=metadata, path=path)


def load_perf_file(path: Path | str) -> PerfDataset:
    """Load and normalize a ``mufold`` or ``colabfold-cuda`` perf JSON file."""
    file_path = Path(path)
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    return load_perf_payload(payload, path=file_path)


def _matches_colabfold_precision(record: PerfRecord, arm: ColabfoldPrecision) -> bool:
    prec = record.precision.lower()
    if arm == "default":
        return "(default)" in prec
    if arm == "bf16":
        return prec.startswith("bf16")
    raise ValueError(f"unknown colabfold precision arm {arm!r}; expected 'default' or 'bf16'")


def _filter_baseline_records(
    dataset: PerfDataset,
    *,
    colabfold_precision: ColabfoldPrecision,
) -> tuple[PerfRecord, ...]:
    if dataset.source_kind != "colabfold-cuda":
        return dataset.records
    return tuple(rec for rec in dataset.records if _matches_colabfold_precision(rec, colabfold_precision))


def _dedupe_latest(records: Sequence[PerfRecord]) -> tuple[PerfRecord, ...]:
    latest: dict[tuple[str, str, str, str, str], PerfRecord] = {}
    for rec in records:
        latest[rec.full_match_key] = rec
    return tuple(latest.values())


def _lookup_inference_baseline(
    cand: PerfRecord,
    by_key: Mapping[tuple[str, str, str, str], PerfRecord],
    *,
    baseline_kind: SourceKind,
) -> tuple[PerfRecord | None, float | None, bool]:
    """Match a candidate inference record to a baseline record, supporting ``est_5n_shared_trunk_s``."""
    spec = MODEL_SPECS.get(cand.canonical_model)
    msa_candidates: tuple[str, ...]
    if spec is not None and not spec.supports_msa:
        alt = "msa" if cand.msa_mode == "seq" else "seq"
        msa_candidates = (cand.msa_mode, alt)
    else:
        msa_candidates = (cand.msa_mode,)

    for msa_mode in msa_candidates:
        exact = by_key.get((cand.canonical_model, cand.target, cand.config, msa_mode))
        if exact is not None:
            return exact, exact.warm_wall_med_s, False

    if (
        baseline_kind == "colabfold-cuda"
        and cand.config.endswith("_5n")
        and cand.canonical_model in {"esmfold2", "esmfold2:fast"}
    ):
        cfg_1n = f"{cand.config[:-3]}_1n"
        for msa_mode in msa_candidates:
            rec_1n = by_key.get((cand.canonical_model, cand.target, cfg_1n, msa_mode))
            if rec_1n is not None and rec_1n.est_5n_shared_trunk_s is not None:
                return rec_1n, rec_1n.est_5n_shared_trunk_s, True

    return None, None, False


def _geomean(values: Sequence[float]) -> float | None:
    positive = [v for v in values if v > 0.0]
    if not positive:
        return None
    return math.exp(sum(math.log(v) for v in positive) / len(positive))


def compare_runs(
    candidate: PerfDataset,
    baseline: PerfDataset | None = None,
    *,
    colabfold_precision: ColabfoldPrecision = "default",
    max_regression_pct: float | None = None,
) -> tuple[
    tuple[ComparisonRow, ...],
    tuple[ComparisonRow, ...],
    dict[str, float],
    float | None,
    float | None,
    tuple[RegressionFailure, ...],
]:
    """Pair candidate inference & gradient records against baseline and compute speedups and regressions."""
    cand_records = _dedupe_latest(candidate.records)
    inf_base_by_key: dict[tuple[str, str, str, str], PerfRecord] = {}
    grad_base_by_key: dict[tuple[str, str, str, str, str], PerfRecord] = {}
    if baseline is not None:
        for rec in _filter_baseline_records(baseline, colabfold_precision=colabfold_precision):
            if rec.is_gradient:
                grad_base_by_key[rec.full_match_key] = rec
            else:
                inf_base_by_key[rec.match_key] = rec

    inf_rows: list[ComparisonRow] = []
    grad_rows: list[ComparisonRow] = []
    speedups_by_model: dict[str, list[float]] = {}
    all_inf_speedups: list[float] = []
    all_grad_speedups: list[float] = []
    failures: list[RegressionFailure] = []

    for cand in cand_records:
        if not cand.is_gradient:
            if baseline is None or cand.warm_wall_med_s is None:
                inf_rows.append(ComparisonRow(cand, None, None, False, None, None))
                continue
            base_rec, base_s, est_5n = _lookup_inference_baseline(
                cand, inf_base_by_key, baseline_kind=baseline.source_kind
            )
            if base_s is None or base_s <= 0.0 or cand.warm_wall_med_s <= 0.0:
                inf_rows.append(ComparisonRow(cand, base_rec, base_s, est_5n, None, None))
                continue
            speedup = base_s / cand.warm_wall_med_s
            regression_pct = ((cand.warm_wall_med_s - base_s) / base_s) * 100.0
            inf_rows.append(ComparisonRow(cand, base_rec, base_s, est_5n, speedup, regression_pct))
            speedups_by_model.setdefault(cand.canonical_model, []).append(speedup)
            all_inf_speedups.append(speedup)
            if max_regression_pct is not None and regression_pct > max_regression_pct:
                failures.append(
                    RegressionFailure(
                        model=cand.canonical_model,
                        target=cand.target,
                        config=cand.config,
                        msa_mode=cand.msa_mode,
                        candidate_s=cand.warm_wall_med_s,
                        baseline_s=base_s,
                        regression_pct=regression_pct,
                        baseline_estimated_5n=est_5n,
                        kind="inference",
                    )
                )
        else:
            base_rec = grad_base_by_key.get(cand.full_match_key) if baseline is not None else None
            base_s = base_rec.warm_wall_med_s if base_rec is not None else None
            if (
                base_s is None
                or base_s <= 0.0
                or cand.warm_wall_med_s is None
                or cand.warm_wall_med_s <= 0.0
                or cand.status != "ok"
            ):
                grad_rows.append(ComparisonRow(cand, base_rec, base_s, False, None, None))
                continue
            speedup = base_s / cand.warm_wall_med_s
            regression_pct = ((cand.warm_wall_med_s - base_s) / base_s) * 100.0
            grad_rows.append(ComparisonRow(cand, base_rec, base_s, False, speedup, regression_pct))
            all_grad_speedups.append(speedup)
            if max_regression_pct is not None and regression_pct > max_regression_pct:
                failures.append(
                    RegressionFailure(
                        model=cand.canonical_model,
                        target=cand.target,
                        config=cand.case or cand.config,
                        msa_mode=cand.msa_mode,
                        candidate_s=cand.warm_wall_med_s,
                        baseline_s=base_s,
                        regression_pct=regression_pct,
                        baseline_estimated_5n=False,
                        kind=cand.kind,
                    )
                )

    geomean_by_model = {model: gm for model, vals in speedups_by_model.items() if (gm := _geomean(vals)) is not None}
    return (
        tuple(inf_rows),
        tuple(grad_rows),
        geomean_by_model,
        _geomean(all_inf_speedups),
        _geomean(all_grad_speedups),
        tuple(failures),
    )


def _fmt_s(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _fmt_stages(rec: PerfRecord) -> str:
    return " / ".join(
        (
            _fmt_s(rec.lm_med_s),
            _fmt_s(rec.trunk_med_s),
            _fmt_s(rec.diff_med_s),
            _fmt_s(rec.conf_med_s),
        )
    )


def _fmt_baseline_cell(row: ComparisonRow) -> str:
    if row.baseline_med_s is None:
        return "-"
    suffix = " (est 5n)" if row.baseline_estimated_5n else ""
    return f"{row.baseline_med_s:.3f}{suffix}"


def _fmt_config_cell(rec: PerfRecord) -> str:
    return f"`{rec.config}` ({rec.msa_mode})"


def _render_gradient_section(
    grad_rows: Sequence[ComparisonRow],
    *,
    has_grad_baseline: bool,
    gradient_geomean: float | None,
) -> list[str]:
    lines: list[str] = ["", "## Design & Steering Gradient Performance", ""]
    if has_grad_baseline:
        lines.extend(
            [
                "| Model | Target | Tokens | Case | Compile (s) | Warm Step med (s) | "
                "Peak Mem (MiB) | Baseline med (s) | Speedup | Status |",
                "|---|---|---:|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in grad_rows:
            c = row.candidate
            sp = "-" if row.speedup is None else f"{row.speedup:.2f}x"
            tok = "-" if c.tokens is None or c.tokens <= 0 else str(c.tokens)
            lines.append(
                f"| `{c.canonical_model}` | `{c.target}` | {tok} | `{c.case or c.config}` | "
                f"{_fmt_s(c.compile_s)} | {_fmt_s(c.warm_wall_med_s)} | {_fmt_s(c.peak_mem_mb, 1)} | "
                f"{_fmt_s(row.baseline_med_s)} | {sp} | {c.status} |"
            )
        if gradient_geomean is not None:
            matched_g = [r.speedup for r in grad_rows if r.speedup is not None]
            lines.extend(
                [
                    "",
                    f"- **Gradient geomean speedup** ({len(matched_g)} matched): **{gradient_geomean:.2f}x** "
                    f"(min {min(matched_g):.2f}x, max {max(matched_g):.2f}x)",
                ]
            )
    else:
        lines.extend(
            [
                "| Model | Target | Tokens | Case | Compile (s) | Warm Step med (s) | "
                "Peak Mem (MiB) | Grad Norm | Status |",
                "|---|---|---:|---|---:|---:|---:|---:|---|",
            ]
        )
        for row in grad_rows:
            c = row.candidate
            tok = "-" if c.tokens is None or c.tokens <= 0 else str(c.tokens)
            gn = "-" if c.grad_norm is None else f"{c.grad_norm:.4g}"
            lines.append(
                f"| `{c.canonical_model}` | `{c.target}` | {tok} | `{c.case or c.config}` | "
                f"{_fmt_s(c.compile_s)} | {_fmt_s(c.warm_wall_med_s)} | {_fmt_s(c.peak_mem_mb, 1)} | "
                f"{gn} | {c.status} |"
            )
    return lines


def render_report(
    candidate: PerfDataset,
    baseline: PerfDataset | None = None,
    *,
    colabfold_precision: ColabfoldPrecision = "default",
    max_regression_pct: float | None = None,
    label: str | None = None,
) -> PerfReport:
    """Render candidate vs baseline performance comparison as clean Markdown."""
    rows, grad_rows, geomean_by_model, overall_geomean, gradient_geomean, failures = compare_runs(
        candidate,
        baseline,
        colabfold_precision=colabfold_precision,
        max_regression_pct=max_regression_pct,
    )
    all_rows = (*rows, *grad_rows)
    matched = sum(1 for row in all_rows if row.baseline_med_s is not None)
    passed = True if max_regression_pct is None else (matched > 0 and len(failures) == 0)

    meta = candidate.metadata
    title = f"# MuFold Performance Report (`{label}`)" if label else "# MuFold Performance Report"
    lines: list[str] = [title, ""]

    if max_regression_pct is not None:
        status = "PASS" if passed else "**FAIL**"
        lines.append(f"- **Regression gate** (`<= +{max_regression_pct:.1f}%`): {status}")
    prof_note = f", profile=`{meta['profile']}`" if meta.get("profile") else ""
    lines.append(
        f"- **Candidate**: device=`{meta.get('device', '-')}`, backend=`{meta.get('backend', '-')}`, "
        f"hpf=`{meta.get('hpf_backend', '-')}`{prof_note}, precision=`{meta.get('precision', '-')}`, "
        f"kernel=`{meta.get('kernel', '-')}`, git=`{meta.get('git_sha', '-')}`"
    )
    if baseline is not None:
        base_label = baseline.path.name if baseline.path is not None else baseline.source_kind
        arm_note = f", precision arm=`{colabfold_precision}`" if baseline.source_kind == "colabfold-cuda" else ""
        lines.append(
            f"- **Baseline**: `{base_label}` (detected: `{baseline.source_kind}`{arm_note}; "
            f"matched {matched}/{len(all_rows)} cases)"
        )
    else:
        lines.append(f"- **Records**: {len(all_rows)} benchmark cases (no baseline)")

    if rows:
        lines.extend(["", "## Headline Comparison", ""])
        if baseline is not None:
            lines.extend(
                [
                    "| Model | Target | Config | mufold med (s) | Baseline med (s) | "
                    "Speedup (base/cand) | LM / Trunk / Diff / Conf | pTM | pLDDT |",
                    "|---|---|---|---:|---:|---:|---|---:|---:|",
                ]
            )
            for row in rows:
                c = row.candidate
                sp = "-" if row.speedup is None else f"{row.speedup:.2f}x"
                lines.append(
                    f"| `{c.canonical_model}` | `{c.target}` | {_fmt_config_cell(c)} | "
                    f"{_fmt_s(c.warm_wall_med_s)} | {_fmt_baseline_cell(row)} | {sp} | "
                    f"{_fmt_stages(c)} | {_fmt_s(c.ptm, 4)} | {_fmt_s(c.plddt, 2)} |"
                )
        else:
            lines.extend(
                [
                    "| Model | Target | Config | mufold med (s) | mufold min (s) | "
                    "LM / Trunk / Diff / Conf | pTM | pLDDT |",
                    "|---|---|---|---:|---:|---|---:|---:|",
                ]
            )
            for row in rows:
                c = row.candidate
                lines.append(
                    f"| `{c.canonical_model}` | `{c.target}` | {_fmt_config_cell(c)} | "
                    f"{_fmt_s(c.warm_wall_med_s)} | {_fmt_s(c.warm_wall_min_s)} | "
                    f"{_fmt_stages(c)} | {_fmt_s(c.ptm, 4)} | {_fmt_s(c.plddt, 2)} |"
                )

        if baseline is not None and geomean_by_model:
            lines.extend(
                [
                    "",
                    "## Speedup Summary (Geometric Mean)",
                    "",
                    "| Model | Matched | Geomean Speedup | Min Speedup | Max Speedup |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for model, gm in geomean_by_model.items():
                vals = [
                    row.speedup for row in rows if row.candidate.canonical_model == model and row.speedup is not None
                ]
                lines.append(f"| `{model}` | {len(vals)} | {gm:.2f}x | {min(vals):.2f}x | {max(vals):.2f}x |")
            all_vals = [row.speedup for row in rows if row.speedup is not None]
            if overall_geomean is not None and all_vals:
                lines.append(
                    f"| **Overall** | **{len(all_vals)}** | **{overall_geomean:.2f}x** | "
                    f"**{min(all_vals):.2f}x** | **{max(all_vals):.2f}x** |"
                )

    if grad_rows:
        has_grad_baseline = any(r.baseline_med_s is not None for r in grad_rows)
        lines.extend(
            _render_gradient_section(grad_rows, has_grad_baseline=has_grad_baseline, gradient_geomean=gradient_geomean)
        )

    if max_regression_pct is not None:
        lines.extend(["", "## Regression Gate", ""])
        if matched == 0:
            lines.append("- **FAIL**: 0 candidate records matched the baseline.")
        elif not failures:
            lines.append(f"- **PASS**: All {matched} matched cases stayed within `+{max_regression_pct:.1f}%`.")
        else:
            lines.append(
                f"- **FAIL**: {len(failures)}/{matched} matched case(s) regressed beyond `+{max_regression_pct:.1f}%`:"
            )
            for fail in failures:
                est_tag = " (est 5n)" if fail.baseline_estimated_5n else ""
                kind_tag = f"[{fail.kind}] " if fail.kind != "inference" else ""
                lines.append(
                    f"  - {kind_tag}`{fail.model}` / `{fail.target}` / `{fail.config}` ({fail.msa_mode}): "
                    f"{fail.candidate_s:.3f}s vs {fail.baseline_s:.3f}s{est_tag} (`+{fail.regression_pct:.1f}%`)"
                )

    return PerfReport(
        markdown="\n".join(lines) + "\n",
        rows=rows,
        gradient_rows=grad_rows,
        geomean_by_model=geomean_by_model,
        overall_geomean=overall_geomean,
        gradient_geomean=gradient_geomean,
        baseline_kind=None if baseline is None else baseline.source_kind,
        failures=failures,
        max_regression_pct=max_regression_pct,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render a Markdown performance comparison report for mufold perf JSON results."
    )
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate mufold perf JSON file.")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE_PATH,
        help=f"Baseline colabfold-cuda or prior mufold JSON (default: {DEFAULT_BASELINE_PATH.name}).",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="Render candidate metrics standalone without comparing against a baseline.",
    )
    parser.add_argument(
        "--colabfold-precision",
        choices=("default", "bf16"),
        default="default",
        help="Which colabfold-cuda precision arm to compare against (default: default).",
    )
    parser.add_argument(
        "--max-regression-pct",
        type=float,
        default=None,
        help="Optional regression gate threshold in percent (exit 1 if any matched case slows down more).",
    )
    parser.add_argument("--label", type=str, default=None, help="Optional title label for the report.")
    parser.add_argument("--out", type=Path, default=None, help="Write Markdown report to this path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.no_baseline and args.max_regression_pct is not None:
        raise ValueError("--max-regression-pct requires a baseline (cannot combine with --no-baseline)")

    candidate = load_perf_file(args.candidate)
    baseline: PerfDataset | None = None
    if not args.no_baseline and args.baseline is not None:
        baseline = load_perf_file(args.baseline)

    report = render_report(
        candidate,
        baseline,
        colabfold_precision=args.colabfold_precision,
        max_regression_pct=args.max_regression_pct,
        label=args.label,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report.markdown, encoding="utf-8")
    else:
        print(report.markdown, end="")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
