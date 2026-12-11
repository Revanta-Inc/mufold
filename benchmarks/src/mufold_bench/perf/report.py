"""Compare ``mufold`` inference and gradient perf Parquet results against prior ``mufold`` baselines."""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from mufold_bench.perf.targets import MODEL_SPECS

_OPT_FLOATS = (
    "compile_s", "peak_mem_mb", "grad_norm", "warm_wall_min_s",
    "lm_med_s", "trunk_med_s", "diff_med_s", "conf_med_s", "ptm", "plddt",
)
_META_KEYS = ("device", "backend", "hpf_backend", "profile", "precision", "kernel", "git_sha", "timestamp")


class PerfDataset(NamedTuple):
    records: tuple[dict[str, Any], ...]
    metadata: Mapping[str, Any]
    label: str = "mufold"


@dataclass(frozen=True, slots=True)
class PerfReport:
    markdown: str
    rows: tuple[dict[str, Any], ...]
    gradient_rows: tuple[dict[str, Any], ...]
    geomean_by_model: Mapping[str, float]
    overall_geomean: float | None
    gradient_geomean: float | None
    failures: tuple[dict[str, Any], ...]
    max_regression_pct: float | None

    @property
    def matched_count(self) -> int:
        return sum(1 for r in (*self.rows, *self.gradient_rows) if r["baseline_med_s"] is not None)

    @property
    def passed(self) -> bool:
        return True if self.max_regression_pct is None else (self.matched_count > 0 and not self.failures)


def _opt_float(v: Any) -> float | None:
    return None if v is None or math.isnan(f := float(v)) else f


def _normalize_record(raw: Mapping[str, Any]) -> dict[str, Any]:
    val = str(raw.get("kind", "")).strip().lower()
    kind = "design" if (val == "design" or (val == "" and raw.get("case") is not None)) else "inference"
    model, target = str(raw["model"]).strip().lower(), str(raw["target"]).strip().lower()
    case = str(raw["case"]).strip() if raw.get("case") is not None and str(raw["case"]).strip() else None
    config, raw_msa, spec = str(raw.get("config") or case or "").strip(), raw.get("msa_mode"), MODEL_SPECS.get(model)
    msa = (
        (spec.default_msa_mode if spec is not None else "msa")
        if (raw_msa is None or not str(raw_msa).strip())
        else str(raw_msa).strip().lower()
    )
    wall = _opt_float(raw.get("warm_wall_med_s"))
    if wall is None and kind == "inference":
        raise ValueError(f"record ({raw['model']}, {target}, {config}) missing warm_wall_med_s")
    return {
        "kind": kind, "model": model, "target": target, "case": case, "config": config, "msa_mode": msa,
        "status": str(raw.get("status", "ok")).strip().lower(), "warm_wall_med_s": wall,
        "tokens": None if raw.get("tokens") is None else int(raw["tokens"]),
        **{k: _opt_float(raw.get(k)) for k in _OPT_FLOATS},
    }


def _row_key(r: Mapping[str, Any]) -> tuple[str, str, str, str, str]:
    return (r["kind"], r["model"], r["target"], r["case"] or r["config"], r["msa_mode"])


def load_perf_payload(payload: Any, *, label: str = "mufold") -> PerfDataset:
    if isinstance(payload, Mapping):
        raw_records, meta = payload.get("records", ()), {k: v for k, v in payload.items() if k != "records"}
    elif isinstance(payload, list):
        raw_records = payload
        last = raw_records[-1] if raw_records and isinstance(raw_records[-1], Mapping) else {}
        meta = {k: last[k] for k in _META_KEYS if k in last}
    else:
        raise ValueError(f"unsupported perf payload top-level type: {type(payload).__name__}")
    return PerfDataset(tuple(_normalize_record(r) for r in raw_records if isinstance(r, Mapping)), meta, label)


def load_perf_file(
    source: Path | str, *, profile: str | None = None, device: str | None = None, precision: str | None = None
) -> PerfDataset:
    import polars as pl

    from mufold_bench._store import read_table

    raw, df = str(source), read_table(source)
    for col, val, ci in (("profile", profile, True), ("device", device, False), ("precision", precision, True)):
        if val and col in df.columns:
            df = df.filter(pl.col(col).str.to_lowercase() == val.lower() if ci else pl.col(col) == val)
    return load_perf_payload(df.to_dicts(), label=Path(raw.split("?")[0]).name or raw)


def _geomean(values: Sequence[float]) -> float | None:
    pos = [v for v in values if v > 0.0]
    return math.exp(sum(math.log(v) for v in pos) / len(pos)) if pos else None


def _fmt(v: float | None, digits: int = 3) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def _fmt_sp(v: float | None) -> str:
    return "-" if v is None else f"{v:.2f}x"


def _md_table(headers: Sequence[str], aligns: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return [f"| {' | '.join(headers)} |", f"|{'|'.join(aligns)}|", *(f"| {' | '.join(r)} |" for r in rows)]


def render_report(
    candidate: PerfDataset, baseline: PerfDataset | None = None, *,
    max_regression_pct: float | None = None, label: str | None = None,
) -> PerfReport:
    """Compare candidate against optional baseline and render Markdown + regression verdict."""
    cand_latest = {_row_key(r): r for r in candidate.records}
    base_by_key = {_row_key(r): r for r in baseline.records} if baseline is not None else {}
    inf_rows, grad_rows, failures, inf_sp, grad_sp = [], [], [], [], []
    by_model: dict[str, list[float]] = {}

    for key, c in cand_latest.items():
        base = base_by_key.get(key)
        b_med, c_med = (base["warm_wall_med_s"] if base is not None else None), c["warm_wall_med_s"]
        sp = reg = None
        if b_med is not None and c_med is not None and b_med > 0.0 and c_med > 0.0:
            sp, reg = b_med / c_med, (c_med - b_med) / b_med * 100.0
            if c["kind"] == "design":
                grad_sp.append(sp)
            else:
                by_model.setdefault(c["model"], []).append(sp)
                inf_sp.append(sp)
            if max_regression_pct is not None and reg > max_regression_pct:
                failures.append({
                    "kind": c["kind"], "model": c["model"], "target": c["target"], "config": c["case"] or c["config"],
                    "msa_mode": c["msa_mode"], "candidate_s": c_med, "baseline_s": b_med, "regression_pct": reg,
                })
        (grad_rows if c["kind"] == "design" else inf_rows).append(
            {"candidate": c, "baseline_med_s": b_med, "speedup": sp, "regression_pct": reg}
        )

    gm_by_model = {m: gm for m, vs in by_model.items() if (gm := _geomean(vs)) is not None}
    overall_gm, grad_gm = _geomean(inf_sp), _geomean(grad_sp)
    all_rows = (*inf_rows, *grad_rows)
    matched = sum(1 for r in all_rows if r["baseline_med_s"] is not None)
    passed = True if max_regression_pct is None else (matched > 0 and not failures)

    meta = candidate.metadata
    lines = [f"# MuFold Performance Report (`{label}`)" if label else "# MuFold Performance Report", ""]
    if max_regression_pct is not None:
        lines.append(f"- **Regression gate** (`<= +{max_regression_pct:.1f}%`): {'PASS' if passed else '**FAIL**'}")
    prof = f", profile=`{meta['profile']}`" if meta.get("profile") else ""
    lines.append(
        f"- **Candidate**: device=`{meta.get('device', '-')}`, backend=`{meta.get('backend', '-')}`, "
        f"hpf=`{meta.get('hpf_backend', '-')}`{prof}, precision=`{meta.get('precision', '-')}`, "
        f"kernel=`{meta.get('kernel', '-')}`, git=`{meta.get('git_sha', '-')}`"
    )
    lines.append(
        f"- **Baseline**: `{baseline.label}` (matched {matched}/{len(all_rows)} cases)"
        if baseline is not None
        else f"- **Records**: {len(all_rows)} benchmark cases (no baseline)"
    )

    if inf_rows:
        lines.extend(["", "## Headline Comparison", ""])
        has_b = baseline is not None
        mid_h = ["Baseline med (s)", "Speedup (base/cand)"] if has_b else ["mufold min (s)"]
        hdr = ["Model", "Target", "Config", "mufold med (s)", *mid_h, "LM / Trunk / Diff / Conf", "pTM", "pLDDT"]
        aln = ["---", "---", "---", "---:", *(["---:"] * len(mid_h)), "---", "---:", "---:"]
        body = [
            [
                f"`{c['model']}`", f"`{c['target']}`", f"`{c['config']}` ({c['msa_mode']})", _fmt(c["warm_wall_med_s"]),
                *([_fmt(r["baseline_med_s"]), _fmt_sp(r["speedup"])] if has_b else [_fmt(c["warm_wall_min_s"])]),
                " / ".join(_fmt(c[k]) for k in ("lm_med_s", "trunk_med_s", "diff_med_s", "conf_med_s")),
                _fmt(c["ptm"], 4), _fmt(c["plddt"], 2),
            ]
            for r in inf_rows
            for c in (r["candidate"],)
        ]
        lines.extend(_md_table(hdr, aln, body))
        if has_b and gm_by_model:
            lines.extend(["", "## Speedup Summary (Geometric Mean)", ""])
            srows = [
                [f"`{m}`", str(len(by_model[m])), f"{gm:.2f}x", f"{min(by_model[m]):.2f}x", f"{max(by_model[m]):.2f}x"]
                for m, gm in gm_by_model.items()
            ]
            if overall_gm is not None and inf_sp:
                srows.append([
                    "**Overall**", f"**{len(inf_sp)}**", f"**{overall_gm:.2f}x**",
                    f"**{min(inf_sp):.2f}x**", f"**{max(inf_sp):.2f}x**",
                ])
            s_hdr = ["Model", "Matched", "Geomean Speedup", "Min Speedup", "Max Speedup"]
            lines.extend(_md_table(s_hdr, ["---", "---:", "---:", "---:", "---:"], srows))

    if grad_rows:
        lines.extend(["", "## Gradient Performance (Compiled `value_and_grad` Step)", ""])
        has_gb = any(r["baseline_med_s"] is not None for r in grad_rows)
        mid_h = ["Baseline med (s)", "Speedup", "Peak Mem (MiB)"] if has_gb else ["Peak Mem (MiB)", "Grad Norm"]
        hdr = ["Model", "Target", "Tokens", "Case", "Compile (s)", "Warm med (s)", *mid_h, "Status"]
        aln = ["---", "---", "---:", "---", "---:", "---:", *(["---:"] * len(mid_h)), "---"]
        body = []
        for r in grad_rows:
            c, pm = r["candidate"], _fmt(r["candidate"]["peak_mem_mb"], 1)
            gn = "-" if c["grad_norm"] is None else f"{c['grad_norm']:.4g}"
            mid = [_fmt(r["baseline_med_s"]), _fmt_sp(r["speedup"]), pm] if has_gb else [pm, gn]
            body.append([
                f"`{c['model']}`", f"`{c['target']}`", "-" if c["tokens"] is None else str(c["tokens"]),
                f"`{c['case'] or c['config']}`", _fmt(c["compile_s"]), _fmt(c["warm_wall_med_s"]), *mid, c["status"],
            ])
        lines.extend(_md_table(hdr, aln, body))
        if has_gb and grad_gm is not None and grad_sp:
            lines.append(
                f"\nGradient speedup geomean ({len(grad_sp)} matched): **{grad_gm:.2f}x** "
                f"(min {min(grad_sp):.2f}x, max {max(grad_sp):.2f}x)"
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
            for f in failures:
                tag = f"[{f['kind']}] " if f["kind"] != "inference" else ""
                lines.append(
                    f"  - {tag}`{f['model']}` / `{f['target']}` / `{f['config']}` ({f['msa_mode']}): "
                    f"{f['candidate_s']:.3f}s vs {f['baseline_s']:.3f}s (`+{f['regression_pct']:.1f}%`)"
                )

    return PerfReport(
        "\n".join(lines) + "\n", tuple(inf_rows), tuple(grad_rows),
        gm_by_model, overall_gm, grad_gm, tuple(failures), max_regression_pct,
    )


def write_report(candidate_src: Path | str, baseline_src: str | None, out_path: Path) -> None:
    base_ds = load_perf_file(baseline_src) if baseline_src is not None else None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_report(load_perf_file(candidate_src), base_ds).markdown, encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(description="Render a Markdown comparison report from perf Parquet tables.")
    p.add_argument("--candidate", type=str, required=True)
    for flag in ("--baseline", "--profile", "--device", "--precision", "--label"):
        p.add_argument(flag, type=str, default=None)
    p.add_argument("--max-regression-pct", type=float, default=None)
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.baseline is None and args.max_regression_pct is not None:
        raise ValueError("--max-regression-pct requires --baseline")
    flt = {"profile": args.profile, "device": args.device, "precision": args.precision}
    cand = load_perf_file(args.candidate, **flt)
    base = load_perf_file(args.baseline, **flt) if args.baseline is not None else None
    report = render_report(cand, base, max_regression_pct=args.max_regression_pct, label=args.label)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report.markdown, encoding="utf-8")
    else:
        print(report.markdown, end="")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
