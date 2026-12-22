"""Render 3-tier gradient verification Parquet tables to Markdown and enforce gate exit codes."""

from __future__ import annotations

import argparse
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mufold_bench._report import Coverage, emit_markdown, filter_df, fmt_float, fmt_sci, md_table, source_label

_RUN_KEYS = ("device", "hpf_backend", "target_id", "binder_length", "seed")
_BADGES = {"pass": "PASS", "skipped": "SKIP", "skip": "SKIP", "error": "**ERROR**"}
_TABLES = {
    "summary": ("## Model x Tier Summary", "Model|Tier 1 (FD)|Tier 2 (Parity)|Tier 3 (Descent)|Overall"),
    "t1": (
        "## Tier 1: Directional Finite-Difference Ground Truth (`fp32 / xla / highest`)",
        "Model|Path|Max Rel Err:|Dir Cos:|`grad(jit)` Cos:|Wall (s):|Status",
    ),
    "t2": (
        "## Tier 2: Backend & Precision Gradient Parity",
        "Model|Path|Comparison|Cosine:|Norm Ratio:|Rel L2:|Max Abs:|Finite|Wall (s):|Status",
    ),
    "t3": (
        "## Tier 3: Short Optimization Smoke (`simplex_APGM`)",
        "Model|Mode|Steps:|Loss Init -> Final (Delta)|Simplex Valid|Wall (s):|Status",
    ),
}


@dataclass(frozen=True, slots=True)
class GradientReport:
    markdown: str
    failures: tuple[str, ...]
    passed: bool


def _reconstruct_table(df: Any | None, tier: int, name: str, col: str, container: str) -> list[dict[str, Any]]:
    if df is None or df.is_empty():
        return []
    out: list[dict[str, Any]] = []
    for _, grp in df.group_by("model", *_RUN_KEYS, maintain_order=True):
        rows = grp.to_dicts()
        base = {**rows[0], "tier": tier, "tier_name": name}
        if any(r[col] == "all" and r["status"] == "error" for r in rows):
            out.append({**base, "status": "error", "passed": False})
            continue
        if tier == 2:
            items: dict[str, Any] = {}
            for r in rows:
                pname = str(r["path"])
                if r["comparison"] in ("skip", "error") and r["status"] in ("skip", "skipped"):
                    items[pname] = {"status": "skipped", "passed": True, "error": r["error"]}
                else:
                    entry = items.setdefault(pname, {"status": "pass", "passed": True, "comparisons": {}})
                    entry["comparisons"][str(r["comparison"])] = r
                    if not r["passed"]:
                        entry["status"], entry["passed"] = "fail", False
            ok = all(bool(p.get("passed", True)) for p in items.values())
        else:
            items = {str(r[col]): r for r in rows}
            ok = all(bool(v.get("passed", True)) for v in items.values() if v.get("status") not in ("skip", "skipped"))
        out.append({**base, "status": "pass" if ok else "fail", "passed": ok, container: items})
    return out


def load_records(
    source: str | Path, *, tiers: Collection[int] = (1, 2, 3), device: str | None = None
) -> list[dict[str, Any]]:
    """Load gradient records from a Parquet directory or an ``r2:releases/<ver>`` prefix."""
    from mufold_bench._store import GRADIENTS_DESCENT_TABLE, GRADIENTS_FD_TABLE, GRADIENTS_PARITY_TABLE, read_table

    raw, out = str(source), []
    specs = (
        (GRADIENTS_FD_TABLE, 1, "fd", "path", "paths"),
        (GRADIENTS_PARITY_TABLE, 2, "parity", "path", "paths"),
        (GRADIENTS_DESCENT_TABLE, 3, "descent", "mode", "modes"),
    )
    for table, tier, name, col, container in specs:
        if tier not in tiers:
            continue
        if raw.startswith(("http://", "https://", "r2:")):
            df = read_table(f"{raw.rstrip('/')}/{table.filename}", table=table)
        else:
            p = Path(raw)
            fpath = p if p.is_file() and p.name == table.filename else p / table.filename
            if not fpath.is_file():
                continue
            df = read_table(fpath, table=table)
        out.extend(_reconstruct_table(filter_df(df, {"device": device}), tier, name, col, container))
    return out


def _badge(status: str | None) -> str:
    return _BADGES.get((status or "unknown").lower(), "**FAIL**")


def render_report(
    records: Sequence[Mapping[str, Any]], *, models: Sequence[str], tiers: Sequence[int], label: str | None = None
) -> GradientReport:
    """Render the selected tiers into Markdown tables. Every run needs a result for each model and tier."""
    records = [r for r in records if r["model"] in models]
    runs = list({tuple(r[c] for c in _RUN_KEYS): r for r in records}.values())
    differing = [c for c in _RUN_KEYS if len({r[c] for r in runs}) > 1]

    def _name(run: Mapping[str, Any], model: str) -> str:
        return " ".join((model, *(f"{c}={run[c]}" for c in differing)))

    by_key = {(_name(r, r["model"]), r["tier"]): r for r in records}
    coverage = Coverage.of(((_name(run, m), t) for run in runs or [{}] for m in models for t in tiers), by_key.keys())

    def _row(prefix: list[str], item: Mapping[str, Any], n_dash: int, vals: list[str]) -> list[str]:
        if item.get("status") == "skipped":
            return [*prefix, *["-"] * n_dash, f"SKIP ({item.get('error') or ''})"]
        return [*prefix, *vals]

    summary, t1, t2, t3, failures = [], [], [], [], []
    for m in dict.fromkeys(name for name, _ in by_key):
        recs = [by_key.get((m, t)) for t in (1, 2, 3)]
        sts = [str(r.get("status", "unknown")).lower() for r in recs if r is not None]
        overall = "PASS" if len(sts) == len(tiers) and all(s in ("pass", "skipped") for s in sts) else "**FAIL**"
        summary.append([f"`{m}`", *("-" if r is None else _badge(str(r.get("status"))) for r in recs), overall])

        for tier, rec in enumerate(recs, start=1):
            if rec is not None and str(rec.get("status", "")).lower() == "error":
                failures.append(f"`{m}` Tier {tier} `runtime`: {rec.get('error', 'unknown error')}")

        if (r1 := recs[0]) is not None:
            if r1.get("status") == "error":
                t1.append([f"`{m}`", *["-"] * 5, "**ERROR**"])
            for path, p in (r1.get("paths") or {}).items():
                if p.get("status") == "fail":
                    failures.append(
                        f"`{m}` Tier 1 `fd/{path}`: max_rel_err={fmt_sci(p.get('max_dir_rel_err'))}, "
                        f"dir_cos={fmt_float(p.get('dir_cosine'), 5)}"
                    )
                t1.append(
                    _row(
                        [f"`{m}`", path],
                        p,
                        4,
                        [
                            fmt_sci(p.get("max_dir_rel_err")),
                            fmt_float(p.get("dir_cosine"), 5),
                            fmt_float(p.get("grad_jit_cosine"), 5),
                            fmt_float(p.get("wall_s"), 1),
                            _badge(p.get("status")),
                        ],
                    )
                )
        if (r2 := recs[1]) is not None:
            if r2.get("status") == "error":
                t2.append([f"`{m}`", *["-"] * 8, "**ERROR**"])
            for path, p in (r2.get("paths") or {}).items():
                if p.get("status") == "skipped":
                    t2.append([f"`{m}`", path, *["-"] * 7, "SKIP"])
                    continue
                for cname, c in (p.get("comparisons") or {}).items():
                    if c.get("status") == "fail":
                        failures.append(
                            f"`{m}` Tier 2 `parity/{path}/{cname}`: cos={fmt_float(c.get('cosine'), 5)}, "
                            f"norm_ratio={fmt_float(c.get('norm_ratio'), 4)}, rel_l2={fmt_sci(c.get('rel_l2'))}"
                        )
                    t2.append(
                        _row(
                            [f"`{m}`", path, f"`{cname}`"],
                            c,
                            6,
                            [
                                fmt_float(c.get("cosine"), 5),
                                fmt_float(c.get("norm_ratio"), 4),
                                fmt_sci(c.get("rel_l2")),
                                fmt_sci(c.get("max_abs")),
                                str(c.get("finite")),
                                fmt_float(c.get("wall_s"), 1),
                                _badge(c.get("status")),
                            ],
                        )
                    )
        if (r3 := recs[2]) is not None:
            if r3.get("status") == "error":
                t3.append([f"`{m}`", *["-"] * 5, "**ERROR**"])
            for mname, d in (r3.get("modes") or {}).items():
                loss_s = (
                    f"{fmt_float(d.get('loss_init'), 4)} -> {fmt_float(d.get('loss_final'), 4)} "
                    f"({fmt_float(d.get('loss_delta'), 4)})"
                )
                if d.get("status") == "fail":
                    failures.append(f"`{m}` Tier 3 `descent/{mname}`: {d.get('error') or loss_s}")
                t3.append(
                    _row(
                        [f"`{m}`", f"`{mname}`"],
                        d,
                        4,
                        [
                            str(d.get("n_steps", "-")),
                            loss_s,
                            str(d.get("simplex_valid")),
                            fmt_float(d.get("wall_s"), 1),
                            _badge(d.get("status")),
                        ],
                    )
                )

    passed = coverage.complete and all(r["status"] in ("pass", "skipped") for r in records)
    lines = [
        f"# Gradient Verification Report (`{label}`)" if label else "# Gradient Verification Report",
        "",
        f"- **Overall gate status**: **{'PASS' if passed else 'FAIL'}**",
        f"- **Coverage**: {coverage}",
        *(f"- **Run**: {', '.join(f'{c}=`{r[c]}`' for c in (*_RUN_KEYS, 'jax_backend', 'git_sha'))}" for r in runs),
    ]
    for key, rows in (("summary", summary), ("t1", t1), ("t2", t2), ("t3", t3)):
        if rows:
            heading, cols_spec = _TABLES[key]
            lines.extend(["", heading, "", *md_table(cols_spec.split("|"), rows)])
    if failures:
        lines.extend(["", "## Gate Failures", *(f"- {f}" for f in failures)])
    return GradientReport("\n".join(lines) + "\n", tuple(failures), passed)


def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(description="Render 3-tier gradient verification Parquet tables to Markdown.")
    p.add_argument("--source", required=True, help="Directory of gradients_*.parquet or r2:releases/<ver>.")
    p.add_argument("--device", default=None, help="Optional device filter.")
    p.add_argument("--models", default="all", help="Models the run must cover, as passed to `mufold bench gradients`.")
    p.add_argument("--tiers", default="1,2,3", help="Tiers the run must cover.")
    p.add_argument("--out", type=Path, default=None, help="Optional output Markdown report path.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    from mufold_bench.gradients._adapters import resolve_model_names
    from mufold_bench.gradients.run import parse_tiers

    args = build_parser().parse_args(argv)
    tiers = parse_tiers(args.tiers)
    label = source_label(args.source, use_name=True, default="gradients")
    report = render_report(
        load_records(args.source, tiers=tiers, device=args.device),
        models=resolve_model_names(args.models),
        tiers=tiers,
        label=label,
    )
    emit_markdown(report.markdown, args.out)
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
