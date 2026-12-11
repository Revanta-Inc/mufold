"""Render 3-tier gradient verification JSONL records to Markdown and enforce gate exit codes."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class GateFailure:
    """One failing or errored gate check extracted from a JSONL record."""

    model: str
    tier: int
    check: str
    detail: str


@dataclass(frozen=True, slots=True)
class GradientReport:
    """Rendered Markdown summary and gate verdict."""

    markdown: str
    failures: tuple[GateFailure, ...]
    n_records: int

    @property
    def passed(self) -> bool:
        return self.n_records > 0 and len(self.failures) == 0


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load all valid JSON objects from a JSONL file."""
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        records.append(json.loads(text))
    return records


def _latest_by_model_tier(records: Sequence[Mapping[str, Any]]) -> dict[tuple[str, int], Mapping[str, Any]]:
    latest: dict[tuple[str, int], Mapping[str, Any]] = {}
    for rec in records:
        key = (str(rec.get("model", "")), int(rec.get("tier", 0)))
        latest[key] = rec
    return latest


def _fmt(val: float | None, digits: int = 4) -> str:
    return "-" if val is None else f"{val:.{digits}f}"


def _fmt_sci(val: float | None) -> str:
    if val is None:
        return "-"
    if val == 0.0:
        return "0"
    if abs(val) < 1e-3 or abs(val) >= 1e4:
        return f"{val:.2e}"
    return f"{val:.4f}"


def _badge(status: str | None) -> str:
    s = (status or "unknown").lower()
    if s == "pass":
        return "PASS"
    if s == "skipped":
        return "SKIP"
    if s == "error":
        return "**ERROR**"
    return "**FAIL**"


def _collect_failures(by_key: Mapping[tuple[str, int], Mapping[str, Any]]) -> list[GateFailure]:
    failures: list[GateFailure] = []
    for (model, tier), rec in by_key.items():
        status = str(rec.get("status", "")).lower()
        if status == "skipped":
            continue
        if status == "error":
            failures.append(GateFailure(model, tier, "runtime", str(rec.get("error", "unknown error"))))
            continue
        if tier == 1:
            for path, p in (rec.get("paths") or {}).items():
                if p.get("status") == "fail":
                    failures.append(
                        GateFailure(
                            model,
                            tier,
                            f"fd/{path}",
                            f"max_rel_err={_fmt_sci(p.get('max_dir_rel_err'))}, "
                            f"dir_cos={_fmt(p.get('dir_cosine'), 5)}, "
                            f"grad_jit_cos={_fmt(p.get('grad_jit_cosine'), 5)}",
                        )
                    )
        elif tier == 2:
            for path, p in (rec.get("paths") or {}).items():
                if p.get("status") == "skipped":
                    continue
                for cmp_name, c in (p.get("comparisons") or {}).items():
                    if c.get("status") == "fail":
                        failures.append(
                            GateFailure(
                                model,
                                tier,
                                f"parity/{path}/{cmp_name}",
                                f"cos={_fmt(c.get('cosine'), 5)}, "
                                f"norm_ratio={_fmt(c.get('norm_ratio'), 4)}, "
                                f"rel_l2={_fmt_sci(c.get('rel_l2'))}, finite={c.get('finite')}",
                            )
                        )
        elif tier == 3:
            for mode_name, m in (rec.get("modes") or {}).items():
                if m.get("status") == "fail":
                    detail = str(
                        m.get("error")
                        or f"loss {_fmt(m.get('loss_init'))} -> {_fmt(m.get('loss_final'))}, "
                        f"finite={m.get('all_finite')}, simplex={m.get('simplex_valid')}"
                    )
                    failures.append(GateFailure(model, tier, f"descent/{mode_name}", detail))
        elif status != "pass":
            failures.append(GateFailure(model, tier, "tier", f"status={status}"))
    return failures


def render_report(records: Sequence[Mapping[str, Any]], *, label: str | None = None) -> GradientReport:
    """Render all 3 tiers into clean Markdown tables with overall gate summary."""
    by_key = _latest_by_model_tier(records)
    models = list(dict.fromkeys(m for m, _ in by_key))
    failures = tuple(_collect_failures(by_key))
    passed = len(by_key) > 0 and len(failures) == 0

    meta = records[-1] if records else {}
    title = f"# Gradient Verification Report (`{label}`)" if label else "# Gradient Verification Report"
    lines: list[str] = [
        title,
        "",
        f"- **Overall gate status**: **{'PASS' if passed else 'FAIL'}**",
        f"- **Records**: {len(by_key)} `(model, tier)` results across {len(models)} model(s)",
        f"- **Target**: `{meta.get('target_id', '-')}` (binder_length={meta.get('binder_length', '-')}, "
        f"seed={meta.get('seed', '-')})",
        f"- **Runtime**: device=`{meta.get('device', '-')}`, jax=`{meta.get('jax_backend', '-')}`, "
        f"hpf=`{meta.get('hpf_backend', '-')}`, git=`{meta.get('git_sha', '-')}`",
        "",
        "## Model x Tier Summary",
        "",
        "| Model | Tier 1 (FD) | Tier 2 (Parity) | Tier 3 (Descent) | Overall |",
        "|---|---|---|---|---|",
    ]
    for model in models:
        cells = []
        statuses = []
        for tier in (1, 2, 3):
            rec = by_key.get((model, tier))
            if rec is None:
                cells.append("-")
            else:
                st = str(rec.get("status", "unknown")).lower()
                statuses.append(st)
                cells.append(_badge(st))
        overall = "PASS" if statuses and all(s in ("pass", "skipped") for s in statuses) else "**FAIL**"
        lines.append(f"| `{model}` | {' | '.join(cells)} | {overall} |")

    # Tier 1 table
    t1_rows: list[str] = []
    for model in models:
        rec = by_key.get((model, 1))
        if rec is None:
            continue
        if rec.get("status") == "error":
            t1_rows.append(f"| `{model}` | - | - | - | - | - | **ERROR** |")
            continue
        for path, p in (rec.get("paths") or {}).items():
            if p.get("status") == "skipped":
                t1_rows.append(f"| `{model}` | {path} | - | - | - | - | SKIP ({p.get('skip_reason', '')}) |")
            else:
                t1_rows.append(
                    f"| `{model}` | {path} | {_fmt_sci(p.get('max_dir_rel_err'))} | "
                    f"{_fmt(p.get('dir_cosine'), 5)} | {_fmt(p.get('grad_jit_cosine'), 5)} | "
                    f"{_fmt(p.get('wall_s'), 1)} | {_badge(p.get('status'))} |"
                )
    if t1_rows:
        lines.extend(
            [
                "",
                "## Tier 1: Directional Finite-Difference Ground Truth (`fp32 / xla / highest`)",
                "",
                "| Model | Path | Max Rel Err | Dir Cos | `grad(jit)` Cos | Wall (s) | Status |",
                "|---|---|---:|---:|---:|---:|---|",
                *t1_rows,
            ]
        )

    # Tier 2 table
    t2_rows: list[str] = []
    for model in models:
        rec = by_key.get((model, 2))
        if rec is None:
            continue
        if rec.get("status") == "error":
            t2_rows.append(f"| `{model}` | - | - | - | - | - | - | - | - | **ERROR** |")
            continue
        for path, p in (rec.get("paths") or {}).items():
            if p.get("status") == "skipped":
                t2_rows.append(f"| `{model}` | {path} | - | - | - | - | - | - | - | SKIP |")
                continue
            for cmp_name, c in (p.get("comparisons") or {}).items():
                if c.get("status") == "skipped":
                    t2_rows.append(
                        f"| `{model}` | {path} | `{cmp_name}` | - | - | - | - | - | - | "
                        f"SKIP ({c.get('skip_reason', '')}) |"
                    )
                else:
                    t2_rows.append(
                        f"| `{model}` | {path} | `{cmp_name}` | {_fmt(c.get('cosine'), 5)} | "
                        f"{_fmt(c.get('norm_ratio'), 4)} | {_fmt_sci(c.get('rel_l2'))} | "
                        f"{_fmt_sci(c.get('max_abs'))} | {c.get('finite')} | "
                        f"{_fmt(c.get('wall_s'), 1)} | {_badge(c.get('status'))} |"
                    )
    if t2_rows:
        lines.extend(
            [
                "",
                "## Tier 2: Backend & Precision Gradient Parity",
                "",
                "| Model | Path | Comparison | Cosine | Norm Ratio | Rel L2 | Max Abs | Finite | Wall (s) | Status |",
                "|---|---|---|---:|---:|---:|---:|---|---:|---|",
                *t2_rows,
            ]
        )

    # Tier 3 table
    t3_rows: list[str] = []
    for model in models:
        rec = by_key.get((model, 3))
        if rec is None:
            continue
        if rec.get("status") == "error":
            t3_rows.append(f"| `{model}` | - | - | - | - | - | **ERROR** |")
            continue
        for mode_name, m in (rec.get("modes") or {}).items():
            if m.get("status") == "skipped":
                t3_rows.append(f"| `{model}` | `{mode_name}` | - | - | - | - | SKIP ({m.get('skip_reason', '')}) |")
            else:
                loss_str = (
                    f"{_fmt(m.get('loss_init'), 4)} -> {_fmt(m.get('loss_final'), 4)} ({_fmt(m.get('loss_delta'), 4)})"
                )
                t3_rows.append(
                    f"| `{model}` | `{mode_name}` | {m.get('n_steps', '-')} | {loss_str} | "
                    f"{m.get('simplex_valid')} | {_fmt(m.get('wall_s'), 1)} | {_badge(m.get('status'))} |"
                )
    if t3_rows:
        lines.extend(
            [
                "",
                "## Tier 3: Short Optimization Smoke (`simplex_APGM`)",
                "",
                "| Model | Mode | Steps | Loss Init -> Final (Delta) | Simplex Valid | Wall (s) | Status |",
                "|---|---|---:|---|---|---:|---|",
                *t3_rows,
            ]
        )

    if failures:
        lines.extend(["", "## Gate Failures", ""])
        for f in failures:
            lines.append(f"- `{f.model}` Tier {f.tier} `{f.check}`: {f.detail}")

    return GradientReport(markdown="\n".join(lines) + "\n", failures=failures, n_records=len(by_key))


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render 3-tier gradient verification JSONL records to Markdown.")
    parser.add_argument("--records", type=Path, required=True, help="Input JSONL records path.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output Markdown report path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    records = load_records(args.records)
    report = render_report(records, label=args.records.stem)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report.markdown, encoding="utf-8")
    print(report.markdown, end="")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
