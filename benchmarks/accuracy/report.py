"""Aggregate accuracy JSONL records into Anchor/Challenging Markdown tables and check pass/fail thresholds."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Pass/fail thresholds (Candidate - Baseline).
ANCHOR_LDDT_MIN_DELTA = -0.010
ANCHOR_TM_MIN_DELTA = -0.015
ANCHOR_DOCKQ_MIN_DELTA = -0.025
ANCHOR_PTM_MIN_DELTA = -0.015
ANCHOR_LIGAND_MAX_REGRESSIONS = 0

CHALLENGING_LDDT_MIN_DELTA = -0.025
CHALLENGING_TM_MIN_DELTA = -0.030
CHALLENGING_DOCKQ_MIN_DELTA = -0.050
CHALLENGING_LIGAND_MAX_REGRESSIONS = 1
CHALLENGING_FALSE_CONF_MAX_DELTA = 0.050

# Per-target bidirectional shift check (fixed |delta| cutoffs on per-target all-sample means).
PER_TARGET_SHIFT_MAX_DELTA: dict[str, float] = {
    "lddt_ca": 0.050,
    "tm_score": 0.050,
    "dockq": 0.100,
}
ANCHOR_SHIFT_MAX_TARGETS = 0
CHALLENGING_SHIFT_MAX_TARGETS = 1

# Non-blocking Anchor per-target warnings.
ANCHOR_LDDT_TARGET_WARN = -0.030
ANCHOR_TM_TARGET_WARN = -0.040

LIGAND_SUCCESS_RMSD = 2.0
CATASTROPHIC_CLASH_THRESHOLD = 50


@dataclass(frozen=True, slots=True)
class GateResult:
    """Outcome of a single pass/fail threshold check."""

    tier: str
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class TargetShift:
    """Per-target bidirectional all-sample shift exceeding the fixed |delta| cutoff."""

    tier: str
    target_id: str
    metric: str
    candidate: float
    baseline: float
    delta: float


@dataclass(frozen=True, slots=True)
class ComparisonReport:
    """Structured baseline-vs-candidate evaluation result."""

    markdown: str
    gates: tuple[GateResult, ...]
    warnings: tuple[str, ...]
    shifts: tuple[TargetShift, ...] = ()

    @property
    def passed(self) -> bool:
        return all(g.passed for g in self.gates)


def load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        records.append(json.loads(text))
    return records


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(clean)) if clean else None


def _fmt(val: float | None, digits: int = 3) -> str:
    return "-" if val is None else f"{val:.{digits}f}"


def _fmt_delta(val: float | None, digits: int = 3) -> str:
    return "-" if val is None else f"{val:+.{digits}f}"


def _top1(rec: Mapping[str, Any]) -> Mapping[str, Any]:
    return rec.get("top1") or {}


def _best5(rec: Mapping[str, Any]) -> Mapping[str, Any]:
    return rec.get("best5") or _top1(rec)


def _samples(rec: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    raw = rec.get("samples")
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
        return []
    return [s for s in raw if isinstance(s, Mapping)]


def _finite_values(dicts: Sequence[Mapping[str, Any]], key: str) -> list[float]:
    return [float(d[key]) for d in dicts if d.get(key) is not None and np.isfinite(d[key])]


def _is_ok(rec: Mapping[str, Any]) -> bool:
    return rec.get("status", "ok") == "ok" and bool(rec.get("top1"))


def _record_key(rec: Mapping[str, Any]) -> tuple[str, int]:
    return (str(rec["target_id"]), int(rec.get("seed", 0)))


def _aggregate_by_target(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Collapse multi-seed records for the same target into one per-target mean record."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for rec in records:
        if rec.get("status") == "skipped":
            continue
        grouped.setdefault(str(rec["target_id"]), []).append(rec)

    out: list[dict[str, Any]] = []
    for tid, group in grouped.items():
        ok = [r for r in group if _is_ok(r)]
        ref = group[0]
        if not ok:
            out.append({**ref, "status": "error", "n_seeds": len(group), "n_ok_seeds": 0})
            continue
        t1s = [_top1(r) for r in ok]
        b5s = [_best5(r) for r in ok]

        def _agg(dicts: Sequence[Mapping[str, Any]], key: str) -> float | None:
            return _mean_or_none([d.get(key) for d in dicts])

        def _std(dicts: Sequence[Mapping[str, Any]], key: str) -> float | None:
            vals = _finite_values(dicts, key)
            return float(np.std(vals, ddof=1)) if len(vals) > 1 else None

        # Per-seed all-sample means (falling back to top1 when samples are absent) and TM spread.
        seed_all_lddt: list[float] = []
        seed_all_tm: list[float] = []
        seed_all_dockq: list[float] = []
        seed_tm_spread: list[float] = []
        for r in ok:
            src = _samples(r) or [_top1(r)]
            s_lddt = _finite_values(src, "lddt_ca")
            if s_lddt:
                seed_all_lddt.append(float(np.mean(s_lddt)))
            s_tm = _finite_values(src, "tm_score")
            if s_tm:
                seed_all_tm.append(float(np.mean(s_tm)))
                if len(s_tm) >= 2:
                    seed_tm_spread.append(float(np.std(s_tm, ddof=1)))
            s_dq = _finite_values(src, "dockq")
            if s_dq:
                seed_all_dockq.append(float(np.mean(s_dq)))

        top1_agg: dict[str, Any] = {
            "lddt_ca": _agg(t1s, "lddt_ca"),
            "lddt_ca_std": _std(t1s, "lddt_ca"),
            "tm_score": _agg(t1s, "tm_score"),
            "tm_score_std": _std(t1s, "tm_score"),
            "dockq": _agg(t1s, "dockq"),
            "ligand_rmsd": _agg(t1s, "ligand_rmsd"),
            "ptm": _agg(t1s, "ptm"),
            "iptm": _agg(t1s, "iptm"),
            "mean_plddt": _agg(t1s, "mean_plddt"),
            "finite_coords": all(bool(m.get("finite_coords", True)) for m in t1s),
            "clash_count": max((int(m.get("clash_count", 0)) for m in t1s), default=0),
        }
        best5_agg: dict[str, Any] = {
            "lddt_ca": _agg(b5s, "lddt_ca"),
            "tm_score": _agg(b5s, "tm_score"),
        }
        all_samples_agg: dict[str, Any] = {
            "lddt_ca": _mean_or_none(seed_all_lddt),
            "tm_score": _mean_or_none(seed_all_tm),
            "dockq": _mean_or_none(seed_all_dockq),
            "tm_score_spread": _mean_or_none(seed_tm_spread),
        }
        out.append(
            {
                "status": "ok" if len(ok) == len(group) else "error",
                "target_id": tid,
                "tier": ref.get("tier"),
                "category": ref.get("category"),
                "n_seeds": len(group),
                "n_ok_seeds": len(ok),
                "top1": top1_agg,
                "best5": best5_agg,
                "all_samples": all_samples_agg,
            }
        )
    return out


def _tier_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    attempted = [r for r in records if r.get("status") != "skipped"]
    ok_raw = [r for r in attempted if _is_ok(r)]
    t1_raw = [_top1(r) for r in ok_raw]
    finite_ok = all(bool(m.get("finite_coords", True)) for m in t1_raw)
    clash_ok = all(int(m.get("clash_count", 0)) < CATASTROPHIC_CLASH_THRESHOLD for m in t1_raw)

    by_target = _aggregate_by_target(attempted)
    ok_targets = [r for r in by_target if _is_ok(r)]
    t1 = [_top1(r) for r in ok_targets]
    b5 = [_best5(r) for r in ok_targets]
    all_s = [r.get("all_samples") or {} for r in ok_targets]

    dockq_cats = ("multimer", "antibody_antigen")
    dockq_t1 = [
        m.get("dockq")
        for r, m in zip(ok_targets, t1, strict=True)
        if r.get("category") in dockq_cats and m.get("dockq") is not None
    ]
    dockq_all = [
        m.get("dockq")
        for r, m in zip(ok_targets, all_s, strict=True)
        if r.get("category") in dockq_cats and m.get("dockq") is not None
    ]
    lig_t1 = [
        m.get("ligand_rmsd")
        for r, m in zip(ok_targets, t1, strict=True)
        if r.get("category") == "protein_ligand" and m.get("ligand_rmsd") is not None
    ]
    lig_pass = sum(1 for v in lig_t1 if v is not None and float(v) < LIGAND_SUCCESS_RMSD)
    ptm_deltas = [
        float(m["ptm"]) - float(m["tm_score"]) for m in t1 if m.get("ptm") is not None and m.get("tm_score") is not None
    ]
    seeds = {int(r.get("seed", 0)) for r in ok_raw}
    return {
        "n": len(ok_targets),
        "n_records": len(ok_raw),
        "n_seeds": len(seeds) if seeds else 0,
        "n_errors": len(attempted) - len(ok_raw),
        "n_skipped": len(records) - len(attempted),
        "lddt_ca": _mean_or_none([m.get("lddt_ca") for m in t1]),
        "lddt_ca_std": _mean_or_none([m.get("lddt_ca_std") for m in t1]),
        "lddt_ca_all": _mean_or_none([m.get("lddt_ca") for m in all_s]),
        "lddt_ca_best5": _mean_or_none([m.get("lddt_ca") for m in b5]),
        "tm_score": _mean_or_none([m.get("tm_score") for m in t1]),
        "tm_score_std": _mean_or_none([m.get("tm_score_std") for m in t1]),
        "tm_score_all": _mean_or_none([m.get("tm_score") for m in all_s]),
        "tm_score_best5": _mean_or_none([m.get("tm_score") for m in b5]),
        "tm_score_spread": _mean_or_none([m.get("tm_score_spread") for m in all_s]),
        "dockq": _mean_or_none(dockq_t1),
        "dockq_all": _mean_or_none(dockq_all),
        "ligand_rmsd": float(np.median([float(v) for v in lig_t1 if v is not None])) if lig_t1 else None,
        "ligand_pass": lig_pass,
        "ligand_total": len(lig_t1),
        "ptm": _mean_or_none([m.get("ptm") for m in t1]),
        "ptm_minus_tm": _mean_or_none(ptm_deltas),
        "mean_plddt": _mean_or_none([m.get("mean_plddt") for m in t1]),
        "sanity_pass": len(ok_raw) == len(attempted) and finite_ok and clash_ok,
        "finite_ok": finite_ok,
        "clash_ok": clash_ok,
    }


def _match_records(
    baseline_records: Sequence[Mapping[str, Any]],
    candidate_records: Sequence[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    base_by_key = {_record_key(r): r for r in baseline_records}
    cand_by_key = {_record_key(r): r for r in candidate_records}
    shared_keys = [
        key
        for key in base_by_key
        if key in cand_by_key
        and base_by_key[key].get("status") != "skipped"
        and cand_by_key[key].get("status") != "skipped"
    ]
    return [base_by_key[k] for k in shared_keys], [cand_by_key[k] for k in shared_keys]


def _find_tier_shifts(
    b_targets: Sequence[Mapping[str, Any]],
    c_targets: Sequence[Mapping[str, Any]],
    tier: str,
) -> list[TargetShift]:
    """Identify per-target all-sample shifts exceeding fixed |delta| cutoffs."""
    label = tier.capitalize()
    shifts: list[TargetShift] = []
    for br, cr in zip(b_targets, c_targets, strict=True):
        if not (_is_ok(br) and _is_ok(cr)):
            continue
        b_all = br.get("all_samples") or {}
        c_all = cr.get("all_samples") or {}
        for metric, cutoff in PER_TARGET_SHIFT_MAX_DELTA.items():
            bv, cv = b_all.get(metric), c_all.get(metric)
            if bv is None or cv is None:
                continue
            delta = float(cv) - float(bv)
            if abs(delta) > cutoff:
                shifts.append(
                    TargetShift(
                        tier=label,
                        target_id=str(cr["target_id"]),
                        metric=metric,
                        candidate=float(cv),
                        baseline=float(bv),
                        delta=delta,
                    )
                )
    return shifts


def _evaluate_gates_detailed(
    baseline_records: Sequence[Mapping[str, Any]],
    candidate_records: Sequence[Mapping[str, Any]],
) -> tuple[tuple[GateResult, ...], tuple[str, ...], tuple[TargetShift, ...]]:
    """Evaluate all 7 Anchor and Challenging checks on matched (target, seed) pairs."""
    matched_base, matched_cand = _match_records(baseline_records, candidate_records)

    gates: list[GateResult] = []
    warnings: list[str] = []
    shifts: list[TargetShift] = []

    for tier in ("anchor", "challenging"):
        b_tier = [r for r in matched_base if r.get("tier") == tier]
        c_tier = [r for r in matched_cand if r.get("tier") == tier]
        if not b_tier:
            continue

        bm = _tier_metrics(b_tier)
        cm = _tier_metrics(c_tier)
        b_targets = _aggregate_by_target(b_tier)
        c_targets = _aggregate_by_target(c_tier)
        label = tier.capitalize()

        # 1. Finite coords, errors, and non-catastrophic clashes.
        gates.append(
            GateResult(
                tier=label,
                name="Finite coords & clashes",
                passed=bool(cm["sanity_pass"]),
                detail=(
                    f"errors={cm['n_errors']}, finite={cm['finite_ok']}, "
                    f"clashes<{CATASTROPHIC_CLASH_THRESHOLD}={cm['clash_ok']}"
                ),
            )
        )

        # 2-4. All-sample tier means: lDDT-CA, TM-score, and DockQ (multimer / antibody_antigen).
        mean_gate_specs = (
            ("All-sample lDDT-CA", "lddt_ca_all", ANCHOR_LDDT_MIN_DELTA, CHALLENGING_LDDT_MIN_DELTA),
            ("All-sample TM-score", "tm_score_all", ANCHOR_TM_MIN_DELTA, CHALLENGING_TM_MIN_DELTA),
            ("All-sample DockQ", "dockq_all", ANCHOR_DOCKQ_MIN_DELTA, CHALLENGING_DOCKQ_MIN_DELTA),
        )
        for gate_name, key, anchor_thr, chal_thr in mean_gate_specs:
            if bm[key] is not None and cm[key] is not None:
                delta = cm[key] - bm[key]
                thr = anchor_thr if tier == "anchor" else chal_thr
                gates.append(
                    GateResult(
                        tier=label,
                        name=gate_name,
                        passed=delta >= thr,
                        detail=f"cand={cm[key]:.4f}, base={bm[key]:.4f}, delta={delta:+.4f} (threshold >= {thr:+.3f})",
                    )
                )

        if tier == "anchor":
            for br, cr in zip(b_targets, c_targets, strict=True):
                if not (_is_ok(br) and _is_ok(cr)):
                    continue
                ba, ca = br.get("all_samples") or {}, cr.get("all_samples") or {}
                if ba.get("lddt_ca") is not None and ca.get("lddt_ca") is not None:
                    d_lddt = float(ca["lddt_ca"]) - float(ba["lddt_ca"])
                    if d_lddt < ANCHOR_LDDT_TARGET_WARN:
                        warnings.append(
                            f"Anchor target {cr['target_id']} lDDT-CA delta {d_lddt:+.4f} < {ANCHOR_LDDT_TARGET_WARN}"
                        )
                if ba.get("tm_score") is not None and ca.get("tm_score") is not None:
                    d_tm = float(ca["tm_score"]) - float(ba["tm_score"])
                    if d_tm < ANCHOR_TM_TARGET_WARN:
                        warnings.append(
                            f"Anchor target {cr['target_id']} TM-score delta {d_tm:+.4f} < {ANCHOR_TM_TARGET_WARN}"
                        )

        # 5. Ligand % < 2.0 A check (top-1 pose).
        if bm["ligand_total"] > 0:
            regressions = 0
            for br, cr in zip(b_targets, c_targets, strict=True):
                if br.get("category") != "protein_ligand" or not (_is_ok(br) and _is_ok(cr)):
                    continue
                b_val = _top1(br).get("ligand_rmsd")
                c_val = _top1(cr).get("ligand_rmsd")
                if (
                    b_val is not None
                    and float(b_val) < LIGAND_SUCCESS_RMSD
                    and (c_val is None or float(c_val) >= LIGAND_SUCCESS_RMSD)
                ):
                    regressions += 1
            max_reg = ANCHOR_LIGAND_MAX_REGRESSIONS if tier == "anchor" else CHALLENGING_LIGAND_MAX_REGRESSIONS
            gates.append(
                GateResult(
                    tier=label,
                    name="Ligand < 2.0 A",
                    passed=regressions <= max_reg,
                    detail=(
                        f"cand={cm['ligand_pass']}/{cm['ligand_total']}, "
                        f"base={bm['ligand_pass']}/{bm['ligand_total']}, "
                        f"regressions={regressions} (max {max_reg})"
                    ),
                )
            )

        # 6. Confidence check (when pTM is present).
        if tier == "anchor" and bm["ptm"] is not None and cm["ptm"] is not None:
            delta_ptm = cm["ptm"] - bm["ptm"]
            gates.append(
                GateResult(
                    tier=label,
                    name="Confidence",
                    passed=delta_ptm >= ANCHOR_PTM_MIN_DELTA,
                    detail=(
                        f"pTM cand={cm['ptm']:.4f}, base={bm['ptm']:.4f}, "
                        f"delta={delta_ptm:+.4f} (threshold >= {ANCHOR_PTM_MIN_DELTA:+.3f})"
                    ),
                )
            )
        elif tier == "challenging" and bm["ptm_minus_tm"] is not None and cm["ptm_minus_tm"] is not None:
            overconf_jump = cm["ptm_minus_tm"] - bm["ptm_minus_tm"]
            gates.append(
                GateResult(
                    tier=label,
                    name="Confidence",
                    passed=overconf_jump <= CHALLENGING_FALSE_CONF_MAX_DELTA,
                    detail=(
                        f"pTM-TM cand={cm['ptm_minus_tm']:+.4f}, base={bm['ptm_minus_tm']:+.4f}, "
                        f"jump={overconf_jump:+.4f} (threshold <= +{CHALLENGING_FALSE_CONF_MAX_DELTA:.3f})"
                    ),
                )
            )

        # 7. Per-target bidirectional shift check (fixed |delta| cutoffs on all-sample means).
        tier_shifts = _find_tier_shifts(b_targets, c_targets, tier)
        shifts.extend(tier_shifts)
        flagged_targets = sorted({s.target_id for s in tier_shifts})
        max_shifts = ANCHOR_SHIFT_MAX_TARGETS if tier == "anchor" else CHALLENGING_SHIFT_MAX_TARGETS
        flagged_list = (
            f" ({', '.join(flagged_targets)}; max {max_shifts})" if flagged_targets else f" (max {max_shifts})"
        )
        gates.append(
            GateResult(
                tier=label,
                name="Per-target |d|",
                passed=len(flagged_targets) <= max_shifts,
                detail=f"{len(flagged_targets)}/{cm['n']} targets flagged{flagged_list}",
            )
        )

    return tuple(gates), tuple(warnings), tuple(shifts)


def evaluate_gates(
    baseline_records: Sequence[Mapping[str, Any]],
    candidate_records: Sequence[Mapping[str, Any]],
) -> tuple[tuple[GateResult, ...], tuple[str, ...]]:
    """Evaluate all Anchor and Challenging threshold checks on matched (target, seed) pairs."""
    gates, warnings, _ = _evaluate_gates_detailed(baseline_records, candidate_records)
    return gates, warnings


def _fmt_mean_std(mean: float | None, std: float | None, digits: int = 3) -> str:
    if mean is None:
        return "-"
    if std is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _fmt_val_std_delta(mean: float | None, std: float | None, delta: float | None, digits: int = 3) -> str:
    if mean is None:
        return f"- ({_fmt_delta(delta, digits)})"
    base_str = f"{mean:.{digits}f}±{std:.{digits}f}" if std is not None else f"{mean:.{digits}f}"
    return f"{base_str} ({_fmt_delta(delta, digits)})"


def render_comparison(
    baseline_records: Sequence[Mapping[str, Any]],
    candidate_records: Sequence[Mapping[str, Any]],
    *,
    baseline_label: str = "baseline",
    candidate_label: str = "candidate",
) -> ComparisonReport:
    """Render Anchor vs. Challenging Markdown tables and check verdict."""
    gates, warnings, shifts = _evaluate_gates_detailed(baseline_records, candidate_records)
    matched_base, matched_cand = _match_records(baseline_records, candidate_records)
    base_targets = _aggregate_by_target(matched_base)
    cand_targets = _aggregate_by_target(matched_cand)
    n_seeds = len({int(r.get("seed", 0)) for r in matched_cand}) if matched_cand else 0

    lines = [
        "# Structural Accuracy Benchmark Report",
        "",
        f"- **Baseline**: `{baseline_label}` ({len(baseline_records)} records)",
        f"- **Candidate**: `{candidate_label}` ({len(candidate_records)} records)",
        f"- **Matched**: {len(cand_targets)} targets x {n_seeds} seed(s) ({len(matched_cand)} records)",
        f"- **Status**: **{'PASS' if all(g.passed for g in gates) else 'FAIL'}**",
        "",
        "## Tier Summary (Top-1 / All-Sample / Oracle Best-5)",
        "",
        "| Tier | N | lDDT-CA (d) | TM-score (d) | All-Sample TM (d) "
        "| Best-5 TM (d) | DockQ (d) | Lig <2A | pTM (pTM-TM) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tier in ("anchor", "challenging"):
        b_tier = [r for r in matched_base if r.get("tier") == tier]
        c_tier = [r for r in matched_cand if r.get("tier") == tier]
        if not c_tier:
            continue
        bm = _tier_metrics(b_tier)
        cm = _tier_metrics(c_tier)
        d_lddt = None if bm["lddt_ca"] is None or cm["lddt_ca"] is None else cm["lddt_ca"] - bm["lddt_ca"]
        d_tm = None if bm["tm_score"] is None or cm["tm_score"] is None else cm["tm_score"] - bm["tm_score"]
        d_all_tm = (
            None
            if bm["tm_score_all"] is None or cm["tm_score_all"] is None
            else cm["tm_score_all"] - bm["tm_score_all"]
        )
        d_b5_tm = (
            None
            if bm["tm_score_best5"] is None or cm["tm_score_best5"] is None
            else cm["tm_score_best5"] - bm["tm_score_best5"]
        )
        d_dq = None if bm["dockq"] is None or cm["dockq"] is None else cm["dockq"] - bm["dockq"]
        lig_col = f"{cm['ligand_pass']}/{cm['ligand_total']}" if cm["ligand_total"] else "-"
        n_col = f"{cm['n']}x{cm['n_seeds']}" if cm["n_seeds"] > 1 else str(cm["n"])
        lines.append(
            f"| {tier.capitalize()} | {n_col} | {_fmt(cm['lddt_ca'])} ({_fmt_delta(d_lddt)}) | "
            f"{_fmt(cm['tm_score'])} ({_fmt_delta(d_tm)}) | "
            f"{_fmt(cm['tm_score_all'])} ({_fmt_delta(d_all_tm)}) | "
            f"{_fmt(cm['tm_score_best5'])} ({_fmt_delta(d_b5_tm)}) | "
            f"{_fmt(cm['dockq'])} ({_fmt_delta(d_dq)}) | {lig_col} | "
            f"{_fmt(cm['ptm'])} ({_fmt_delta(cm['ptm_minus_tm'])}) |"
        )

    lines.extend(
        [
            "",
            "## Checks",
            "",
            "| Tier | Check | Status | Detail |",
            "|---|---|---|---|",
        ]
    )
    for g in gates:
        gate_cell = g.name.replace("|", r"\|")
        lines.append(f"| {g.tier} | {gate_cell} | {'PASS' if g.passed else '**FAIL**'} | {g.detail} |")

    if shifts:
        lines.extend(
            [
                "",
                "## Flagged Per-Target Shifts",
                "",
                "| Tier | Target | Metric | Candidate | Baseline | Delta |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for s in shifts:
            lines.append(
                f"| {s.tier} | `{s.target_id}` | `{s.metric}` | {s.candidate:.3f} | {s.baseline:.3f} | {s.delta:+.3f} |"
            )

    if warnings:
        lines.extend(["", "## Per-Target Warnings", ""])
        for w in warnings:
            lines.append(f"- {w}")

    lines.extend(
        [
            "",
            "## Per-Target Breakdown",
            "",
            "| Target | Tier | Category | lDDT (d) | TM (d) | TM Spread | DockQ (d) | Lig RMSD (d) | pTM | Clashes |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for br, cr in zip(base_targets, cand_targets, strict=True):
        bt, ct = _top1(br), _top1(cr)
        c_spread = (cr.get("all_samples") or {}).get("tm_score_spread")
        d_lddt = (
            None
            if bt.get("lddt_ca") is None or ct.get("lddt_ca") is None
            else float(ct["lddt_ca"]) - float(bt["lddt_ca"])
        )
        d_tm = (
            None
            if bt.get("tm_score") is None or ct.get("tm_score") is None
            else float(ct["tm_score"]) - float(bt["tm_score"])
        )
        d_dq = None if bt.get("dockq") is None or ct.get("dockq") is None else float(ct["dockq"]) - float(bt["dockq"])
        d_lig = (
            None
            if bt.get("ligand_rmsd") is None or ct.get("ligand_rmsd") is None
            else float(ct["ligand_rmsd"]) - float(bt["ligand_rmsd"])
        )
        lines.append(
            f"| `{cr['target_id']}` | {cr.get('tier', '')} | {cr.get('category', '')} | "
            f"{_fmt_val_std_delta(ct.get('lddt_ca'), ct.get('lddt_ca_std'), d_lddt)} | "
            f"{_fmt_val_std_delta(ct.get('tm_score'), ct.get('tm_score_std'), d_tm)} | "
            f"{_fmt(c_spread)} | "
            f"{_fmt(ct.get('dockq'))} ({_fmt_delta(d_dq)}) | "
            f"{_fmt(ct.get('ligand_rmsd'), 2)} ({_fmt_delta(d_lig, 2)}) | "
            f"{_fmt(ct.get('ptm'))} | {ct.get('clash_count', '-')} |"
        )

    return ComparisonReport(markdown="\n".join(lines) + "\n", gates=gates, warnings=warnings, shifts=shifts)


def render_summary(records: Sequence[Mapping[str, Any]], *, label: str = "candidate") -> str:
    """Render a standalone Markdown summary table for a single run."""
    lines = [
        f"# Structural Accuracy Summary (`{label}`)",
        "",
        "| Tier | N | lDDT-CA | TM-score | Best-5 TM | DockQ | Lig <2A | pTM |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tier in ("anchor", "challenging"):
        sub = [r for r in records if r.get("tier") == tier]
        if not sub:
            continue
        m = _tier_metrics(sub)
        lig_col = f"{m['ligand_pass']}/{m['ligand_total']}" if m["ligand_total"] else "-"
        n_col = f"{m['n']}x{m['n_seeds']}" if m["n_seeds"] > 1 else str(m["n"])
        lines.append(
            f"| {tier.capitalize()} | {n_col} | {_fmt_mean_std(m['lddt_ca'], m['lddt_ca_std'])} | "
            f"{_fmt_mean_std(m['tm_score'], m['tm_score_std'])} | "
            f"{_fmt(m['tm_score_best5'])} | {_fmt(m['dockq'])} | {lig_col} | {_fmt(m['ptm'])} |"
        )
    return "\n".join(lines) + "\n"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare accuracy JSONL runs against pass/fail thresholds.")
    parser.add_argument("--baseline", type=Path, default=None, help="Baseline JSONL records path.")
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate JSONL records path.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output Markdown report path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cand_records = load_records(args.candidate)
    if args.baseline is None:
        md = render_summary(cand_records, label=args.candidate.stem)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(md, encoding="utf-8")
        print(md, end="")
        return 0

    base_records = load_records(args.baseline)
    report = render_comparison(
        base_records,
        cand_records,
        baseline_label=args.baseline.stem,
        candidate_label=args.candidate.stem,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report.markdown, encoding="utf-8")
    print(report.markdown, end="")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
