"""Aggregate accuracy Parquet records into Anchor/Challenging Markdown tables and check pass/fail thresholds."""

from __future__ import annotations

import argparse
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mufold_bench._common import parse_csv
from mufold_bench._report import (
    Coverage,
    emit_markdown,
    fmt_float,
    md_gate_table,
    md_table,
    read_filtered_table,
    source_label,
)
from mufold_bench.accuracy.manifest import load_manifest, manifest_sites, supported_targets

_TIER_GATES: dict[str, dict[str, float]] = {
    "anchor": {
        "lddt_ca_all": -0.010,
        "tm_score_all": -0.015,
        "dockq_all": -0.025,
        "ptm": -0.015,
        "ligand_max_reg": 0,
        "shift_max_targets": 0,
    },
    "challenging": {
        "lddt_ca_all": -0.025,
        "tm_score_all": -0.030,
        "dockq_all": -0.050,
        "false_conf_max": 0.050,
        "ligand_max_reg": 1,
        "shift_max_targets": 1,
    },
}
PER_TARGET_SHIFT_MAX_DELTA: dict[str, float] = {"lddt_ca": 0.050, "tm_score": 0.050, "dockq": 0.100}
BIMODAL_MIN_GAP, BIMODAL_MIN_FRAC, BIMODAL_MIN_R2 = 0.10, 0.08, 0.65
BIMODAL_STD_THRESHOLD, BIMODAL_Z_THRESHOLD = 0.035, 2.5
ANCHOR_TARGET_WARN: dict[str, tuple[str, float]] = {"lddt_ca": ("lDDT-CA", -0.030), "tm_score": ("TM-score", -0.040)}
LIGAND_SUCCESS_RMSD = 2.0
CATASTROPHIC_CLASH_THRESHOLD = 50

_SAMPLE_FIELDS = (
    "lddt_ca",
    "tm_score",
    "ca_rmsd",
    "dockq",
    "i_lddt",
    "ligand_rmsd",
    "lddt_pli",
    "clash_count",
    "ptm",
    "iptm",
    "mean_plddt",
)
_SAMPLE_ONLY = frozenset((*_SAMPLE_FIELDS, "sample_idx", "rank"))
type _TierStats = dict[str, tuple[dict[str, Any], dict[str, Any]]]


@dataclass(frozen=True, slots=True)
class GateResult:
    tier: str
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class TargetShift:
    tier: str
    target_id: str
    metric: str
    candidate: float
    baseline: float
    delta: float


@dataclass(frozen=True, slots=True)
class ComparisonReport:
    markdown: str
    gates: tuple[GateResult, ...]
    warnings: tuple[str, ...]
    shifts: tuple[TargetShift, ...] = ()

    @property
    def passed(self) -> bool:
        return all(g.passed for g in self.gates)


def df_to_accuracy_records(df: Any) -> list[dict[str, Any]]:
    """Reconstruct target-seed accuracy records from a sample-level ``ACCURACY_TABLE`` DataFrame."""
    from mufold_bench._store import ACCURACY_TABLE, normalize_df
    from mufold_bench.accuracy.score import primary_rank_key

    norm = normalize_df(df, ACCURACY_TABLE)
    if norm.is_empty():
        return []
    group_cols = ["device", "hpf_backend", "model", "precision", "target_id", "seed"]
    records: list[dict[str, Any]] = []
    for _, grp in norm.group_by(group_cols, maintain_order=True):
        rows = grp.sort("sample_idx").to_dicts()
        first = rows[0]
        rec = {k: v for k, v in first.items() if k not in _SAMPLE_ONLY}
        # The scorer gives a non-finite structure an infinite CA RMSD.
        samples = [
            {**{k: row[k] for k in _SAMPLE_FIELDS}, "finite_coords": row["ca_rmsd"] not in (None, np.inf)}
            for row in rows
        ]
        ranking = [i for _, i in sorted((r["rank"] if r["rank"] is not None else i, i) for i, r in enumerate(rows))]
        cat = str(first.get("category") or "")
        best_idx = max(range(len(samples)), key=lambda i: primary_rank_key(cat, samples[i]))
        rec.update(samples=samples, ranking=ranking, top1=samples[ranking[0]], best5=samples[best_idx])
        records.append(rec)
    return records


def load_records(
    source: str | Path,
    *,
    model: str | None = None,
    precision: str | None = None,
    hpf_backend: str | None = None,
    device: str | None = None,
) -> list[dict[str, Any]]:
    """Load target-seed accuracy records from a Parquet file, HTTPS URL, or ``r2:...`` ref."""
    from mufold_bench._store import ACCURACY_TABLE

    df = read_filtered_table(
        source,
        table=ACCURACY_TABLE,
        filters={"model": model, "precision": precision, "hpf_backend": hpf_backend, "device": device},
        single=("model", "precision", "hpf_backend", "device"),
    )
    return df_to_accuracy_records(df)


def _mean(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(clean)) if clean else None


def _sub(cand: float | None, base: float | None) -> float | None:
    return None if cand is None or base is None else float(cand) - float(base)


def _is_ok(rec: Mapping[str, Any]) -> bool:
    return rec.get("status", "ok") == "ok" and bool(rec.get("top1"))


def _finite_vals(dicts: Sequence[Mapping[str, Any]], key: str) -> list[float]:
    return [float(d[key]) for d in dicts if d.get(key) is not None and np.isfinite(d[key])]


def detect_metric_modes(
    values: Sequence[float],
    *,
    min_gap: float = BIMODAL_MIN_GAP,
    min_frac: float = BIMODAL_MIN_FRAC,
    min_r2: float = BIMODAL_MIN_R2,
) -> tuple[int, float, float]:
    """Exact 1D 2-means split on sorted ``values`` -> ``(n_modes, lower_mean, upper_mean)``."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    if n == 0:
        return 1, 0.0, 0.0
    mean_all = float(np.mean(arr))
    m_min = max(2, int(np.ceil(n * min_frac)))
    if n < 6 or float(arr[-1] - arr[0]) < min_gap or 2 * m_min > n:
        return 1, mean_all, mean_all
    csum, csum2 = np.concatenate(([0.0], np.cumsum(arr))), np.concatenate(([0.0], np.cumsum(arr * arr)))
    best_sse, best_k = float("inf"), -1
    for k in range(m_min, n - m_min + 1):
        s_lo, s2_lo = float(csum[k]), float(csum2[k])
        s_hi, s2_hi = float(csum[n] - s_lo), float(csum2[n] - s2_lo)
        if (sse := (s2_lo - s_lo * s_lo / k) + (s2_hi - s_hi * s_hi / (n - k))) < best_sse:
            best_sse, best_k = sse, k
    if best_k < 0:
        return 1, mean_all, mean_all
    lo_m, hi_m = float(csum[best_k] / best_k), float((csum[n] - csum[best_k]) / (n - best_k))
    r2 = 1.0 - best_sse / max(float(csum2[n] - csum[n] * csum[n] / n), 1e-12)
    return (2, lo_m, hi_m) if (hi_m - lo_m) >= min_gap and r2 >= min_r2 else (1, mean_all, mean_all)


def _sample_metric_stats(per_seed: Sequence[Sequence[float]]) -> tuple[float | None, float, float, int, float | None]:
    """Return ``(mean, std, se, n_modes, upper_mean)`` where ``upper_mean`` is per-seed best-of-k mean."""
    seed_means = [float(np.mean(vs)) for vs in per_seed if vs]
    seed_maxes = [float(np.max(vs)) for vs in per_seed if vs]
    flat = [v for vs in per_seed for v in vs]
    if not seed_means:
        return None, 0.0, 0.0, 1, None
    std_flat = float(np.std(flat, ddof=1)) if len(flat) > 1 else 0.0
    se_seed = float(np.std(seed_means, ddof=1) / np.sqrt(len(seed_means))) if len(seed_means) > 1 else 0.0
    se_flat = std_flat / float(np.sqrt(len(flat))) if len(flat) > 1 else 0.0
    n_modes = detect_metric_modes(flat)[0]
    return float(np.mean(seed_means)), std_flat, max(se_seed, se_flat), n_modes, float(np.mean(seed_maxes))


def _aggregate_by_target(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for rec in records:
        if rec.get("status") != "skipped":
            grouped.setdefault(str(rec["target_id"]), []).append(rec)

    out: list[dict[str, Any]] = []
    for tid, group in grouped.items():
        ok = [r for r in group if _is_ok(r)]
        ref = group[0]
        if not ok:
            out.append({**ref, "status": "error"})
            continue
        t1s, b5s = [r["top1"] for r in ok], [r.get("best5") or r["top1"] for r in ok]
        seed_samples: dict[str, list[list[float]]] = {k: [] for k in PER_TARGET_SHIFT_MAX_DELTA}
        tm_spread: list[float] = []
        for r in ok:
            raw = r.get("samples")
            src = (
                [s for s in raw if isinstance(s, Mapping)]
                if isinstance(raw, Sequence) and not isinstance(raw, str | bytes)
                else []
            ) or [r["top1"]]
            for key in seed_samples:
                if vals := _finite_vals(src, key):
                    seed_samples[key].append(vals)
                    if key == "tm_score" and len(vals) >= 2:
                        tm_spread.append(float(np.std(vals, ddof=1)))

        all_s: dict[str, Any] = {"tm_score_spread": _mean(tm_spread)}
        for key, per_seed in seed_samples.items():
            mean, std_f, se, modes, upper = _sample_metric_stats(per_seed)
            all_s.update(
                {key: mean, f"{key}_std": std_f, f"{key}_se": se, f"{key}_modes": modes, f"{key}_upper": upper}
            )
        out.append(
            {
                "status": "ok" if len(ok) == len(group) else "error",
                "target_id": tid,
                "tier": ref.get("tier"),
                "category": ref.get("category"),
                "top1": {
                    **{
                        k: _mean([m.get(k) for m in t1s])
                        for k in ("lddt_ca", "tm_score", "dockq", "ligand_rmsd", "ptm")
                    },
                    **{
                        f"{k}_std": (float(np.std(vs, ddof=1)) if len(vs := _finite_vals(t1s, k)) > 1 else None)
                        for k in ("lddt_ca", "tm_score")
                    },
                    "clash_count": max((int(m.get("clash_count", 0)) for m in t1s), default=0),
                },
                "best5": {"tm_score": _mean([m.get("tm_score") for m in b5s])},
                "all_samples": all_s,
            }
        )
    return out


def _tier_metrics(
    records: Sequence[Mapping[str, Any]], by_target: Sequence[Mapping[str, Any]] | None = None
) -> dict[str, Any]:
    attempted = [r for r in records if r.get("status") != "skipped"]
    ok_raw = [r for r in attempted if _is_ok(r)]
    t1_raw = [r["top1"] for r in ok_raw]
    finite_ok = all(bool(m.get("finite_coords", True)) for m in t1_raw)
    clash_ok = all(int(m.get("clash_count", 0)) < CATASTROPHIC_CLASH_THRESHOLD for m in t1_raw)

    ok_t = [r for r in (_aggregate_by_target(attempted) if by_target is None else by_target) if _is_ok(r)]
    t1, b5 = [r["top1"] for r in ok_t], [r.get("best5") or r["top1"] for r in ok_t]
    all_s = [r.get("all_samples") or {} for r in ok_t]
    dq_cats = ("multimer", "antibody_antigen")
    lig_t1 = [
        float(m["ligand_rmsd"])
        for r, m in zip(ok_t, t1, strict=True)
        if r.get("category") == "protein_ligand" and m.get("ligand_rmsd") is not None
    ]
    ptm_d = [
        float(m["ptm"]) - float(m["tm_score"]) for m in t1 if m.get("ptm") is not None and m.get("tm_score") is not None
    ]
    return {
        "n": len(ok_t),
        "n_seeds": len({int(r.get("seed", 0)) for r in ok_raw}),
        "n_errors": len(attempted) - len(ok_raw),
        "lddt_ca": _mean([m.get("lddt_ca") for m in t1]),
        "lddt_ca_std": _mean([m.get("lddt_ca_std") for m in t1]),
        "lddt_ca_all": _mean([m.get("lddt_ca") for m in all_s]),
        "tm_score": _mean([m.get("tm_score") for m in t1]),
        "tm_score_std": _mean([m.get("tm_score_std") for m in t1]),
        "tm_score_all": _mean([m.get("tm_score") for m in all_s]),
        "tm_score_best5": _mean([m.get("tm_score") for m in b5]),
        "dockq": _mean([m.get("dockq") for r, m in zip(ok_t, t1, strict=True) if r.get("category") in dq_cats]),
        "dockq_all": _mean([m.get("dockq") for r, m in zip(ok_t, all_s, strict=True) if r.get("category") in dq_cats]),
        "ligand_pass": sum(v < LIGAND_SUCCESS_RMSD for v in lig_t1),
        "ligand_total": len(lig_t1),
        "ptm": _mean([m.get("ptm") for m in t1]),
        "ptm_minus_tm": _mean(ptm_d),
        "sanity_pass": len(ok_raw) == len(attempted) and finite_ok and clash_ok,
        "finite_ok": finite_ok,
        "clash_ok": clash_ok,
    }


def _match_records(
    baseline: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]]
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    b_map = {(str(r["target_id"]), int(r.get("seed", 0))): r for r in baseline}
    c_map = {(str(r["target_id"]), int(r.get("seed", 0))): r for r in candidate}
    keys = [
        k for k in b_map if k in c_map and b_map[k].get("status") != "skipped" and c_map[k].get("status") != "skipped"
    ]
    return [b_map[k] for k in keys], [c_map[k] for k in keys]


def _find_tier_shifts(
    b_targets: Sequence[Mapping[str, Any]],
    c_targets: Sequence[Mapping[str, Any]],
    tier: str,
    *,
    sites_by_target: Mapping[str, int] | None = None,
) -> tuple[list[TargetShift], list[str]]:
    """Mode-aware per-target shift check: bidirectional on unimodal targets, asymmetric on bimodal/multi-site."""
    label, sites_map = tier.capitalize(), (manifest_sites() if sites_by_target is None else sites_by_target)
    shifts: list[TargetShift] = []
    notes: list[str] = []
    for br, cr in zip(b_targets, c_targets, strict=True):
        if not (_is_ok(br) and _is_ok(cr)):
            continue
        tid = str(cr["target_id"])
        sites_hint = int(sites_map.get(tid, 1))
        b_all, c_all = br.get("all_samples") or {}, cr.get("all_samples") or {}
        for metric, cutoff in PER_TARGET_SHIFT_MAX_DELTA.items():
            bv, cv = b_all.get(metric), c_all.get(metric)
            if bv is None or cv is None or abs(delta := float(cv) - float(bv)) <= cutoff:
                continue
            b_modes, c_modes = int(b_all.get(f"{metric}_modes", 1)), int(c_all.get(f"{metric}_modes", 1))
            se_diff = float(np.hypot(float(b_all.get(f"{metric}_se", 0.0)), float(c_all.get(f"{metric}_se", 0.0))))
            b_upper, c_upper = b_all.get(f"{metric}_upper"), c_all.get(f"{metric}_upper")
            if delta > cutoff:
                if sites_hint > 1 or b_modes >= 2 or c_modes >= 2:
                    notes.append(
                        f"{label} multi-site target {tid} {metric} improved {delta:+.4f} "
                        f"(cand={float(cv):.3f}, base={float(bv):.3f})"
                    )
                    continue
            else:
                # Only baseline multimodality grants downward bimodal variance forgiveness.
                b_std = float(b_all.get(f"{metric}_std", 0.0))
                base_bi = b_modes >= 2 or (sites_hint > 1 and b_std >= BIMODAL_STD_THRESHOLD)
                upper_lost = b_upper is not None and c_upper is not None and (float(c_upper) - float(b_upper)) < -cutoff
                sig_drop = delta < -max(cutoff, BIMODAL_Z_THRESHOLD * se_diff)
                if base_bi and not upper_lost and not sig_drop:
                    notes.append(
                        f"{label} multi-site target {tid} {metric} delta {delta:+.4f} within bimodal variance "
                        f"(SE={se_diff:.3f}, upper={fmt_float(c_upper)} vs {fmt_float(b_upper)})"
                    )
                    continue
            shifts.append(TargetShift(label, tid, metric, float(cv), float(bv), delta))
    return shifts, notes


def _evaluate_gates(
    matched_base: Sequence[Mapping[str, Any]], matched_cand: Sequence[Mapping[str, Any]]
) -> tuple[tuple[GateResult, ...], tuple[str, ...], tuple[TargetShift, ...], _TierStats]:
    gates: list[GateResult] = []
    warnings: list[str] = []
    shifts: list[TargetShift] = []
    tier_stats: _TierStats = {}

    for tier in ("anchor", "challenging"):
        b_tier = [r for r in matched_base if r.get("tier") == tier]
        c_tier = [r for r in matched_cand if r.get("tier") == tier]
        if not b_tier:
            continue
        b_t, c_t = _aggregate_by_target(b_tier), _aggregate_by_target(c_tier)
        bm, cm = _tier_metrics(b_tier, b_t), _tier_metrics(c_tier, c_t)
        tier_stats[tier] = (bm, cm)
        label, cfg = tier.capitalize(), _TIER_GATES[tier]

        def add(name: str, ok: bool, detail: str, *, _lbl: str = label) -> None:
            gates.append(GateResult(_lbl, name, ok, detail))

        add(
            "Finite coords & clashes",
            bool(cm["sanity_pass"]),
            f"errors={cm['n_errors']}, finite={cm['finite_ok']}, "
            f"clashes<{CATASTROPHIC_CLASH_THRESHOLD}={cm['clash_ok']}",
        )
        mean_specs = (
            ("All-sample lDDT-CA", "lddt_ca_all"),
            ("All-sample TM-score", "tm_score_all"),
            ("All-sample DockQ", "dockq_all"),
        )
        for name, key in mean_specs:
            if (delta := _sub(cm[key], bm[key])) is not None:
                thr = cfg[key]
                add(
                    name,
                    delta >= thr,
                    f"cand={cm[key]:.4f}, base={bm[key]:.4f}, delta={delta:+.4f} (threshold >= {thr:+.3f})",
                )

        if tier == "anchor":
            for br, cr in zip(b_t, c_t, strict=True):
                if _is_ok(br) and _is_ok(cr):
                    ba, ca = br.get("all_samples") or {}, cr.get("all_samples") or {}
                    for k, (mname, warn_thr) in ANCHOR_TARGET_WARN.items():
                        if (d := _sub(ca.get(k), ba.get(k))) is not None and d < warn_thr:
                            warnings.append(f"Anchor target {cr['target_id']} {mname} delta {d:+.4f} < {warn_thr}")

        if bm["ligand_total"] > 0:
            regs = sum(
                1
                for br, cr in zip(b_t, c_t, strict=True)
                if br.get("category") == "protein_ligand"
                and _is_ok(br)
                and _is_ok(cr)
                and (bv := br["top1"].get("ligand_rmsd")) is not None
                and float(bv) < LIGAND_SUCCESS_RMSD
                and ((cv := cr["top1"].get("ligand_rmsd")) is None or float(cv) >= LIGAND_SUCCESS_RMSD)
            )
            max_reg = int(cfg["ligand_max_reg"])
            add(
                "Ligand < 2.0 A",
                regs <= max_reg,
                f"cand={cm['ligand_pass']}/{cm['ligand_total']}, base={bm['ligand_pass']}/{bm['ligand_total']}, "
                f"regressions={regs} (max {max_reg})",
            )

        if tier == "anchor" and (d_ptm := _sub(cm["ptm"], bm["ptm"])) is not None:
            add(
                "Confidence",
                d_ptm >= cfg["ptm"],
                f"pTM cand={cm['ptm']:.4f}, base={bm['ptm']:.4f}, delta={d_ptm:+.4f} (threshold >= {cfg['ptm']:+.3f})",
            )
        elif tier == "challenging" and (jump := _sub(cm["ptm_minus_tm"], bm["ptm_minus_tm"])) is not None:
            add(
                "Confidence",
                jump <= cfg["false_conf_max"],
                f"pTM-TM cand={cm['ptm_minus_tm']:+.4f}, base={bm['ptm_minus_tm']:+.4f}, "
                f"jump={jump:+.4f} (threshold <= +{cfg['false_conf_max']:.3f})",
            )

        t_shifts, t_notes = _find_tier_shifts(b_t, c_t, tier)
        shifts.extend(t_shifts)
        warnings.extend(t_notes)
        flagged, max_s = sorted({s.target_id for s in t_shifts}), int(cfg["shift_max_targets"])
        suffix = f" ({', '.join(flagged)}; max {max_s})" if flagged else f" (max {max_s})"
        add("Per-target |d|", len(flagged) <= max_s, f"{len(flagged)}/{cm['n']} targets flagged{suffix}")

    return tuple(gates), tuple(warnings), tuple(shifts), tier_stats


def _coverage(
    records: Sequence[Mapping[str, Any]], targets: Collection[str], seed_source: Sequence[Mapping[str, Any]]
) -> Coverage:
    """Every target is expected for every seed that ``seed_source`` scored at least once."""
    seeds = sorted({int(r.get("seed", 0)) for r in seed_source})
    finished = {(str(r["target_id"]), int(r.get("seed", 0))) for r in records if _is_ok(r)}
    return Coverage.of(((t, s) for t in targets for s in seeds), finished)


def _fmt_std_delta(ct: Mapping[str, Any], bt: Mapping[str, Any], key: str, digits: int = 3) -> str:
    mean, std = ct.get(key), ct.get(f"{key}_std")
    base = "-" if mean is None else (f"{mean:.{digits}f}±{std:.{digits}f}" if std is not None else f"{mean:.{digits}f}")
    return f"{base} ({fmt_float(_sub(mean, bt.get(key)), digits, signed=True)})"


def render_comparison(
    baseline_records: Sequence[Mapping[str, Any]],
    candidate_records: Sequence[Mapping[str, Any]],
    *,
    targets: Collection[str] | None = None,
    baseline_label: str = "baseline",
    candidate_label: str = "candidate",
) -> ComparisonReport:
    """Render Anchor vs. Challenging Markdown tables and check verdict. ``targets`` defaults to the baseline's."""
    if targets is None:
        targets = list(dict.fromkeys(str(r["target_id"]) for r in baseline_records))
    baseline_records = [r for r in baseline_records if r["target_id"] in targets]
    candidate_records = [r for r in candidate_records if r["target_id"] in targets]
    matched_base, matched_cand = _match_records(baseline_records, candidate_records)
    gates, warnings, shifts, tier_stats = _evaluate_gates(matched_base, matched_cand)
    for role, records in (("Baseline", baseline_records), ("Candidate", candidate_records)):
        coverage = _coverage(records, targets, candidate_records or baseline_records)
        gates = (GateResult("All", f"{role} coverage", coverage.complete, str(coverage)), *gates)
    base_targets, cand_targets = _aggregate_by_target(matched_base), _aggregate_by_target(matched_cand)
    n_seeds = len({int(r.get("seed", 0)) for r in matched_cand}) if matched_cand else 0

    tier_rows = []
    for tier in ("anchor", "challenging"):
        if tier not in tier_stats:
            continue
        bm, cm = tier_stats[tier]
        n_col = f"{cm['n']}x{cm['n_seeds']}" if cm["n_seeds"] > 1 else str(cm["n"])
        lig_col = f"{cm['ligand_pass']}/{cm['ligand_total']}" if cm["ligand_total"] else "-"
        cols = [
            f"{fmt_float(cm[k])} ({fmt_float(_sub(cm[k], bm[k]), signed=True)})"
            for k in ("lddt_ca", "tm_score", "tm_score_all", "tm_score_best5", "dockq")
        ]
        tier_rows.append(
            [
                tier.capitalize(),
                n_col,
                *cols,
                lig_col,
                f"{fmt_float(cm['ptm'])} ({fmt_float(cm['ptm_minus_tm'], signed=True)})",
            ]
        )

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
        *md_table(
            (
                "Tier",
                "N:",
                "lDDT-CA (d):",
                "TM-score (d):",
                "All-Sample TM (d):",
                "Best-5 TM (d):",
                "DockQ (d):",
                "Lig <2A:",
                "pTM (pTM-TM):",
            ),
            tier_rows,
        ),
        "",
        "## Checks",
        "",
        *md_gate_table("Tier", gates),
    ]
    if shifts:
        lines.extend(
            [
                "",
                "## Flagged Per-Target Shifts",
                "",
                *md_table(
                    ("Tier", "Target", "Metric", "Candidate:", "Baseline:", "Delta:"),
                    [
                        [
                            s.tier,
                            f"`{s.target_id}`",
                            f"`{s.metric}`",
                            f"{s.candidate:.3f}",
                            f"{s.baseline:.3f}",
                            f"{s.delta:+.3f}",
                        ]
                        for s in shifts
                    ],
                ),
            ]
        )
    if warnings:
        lines.extend(["", "## Per-Target Warnings", "", *(f"- {w}" for w in warnings)])

    target_rows = []
    for br, cr in zip(base_targets, cand_targets, strict=True):
        bt, ct = br.get("top1") or {}, cr.get("top1") or {}
        c_spread = (cr.get("all_samples") or {}).get("tm_score_spread")
        dq_s = f"{fmt_float(ct.get('dockq'))} ({fmt_float(_sub(ct.get('dockq'), bt.get('dockq')), signed=True)})"
        d_lig = fmt_float(_sub(ct.get("ligand_rmsd"), bt.get("ligand_rmsd")), 2, signed=True)
        lig_s = f"{fmt_float(ct.get('ligand_rmsd'), 2)} ({d_lig})"
        target_rows.append(
            [
                f"`{cr['target_id']}`",
                str(cr.get("tier", "")),
                str(cr.get("category", "")),
                _fmt_std_delta(ct, bt, "lddt_ca"),
                _fmt_std_delta(ct, bt, "tm_score"),
                fmt_float(c_spread),
                dq_s,
                lig_s,
                fmt_float(ct.get("ptm")),
                str(ct.get("clash_count", "-")),
            ]
        )
    lines.extend(
        [
            "",
            "## Per-Target Breakdown",
            "",
            *md_table(
                (
                    "Target",
                    "Tier",
                    "Category",
                    "lDDT (d):",
                    "TM (d):",
                    "TM Spread:",
                    "DockQ (d):",
                    "Lig RMSD (d):",
                    "pTM:",
                    "Clashes:",
                ),
                target_rows,
            ),
        ]
    )
    return ComparisonReport(markdown="\n".join(lines) + "\n", gates=gates, warnings=warnings, shifts=shifts)


def render_summary(records: Sequence[Mapping[str, Any]], *, targets: Collection[str], label: str = "candidate") -> str:
    """Render a standalone Markdown summary table for a single run."""
    rows, records = [], [r for r in records if r["target_id"] in targets]
    for tier in ("anchor", "challenging"):
        if not (sub := [r for r in records if r.get("tier") == tier]):
            continue
        m = _tier_metrics(sub)
        n_col = f"{m['n']}x{m['n_seeds']}" if m["n_seeds"] > 1 else str(m["n"])
        lig_col = f"{m['ligand_pass']}/{m['ligand_total']}" if m["ligand_total"] else "-"
        lddt = fmt_float(m["lddt_ca"]) if m["lddt_ca_std"] is None else f"{m['lddt_ca']:.3f} ± {m['lddt_ca_std']:.3f}"
        tm = fmt_float(m["tm_score"]) if m["tm_score_std"] is None else f"{m['tm_score']:.3f} ± {m['tm_score_std']:.3f}"
        rows.append(
            [
                tier.capitalize(),
                n_col,
                lddt,
                tm,
                fmt_float(m["tm_score_best5"]),
                fmt_float(m["dockq"]),
                lig_col,
                fmt_float(m["ptm"]),
            ]
        )
    lines = [
        f"# Structural Accuracy Summary (`{label}`)",
        "",
        f"- **Coverage**: {_coverage(records, targets, records)}",
        "",
        *md_table(("Tier", "N:", "lDDT-CA:", "TM-score:", "Best-5 TM:", "DockQ:", "Lig <2A:", "pTM:"), rows),
    ]
    return "\n".join(lines) + "\n"


def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(description="Compare accuracy Parquet tables against pass/fail thresholds.")
    p.add_argument("--baseline", type=str, default=None)
    p.add_argument("--candidate", type=str, required=True)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--suite", choices=("smoke", "full"), default="full", help="Targets the run must have scored.")
    p.add_argument("--targets", type=str, default=None, help="Comma-separated target IDs, instead of --suite.")
    p.add_argument("--precision", type=str, default=None)
    p.add_argument("--baseline-precision", type=str, default=None)
    p.add_argument("--baseline-device", type=str, default=None)
    p.add_argument("--hpf-backend", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cand = load_records(
        args.candidate, model=args.model, precision=args.precision, hpf_backend=args.hpf_backend, device=args.device
    )
    cand_label = source_label(args.candidate, args.model, args.precision)
    model = cand[0]["model"] if cand else args.model or ""
    selected = load_manifest().select(suite=args.suite, targets=parse_csv(args.targets) or None)
    targets = [t.target_id for t in supported_targets(model, selected)]
    if args.baseline is None:
        md, rc = render_summary(cand, targets=targets, label=cand_label), 0
    else:
        base_prec = args.baseline_precision or args.precision
        base = load_records(args.baseline, model=model, precision=base_prec, device=args.baseline_device)
        rep = render_comparison(
            base,
            cand,
            targets=targets,
            baseline_label=source_label(args.baseline, args.model, base_prec),
            candidate_label=cand_label,
        )
        md, rc = rep.markdown, (0 if rep.passed else 1)
    emit_markdown(md, args.out)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
