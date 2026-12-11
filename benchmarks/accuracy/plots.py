"""Generate reproducible Vega-Lite v5 diagnostic plots from accuracy JSONL records.

Zero extra dependencies at import time (stdlib + NumPy only). Always writes pure
Vega-Lite v5 ``.vl.json`` specs, and renders high-DPI ``.png`` files when
``vl-convert-python`` is available::

    uv run --with vl-convert-python python -m benchmarks.accuracy.plots \\
        --records-dir benchmarks/accuracy/records \\
        --out-dir /tmp/accuracy_plots
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

VEGA_LITE_SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"

MODELS_WITH_UPSTREAM: tuple[str, ...] = (
    "boltz2",
    "esmfold2:fast",
    "esmfold2",
    "opendde2",
    "mol1",
    "promera",
    "bioemu2",
)
ALL_MUFOLD_MODELS: tuple[str, ...] = (*MODELS_WITH_UPSTREAM, "protenix2")
PRECISIONS: tuple[str, ...] = ("fp32", "bf16")

CATEGORY_ORDER: tuple[str, ...] = (
    "monomer",
    "multimer",
    "antibody_antigen",
    "protein_ligand",
    "protein_nucleic",
)
CATEGORY_DISPLAY: dict[str, str] = {
    "monomer": "Monomer",
    "multimer": "Multimer",
    "antibody_antigen": "Antibody-Antigen",
    "protein_ligand": "Protein-Ligand",
    "protein_nucleic": "Protein-Nucleic",
}
CATEGORY_SHORT: dict[str, str] = {
    "monomer": "mono",
    "multimer": "multi",
    "antibody_antigen": "Ab-Ag",
    "protein_ligand": "lig",
    "protein_nucleic": "nuc",
}
CATEGORY_COLORS: dict[str, str] = {
    "monomer": "#2563eb",
    "multimer": "#ea580c",
    "antibody_antigen": "#dc2626",
    "protein_ligand": "#059669",
    "protein_nucleic": "#7c3aed",
}

DIAGNOSTIC_TARGETS: tuple[str, ...] = (
    "1omp",
    "1brs",
    "35aw",
    "11uz",
    "1vfb",
    "1dqj",
    "9yio",
    "9rvp",
)
DIAGNOSTIC_MODELS: tuple[str, ...] = ("opendde2", "mol1", "promera", "boltz2")
DIAGNOSTIC_MODEL_LABELS: dict[str, str] = {
    "opendde2": "opendde2",
    "mol1": "mol1",
    "promera": "promera",
    "boltz2": "boltz2 (control)",
}

# Regression gate thresholds mirrored from report.py (kept local so plots.py is standalone).
ANCHOR_LDDT_TARGET_WARN = -0.030
ANCHOR_TM_TARGET_WARN = -0.040
CATASTROPHIC_CLASH_THRESHOLD = 50

FONT_STACK = "Helvetica Neue, Arial, sans-serif"

RecordIndex = dict[tuple[str, str, str], list[dict[str, Any]]]


def _base_config() -> dict[str, Any]:
    return {
        "background": "white",
        "font": FONT_STACK,
        "view": {"stroke": "#d1d5db", "strokeWidth": 0.8},
        "title": {
            "font": FONT_STACK,
            "fontSize": 15,
            "fontWeight": "bold",
            "color": "#111827",
            "subtitleFont": FONT_STACK,
            "subtitleFontSize": 11.5,
            "subtitleColor": "#4b5563",
            "subtitlePadding": 5,
            "anchor": "start",
            "offset": 12,
        },
        "axis": {
            "labelFont": FONT_STACK,
            "titleFont": FONT_STACK,
            "labelColor": "#374151",
            "titleColor": "#111827",
            "labelFontSize": 10,
            "titleFontSize": 11,
            "titleFontWeight": 600,
            "gridColor": "#e5e7eb",
            "domainColor": "#9ca3af",
            "tickColor": "#9ca3af",
        },
        "header": {
            "labelFont": FONT_STACK,
            "titleFont": FONT_STACK,
            "labelColor": "#111827",
            "titleColor": "#111827",
            "labelFontSize": 11,
            "labelFontWeight": 600,
            "titleFontSize": 11,
            "titleFontWeight": 600,
        },
        "legend": {
            "labelFont": FONT_STACK,
            "titleFont": FONT_STACK,
            "labelColor": "#374151",
            "titleColor": "#111827",
            "labelFontSize": 10.5,
            "titleFontSize": 10.5,
            "titleFontWeight": 600,
        },
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read newline-delimited JSON records from ``path``."""
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text:
            out.append(json.loads(text))
    return out


def load_record_index(records_dir: Path) -> RecordIndex:
    """Index all ``mufold_*.jsonl`` and ``upstream_*.jsonl`` files by ``(source, model, precision)``."""
    index: RecordIndex = {}
    for path in sorted(records_dir.glob("*.jsonl")):
        if path.name.startswith("mufold_"):
            source = "mufold"
        elif path.name.startswith("upstream_"):
            source = "upstream"
        else:
            continue
        records = load_jsonl(path)
        if not records or "model" not in records[0] or "precision" not in records[0]:
            continue
        model = str(records[0]["model"])
        precision = str(records[0]["precision"])
        index[(source, model, precision)] = records
    return index


def _is_ok(rec: Mapping[str, Any]) -> bool:
    return rec.get("status", "ok") == "ok" and bool(rec.get("top1"))


def _primary_metric_for_category(category: str) -> tuple[str, str]:
    """Return ``(json_key, short_label)`` for the primary accuracy metric of a category."""
    if category in ("multimer", "antibody_antigen"):
        return ("dockq", "DockQ")
    return ("tm_score", "TM")


def _aggregate_targets(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute per-target 5-seed summary statistics from raw records."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for rec in records:
        if not _is_ok(rec):
            continue
        grouped.setdefault(str(rec["target_id"]), []).append(rec)

    out: dict[str, dict[str, Any]] = {}
    for tid, grp in grouped.items():
        ref = grp[0]
        top1s = [r["top1"] for r in grp]

        def _mean_std(key: str, rows: list[Mapping[str, Any]] = top1s) -> tuple[float | None, float | None]:
            vals = [float(d[key]) for d in rows if d.get(key) is not None and np.isfinite(d[key])]
            if not vals:
                return None, None
            mean = float(np.mean(vals))
            sd = float(np.std(vals, ddof=0)) if len(vals) > 1 else 0.0
            return mean, sd

        tm_mean, tm_sd = _mean_std("tm_score")
        lddt_mean, lddt_sd = _mean_std("lddt_ca")
        dockq_mean, dockq_sd = _mean_std("dockq")
        out[tid] = {
            "target_id": tid,
            "tier": str(ref.get("tier", "")),
            "category": str(ref.get("category", "")),
            "tm_mean": tm_mean,
            "tm_sd": tm_sd,
            "lddt_mean": lddt_mean,
            "lddt_sd": lddt_sd,
            "dockq_mean": dockq_mean,
            "dockq_sd": dockq_sd,
            "max_clash": max(int(d.get("clash_count", 0)) for d in top1s),
            "n_seeds": len(grp),
        }
    return out


def _top1_sample_index(rec: Mapping[str, Any]) -> int:
    """Return index into ``rec['samples']`` corresponding to ``rec['top1']``."""
    samples = rec.get("samples") or []
    ranking = rec.get("ranking")
    if ranking:
        idx = int(ranking[0])
        if 0 <= idx < len(samples):
            return idx
    top1 = rec.get("top1")
    for idx, sample in enumerate(samples):
        if sample == top1:
            return idx
    return 0


def _place_scatter_labels(
    outliers: list[dict[str, Any]],
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    panel_w: float,
    panel_h: float,
) -> list[dict[str, Any]]:
    """Compute collision-free data-space label coordinates for outlier points in one facet."""
    if not outliers:
        return []

    sx = panel_w / (x_max - x_min)
    sy = panel_h / (y_max - y_min)

    placed: list[dict[str, Any]] = []
    # Sort bottom-to-top so vertical nudging resolves clusters cleanly.
    for row in sorted(outliers, key=lambda r: (r["mu_tm"], r["up_tm"])):
        px = (row["up_tm"] - x_min) * sx
        py = (y_max - row["mu_tm"]) * sy  # screen y grows downward
        above = row["mu_tm"] >= row["up_tm"]

        # Place above-diagonal labels toward upper-left, below-diagonal toward lower-right.
        lx = px - 14.0 if above else px + 14.0
        ly = py - 9.0 if above else py + 11.0
        # Keep inside panel margins; nudge away from dense top-right corner.
        lx = float(np.clip(lx, 18.0, panel_w - 18.0))
        ly = float(np.clip(ly, 10.0, panel_h - 8.0))
        if row["up_tm"] > 0.84 and not above:
            lx = min(lx, px - 15.0)
        placed.append(
            {
                "row": row,
                "px": px,
                "py": py,
                "lx": lx,
                "ly": ly,
            }
        )

    # Iteratively repel overlapping label boxes (approx 30px wide x 12px tall).
    min_dx = 30.0
    min_dy = 12.0
    for _ in range(40):
        moved = False
        for i in range(len(placed)):
            for j in range(i + 1, len(placed)):
                a, b = placed[i], placed[j]
                dx = b["lx"] - a["lx"]
                dy = b["ly"] - a["ly"]
                if abs(dx) < min_dx and abs(dy) < min_dy:
                    push_y = 0.5 * (min_dy - abs(dy)) + 1.0
                    if dy >= 0:
                        a["ly"] = float(np.clip(a["ly"] - push_y, 9.0, panel_h - 8.0))
                        b["ly"] = float(np.clip(b["ly"] + push_y, 9.0, panel_h - 8.0))
                    else:
                        a["ly"] = float(np.clip(a["ly"] + push_y, 9.0, panel_h - 8.0))
                        b["ly"] = float(np.clip(b["ly"] - push_y, 9.0, panel_h - 8.0))
                    # Also nudge horizontally away from the diagonal if still tight.
                    if abs(b["ly"] - a["ly"]) < min_dy * 0.9:
                        push_x = 4.0
                        if dx >= 0:
                            a["lx"] = float(np.clip(a["lx"] - push_x, 16.0, panel_w - 16.0))
                            b["lx"] = float(np.clip(b["lx"] + push_x, 16.0, panel_w - 16.0))
                        else:
                            a["lx"] = float(np.clip(a["lx"] + push_x, 16.0, panel_w - 16.0))
                            b["lx"] = float(np.clip(b["lx"] - push_x, 16.0, panel_w - 16.0))
                    moved = True
        if not moved:
            break

    result: list[dict[str, Any]] = []
    for item in placed:
        row = item["row"]
        dist = float(np.hypot(item["lx"] - item["px"], item["ly"] - item["py"]))
        label_x = x_min + item["lx"] / sx
        label_y = y_max - item["ly"] / sy
        result.append(
            {
                **row,
                "label_x": round(label_x, 4),
                "label_y": round(label_y, 4),
                "show_leader": dist > 17.0,
            }
        )
    return result


def build_parity_scatter_spec(index: RecordIndex) -> dict[str, Any]:
    """Chart 1: Faceted mufold vs upstream 5-seed mean TM-score parity scatter."""
    x_min, x_max = 0.12, 1.02
    y_min, y_max = 0.12, 1.02
    panel_w, panel_h = 172.0, 172.0

    rows: list[dict[str, Any]] = []
    for prec in PRECISIONS:
        for model in MODELS_WITH_UPSTREAM:
            mu_recs = index.get(("mufold", model, prec))
            up_recs = index.get(("upstream", model, prec))
            if not mu_recs or not up_recs:
                continue
            mu_agg = _aggregate_targets(mu_recs)
            up_agg = _aggregate_targets(up_recs)

            panel_points: list[dict[str, Any]] = []
            panel_outliers: list[dict[str, Any]] = []
            for tid in sorted(set(mu_agg) & set(up_agg)):
                m_row, u_row = mu_agg[tid], up_agg[tid]
                if m_row["tm_mean"] is None or u_row["tm_mean"] is None:
                    continue
                up_tm = float(u_row["tm_mean"])
                mu_tm = float(m_row["tm_mean"])
                up_sd = float(u_row["tm_sd"] or 0.0)
                mu_sd = float(m_row["tm_sd"] or 0.0)
                delta = mu_tm - up_tm
                is_outlier = abs(delta) > 0.03
                cat = m_row["category"]
                pt = {
                    "model": model,
                    "precision": prec,
                    "target_id": tid,
                    "category": CATEGORY_DISPLAY.get(cat, cat),
                    "tier": m_row["tier"],
                    "up_tm": round(up_tm, 4),
                    "mu_tm": round(mu_tm, 4),
                    "up_lo": round(max(x_min, up_tm - up_sd), 4),
                    "up_hi": round(min(1.0, up_tm + up_sd), 4),
                    "mu_lo": round(max(y_min, mu_tm - mu_sd), 4),
                    "mu_hi": round(min(1.0, mu_tm + mu_sd), 4),
                    "delta": round(delta, 4),
                    "is_outlier": is_outlier,
                    "label_text": "",
                    "label_x": round(up_tm, 4),
                    "label_y": round(mu_tm, 4),
                    "show_leader": False,
                }
                panel_points.append(pt)
                if is_outlier:
                    panel_outliers.append(pt)

            labeled = {
                r["target_id"]: r
                for r in _place_scatter_labels(
                    panel_outliers,
                    x_min=x_min,
                    x_max=x_max,
                    y_min=y_min,
                    y_max=y_max,
                    panel_w=panel_w,
                    panel_h=panel_h,
                )
            }
            for pt in panel_points:
                if pt["target_id"] in labeled:
                    placed = labeled[pt["target_id"]]
                    pt["label_text"] = pt["target_id"]
                    pt["label_x"] = placed["label_x"]
                    pt["label_y"] = placed["label_y"]
                    pt["show_leader"] = placed["show_leader"]
                rows.append(pt)

    cat_domain = [CATEGORY_DISPLAY[c] for c in CATEGORY_ORDER]
    cat_range = [CATEGORY_COLORS[c] for c in CATEGORY_ORDER]
    ticks = [0.2, 0.4, 0.6, 0.8, 1.0]

    diag_data = [{"x": x_min, "y": y_min}, {"x": 1.0, "y": 1.0}]
    band_hi_data = [{"x": x_min, "y": x_min + 0.03}, {"x": 0.97, "y": 1.0}]
    band_lo_data = [{"x": x_min + 0.03, "y": x_min}, {"x": 1.0, "y": 0.97}]

    return {
        "$schema": VEGA_LITE_SCHEMA,
        "title": {
            "text": "mufold vs. Upstream Parity: Per-Target 5-Seed Mean TM-Score",
            "subtitle": (
                "Error bars show +/-1 SD across 5 seeds; dashed diagonal is y = x "
                "(dotted guides at +/-0.03); outliers with |mufold - upstream| > 0.03 are labeled"
            ),
        },
        "data": {"values": rows},
        "facet": {
            "row": {
                "field": "precision",
                "type": "nominal",
                "sort": list(PRECISIONS),
                "title": None,
                "header": {"labelFontSize": 12, "labelFontWeight": "bold", "labelAngle": 0, "labelPadding": 8},
            },
            "column": {
                "field": "model",
                "type": "nominal",
                "sort": list(MODELS_WITH_UPSTREAM),
                "title": None,
                "header": {"labelFontSize": 11.5, "labelFontWeight": "bold", "labelPadding": 6},
            },
        },
        "spacing": {"row": 14, "column": 10},
        "spec": {
            "width": panel_w,
            "height": panel_h,
            "layer": [
                {
                    "data": {"values": band_hi_data},
                    "mark": {"type": "line", "color": "#d1d5db", "strokeDash": [2, 3], "strokeWidth": 0.9},
                    "encoding": {
                        "x": {"field": "x", "type": "quantitative", "scale": {"domain": [x_min, x_max]}},
                        "y": {"field": "y", "type": "quantitative", "scale": {"domain": [y_min, y_max]}},
                    },
                },
                {
                    "data": {"values": band_lo_data},
                    "mark": {"type": "line", "color": "#d1d5db", "strokeDash": [2, 3], "strokeWidth": 0.9},
                    "encoding": {
                        "x": {"field": "x", "type": "quantitative"},
                        "y": {"field": "y", "type": "quantitative"},
                    },
                },
                {
                    "data": {"values": diag_data},
                    "mark": {"type": "line", "color": "#6b7280", "strokeDash": [4, 3], "strokeWidth": 1.1},
                    "encoding": {
                        "x": {"field": "x", "type": "quantitative"},
                        "y": {"field": "y", "type": "quantitative"},
                    },
                },
                {
                    "mark": {"type": "rule", "strokeWidth": 1.0},
                    "encoding": {
                        "x": {
                            "field": "up_lo",
                            "type": "quantitative",
                            "scale": {"domain": [x_min, x_max]},
                            "axis": {"title": "Upstream TM-score", "values": ticks, "format": ".1f"},
                        },
                        "x2": {"field": "up_hi"},
                        "y": {
                            "field": "mu_tm",
                            "type": "quantitative",
                            "scale": {"domain": [y_min, y_max]},
                            "axis": {"title": "mufold TM-score", "values": ticks, "format": ".1f"},
                        },
                        "opacity": {"value": 0.45},
                        "color": {
                            "field": "category",
                            "type": "nominal",
                            "scale": {"domain": cat_domain, "range": cat_range},
                            "legend": {
                                "title": "Target category",
                                "orient": "bottom",
                                "direction": "horizontal",
                                "symbolType": "circle",
                                "symbolOpacity": 1.0,
                                "symbolSize": 90,
                                "symbolStrokeWidth": 0,
                            },
                        },
                    },
                },
                {
                    "mark": {"type": "rule", "strokeWidth": 1.0},
                    "encoding": {
                        "x": {"field": "up_tm", "type": "quantitative"},
                        "y": {"field": "mu_lo", "type": "quantitative"},
                        "y2": {"field": "mu_hi"},
                        "opacity": {"value": 0.45},
                        "color": {
                            "field": "category",
                            "type": "nominal",
                            "scale": {"domain": cat_domain, "range": cat_range},
                        },
                    },
                },
                {
                    "transform": [{"filter": "datum.show_leader == true"}],
                    "mark": {"type": "rule", "color": "#9ca3af", "strokeWidth": 0.7},
                    "encoding": {
                        "x": {"field": "up_tm", "type": "quantitative"},
                        "y": {"field": "mu_tm", "type": "quantitative"},
                        "x2": {"field": "label_x"},
                        "y2": {"field": "label_y"},
                    },
                },
                {
                    "mark": {"type": "circle", "stroke": "white", "strokeWidth": 0.6},
                    "encoding": {
                        "x": {"field": "up_tm", "type": "quantitative"},
                        "y": {"field": "mu_tm", "type": "quantitative"},
                        "color": {
                            "field": "category",
                            "type": "nominal",
                            "scale": {"domain": cat_domain, "range": cat_range},
                        },
                        "size": {
                            "condition": {"test": "datum.is_outlier", "value": 54},
                            "value": 34,
                        },
                        "opacity": {
                            "condition": {"test": "datum.is_outlier", "value": 0.96},
                            "value": 0.72,
                        },
                    },
                },
                {
                    "transform": [{"filter": "datum.is_outlier == true"}],
                    "mark": {
                        "type": "text",
                        "fontSize": 8.5,
                        "fontWeight": 600,
                        "align": "center",
                        "baseline": "middle",
                        "stroke": "white",
                        "strokeWidth": 2.6,
                        "strokeJoin": "round",
                    },
                    "encoding": {
                        "x": {"field": "label_x", "type": "quantitative"},
                        "y": {"field": "label_y", "type": "quantitative"},
                        "text": {"field": "label_text", "type": "nominal"},
                    },
                },
                {
                    "transform": [{"filter": "datum.is_outlier == true"}],
                    "mark": {
                        "type": "text",
                        "fontSize": 8.5,
                        "fontWeight": 600,
                        "align": "center",
                        "baseline": "middle",
                        "color": "#111827",
                    },
                    "encoding": {
                        "x": {"field": "label_x", "type": "quantitative"},
                        "y": {"field": "label_y", "type": "quantitative"},
                        "text": {"field": "label_text", "type": "nominal"},
                    },
                },
            ],
        },
        "config": _base_config(),
    }


def _collect_canonical_targets(index: RecordIndex) -> list[dict[str, str]]:
    """Collect the 24 benchmark targets in deterministic tier -> category -> manifest order."""
    ref_recs = index.get(("mufold", "boltz2", "fp32"))
    if ref_recs is None:
        ref_recs = next(iter(index.values()))
    seen: dict[str, dict[str, str]] = {}
    order_idx: dict[str, int] = {}
    for rec in ref_recs:
        tid = str(rec["target_id"])
        if tid not in seen:
            order_idx[tid] = len(seen)
            seen[tid] = {
                "target_id": tid,
                "tier": str(rec["tier"]),
                "category": str(rec["category"]),
            }

    tier_rank = {"anchor": 0, "challenging": 1}
    cat_rank = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    return sorted(
        seen.values(),
        key=lambda t: (tier_rank.get(t["tier"], 9), cat_rank.get(t["category"], 9), order_idx[t["target_id"]]),
    )


def build_delta_heatmap_spec(index: RecordIndex) -> dict[str, Any]:
    """Chart 2: Diverging heatmap of per-target primary-metric deltas (mufold - upstream)."""
    targets = _collect_canonical_targets(index)
    tier_display = {"anchor": "Anchor (14)", "challenging": "Challenging (10)"}

    # Pre-aggregate all needed runs.
    agg_cache: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}
    for model in MODELS_WITH_UPSTREAM:
        for prec in PRECISIONS:
            for src in ("mufold", "upstream"):
                recs = index.get((src, model, prec))
                if recs:
                    agg_cache[(src, model, prec)] = _aggregate_targets(recs)

    row_order_by_tier: dict[str, list[str]] = {"anchor": [], "challenging": []}
    cells_by_tier: dict[str, list[dict[str, Any]]] = {"anchor": [], "challenging": []}
    for t in targets:
        tid = t["target_id"]
        tier = t["tier"]
        cat = t["category"]
        metric_key, metric_label = _primary_metric_for_category(cat)
        row_label = f"{tid} ({CATEGORY_SHORT.get(cat, cat)}, {metric_label})"
        row_order_by_tier[tier].append(row_label)

        for model in MODELS_WITH_UPSTREAM:
            for prec in PRECISIONS:
                mu_row = agg_cache.get(("mufold", model, prec), {}).get(tid)
                up_row = agg_cache.get(("upstream", model, prec), {}).get(tid)
                mean_field = "dockq_mean" if metric_key == "dockq" else "tm_mean"
                if mu_row is None or up_row is None or mu_row[mean_field] is None or up_row[mean_field] is None:
                    cells_by_tier[tier].append(
                        {
                            "tier": tier_display[tier],
                            "target_label": row_label,
                            "model": model,
                            "precision": prec,
                            "delta": None,
                            "delta_text": "-",
                            "is_missing": True,
                            "show_text": False,
                            "high_contrast": False,
                        }
                    )
                else:
                    delta = float(mu_row[mean_field]) - float(up_row[mean_field])
                    cells_by_tier[tier].append(
                        {
                            "tier": tier_display[tier],
                            "target_label": row_label,
                            "model": model,
                            "precision": prec,
                            "delta": round(delta, 4),
                            "delta_text": f"{delta:+.2f}",
                            "is_missing": False,
                            "show_text": abs(delta) >= 0.03,
                            "high_contrast": abs(delta) >= 0.11,
                        }
                    )

    def _tier_block(tier: str, *, show_col_headers: bool, show_x_labels: bool, show_legend: bool) -> dict[str, Any]:
        row_order = row_order_by_tier[tier]
        x_axis: dict[str, Any] = (
            {"title": None, "labelAngle": 0, "labelFontSize": 10, "ticks": False, "domain": False}
            if show_x_labels
            else {"title": None, "labels": False, "ticks": False, "domain": False}
        )
        col_header: dict[str, Any] = (
            {"labelFontSize": 11, "labelFontWeight": "bold", "labelPadding": 6}
            if show_col_headers
            else {"labels": False, "labelPadding": 0}
        )
        color_legend: dict[str, Any] | None = (
            {
                "title": "mufold - upstream (clamped to +/-0.20)",
                "titleLimit": 340,
                "orient": "bottom",
                "direction": "horizontal",
                "gradientLength": 360,
                "gradientThickness": 12,
                "format": "+.2f",
                "values": [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20],
            }
            if show_legend
            else None
        )
        return {
            "data": {"values": cells_by_tier[tier]},
            "facet": {
                "column": {
                    "field": "model",
                    "type": "nominal",
                    "sort": list(MODELS_WITH_UPSTREAM),
                    "title": None,
                    "header": col_header,
                },
            },
            "spacing": 7,
            "spec": {
                "width": {"step": 46},
                "height": {"step": 22},
                "layer": [
                    {
                        "transform": [{"filter": "datum.is_missing == true"}],
                        "mark": {"type": "rect", "color": "#f3f4f6", "stroke": "white", "strokeWidth": 1},
                        "encoding": {
                            "x": {
                                "field": "precision",
                                "type": "nominal",
                                "sort": list(PRECISIONS),
                                "axis": x_axis,
                            },
                            "y": {
                                "field": "target_label",
                                "type": "nominal",
                                "sort": row_order,
                                "axis": {
                                    "title": tier_display[tier],
                                    "titleFontSize": 11,
                                    "titleFontWeight": "bold",
                                    "titlePadding": 10,
                                    "labelFontSize": 10,
                                    "labelLimit": 200,
                                    "ticks": False,
                                    "domain": False,
                                },
                            },
                        },
                    },
                    {
                        "transform": [{"filter": "datum.is_missing == true"}],
                        "mark": {"type": "text", "text": "N/A", "fontSize": 8, "color": "#9ca3af"},
                        "encoding": {
                            "x": {"field": "precision", "type": "nominal", "sort": list(PRECISIONS)},
                            "y": {"field": "target_label", "type": "nominal", "sort": row_order},
                        },
                    },
                    {
                        "transform": [{"filter": "datum.is_missing == false"}],
                        "mark": {"type": "rect", "stroke": "white", "strokeWidth": 1},
                        "encoding": {
                            "x": {"field": "precision", "type": "nominal", "sort": list(PRECISIONS)},
                            "y": {"field": "target_label", "type": "nominal", "sort": row_order},
                            "color": {
                                "field": "delta",
                                "type": "quantitative",
                                "scale": {
                                    "scheme": "redblue",
                                    "domain": [-0.20, 0.20],
                                    "domainMid": 0.0,
                                    "clamp": True,
                                },
                                "legend": color_legend,
                            },
                        },
                    },
                    {
                        "transform": [{"filter": "datum.show_text == true"}],
                        "mark": {"type": "text", "fontSize": 9, "fontWeight": 600},
                        "encoding": {
                            "x": {"field": "precision", "type": "nominal", "sort": list(PRECISIONS)},
                            "y": {"field": "target_label", "type": "nominal", "sort": row_order},
                            "text": {"field": "delta_text", "type": "nominal"},
                            "color": {
                                "condition": {"test": "datum.high_contrast", "value": "white"},
                                "value": "#111827",
                            },
                        },
                    },
                ],
            },
        }

    return {
        "$schema": VEGA_LITE_SCHEMA,
        "title": {
            "text": "Per-Target Primary Metric Delta (mufold - upstream)",
            "subtitle": (
                "5-seed top-1 mean difference on DockQ (multimer, Ab-Ag) or TM-score "
                "(monomer, protein-ligand, protein-nucleic); numeric labels shown where |delta| >= 0.03; "
                "gray N/A cells are unsupported modalities"
            ),
        },
        "vconcat": [
            _tier_block("anchor", show_col_headers=True, show_x_labels=False, show_legend=True),
            _tier_block("challenging", show_col_headers=False, show_x_labels=True, show_legend=True),
        ],
        "spacing": 14,
        "config": {
            **_base_config(),
            "view": {"stroke": None},
        },
    }


def build_sample_distributions_spec(index: RecordIndex) -> dict[str, Any]:
    """Chart 3: Individual-sample (25 = 5 seeds x 5 samples) strip + IQR/median distributions."""
    conditions: tuple[tuple[str, str, str], ...] = (
        ("upstream", "fp32", "up fp32"),
        ("mufold", "fp32", "mu fp32"),
        ("upstream", "bf16", "up bf16"),
        ("mufold", "bf16", "mu bf16"),
    )
    cond_order = [label for _, _, label in conditions]
    cond_colors = ["#6baed6", "#1d4ed8", "#fdae6b", "#c2410c"]

    # Determine each diagnostic target's category & primary metric from boltz2 fp32.
    ref_recs = index.get(("mufold", "boltz2", "fp32")) or next(iter(index.values()))
    cat_by_tid = {str(r["target_id"]): str(r["category"]) for r in ref_recs}
    target_headers: dict[str, str] = {}
    for tid in DIAGNOSTIC_TARGETS:
        _, m_label = _primary_metric_for_category(cat_by_tid[tid])
        target_headers[tid] = f"{tid} ({m_label})"
    target_order = [target_headers[tid] for tid in DIAGNOSTIC_TARGETS]
    model_order = [DIAGNOSTIC_MODEL_LABELS[m] for m in DIAGNOSTIC_MODELS]

    rng = np.random.default_rng(2026)
    sample_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for model in DIAGNOSTIC_MODELS:
        m_label = DIAGNOSTIC_MODEL_LABELS[model]
        for tid in DIAGNOSTIC_TARGETS:
            metric_key, _ = _primary_metric_for_category(cat_by_tid[tid])
            t_header = target_headers[tid]

            for src, prec, cond_label in conditions:
                recs = [r for r in index.get((src, model, prec), []) if str(r.get("target_id")) == tid and _is_ok(r)]
                recs.sort(key=lambda r: int(r.get("seed", 0)))

                vals: list[float] = []
                for seed_i, rec in enumerate(recs):
                    samples = rec.get("samples") or []
                    t1_idx = _top1_sample_index(rec)
                    for samp_i, samp in enumerate(samples):
                        raw_val = samp.get(metric_key)
                        if raw_val is None or not np.isfinite(raw_val):
                            continue
                        val = float(raw_val)
                        vals.append(val)
                        is_top1 = samp_i == t1_idx
                        # Keep top-1 markers tighter near center, spread other 4 samples gently.
                        if is_top1:
                            jitter = (seed_i - 2.0) * 0.14
                        else:
                            jitter = float(rng.uniform(-0.62, 0.62))
                        sample_rows.append(
                            {
                                "model": m_label,
                                "target": t_header,
                                "condition": cond_label,
                                "score": round(val, 4),
                                "jitter": round(jitter, 4),
                                "sample_role": "Top-1 (selected, n=5)" if is_top1 else "Other samples (n=20)",
                                "is_top1": is_top1,
                            }
                        )

                if vals:
                    q25, med, q75 = np.percentile(vals, [25, 50, 75])
                    summary_rows.append(
                        {
                            "model": m_label,
                            "target": t_header,
                            "condition": cond_label,
                            "q25": round(float(q25), 4),
                            "median": round(float(med), 4),
                            "q75": round(float(q75), 4),
                        }
                    )

    # Combine sample & summary rows in one top-level dataset with a row_type discriminator
    # so Vega-Lite facets both cleanly without nested data warnings.
    combined: list[dict[str, Any]] = [{"row_type": "summary", **r} for r in summary_rows] + [
        {"row_type": "sample", **r} for r in sample_rows
    ]

    return {
        "$schema": VEGA_LITE_SCHEMA,
        "title": {
            "text": "Individual-Sample Distributions on 8 Diagnostic Targets (25 Samples = 5 Seeds x 5 Samples)",
            "subtitle": (
                "Shaded vertical bars = IQR (25th-75th pct), horizontal tick = median across all 25 samples; "
                "outlined diamonds = top-1 selected sample per seed (n=5), "
                "small circles = other 4 samples per seed (n=20)"
            ),
        },
        "data": {"values": combined},
        "facet": {
            "row": {
                "field": "model",
                "type": "nominal",
                "sort": model_order,
                "title": None,
                "header": {
                    "labelFontSize": 11.5,
                    "labelFontWeight": "bold",
                    "labelAngle": 0,
                    "labelAlign": "right",
                    "labelPadding": 8,
                },
            },
            "column": {
                "field": "target",
                "type": "nominal",
                "sort": target_order,
                "title": None,
                "header": {"labelFontSize": 11, "labelFontWeight": "bold", "labelPadding": 6},
            },
        },
        "spacing": {"row": 12, "column": 8},
        "spec": {
            "width": 152,
            "height": 134,
            "layer": [
                {
                    "transform": [{"filter": "datum.row_type == 'summary'"}],
                    "mark": {"type": "bar", "width": 16, "opacity": 0.24, "cornerRadius": 2},
                    "encoding": {
                        "x": {
                            "field": "condition",
                            "type": "nominal",
                            "sort": cond_order,
                            "axis": {"title": None, "labelAngle": -30, "labelFontSize": 9.5},
                        },
                        "y": {
                            "field": "q25",
                            "type": "quantitative",
                            "scale": {"domain": [0.0, 1.02]},
                            "axis": {
                                "title": "Primary metric",
                                "values": [0.0, 0.5, 1.0],
                                "format": ".2f",
                            },
                        },
                        "y2": {"field": "q75"},
                        "color": {
                            "field": "condition",
                            "type": "nominal",
                            "scale": {"domain": cond_order, "range": cond_colors},
                            "legend": {
                                "title": "Run condition",
                                "orient": "bottom",
                                "direction": "horizontal",
                                "symbolOpacity": 1.0,
                                "symbolSize": 95,
                                "symbolType": "square",
                            },
                        },
                    },
                },
                {
                    "transform": [{"filter": "datum.row_type == 'summary'"}],
                    "mark": {"type": "tick", "size": 22, "thickness": 2.4},
                    "encoding": {
                        "x": {"field": "condition", "type": "nominal", "sort": cond_order},
                        "y": {"field": "median", "type": "quantitative"},
                        "color": {
                            "field": "condition",
                            "type": "nominal",
                            "scale": {"domain": cond_order, "range": cond_colors},
                        },
                    },
                },
                {
                    "transform": [{"filter": "datum.row_type == 'sample' && datum.is_top1 == false"}],
                    "mark": {"type": "point", "filled": True, "size": 20, "opacity": 0.48},
                    "encoding": {
                        "x": {"field": "condition", "type": "nominal", "sort": cond_order},
                        "xOffset": {"field": "jitter", "type": "quantitative", "scale": {"domain": [-1.0, 1.0]}},
                        "y": {"field": "score", "type": "quantitative"},
                        "color": {
                            "field": "condition",
                            "type": "nominal",
                            "scale": {"domain": cond_order, "range": cond_colors},
                        },
                        "shape": {
                            "field": "sample_role",
                            "type": "nominal",
                            "scale": {
                                "domain": ["Top-1 (selected, n=5)", "Other samples (n=20)"],
                                "range": ["diamond", "circle"],
                            },
                            "legend": {
                                "title": "Sample selection",
                                "orient": "bottom",
                                "direction": "horizontal",
                                "symbolStrokeColor": "#111827",
                                "symbolFillColor": "#6b7280",
                            },
                        },
                    },
                },
                {
                    "transform": [{"filter": "datum.row_type == 'sample' && datum.is_top1 == true"}],
                    "mark": {
                        "type": "point",
                        "filled": True,
                        "size": 58,
                        "opacity": 0.98,
                        "stroke": "#111827",
                        "strokeWidth": 1.0,
                    },
                    "encoding": {
                        "x": {"field": "condition", "type": "nominal", "sort": cond_order},
                        "xOffset": {"field": "jitter", "type": "quantitative", "scale": {"domain": [-1.0, 1.0]}},
                        "y": {"field": "score", "type": "quantitative"},
                        "color": {
                            "field": "condition",
                            "type": "nominal",
                            "scale": {"domain": cond_order, "range": cond_colors},
                        },
                        "shape": {
                            "field": "sample_role",
                            "type": "nominal",
                            "scale": {
                                "domain": ["Top-1 (selected, n=5)", "Other samples (n=20)"],
                                "range": ["diamond", "circle"],
                            },
                        },
                    },
                },
            ],
        },
        "config": _base_config(),
    }


def _select_bf16_outlier_labels(delta_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select clean, non-overlapping outlier target labels for the bf16 - fp32 strip panel."""
    by_group: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in delta_rows:
        d = float(row["delta"])
        model = str(row["model"])
        metric = str(row["metric"])
        if model == "promera":
            if (metric == "TM-score" and d <= -0.060) or (metric == "lDDT-CA" and d <= -0.078):
                by_group.setdefault((model, metric), []).append(row)
        else:
            if abs(d) >= 0.045:
                by_group.setdefault((model, metric), []).append(row)

    labeled: list[dict[str, Any]] = []
    for (model, metric), grp in by_group.items():
        grp_sorted = sorted(grp, key=lambda r: float(r["delta"]))
        # Cluster very close outliers (within 0.016 on x) into a single combined label (e.g. "35aw, 9rvp").
        clusters: list[list[dict[str, Any]]] = []
        for r in grp_sorted:
            if not clusters or abs(float(r["delta"]) - float(clusters[-1][-1]["delta"])) >= 0.016:
                clusters.append([r])
            else:
                clusters[-1].append(r)

        for cluster in clusters:
            mean_x = float(np.mean([float(r["delta"]) for r in cluster]))
            names = ", ".join(str(r["target_id"]) for r in cluster)
            labeled.append(
                {
                    "model": model,
                    "metric": metric,
                    "delta": round(mean_x, 4),
                    "target_id": names,
                }
            )
    return labeled


def build_bf16_vs_fp32_clashes_spec(index: RecordIndex) -> dict[str, Any]:
    """Chart 4: Two-panel bf16 vs fp32 accuracy deltas and max steric clashes across all 8 mufold models."""
    model_order = list(ALL_MUFOLD_MODELS)
    metric_order = ["lDDT-CA", "TM-score"]
    metric_colors = ["#0d9488", "#4f46e5"]

    delta_rows: list[dict[str, Any]] = []
    mean_rows: list[dict[str, Any]] = []
    clash_rows: list[dict[str, Any]] = []

    for model in model_order:
        f32_recs = index.get(("mufold", model, "fp32"))
        b16_recs = index.get(("mufold", model, "bf16"))
        if not f32_recs or not b16_recs:
            continue
        f32_agg = _aggregate_targets(f32_recs)
        b16_agg = _aggregate_targets(b16_recs)

        lddt_deltas: list[float] = []
        tm_deltas: list[float] = []
        for tid in sorted(set(f32_agg) & set(b16_agg)):
            f_row, b_row = f32_agg[tid], b16_agg[tid]
            if f_row["lddt_mean"] is not None and b_row["lddt_mean"] is not None:
                d_l = float(b_row["lddt_mean"]) - float(f_row["lddt_mean"])
                lddt_deltas.append(d_l)
                delta_rows.append(
                    {
                        "model": model,
                        "target_id": tid,
                        "metric": "lDDT-CA",
                        "delta": round(d_l, 4),
                    }
                )
            if f_row["tm_mean"] is not None and b_row["tm_mean"] is not None:
                d_t = float(b_row["tm_mean"]) - float(f_row["tm_mean"])
                tm_deltas.append(d_t)
                delta_rows.append(
                    {
                        "model": model,
                        "target_id": tid,
                        "metric": "TM-score",
                        "delta": round(d_t, 4),
                    }
                )

        if lddt_deltas:
            mean_rows.append({"model": model, "metric": "lDDT-CA", "mean_delta": round(float(np.mean(lddt_deltas)), 4)})
        if tm_deltas:
            mean_rows.append({"model": model, "metric": "TM-score", "mean_delta": round(float(np.mean(tm_deltas)), 4)})

        max_f32 = max((int(r["max_clash"]) for r in f32_agg.values()), default=0)
        max_b16 = max((int(r["max_clash"]) for r in b16_agg.values()), default=0)
        for prec, count in (("fp32", max_f32), ("bf16", max_b16)):
            exceeds = count >= CATASTROPHIC_CLASH_THRESHOLD
            clash_rows.append(
                {
                    "model": model,
                    "precision": prec,
                    "max_clashes": count,
                    "exceeds_gate": exceeds,
                    "label_text": f"{count} (FAIL)" if exceeds else str(count),
                }
            )

    labeled_outliers = _select_bf16_outlier_labels(delta_rows)

    gate_rules = [
        {"x": 0.0, "label": "0", "color": "#6b7280", "dash": [1, 0]},
        {"x": ANCHOR_LDDT_TARGET_WARN, "label": "lDDT warn (-0.03)", "color": "#0d9488", "dash": [4, 3]},
        {"x": ANCHOR_TM_TARGET_WARN, "label": "TM warn (-0.04)", "color": "#4f46e5", "dash": [4, 3]},
    ]

    left_panel: dict[str, Any] = {
        "title": {
            "text": "Per-Target bf16 - fp32 Delta (lDDT-CA & TM-Score)",
            "fontSize": 12.5,
            "fontWeight": "bold",
            "anchor": "start",
            "offset": 18,
        },
        "width": 560,
        "height": 440,
        "layer": [
            {
                "data": {"values": [gate_rules[0]]},
                "mark": {"type": "rule", "color": "#6b7280", "strokeWidth": 1.1},
                "encoding": {"x": {"field": "x", "type": "quantitative", "scale": {"domain": [-0.20, 0.10]}}},
            },
            {
                "data": {"values": [gate_rules[1]]},
                "mark": {"type": "rule", "color": "#0d9488", "strokeDash": [4, 3], "strokeWidth": 1.1, "opacity": 0.8},
                "encoding": {"x": {"field": "x", "type": "quantitative"}},
            },
            {
                "data": {"values": [gate_rules[2]]},
                "mark": {"type": "rule", "color": "#4f46e5", "strokeDash": [4, 3], "strokeWidth": 1.1, "opacity": 0.8},
                "encoding": {"x": {"field": "x", "type": "quantitative"}},
            },
            {
                "data": {"values": [{"x": ANCHOR_LDDT_TARGET_WARN, "text": "-0.03 lDDT"}]},
                "mark": {
                    "type": "text",
                    "y": -6,
                    "align": "left",
                    "dx": 2,
                    "fontSize": 8.5,
                    "fontWeight": 600,
                    "color": "#0d9488",
                },
                "encoding": {
                    "x": {"field": "x", "type": "quantitative"},
                    "text": {"field": "text", "type": "nominal"},
                },
            },
            {
                "data": {"values": [{"x": ANCHOR_TM_TARGET_WARN, "text": "-0.04 TM"}]},
                "mark": {
                    "type": "text",
                    "y": -6,
                    "align": "right",
                    "dx": -2,
                    "fontSize": 8.5,
                    "fontWeight": 600,
                    "color": "#4f46e5",
                },
                "encoding": {
                    "x": {"field": "x", "type": "quantitative"},
                    "text": {"field": "text", "type": "nominal"},
                },
            },
            {
                "data": {"values": delta_rows},
                "mark": {"type": "circle", "size": 34, "opacity": 0.58},
                "encoding": {
                    "y": {
                        "field": "model",
                        "type": "nominal",
                        "sort": model_order,
                        "scale": {"domain": model_order, "paddingInner": 0.25, "paddingOuter": 0.2},
                        "axis": {"title": None, "labelFontSize": 11, "labelFontWeight": 600, "grid": True},
                    },
                    "yOffset": {
                        "field": "metric",
                        "type": "nominal",
                        "scale": {"domain": metric_order, "padding": 1.4},
                    },
                    "x": {
                        "field": "delta",
                        "type": "quantitative",
                        "scale": {"domain": [-0.20, 0.10]},
                        "axis": {
                            "title": "bf16 - fp32 delta (5-seed per-target mean)",
                            "values": [-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10],
                            "format": "+.2f",
                        },
                    },
                    "color": {
                        "field": "metric",
                        "type": "nominal",
                        "scale": {"domain": metric_order, "range": metric_colors},
                        "legend": {
                            "title": "Metric (diamond = model mean)",
                            "orient": "bottom",
                            "direction": "horizontal",
                            "symbolOpacity": 1.0,
                            "symbolSize": 80,
                        },
                    },
                },
            },
            {
                "data": {"values": mean_rows},
                "mark": {
                    "type": "point",
                    "shape": "diamond",
                    "filled": True,
                    "size": 90,
                    "stroke": "#111827",
                    "strokeWidth": 1.1,
                },
                "encoding": {
                    "y": {"field": "model", "type": "nominal", "sort": model_order},
                    "yOffset": {"field": "metric", "type": "nominal", "scale": {"domain": metric_order}},
                    "x": {"field": "mean_delta", "type": "quantitative"},
                    "color": {
                        "field": "metric",
                        "type": "nominal",
                        "scale": {"domain": metric_order, "range": metric_colors},
                    },
                },
            },
            {
                "data": {"values": [r for r in labeled_outliers if r["metric"] == "lDDT-CA"]},
                "mark": {
                    "type": "text",
                    "fontSize": 8.5,
                    "fontWeight": 600,
                    "dy": -8,
                    "color": "#0f766e",
                },
                "encoding": {
                    "y": {"field": "model", "type": "nominal", "sort": model_order},
                    "yOffset": {"field": "metric", "type": "nominal", "scale": {"domain": metric_order}},
                    "x": {"field": "delta", "type": "quantitative"},
                    "text": {"field": "target_id", "type": "nominal"},
                },
            },
            {
                "data": {"values": [r for r in labeled_outliers if r["metric"] == "TM-score"]},
                "mark": {
                    "type": "text",
                    "fontSize": 8.5,
                    "fontWeight": 600,
                    "dy": 10,
                    "color": "#3730a3",
                },
                "encoding": {
                    "y": {"field": "model", "type": "nominal", "sort": model_order},
                    "yOffset": {"field": "metric", "type": "nominal", "scale": {"domain": metric_order}},
                    "x": {"field": "delta", "type": "quantitative"},
                    "text": {"field": "target_id", "type": "nominal"},
                },
            },
        ],
    }

    right_panel: dict[str, Any] = {
        "title": {
            "text": "Max Top-1 Steric Clashes (bf16 vs. fp32)",
            "fontSize": 12.5,
            "fontWeight": "bold",
            "anchor": "start",
            "offset": 18,
        },
        "width": 320,
        "height": 440,
        "layer": [
            {
                "data": {"values": clash_rows},
                "mark": {"type": "bar", "cornerRadiusEnd": 2},
                "encoding": {
                    "y": {
                        "field": "model",
                        "type": "nominal",
                        "sort": model_order,
                        "scale": {"domain": model_order, "paddingInner": 0.25, "paddingOuter": 0.2},
                        "axis": {"title": None, "labels": False, "ticks": False, "grid": True},
                    },
                    "yOffset": {
                        "field": "precision",
                        "type": "nominal",
                        "scale": {"domain": list(PRECISIONS), "paddingInner": 0.25, "paddingOuter": 0.2},
                    },
                    "x": {
                        "field": "max_clashes",
                        "type": "quantitative",
                        "scale": {"domain": [0, 128]},
                        "axis": {
                            "title": "Max top-1 steric clashes across all runs",
                            "values": [0, 25, 50, 75, 100, 125],
                        },
                    },
                    "color": {
                        "field": "precision",
                        "type": "nominal",
                        "sort": list(PRECISIONS),
                        "scale": {"domain": ["fp32", "bf16"], "range": ["#3b82f6", "#f97316"]},
                        "legend": {
                            "title": "Precision",
                            "orient": "bottom",
                            "direction": "horizontal",
                        },
                    },
                },
            },
            {
                "data": {"values": [{"x": CATASTROPHIC_CLASH_THRESHOLD}]},
                "mark": {"type": "rule", "color": "#dc2626", "strokeDash": [5, 3], "strokeWidth": 1.6},
                "encoding": {"x": {"field": "x", "type": "quantitative"}},
            },
            {
                "data": {"values": [{"x": CATASTROPHIC_CLASH_THRESHOLD, "text": "Limit: 50 clashes"}]},
                "mark": {
                    "type": "text",
                    "y": -6,
                    "align": "left",
                    "dx": 4,
                    "fontSize": 9,
                    "fontWeight": "bold",
                    "color": "#dc2626",
                },
                "encoding": {
                    "x": {"field": "x", "type": "quantitative"},
                    "text": {"field": "text", "type": "nominal"},
                },
            },
            {
                "data": {"values": clash_rows},
                "mark": {"type": "text", "align": "left", "dx": 4, "fontSize": 9.5},
                "encoding": {
                    "y": {"field": "model", "type": "nominal", "sort": model_order},
                    "yOffset": {"field": "precision", "type": "nominal", "scale": {"domain": list(PRECISIONS)}},
                    "x": {"field": "max_clashes", "type": "quantitative"},
                    "text": {"field": "label_text", "type": "nominal"},
                    "color": {
                        "condition": {"test": "datum.exceeds_gate", "value": "#dc2626"},
                        "value": "#374151",
                    },
                    "fontWeight": {
                        "condition": {"test": "datum.exceeds_gate", "value": "bold"},
                        "value": "normal",
                    },
                },
            },
        ],
    }

    return {
        "$schema": VEGA_LITE_SCHEMA,
        "title": {
            "text": "bf16 vs. fp32 Precision Stability & Steric Clashes Across All 8 mufold Models",
            "subtitle": (
                "Left: per-target bf16 - fp32 shifts on lDDT-CA and TM-score with target-warning guides; "
                "Right: worst-case top-1 steric clash count vs. the 50-clash limit"
            ),
        },
        "hconcat": [left_panel, right_panel],
        "spacing": 24,
        "resolve": {"scale": {"y": "shared", "yOffset": "independent", "color": "independent"}},
        "config": _base_config(),
    }


PLOT_BUILDERS: tuple[tuple[str, Any], ...] = (
    ("01_parity_scatter", build_parity_scatter_spec),
    ("02_delta_heatmap", build_delta_heatmap_spec),
    ("03_sample_distributions", build_sample_distributions_spec),
    ("04_bf16_vs_fp32_clashes", build_bf16_vs_fp32_clashes_spec),
)


def _load_vl_convert() -> Any | None:
    try:
        return importlib.import_module("vl_convert")
    except ImportError:
        return None


def render_plots(
    records_dir: Path,
    out_dir: Path,
    *,
    fmt: str = "svg",
    scale: float = 2.5,
) -> list[Path]:
    """Write ``.vl.json`` specs (and ``.svg``/``.png`` renders if ``vl-convert-python`` is installed)."""
    index = load_record_index(records_dir)
    if not index:
        raise FileNotFoundError(f"No mufold_*.jsonl or upstream_*.jsonl files found in {records_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    vlc = _load_vl_convert()
    if vlc is None:
        print(
            "vl-convert-python is not installed; writing .vl.json specs only.\n"
            "Render SVGs with:\n"
            f"  uv run --with vl-convert-python python -m benchmarks.accuracy.plots "
            f"--records-dir {records_dir} --out-dir {out_dir}",
            file=sys.stderr,
        )

    written: list[Path] = []
    for stem, builder in PLOT_BUILDERS:
        spec = builder(index)
        spec_path = out_dir / f"{stem}.vl.json"
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        written.append(spec_path)
        if vlc is not None:
            if fmt in ("svg", "both"):
                svg_text = vlc.vegalite_to_svg(spec)
                svg_path = out_dir / f"{stem}.svg"
                svg_path.write_text(svg_text, encoding="utf-8")
                written.append(svg_path)
                print(f"Rendered {svg_path} ({len(svg_text):,} bytes)")
            if fmt in ("png", "both"):
                png_bytes = vlc.vegalite_to_png(spec, scale=scale)
                png_path = out_dir / f"{stem}.png"
                png_path.write_bytes(png_bytes)
                written.append(png_path)
                print(f"Rendered {png_path} ({len(png_bytes):,} bytes)")
        else:
            print(f"Wrote {spec_path}")
    return written


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render Vega-Lite v5 charts from accuracy JSONL records.")
    parser.add_argument(
        "--records-dir",
        type=Path,
        default=Path.home() / ".cache" / "mufold" / "accuracy" / "v1" / "records",
        help="Directory containing mufold_*.jsonl and upstream_*.jsonl records.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("benchmarks/accuracy/plots"),
        help="Output directory for .vl.json specs and rendered charts.",
    )
    parser.add_argument(
        "--format",
        dest="fmt",
        choices=("svg", "png", "both"),
        default="svg",
        help="Output image format alongside .vl.json (default: svg).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.5,
        help="Pixel scale factor for PNG rendering (default: 2.5).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    render_plots(args.records_dir, args.out_dir, fmt=args.fmt, scale=args.scale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
