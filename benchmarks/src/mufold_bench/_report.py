"""Shared Markdown formatting, Parquet filtering, and report output helpers."""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class Coverage:
    """Which expected cases finished. Every gate requires ``complete``."""

    expected: int
    missing: tuple[str, ...]

    @classmethod
    def of(cls, expected: Iterable[tuple[Any, ...]], finished: Collection[tuple[Any, ...]]) -> Coverage:
        cases = list(dict.fromkeys(expected))
        return cls(len(cases), tuple("/".join(map(str, c)) for c in cases if c not in finished))

    @property
    def complete(self) -> bool:
        return self.expected > 0 and not self.missing

    def __str__(self) -> str:
        text = f"{self.expected - len(self.missing)}/{self.expected} cases finished"
        if self.missing:
            text += f"; missing {', '.join(self.missing[:8])}"
            text += f" and {len(self.missing) - 8} more" if len(self.missing) > 8 else ""
        return text


def opt_float(val: Any) -> float | None:
    return None if val is None or math.isnan(f := float(val)) else f


def fmt_float(val: float | None, digits: int = 3, *, signed: bool = False) -> str:
    return "-" if val is None else f"{val:{'+' if signed else ''}.{digits}f}"


def fmt_sci(val: float | None) -> str:
    if val is None:
        return "-"
    return "0" if val == 0.0 else (f"{val:.2e}" if (abs(val) < 1e-3 or abs(val) >= 1e4) else f"{val:.4f}")


def md_table(columns: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Render a Markdown table; column headers ending with ``:`` are right-aligned."""
    hdr = "| " + " | ".join(c.rstrip(":") for c in columns) + " |"
    sep = "|" + "|".join("---:" if c.endswith(":") else "---" for c in columns) + "|"
    return [hdr, sep, *("| " + " | ".join(r) + " |" for r in rows)]


def md_gate_table(col0: str, gates: Sequence[Any]) -> list[str]:
    rows = [[g.tier, g.name.replace("|", r"\|"), "PASS" if g.passed else "**FAIL**", g.detail] for g in gates]
    return md_table((col0, "Check", "Status", "Detail"), rows)


def filter_df(df: Any, filters: Mapping[str, str | None], *, exact: Collection[str] = ("device",)) -> Any:
    import polars as pl

    for col, val in filters.items():
        if val and col in df.columns:
            expr = pl.col(col) == val if col in exact else pl.col(col).str.to_lowercase() == val.lower()
            df = df.filter(expr)
    return df


def read_filtered_table(
    source: str | Path,
    *,
    table: Any = None,
    filters: Mapping[str, str | None] = {},
    exact: Collection[str] = ("device",),
    single: Sequence[str] = (),
) -> Any:
    """Read and filter a table; raise when a column in ``single`` still holds several values."""
    from mufold_bench._store import read_table

    df = filter_df(read_table(source, table=table), filters, exact=exact)
    values = {c: df[c].unique(maintain_order=True).to_list() for c in single if c in df.columns}
    if mixed := [f"{c} ({', '.join(map(str, v))})" for c, v in values.items() if len(v) > 1]:
        raise ValueError(f"{source} holds several runs; select one by {', '.join(mixed)}")
    return df


def source_label(ref: str | Path, *parts: str | None, use_name: bool = False, default: str = "") -> str:
    raw = str(ref).split("?")[0].rstrip("/")
    p = Path(raw)
    head = (p.name if use_name else p.stem) or default or str(ref)
    return " ".join([head, *(part for part in parts if part)])


def emit_markdown(text: str, out: Path | None, *, always_print: bool = True) -> None:
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    if always_print or out is None:
        print(text, end="")
