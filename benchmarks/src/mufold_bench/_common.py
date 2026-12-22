"""Shared lightweight text, CSV, and A3M helpers across ``mufold_bench`` suites."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path


def parse_csv(spec: str | Sequence[str] | None, *, lower: bool = False) -> list[str]:
    if spec is None:
        return []
    items = [spec] if isinstance(spec, str) else list(spec)
    return [tok.lower() if lower else tok for item in items for part in item.split(",") if (tok := part.strip())]


def resolve_csv(
    spec: str | Sequence[str],
    allowed: Sequence[str],
    default: tuple[str, ...],
    label: str,
    *,
    aliases: Mapping[str, Sequence[str]] = {},
) -> tuple[str, ...]:
    tokens = parse_csv(spec, lower=True)
    if not tokens or "all" in tokens:
        return default
    out: list[str] = []
    for tok in tokens:
        if tok in aliases:
            expanded: Sequence[str] = aliases[tok]
        elif tok in allowed:
            expanded = (tok,)
        else:
            opts = (*aliases, *allowed) if aliases else allowed
            raise ValueError(f"unknown {label} {tok!r}; expected one of: {', '.join(opts)}")
        for item in expanded:
            if item not in out:
                out.append(item)
    return tuple(out)


def natural_key(path: Path) -> list[str | int]:
    """Sort key that puts ``sample_2`` before ``sample_10``."""
    return [int(tok) if tok.isdecimal() else tok for tok in re.split(r"(\d+)", str(path))]


def trim_a3m(text: str, max_rows: int) -> str:
    if max_rows < 1:
        raise ValueError("max_rows must be >= 1")
    out: list[str] = []
    seen = 0
    for line in text.splitlines():
        if line.startswith(">") and (seen := seen + 1) > max_rows:
            break
        out.append(line)
    return "\n".join(out) + ("\n" if out else "")
