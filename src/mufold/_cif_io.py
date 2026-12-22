"""Pure-Python STAR/mmCIF 1.1 streaming parser, container types, and serializer."""

import re
from collections.abc import Iterable, Iterator, Mapping, MutableMapping
from os import PathLike
from pathlib import Path
from typing import IO, Any

import numpy as np

from mufold.bcif import Column, MaskValue, _normalize_column

__all__ = [
    "BlockFile",
    "CIFBlock",
    "CIFCategory",
    "CIFColumn",
    "CIFFile",
    "MaskValue",
    "iter_cif_blocks",
]

CIFColumn = Column

_CIF_TOKEN_RE = re.compile(
    r"""
    \#[^\n]*
    | '([^'\n]*(?:'(?![ \t]|$)[^'\n]*)*)'(?=[ \t]|$)
    | "([^"\n]*(?:"(?![ \t]|$)[^"\n]*)*)"(?=[ \t]|$)
    | (['"][^\n]*)
    | ([^ \t]+)
    """,
    re.VERBOSE | re.ASCII,
)
_CIF_STOP_KEYWORDS = frozenset({"loop_", "stop_", "global_"})
_CIF_RESERVED_HEAD = frozenset("_dDlLsSgG")
_NEEDS_QUOTE_START = frozenset("_#$[]'\"`;")


def _is_cif_reserved(tok: str) -> bool:
    if not tok or tok[0] not in _CIF_RESERVED_HEAD:
        return False
    if tok[0] == "_":
        return True
    low = tok.lower()
    return low in _CIF_STOP_KEYWORDS or low.startswith(("data_", "save_"))


def _tokenize_cif_line(line: str) -> Iterator[tuple[str, bool]]:
    if (
        line.isascii()
        and "'" not in line
        and '"' not in line
        and "#" not in line
        and "\x0b" not in line
        and "\x0c" not in line
    ):
        for tok in line.split():
            yield (tok, True)
        return
    for m in _CIF_TOKEN_RE.finditer(line):
        idx = m.lastindex
        if idx is None:
            break
        if idx == 3:
            raise ValueError(f"Unterminated quoted string in CIF: {m.group(3)!r}")
        yield (m.group(idx), idx == 4)


def _iter_cif_tokens(lines: Iterable[str]) -> Iterator[tuple[str, bool]]:
    """Yield ``(value, is_bare)`` tokens from CIF lines, handling quotes, comments, and ``;`` blocks."""
    it = iter(lines)
    for raw_line in it:
        line = raw_line.rstrip("\r\n")
        if not line or line[0] == "#":
            continue
        if line[0] == ";":
            chunks = [line[1:]]
            for next_line in it:
                nl = next_line.rstrip("\r\n")
                if nl == ";" or (len(nl) > 1 and nl[0] == ";" and nl[1] in " \t"):
                    yield ("\n".join(chunks), False)
                    if nl[1:].strip():
                        yield from _tokenize_cif_line(nl[1:])
                    break
                chunks.append(nl)
            else:
                raise ValueError("Unterminated semicolon text field in CIF")
            continue
        yield from _tokenize_cif_line(line)


def iter_cif_blocks(
    lines: Iterable[str],
    wanted: Mapping[str, frozenset[str]] | None = None,
    *,
    lowercase_names: bool = False,
) -> Iterator[tuple[str, dict[str, dict[str, list[str]]]]]:
    """Stream ``(block_code, {category: {field: [values...]}})``, optionally filtering by `wanted`."""
    tokens = _iter_cif_tokens(lines)
    code: str | None = None
    block: dict[str, dict[str, list[str]]] = {}
    pending: tuple[str, bool] | None = None

    def next_tok() -> tuple[str, bool] | None:
        nonlocal pending
        if pending is not None:
            item, pending = pending, None
            return item
        return next(tokens, None)

    def resolve_field(tag: str) -> tuple[str, str] | None:
        if "." not in tag:
            return None
        raw_cat, raw_field = tag[1:].split(".", 1)
        cat_low, field_low = raw_cat.lower(), raw_field.lower()
        if wanted is not None and field_low not in wanted.get(cat_low, ()):
            return None
        return (cat_low, field_low) if lowercase_names else (raw_cat, raw_field)

    while (item := next_tok()) is not None:
        tok, is_bare = item
        if not is_bare:
            if code is not None:
                raise ValueError(f"Unexpected quoted token {tok!r} in data_{code}")
            continue
        low = tok.lower() if tok[0] in _CIF_RESERVED_HEAD else ""
        if low.startswith("data_"):
            if code is not None:
                yield code, block
            code = tok[5:]
            if not code:
                raise ValueError("Empty CIF data_ block header")
            block = {}
            continue
        if low == "global_":
            if code is not None:
                yield code, block
                code, block = None, {}
            continue
        if low.startswith("save_"):
            if low != "save_":
                for skipped in tokens:
                    if skipped[1] and skipped[0][0] in _CIF_RESERVED_HEAD:
                        slow = skipped[0].lower()
                        if slow == "save_":
                            break
                        if slow.startswith("data_"):
                            pending = skipped
                            break
            continue
        if code is None:
            continue
        if low == "loop_":
            cols: list[list[str] | None] = []
            seen: set[tuple[str, str]] = set()
            while (hdr := next_tok()) is not None:
                htok, hbare = hdr
                if not (hbare and htok[0] == "_"):
                    pending = hdr
                    break
                if "." in htok:
                    cat_low, field_low = htok[1:].lower().split(".", 1)
                    if (cat_low, field_low) in seen:
                        raise ValueError(f"Duplicate CIF loop column _{cat_low}.{field_low} in data_{code}")
                    seen.add((cat_low, field_low))
                resolved = resolve_field(htok)
                if resolved is not None:
                    col: list[str] = []
                    block.setdefault(resolved[0], {})[resolved[1]] = col
                    cols.append(col)
                else:
                    cols.append(None)
            ncols = len(cols)
            if not ncols:
                continue
            keep = any(c is not None for c in cols)
            idx = 0
            while (val := next_tok()) is not None:
                vtok, vbare = val
                if vbare and _is_cif_reserved(vtok):
                    pending = val
                    break
                if keep and (target := cols[idx]) is not None:
                    target.append(vtok)
                idx = (idx + 1) % ncols
            if idx != 0:
                raise ValueError(f"Truncated CIF loop in data_{code}: expected {ncols} columns, got {idx}")
            continue
        if tok[0] == "_":
            val = next_tok()
            if val is None or (val[1] and _is_cif_reserved(val[0])):
                raise ValueError(f"Missing value for CIF tag {tok} in data_{code}")
            if (resolved := resolve_field(tok)) is not None:
                block.setdefault(resolved[0], {})[resolved[1]] = [val[0]]
            continue
        if low != "stop_":
            raise ValueError(f"Unexpected bare token {tok!r} in data_{code}")
    if code is not None:
        yield code, block


# ---------------------------------------------------------------------------
# CIF containers & serializer
# ---------------------------------------------------------------------------


def _format_cif_value(value: str) -> str:
    if not value:
        return "''"
    if "\n" in value or "\r" in value:
        if "\n;" in value or "\r;" in value:
            raise ValueError("CIF 1.1 cannot encode a multiline value containing a line starting with ';'")
        return f"\n;{value}\n;\n"
    if not (any(ch in value for ch in (" ", "\t")) or value[0] in _NEEDS_QUOTE_START or _is_cif_reserved(value)):
        return value
    if "'" not in value:
        return f"'{value}'"
    if '"' not in value:
        return f'"{value}"'
    if "' " not in value and "'\t" not in value and not value.endswith("'"):
        return f"'{value}'"
    if '" ' not in value and '"\t' not in value and not value.endswith('"'):
        return f'"{value}"'
    return f"\n;{value}\n;\n"


def _format_column(col: Column) -> list[str]:
    arr, mask = col.array, col.mask
    if np.issubdtype(arr.dtype, np.floating):
        fmt = ".7g" if arr.dtype.itemsize <= 4 else ".12g"
        vals = [f"{float(v):{fmt}}" if np.isfinite(v) else "?" for v in arr.tolist()]
    else:
        vals = [str(v) for v in arr.tolist()]
    if mask is not None:
        for i, m in enumerate(mask.tolist()):
            if m == MaskValue.INAPPLICABLE:
                vals[i] = "."
            elif m == MaskValue.MISSING:
                vals[i] = "?"
    return [_format_cif_value(v) for v in vals]


class _Mapping[V](MutableMapping[str, V]):
    def __init__(self, items: Mapping[str, Any] | None = None) -> None:
        self._data: dict[str, V] = {}
        if items is not None:
            for k, v in items.items():
                self[k] = v

    @staticmethod
    def _coerce(value: Any) -> Any:
        return value

    def __getitem__(self, key: str) -> V:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = self._coerce(value)

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


class CIFCategory(_Mapping[Column]):
    """One mmCIF category mapping field names to ``Column`` objects."""

    @staticmethod
    def _coerce(value: Any) -> Column:
        return _normalize_column(value)

    def serialize(self, name: str) -> str:
        if not self._data:
            return ""
        n = len(next(iter(self._data.values())))
        if n == 0:
            return ""
        if n == 1:
            lines = []
            for field, col in self._data.items():
                tok = _format_column(col)[0]
                lines.append(
                    f"_{name}.{field}{tok.rstrip(chr(10))}" if tok.startswith("\n;") else f"_{name}.{field} {tok}"
                )
            return "\n".join((*lines, "#")) + "\n"
        lines = ["loop_", *(f"_{name}.{field}" for field in self._data)]
        formatted = [_format_column(col) for col in self._data.values()]
        for row_idx in range(n):
            parts: list[str] = []
            for col_vals in formatted:
                tok = col_vals[row_idx]
                if tok.startswith("\n;"):
                    if parts:
                        lines.append(" ".join(parts))
                        parts = []
                    lines.append(tok[1:].rstrip("\n"))
                else:
                    parts.append(tok)
            if parts:
                lines.append(" ".join(parts))
        return "\n".join((*lines, "#")) + "\n"


class CIFBlock(_Mapping[CIFCategory]):
    """One ``data_<code>`` block mapping category names to ``CIFCategory`` objects."""

    @staticmethod
    def _coerce(value: Any) -> CIFCategory:
        return value if isinstance(value, CIFCategory) else CIFCategory(value)

    def serialize(self) -> str:
        return "".join(cat.serialize(name) for name, cat in self._data.items())


class BlockFile(_Mapping[CIFBlock]):
    """In-memory multi-block structure file mapping data-block names to ``CIFBlock`` objects."""

    @staticmethod
    def _coerce(value: Any) -> CIFBlock:
        return value if isinstance(value, CIFBlock) else CIFBlock(value)

    @property
    def block(self) -> CIFBlock:
        if not self._data:
            raise ValueError(f"{type(self).__name__} contains no data blocks")
        return next(iter(self._data.values()))


class CIFFile(BlockFile):
    """In-memory mmCIF file mapping data-block names to ``CIFBlock`` objects."""

    @classmethod
    def read(cls, source: PathLike[str] | str | IO[str]) -> "CIFFile":
        if isinstance(source, (str, PathLike)):
            with Path(source).open("rt", encoding="utf-8") as handle:
                return cls._from_lines(handle)
        return cls._from_lines(source)

    @classmethod
    def _from_lines(cls, lines: Iterable[str]) -> "CIFFile":
        out = cls()
        for code, cats in iter_cif_blocks(lines):
            out._data[code] = CIFBlock({c: CIFCategory(cols) for c, cols in cats.items()})
        return out

    def serialize(self) -> str:
        return "".join(
            f"data_{re.sub(r'\s+', '_', name)}\n#\n{block.serialize()}" for name, block in self._data.items()
        )

    def __str__(self) -> str:
        return self.serialize()

    def write(self, target: PathLike[str] | str | IO[str]) -> None:
        text = self.serialize()
        if isinstance(target, (str, PathLike)):
            Path(target).write_text(text, encoding="utf-8")
        else:
            target.write(text)
