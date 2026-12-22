import gzip
import re
from collections.abc import Sequence
from pathlib import Path

__all__ = [
    "has_pairing_keys",
    "integer_key",
    "paired_row_keys",
    "pairing_key",
    "parse_fasta",
    "read_a3m",
    "split_insertions",
]

_UNIPROT_SPECIES = re.compile(
    r"^(?:tr|sp)\|[A-Z0-9]{6,10}(?:_\d+)?\|[A-Z0-9]{1,10}_(?P<species>[A-Z0-9]{1,5})(?:_\d+)?(?:\s|/|$)"
)
_UNIREF_SPECIES = re.compile(r"^UniRef100_[^_\s]+_([^_/\s]+)(?:/|\s|$)")
_EXPLICIT_KEY = re.compile(r"(?:^|\s)key=(-?\d+)(?:\s|$)")
_NAMED_KEY_BASE = 10**9


def pairing_key(header: str) -> str | None:
    """Extract a cross-chain pairing key from a FASTA/A3M header, or `None`."""
    text = header.lstrip(">").strip()
    if not text:
        return None
    if (match := _EXPLICIT_KEY.search(text)) is not None:
        value = match.group(1)
        return None if value.startswith("-") else value
    if (match := _UNIPROT_SPECIES.match(text)) is not None:
        return match.group("species")
    if (match := _UNIREF_SPECIES.match(text)) is not None:
        return match.group(1)
    return None


def has_pairing_keys(headers: Sequence[str]) -> bool:
    """Whether any non-query header (index >= 1) carries a recognized pairing key."""
    return any(pairing_key(header) is not None for header in headers[1:])


def paired_row_keys(sequences: Sequence[str], headers: Sequence[str]) -> list[str | None]:
    """Cross-chain pairing key of each paired row; without any key in the headers, rows pair by position."""
    if has_pairing_keys(headers):
        return [None, *map(pairing_key, headers[1:])]
    return [f"row {k}" if k and set(sequence) - {"-"} else None for k, sequence in enumerate(sequences)]


def integer_key(key: str, names: dict[str, int]) -> int:
    """`key` as an int32: taxonomy ids keep their value, other keys are numbered in `names`, shared by all chains."""
    if key.isdigit() and int(key) < _NAMED_KEY_BASE:
        return int(key)
    return names.setdefault(key, _NAMED_KEY_BASE + len(names))


def parse_fasta(text: str) -> tuple[list[str], list[str]]:
    sequences: list[str] = []
    headers: list[str] = []
    chunks: list[str] = []
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if current is not None:
                headers.append(current)
                sequences.append("".join(chunks))
            current = line[1:].strip()
            chunks = []
        elif current is not None:
            chunks.append("".join(line.split()))
    if current is not None:
        headers.append(current)
        sequences.append("".join(chunks))
    return sequences, headers


def read_a3m(path: Path | str) -> tuple[list[str], list[str]]:
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            return parse_fasta(handle.read())
    return parse_fasta(path.read_text())


def split_insertions(row: str) -> tuple[list[str], list[int]]:
    """An A3M row as its aligned columns plus per-column insertion counts."""
    columns: list[str] = []
    deletions: list[int] = []
    count = 0
    for char in row:
        if char != "-" and char.islower():
            count += 1
            continue
        columns.append(char)
        deletions.append(count)
        count = 0
    return columns, deletions
