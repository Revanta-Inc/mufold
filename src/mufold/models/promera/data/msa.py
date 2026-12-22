from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from mufold.models.promera.data.ccd import DNA, PROTEIN, RNA, STD_AA, STD_DNA, STD_RNA, TOKEN_INDEX
from mufold.msa import has_pairing_keys, pairing_key, split_insertions

__all__ = [
    "MSA",
    "Taxonomy",
    "chain_msa",
    "dummy_msa",
    "encode_letters",
    "pair_msas",
]

type Taxonomy = Callable[[str], int]
"""Maps a UniRef100 ID to an NCBI taxon ID. Return -1 when unknown."""

_LETTERS = {PROTEIN: set(STD_AA.values()), RNA: set(STD_RNA.values()), DNA: set(STD_DNA.values())}
_UNKNOWN_LETTER = {PROTEIN: "X", RNA: "N", DNA: "N"}


@dataclass(frozen=True, slots=True)
class MSA:
    letters: np.ndarray  # [n_seq, n_res] single characters
    deletions: np.ndarray  # [n_seq, n_res] int
    taxonomy: np.ndarray  # [n_seq] int, -1 where unknown


def dummy_msa(seq: str) -> MSA:
    """The query alone, used for chains without an alignment."""
    return MSA(
        letters=np.array([list(seq)]),
        deletions=np.zeros((1, len(seq)), int),
        taxonomy=np.array([-1]),
    )


def _standard_letter(char: str, mol_type: str | None) -> str:
    if char == "-" or mol_type is None:
        return char
    if mol_type in _LETTERS:
        return char if char in _LETTERS[mol_type] else _UNKNOWN_LETTER[mol_type]
    return "X"


type Records = tuple[list[str], list[str]]
"""Sequences and their corresponding descriptions."""


_SPECIES_KEY_BASE = 10**12
_ROW_KEY_BASE = 2 * 10**12


def chain_msa(
    unpaired: Records | None,
    paired: Records | None,
    mol_type: str | None,
    taxonomy: Taxonomy | None = None,
    *,
    species_ids: dict[str, int] | None = None,
) -> MSA:
    seen: set[str] = set()
    letters, deletions, taxa = [], [], []
    species_map = {} if species_ids is None else species_ids

    def add(sequence: str, tax: int) -> None:
        columns, dels = split_insertions(sequence)
        letters.append([_standard_letter(c, mol_type) for c in columns])
        deletions.append(dels)
        taxa.append(tax)

    if paired is not None:
        p_seqs, p_descs = paired
        keyed = has_pairing_keys(p_descs)
        for row_idx, (sequence, description) in enumerate(zip(p_seqs, p_descs, strict=True)):
            seen.add(sequence.replace("-", "").upper())
            if row_idx == 0 or not sequence or set(sequence) <= {"-"}:
                tax = -1
            elif not keyed:
                tax = -(_ROW_KEY_BASE + row_idx)
            else:
                pk = pairing_key(description)
                if pk is None:
                    tax = -1
                elif pk.isdigit() and int(pk) < _SPECIES_KEY_BASE:
                    tax = -(int(pk) + 2)
                else:
                    tax = -species_map.setdefault(pk, _SPECIES_KEY_BASE + len(species_map) + 2)
            add(sequence, tax)
    if unpaired is not None:
        for sequence, description in zip(*unpaired, strict=True):
            dedup = sequence.replace("-", "").upper()
            if dedup in seen:
                continue
            seen.add(dedup)
            header = (">" + description).split()[0]
            tax = -1
            if taxonomy is not None and header.startswith(">UniRef100"):
                tax = taxonomy(header[1:])
            add(sequence, tax)
    return MSA(np.array(letters), np.array(deletions), np.array(taxa))


def encode_letters(letters: np.ndarray, mol_type: str) -> np.ndarray:
    """Alignment letters -> ``TOKENS`` indices; gaps are ``<gap>``."""
    if mol_type == PROTEIN:
        table = {v: k for k, v in STD_AA.items()} | {"M": "MET"}
    elif mol_type == RNA:
        table = {v: k for k, v in STD_RNA.items()}
    elif mol_type == DNA:
        table = {v: k for k, v in STD_DNA.items()}
    else:
        table = {"X": "<other>"}
    lookup = {letter: TOKEN_INDEX[name] for letter, name in table.items()} | {"-": 1}
    flat = [lookup[c] for c in letters.ravel().tolist()]
    return np.asarray(flat, np.int64).reshape(letters.shape)


def pair_msas(msas: dict[str, MSA], max_pairs: int = 8192, max_total: int = 16384) -> tuple[np.ndarray, np.ndarray]:
    chain_ids = list(msas)
    by_taxon: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for key in chain_ids:
        for i, tax in enumerate(msas[key].taxonomy.tolist()):
            if tax != -1:
                by_taxon[tax].append((key, i))
    # Reproduced as written: a taxon qualifies with two hits, even from one chain.
    shared = sorted(
        ((k, v) for k, v in by_taxon.items() if len(v) > 1),
        key=lambda item: len({c for c, _ in item[1]}),
        reverse=True,
    )
    paired_set = {entry for _, pairs in shared for entry in pairs}
    available = {c: deque(i for i in range(1, len(msas[c].letters)) if (c, i) not in paired_set) for c in chain_ids}

    rows: list[list[int]] = [[0] * len(chain_ids)]
    flags: list[list[int]] = [[1] * len(chain_ids)]

    tiers: dict[int, list[dict[str, list[int]]]] = defaultdict(list)
    for _, pairs in shared:
        occurrences: dict[str, list[int]] = defaultdict(list)
        for chain_id, seq_idx in pairs:
            occurrences[chain_id].append(seq_idx)
        tiers[len(occurrences)].append(dict(occurrences))

    done = False
    for coverage in sorted(tiers, reverse=True):
        tier_rows = []
        for occurrences in tiers[coverage]:
            for i in range(min(len(v) for v in occurrences.values())):
                tier_rows.append(
                    (
                        [occurrences[c][i] if c in occurrences else -1 for c in chain_ids],
                        [int(c in occurrences) for c in chain_ids],
                    )
                )
        # Rows whose present chains all have early (high-confidence) hits first.
        tier_rows.sort(key=lambda r: sum(np.log(abs(idx) + 1e-10) for idx in r[0]))
        for row, flag in tier_rows:
            rows.append(row)
            flags.append(flag)
            if len(rows) >= max_pairs:
                done = True
                break
        if done:
            break

    max_left = max((len(v) for v in available.values()), default=0)
    for _ in range(min(max_total - len(rows), max_left)):
        rows.append([available[c].popleft() if available[c] else -1 for c in chain_ids])
        flags.append([0] * len(chain_ids))
        if len(rows) >= max_total:
            break
    return np.asarray(rows, np.int64), np.asarray(flags, np.int64)
