import time
import warnings
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import httpx
import numpy as np

from mufold.models.boltz2.data import const
from mufold.msa import has_pairing_keys, pairing_key, parse_fasta
from mufold.msa_server import DEFAULT_HOST_URL, PairingStrategy, run_mmseqs2

__all__ = [
    "MAX_MSA_SEQS",
    "MAX_PAIRED_SEQS",
    "MAX_TOTAL_SEQS",
    "ChainMSA",
    "affinity_msa_features",
    "chain_msa_from_a3m",
    "fetch_server_msas",
    "msa_features",
    "server_msa_rows",
]

MAX_MSA_SEQS = 8192
"""Applied after deduplicating each alignment."""
MAX_PAIRED_SEQS = 8192
MAX_TOTAL_SEQS = 16384

NUM_TOKENS = const.num_tokens
_GAP = const.token_ids["-"]
_MET = const.token_ids["MET"]
_UNK = const.token_ids["UNK"]
_PROTEIN = const.chain_type_ids["PROTEIN"]

# const.prot_letter_to_token: upper-case letters are columns; lower case are insertions.
_LETTER_TO_ID = np.full(256, -1, dtype=np.int16)
for _letter, _name in const.prot_letter_to_token.items():
    _LETTER_TO_ID[ord(_letter)] = const.token_ids[_name]


@dataclass(frozen=True, eq=False)
class ChainMSA:
    residues: np.ndarray
    deletions: np.ndarray
    keys: np.ndarray

    def __post_init__(self) -> None:
        rows = self.keys.shape[0]
        if self.residues.ndim != 2 or self.residues.shape[0] != rows or rows == 0:
            raise ValueError(f"residues {self.residues.shape} do not match keys {rows}")
        if self.deletions.shape != self.residues.shape:
            raise ValueError(f"deletions {self.deletions.shape} != {self.residues.shape}")

    @property
    def num_rows(self) -> int:
        return int(self.keys.shape[0])

    @property
    def length(self) -> int:
        return int(self.residues.shape[1])

    @classmethod
    def from_rows(cls, rows: Iterable[tuple[int | None, str]], *, max_seqs: int | None = MAX_MSA_SEQS) -> "ChainMSA":
        seen: set[str] = set()
        residues: list[np.ndarray] = []
        deletions: list[np.ndarray] = []
        keys: list[int] = []
        for key, raw in rows:
            line = raw.strip()
            if not line:
                continue
            ungapped = line.replace("-", "").upper()
            if ungapped in seen:
                continue
            seen.add(ungapped)
            res, dels = _parse_row(line)
            if residues and len(res) != len(residues[0]):
                raise ValueError(
                    f"MSA row {len(residues)} has {len(res)} columns, the query has {len(residues[0])}: {line[:60]}"
                )
            residues.append(res)
            deletions.append(dels)
            keys.append(-1 if key is None else int(key))
            if max_seqs is not None and len(keys) >= max_seqs:
                break
        if not keys:
            raise ValueError("the MSA has no sequences")
        return cls(
            residues=np.stack(residues),
            deletions=np.stack(deletions),
            keys=np.asarray(keys, dtype=np.int32),
        )

    @classmethod
    def from_a3m(cls, text: str, *, max_seqs: int | None = MAX_MSA_SEQS) -> "ChainMSA":
        return cls.from_rows(((None, seq) for seq in _a3m_sequences(text)), max_seqs=max_seqs)


def _parse_row(line: str) -> tuple[np.ndarray, np.ndarray]:
    """One aligned row as residue codes plus insertions before each column."""
    raw = np.frombuffer(line.encode("ascii", errors="replace"), dtype=np.uint8)
    inserted = (raw >= ord("a")) & (raw <= ord("z"))
    columns = np.flatnonzero(~inserted)
    codes = _LETTER_TO_ID[raw[columns]]
    if (codes < 0).any():
        bad = sorted({chr(c) for c in raw[columns][codes < 0]})
        raise ValueError(f"unexpected characters {bad} in MSA row {line[:60]}")
    before = np.cumsum(inserted, dtype=np.int64)[columns]
    return codes.astype(np.int8), np.diff(before, prepend=0).astype(np.int16)


def _a3m_sequences(text: str) -> list[str]:
    records: list[list[str]] = []
    current: list[str] | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            current = []
            records.append(current)
            continue
        if current is None:
            current = []
            records.append(current)
        current.append(line)
    return ["".join(record) for record in records]


def server_msa_rows(paired: str | None, unpaired: str) -> list[tuple[int, str]]:
    paired_rows = (paired or "").strip().splitlines()[1::2][:MAX_PAIRED_SEQS]
    keys = [k for k, s in enumerate(paired_rows) if s != "-" * len(s)]
    paired_rows = [s for s in paired_rows if s != "-" * len(s)]
    unpaired_rows = unpaired.strip().splitlines()[1::2]
    unpaired_rows = unpaired_rows[: MAX_TOTAL_SEQS - len(paired_rows)]
    if paired_rows:
        unpaired_rows = unpaired_rows[1:]
    return list(zip(keys + [-1] * len(unpaired_rows), paired_rows + unpaired_rows, strict=True))


_SPECIES_KEY_BASE = 1_000_000_000


def chain_msa_from_a3m(
    unpaired: str | None,
    paired: str | None = None,
    *,
    species_ids: dict[str, int] | None = None,
    max_seqs: int | None = MAX_MSA_SEQS,
) -> ChainMSA | None:
    if unpaired is None and paired is None:
        return None
    paired_seqs, paired_headers = parse_fasta(paired) if paired else ([], [])
    unpaired_seqs, _ = parse_fasta(unpaired) if unpaired else ([], [])
    if not paired_seqs and not unpaired_seqs:
        return None
    if not paired_seqs:
        return ChainMSA.from_rows(((None, seq) for seq in unpaired_seqs), max_seqs=max_seqs)

    paired_seqs = paired_seqs[:MAX_PAIRED_SEQS]
    paired_headers = paired_headers[:MAX_PAIRED_SEQS]
    keyed = has_pairing_keys(paired_headers)
    species_map = {} if species_ids is None else species_ids

    rows: list[tuple[int | None, str]] = []
    # Query row first (always paired as row 0 by _pair_rows; key -1 avoids duplicating row 0).
    query = paired_seqs[0]
    has_query = bool(query and query != "-" * len(query))
    if has_query:
        rows.append((None, query))
    elif unpaired_seqs:
        rows.append((None, unpaired_seqs[0]))
        has_query = True
    for k, (seq, header) in enumerate(zip(paired_seqs[1:], paired_headers[1:], strict=True), start=1):
        if not seq or seq == "-" * len(seq):
            continue
        if not keyed:
            row_key: int | None = k
        else:
            pk = pairing_key(header)
            if pk is None:
                row_key = None
            elif pk.isdigit() and int(pk) < _SPECIES_KEY_BASE:
                row_key = int(pk)
            else:
                row_key = species_map.setdefault(pk, _SPECIES_KEY_BASE + len(species_map))
        rows.append((row_key, seq))

    extra_unpaired = unpaired_seqs[1:] if has_query and unpaired_seqs else unpaired_seqs
    extra_unpaired = extra_unpaired[: max(0, MAX_TOTAL_SEQS - len(rows))]
    rows.extend((None, seq) for seq in extra_unpaired)
    if not rows:
        return None
    return ChainMSA.from_rows(rows, max_seqs=max_seqs)


def fetch_server_msas(
    sequences: Sequence[str],
    *,
    max_seqs: int | None = MAX_MSA_SEQS,
    pairing_strategy: PairingStrategy = "greedy",
    host_url: str = DEFAULT_HOST_URL,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[ChainMSA]:
    seqs = list(sequences)
    if len(set(seqs)) != len(seqs):
        raise ValueError("pass one sequence per protein entity; entity sequences are distinct")
    paired: list[str | None] = [None] * len(seqs)
    if len(seqs) > 1:
        paired = list(
            run_mmseqs2(
                seqs,
                pairing=True,
                use_env=True,
                pairing_strategy=pairing_strategy,
                host_url=host_url,
                client=client,
                sleep=sleep,
            )
        )
    unpaired = run_mmseqs2(seqs, pairing=False, use_env=True, host_url=host_url, client=client, sleep=sleep)
    return [ChainMSA.from_rows(server_msa_rows(p, u), max_seqs=max_seqs) for p, u in zip(paired, unpaired, strict=True)]


# --------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------


def _chain_alignment(
    asym_id: int, residue_types: np.ndarray, msa: ChainMSA | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dummy = (residue_types[None, :], np.zeros((1, len(residue_types)), np.int16), np.array([-1]))
    if msa is None:
        return dummy
    query = msa.residues[0].astype(np.int64)
    if len(query) != len(residue_types):
        warnings.warn(
            f"MSA of chain {asym_id} has {len(query)} columns but the chain has "
            f"{len(residue_types)} residues; using a single-sequence MSA",
            stacklevel=3,
        )
        return dummy
    residues = msa.residues
    mismatch = np.flatnonzero(residue_types != query)
    if len(mismatch):
        input_met = residue_types[mismatch] == _MET
        input_unk = residue_types[mismatch] == _UNK
        msa_unk = query[mismatch] == _UNK
        if not ((input_met.all() and msa_unk.all()) or input_unk.all()):
            warnings.warn(
                f"MSA query of chain {asym_id} does not match its sequence; using a single-sequence MSA",
                stacklevel=3,
            )
            return dummy
        residues = residues.copy()
        residues[0] = residue_types
    return residues, msa.deletions, msa.keys


def _pair_rows(
    chain_ids: Sequence[int],
    keys: Mapping[int, np.ndarray],
    *,
    max_seqs: int,
    max_pairs: int = MAX_PAIRED_SEQS,
    max_total: int = MAX_TOTAL_SEQS,
) -> tuple[np.ndarray, np.ndarray]:
    # Rows sharing a key across (or within) chains, in chain then row order.
    taxonomy: dict[int, list[tuple[int, int]]] = {}
    for c in chain_ids:
        for row in np.flatnonzero(keys[c] != -1):
            taxonomy.setdefault(int(keys[c][row]), []).append((c, int(row)))
    groups = [pairs for pairs in taxonomy.values() if len(pairs) > 1]
    groups.sort(key=lambda pairs: len({c for c, _ in pairs}), reverse=True)  # stable

    # Rows used for pairing remain eligible for unpaired sampling.
    available = {c: deque(range(1, len(keys[c]))) for c in chain_ids}

    def fill(row: dict[int, int], flags: dict[int, int]) -> None:
        for c in chain_ids:
            if c not in row:
                flags[c] = 0
                row[c] = available[c].popleft() if available[c] else -1

    pairing: list[dict[int, int]] = [dict.fromkeys(chain_ids, 0)]
    is_paired: list[dict[int, int]] = [dict.fromkeys(chain_ids, 1)]
    for pairs in groups:
        occurrences: dict[int, list[int]] = {}
        for c, row in pairs:
            occurrences.setdefault(c, []).append(row)
        for i in range(max(len(v) for v in occurrences.values())):
            row = {c: rows[i % len(rows)] for c, rows in occurrences.items()}
            flags = dict.fromkeys(occurrences, 1)
            fill(row, flags)
            pairing.append(row)
            is_paired.append(flags)
            if len(pairing) >= max_pairs:
                break
        if len(pairing) >= max_pairs:
            break

    max_left = max(len(v) for v in available.values())
    for _ in range(min(max_total - len(pairing), max_left)):
        row, flags = {}, {}
        fill(row, flags)
        pairing.append(row)
        is_paired.append(flags)
        if len(pairing) >= max_total:
            break

    pairing, is_paired = pairing[:max_seqs], is_paired[:max_seqs]
    as_array = lambda rows: np.array([[r[c] for c in chain_ids] for r in rows], np.int64)  # noqa: E731
    return as_array(pairing), as_array(is_paired)


def msa_features(
    token_asym_id: np.ndarray,
    token_res_idx: np.ndarray,
    token_mol_type: np.ndarray,
    chain_res_type: Mapping[int, np.ndarray],
    chain_msas: Mapping[int, ChainMSA],
    *,
    max_seqs: int = MAX_TOTAL_SEQS,
    zero_deletions: bool = False,
) -> dict[str, np.ndarray]:
    """Tokens must be contiguous and ordered by chain. For a crop, supply the cropped tokens and the full per-chain
    residue types.
    """
    asym = np.asarray(token_asym_id, dtype=np.int64)
    res_idx = np.asarray(token_res_idx, dtype=np.int64)
    mol_type = np.asarray(token_mol_type)
    if np.any(np.diff(asym) < 0):
        raise ValueError("token chains must be contiguous and ascending")
    chain_ids = [int(c) for c in np.unique(asym)]
    for c, msa in chain_msas.items():
        if c in chain_ids and np.any(mol_type[asym == c] != _PROTEIN):
            raise ValueError(f"chain {c} is not a protein; only protein chains take an MSA")
        if not isinstance(msa, ChainMSA):
            raise TypeError(f"chain {c}: expected a ChainMSA, got {type(msa).__name__}")

    alignments = {c: _chain_alignment(c, np.asarray(chain_res_type[c], np.int64), chain_msas.get(c)) for c in chain_ids}
    pairing, is_paired = _pair_rows(chain_ids, {c: a[2] for c, a in alignments.items()}, max_seqs=max_seqs)

    rows, n_tok = len(pairing), len(asym)
    msa = np.full((rows, n_tok), _GAP, dtype=np.int64)
    deletion = np.zeros((rows, n_tok), dtype=np.int16)
    paired = np.zeros((rows, n_tok), dtype=np.float32)
    for k, c in enumerate(chain_ids):
        residues, deletions, _ = alignments[c]
        if zero_deletions:
            # Only the query row retains deletion counts.
            deletions = np.concatenate([deletions[:1], np.zeros_like(deletions[1:])])
        tokens = np.flatnonzero(asym == c)
        seq = pairing[:, k]
        present = seq[:, None] >= 0
        gather = (np.maximum(seq, 0)[:, None], res_idx[tokens][None, :])
        msa[:, tokens] = np.where(present, residues[gather], _GAP)
        deletion[:, tokens] = np.where(present, deletions[gather], 0)
        paired[:, tokens] = is_paired[:, k, None]

    flat = (np.arange(n_tok, dtype=np.int32)[None, :] * NUM_TOKENS + msa.astype(np.int32)).ravel()
    counts = np.bincount(flat, minlength=n_tok * NUM_TOKENS).reshape(n_tok, NUM_TOKENS)
    deletion_value = np.float32(np.pi / 2) * np.arctan(deletion.astype(np.float32) / np.float32(3))
    return {
        "msa": msa,
        "msa_paired": paired,
        "deletion_value": deletion_value,
        "has_deletion": deletion > 0,
        "deletion_mean": deletion_value.mean(axis=0, dtype=np.float64).astype(np.float32),
        "profile": counts.astype(np.float32) / np.float32(rows),
        "msa_mask": np.ones((rows, n_tok), dtype=np.int64),
    }


def affinity_msa_features(
    token_asym_id: np.ndarray,
    token_res_idx: np.ndarray,
    token_mol_type: np.ndarray,
    chain_res_type: Mapping[int, np.ndarray],
    chain_msas: Mapping[int, ChainMSA],
    *,
    zero_deletions: bool = False,
) -> dict[str, np.ndarray]:
    feats = msa_features(
        token_asym_id,
        token_res_idx,
        token_mol_type,
        chain_res_type,
        chain_msas,
        max_seqs=1,
        zero_deletions=zero_deletions,
    )
    return {"profile_affinity": feats["profile"], "deletion_mean_affinity": feats["deletion_mean"]}
