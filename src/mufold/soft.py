from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np

from mufold.alphabet import AMINO_ACIDS
from mufold.design.losses import DEFAULT_STRAIGHT_THROUGH, straight_through_inputs
from mufold.job import Job, Protein, has_chain_break, resolved_chain_ids
from mufold.prepared import PreparedJob

__all__ = [
    "AtomTopology",
    "LmInputMode",
    "RoundedResidue",
    "SoftInputs",
    "SoftSequence",
    "apply_af3_soft_msa",
    "encode_soft_channel",
    "encode_soft_channels",
    "materialize_soft_job",
    "prepare_soft_inputs",
    "resolve_soft_rows",
    "rounded_metadata",
    "update_profile_query",
]

type AtomTopology = Literal["argmax", "base_sequence"]
type LmInputMode = Literal["soft", "hard"]

_AA_INDEX = {letter: i for i, letter in enumerate(AMINO_ACIDS)}
_SUM_TOL = 1e-3


def _parse_probabilities(raw: Any) -> np.ndarray:
    """Validate dense ``[L, 20]`` arrays or sparse ``[{aa: prob}]`` rows into float32 ``[L, 20]``."""
    is_sparse = (
        isinstance(raw, Sequence)
        and not isinstance(raw, (str, bytes, bytearray))
        and bool(raw)
        and isinstance(raw[0], Mapping)
    )
    if is_sparse:
        rows = np.zeros((len(raw), len(AMINO_ACIDS)), dtype=np.float64)
        for i, item in enumerate(raw):
            if not isinstance(item, Mapping) or not item:
                raise ValueError(f"sparse probability row {i} must be a non-empty mapping of amino acid to probability")
            for letter, value in item.items():
                if not isinstance(letter, str) or letter not in _AA_INDEX:
                    raise ValueError(f"unknown amino acid {letter!r} in sparse row {i}; expected one of {AMINO_ACIDS}")
                if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
                    raise TypeError(
                        f"probability for {letter!r} in row {i} must be a number, not {type(value).__name__}"
                    )
                rows[i, _AA_INDEX[letter]] = float(value)
    else:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != len(AMINO_ACIDS):
            raise ValueError(f"probabilities must have shape [L, {len(AMINO_ACIDS)}] with L >= 1, got {arr.shape}")
        rows = arr
    if not np.isfinite(rows).all():
        raise ValueError("soft sequence probabilities must be finite")
    if (rows < 0.0).any():
        raise ValueError("soft sequence probabilities must be nonnegative")
    totals = rows.sum(axis=-1)
    if np.any(np.abs(totals - 1.0) > _SUM_TOL):
        bad = np.flatnonzero(np.abs(totals - 1.0) > _SUM_TOL)[:5].tolist()
        raise ValueError(f"soft sequence probability rows {bad} must sum to 1 within {_SUM_TOL}")
    return (rows / totals[:, None]).astype(np.float32)


@dataclass(frozen=True, slots=True)
class RoundedResidue:
    chain_id: str
    position: int
    amino_acid: str

    def as_dict(self) -> dict[str, Any]:
        return {"chain_id": self.chain_id, "position": self.position, "amino_acid": self.amino_acid}


@dataclass(frozen=True, slots=True, eq=False)
class SoftSequence:
    chain_id: str
    probabilities: np.ndarray
    positions: tuple[int, ...] | None = None

    def __init__(
        self,
        chain_id: str,
        probabilities: Any,
        positions: Sequence[int] | None = None,
    ) -> None:
        if not isinstance(chain_id, str) or not chain_id:
            raise ValueError("SoftSequence.chain_id must be a non-empty string")
        probs = _parse_probabilities(probabilities)
        pos_tuple: tuple[int, ...] | None = None
        if positions is not None:
            pos_list: list[int] = []
            seen: set[int] = set()
            for p in positions:
                if isinstance(p, bool) or not isinstance(p, (int, np.integer)) or int(p) < 1:
                    raise ValueError(f"soft sequence positions must be positive 1-based integers, got {p!r}")
                val = int(p)
                if val in seen:
                    raise ValueError(f"duplicate soft sequence position {val} on chain {chain_id!r}")
                seen.add(val)
                pos_list.append(val)
            if len(pos_list) != len(probs):
                raise ValueError(f"chain {chain_id!r} has {len(pos_list)} positions but {len(probs)} probability rows")
            pos_tuple = tuple(pos_list)
        probs.setflags(write=False)
        object.__setattr__(self, "chain_id", chain_id)
        object.__setattr__(self, "probabilities", probs)
        object.__setattr__(self, "positions", pos_tuple)


@dataclass(frozen=True, slots=True)
class SoftInputs:
    sequence: tuple[SoftSequence, ...]
    straight_through: frozenset[str] = field(default=DEFAULT_STRAIGHT_THROUGH, kw_only=True)
    atom_topology: AtomTopology = field(default="argmax", kw_only=True)
    lm_input: LmInputMode = field(default="soft", kw_only=True)

    def __init__(
        self,
        sequence: Sequence[SoftSequence] | SoftSequence,
        *,
        straight_through: Collection[str] = DEFAULT_STRAIGHT_THROUGH,
        atom_topology: AtomTopology = "argmax",
        lm_input: LmInputMode = "soft",
    ) -> None:
        items = (sequence,) if isinstance(sequence, SoftSequence) else tuple(sequence)
        if not items or not all(isinstance(item, SoftSequence) for item in items):
            raise ValueError("SoftInputs.sequence must contain one or more SoftSequence objects")
        if atom_topology not in ("argmax", "base_sequence"):
            raise ValueError(f"atom_topology must be 'argmax' or 'base_sequence', got {atom_topology!r}")
        if lm_input not in ("soft", "hard"):
            raise ValueError(f"lm_input must be 'soft' or 'hard', got {lm_input!r}")
        object.__setattr__(self, "sequence", items)
        object.__setattr__(self, "straight_through", straight_through_inputs(straight_through))
        object.__setattr__(self, "atom_topology", atom_topology)
        object.__setattr__(self, "lm_input", lm_input)


def _update_a3m_query(a3m: str | None, sequence: str) -> str | None:
    if not a3m:
        return a3m
    lines = a3m.splitlines(keepends=True)
    out: list[str] = []
    in_first_record = False
    replaced = False
    for line in lines:
        if line.startswith(">"):
            if in_first_record:
                out.append(sequence + "\n")
                in_first_record = False
                replaced = True
            elif not replaced:
                in_first_record = True
            out.append(line)
            continue
        if in_first_record:
            continue
        out.append(line)
    if in_first_record:
        out.append(sequence + "\n")
    return "".join(out)


def materialize_soft_job(
    job: Job, soft: SoftInputs
) -> tuple[Job, tuple[RoundedResidue, ...], dict[tuple[str, int], np.ndarray]]:
    assigned = resolved_chain_ids(job)
    chain_owner: dict[str, tuple[int, object]] = {}
    for entry_idx, (entry, cids) in enumerate(zip(job.sequences, assigned, strict=True)):
        if has_chain_break(entry):
            raise ValueError(
                "soft_inputs cannot be used with chain-break separators (':'/'|'); pass separate Protein entries"
            )
        for cid in cids:
            chain_owner[cid] = (entry_idx, entry)

    probs_by_pos: dict[tuple[str, int], np.ndarray] = {}
    rounded: list[RoundedResidue] = []
    overrides_by_chain: dict[str, dict[int, str]] = {}

    for item in soft.sequence:
        if item.chain_id not in chain_owner:
            raise ValueError(f"soft sequence references unknown chain {item.chain_id!r}")
        _, entry = chain_owner[item.chain_id]
        if not isinstance(entry, Protein):
            raise ValueError(f"soft sequence chain {item.chain_id!r} must be a Protein, not {type(entry).__name__}")
        seq_len = len(entry.sequence)
        if item.positions is None:
            if len(item.probabilities) != seq_len:
                raise ValueError(
                    f"full-chain soft sequence for {item.chain_id!r} has {len(item.probabilities)} rows "
                    f"but sequence length is {seq_len}"
                )
            positions = tuple(range(1, seq_len + 1))
        else:
            positions = item.positions
        modified = {mod.position for mod in entry.modifications}
        chain_map = overrides_by_chain.setdefault(item.chain_id, {})
        for pos, row in zip(positions, item.probabilities, strict=True):
            if not 1 <= pos <= seq_len:
                raise ValueError(f"soft sequence position {pos} is outside chain {item.chain_id!r} (length {seq_len})")
            if pos in modified:
                raise ValueError(
                    f"soft sequence position {pos} on chain {item.chain_id!r} overlaps a residue modification"
                )
            key = (item.chain_id, pos)
            if key in probs_by_pos:
                raise ValueError(f"duplicate soft sequence override at chain {item.chain_id!r}, position {pos}")
            probs_by_pos[key] = row
            letter = AMINO_ACIDS[int(np.argmax(row))]
            chain_map[pos] = letter
            rounded.append(RoundedResidue(item.chain_id, pos, letter))

    if soft.atom_topology == "base_sequence":
        return job, tuple(rounded), probs_by_pos

    new_entries = []
    for entry, cids in zip(job.sequences, assigned, strict=True):
        if not isinstance(entry, Protein) or not any(cid in overrides_by_chain for cid in cids):
            new_entries.append(entry)
            continue
        per_chain_seqs: list[tuple[str, str]] = []
        for cid in cids:
            chars = list(entry.sequence)
            for pos, letter in overrides_by_chain.get(cid, {}).items():
                chars[pos - 1] = letter
            per_chain_seqs.append((cid, "".join(chars)))
        unique_seqs = {seq for _, seq in per_chain_seqs}
        if len(unique_seqs) == 1:
            seq = next(iter(unique_seqs))
            new_entries.append(
                replace(
                    entry,
                    sequence=seq,
                    unpaired_msa=_update_a3m_query(entry.unpaired_msa, seq),
                    paired_msa=_update_a3m_query(entry.paired_msa, seq),
                )
            )
        else:
            for cid, seq in per_chain_seqs:
                new_entries.append(
                    replace(
                        entry,
                        ids=(cid,),
                        copies=None,
                        sequence=seq,
                        unpaired_msa=_update_a3m_query(entry.unpaired_msa, seq),
                        paired_msa=_update_a3m_query(entry.paired_msa, seq),
                    )
                )
    return replace(job, sequences=tuple(new_entries)), tuple(rounded), probs_by_pos


def prepare_soft_inputs[P: PreparedJob](
    job: Job | P,
    soft: SoftInputs,
    featurize: Callable[[Job], P],
) -> tuple[P, tuple[RoundedResidue, ...], dict[tuple[str, int], np.ndarray]]:
    if isinstance(job, PreparedJob):
        if soft.atom_topology == "argmax":
            raise ValueError("soft_inputs with atom_topology='argmax' requires a Job, not a prebuilt JobFeatures")
        probs_by_pos: dict[tuple[str, int], np.ndarray] = {}
        rounded: list[RoundedResidue] = []
        for item in soft.sequence:
            chain_rows = np.flatnonzero(job.token_chain_id == item.chain_id)
            if len(chain_rows) == 0:
                raise ValueError(f"soft sequence references unknown chain {item.chain_id!r}")
            kinds = {str(k) for k in job.token_mol_type[chain_rows]}
            if kinds != {"protein"}:
                raise ValueError(
                    f"soft sequence chain {item.chain_id!r} must be a Protein, got molecule types {sorted(kinds)}"
                )
            if item.positions is None:
                if len(chain_rows) != len(item.probabilities):
                    raise ValueError(
                        f"full-chain soft sequence for {item.chain_id!r} has {len(item.probabilities)} rows "
                        f"but prepared chain has {len(chain_rows)} tokens"
                    )
                positions = tuple(int(r) for r in job.token_res_id[chain_rows])
            else:
                positions = item.positions
            for pos, row in zip(positions, item.probabilities, strict=True):
                key = (item.chain_id, pos)
                if key in probs_by_pos:
                    raise ValueError(f"duplicate soft sequence override at chain {item.chain_id!r}, position {pos}")
                probs_by_pos[key] = row
                rounded.append(RoundedResidue(item.chain_id, pos, AMINO_ACIDS[int(np.argmax(row))]))
        return job, tuple(rounded), probs_by_pos
    materialized, rounded_tuple, probs_by_pos = materialize_soft_job(job, soft)
    return featurize(materialized), rounded_tuple, probs_by_pos


def resolve_soft_rows(
    prepared: PreparedJob, probs_by_pos: Mapping[tuple[str, int], np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Map ``(chain_id, 1-based position)`` probability vectors onto `prepared`'s real token rows."""
    pairs = [((chain, pos), (chain, pos)) for chain, pos in probs_by_pos]
    resolved = prepared.resolve_pairs(pairs)
    rows = resolved[:, 0].astype(np.int32)
    probs = np.stack([probs_by_pos[key] for key in probs_by_pos], axis=0).astype(np.float32)
    return rows, probs


def encode_soft_channel(
    probs: np.ndarray,
    channel: str,
    straight_through: Collection[str],
    aa_columns: Sequence[int],
    vocab_size: int,
) -> np.ndarray:
    """Encode `[K, 20]` probabilities into `[K, vocab_size]` float32 for one forward sequence channel."""
    cols = np.asarray(aa_columns, dtype=np.int32)
    out = np.zeros((len(probs), vocab_size), dtype=np.float32)
    if channel in straight_through:
        out[np.arange(len(probs)), cols[np.argmax(probs, axis=-1)]] = 1.0
    else:
        out[:, cols] = probs.astype(np.float32, copy=False)
    return out


def encode_soft_channels(
    probs: np.ndarray,
    soft: SoftInputs,
    aa_columns: Sequence[int],
    vocab_size: int,
    *,
    residues_vocab: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    st = soft.straight_through
    res_vocab = vocab_size if residues_vocab is None else residues_vocab
    return (
        encode_soft_channel(probs, "residues", st, aa_columns, res_vocab),
        encode_soft_channel(probs, "alignment", st, aa_columns, vocab_size),
        encode_soft_channel(probs, "profile", st, aa_columns, vocab_size),
    )


def update_profile_query(
    profile: np.ndarray,
    rows: np.ndarray,
    old_query: np.ndarray,
    new_profile: np.ndarray,
    denom: np.ndarray | float | int,
) -> np.ndarray:
    """Replace the query row's contribution to `profile` at `rows` without disturbing homolog frequencies."""
    out = np.asarray(profile, dtype=np.float32).copy()
    scale = np.maximum(np.asarray(denom, dtype=np.float32), 1.0)
    if scale.ndim == 1:
        scale = scale[:, None]
    out[rows] = out[rows] + (new_profile - old_query) / scale
    return out


def rounded_metadata(rounded: Sequence[RoundedResidue], base: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Attach serialized ``rounded_residues`` to a ``Prediction.metadata`` mapping when non-empty."""
    meta: dict[str, Any] = {} if base is None else dict(base)
    if rounded:
        meta["rounded_residues"] = [r.as_dict() for r in rounded]
    return meta


def apply_af3_soft_msa(
    job: PreparedJob,
    msa_int: np.ndarray,
    profile: np.ndarray,
    rows: np.ndarray,
    aln_enc: np.ndarray,
    prof_enc: np.ndarray,
    *,
    n_real_msa: int,
    gap_token: int = 31,
    vocab_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject soft query alignment & profile updates into AF3-style `[p_msa; u_msa]` MSAs."""
    msa_oh = np.eye(vocab_size, dtype=np.float32)[msa_int]
    n_tok = job.n_token
    asym_id = np.asarray(job.features["asym_id"])[:n_tok]
    entity_id = np.asarray(job.features["entity_id"])[:n_tok]
    mol_types = job.token_mol_type
    protein_entities = {int(entity_id[i]) for i in range(n_tok) if str(mol_types[i]) == "protein"}
    need_pairing = len(protein_entities) > 1

    msa_real = msa_int[:n_real_msa]
    old_query = msa_oh[0, rows].copy()
    denoms = np.ones(len(rows), dtype=np.float32)

    chain_depth_cache: dict[int, tuple[int, bool]] = {}
    for k, r in enumerate(rows.tolist()):
        aid = int(asym_id[r])
        if aid not in chain_depth_cache:
            chain_cols = np.flatnonzero(asym_id == aid)
            non_all_gap = int(np.sum(np.any(msa_real[:, chain_cols] != gap_token, axis=1)))
            dup_query = (
                not need_pairing
                and n_real_msa >= 2
                and bool(np.array_equal(msa_real[1, chain_cols], msa_real[0, chain_cols]))
            )
            depth = max(non_all_gap - (1 if dup_query else 0), 1)
            chain_depth_cache[aid] = (depth, dup_query)
        depth, dup_query = chain_depth_cache[aid]
        msa_oh[0, r] = aln_enc[k]
        if dup_query:
            msa_oh[1, r] = aln_enc[k]
        denoms[k] = float(depth)

    updated_profile = update_profile_query(profile, rows, old_query, prof_enc, denoms)
    return msa_oh, updated_profile
