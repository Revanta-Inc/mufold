from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mufold.alphabet import AMINO_ACIDS
from mufold.job import MSA, Assembly, Protein, has_chain_break, resolved_chain_ids
from mufold.prepared import PreparedJob

__all__ = [
    "DEFAULT_STRAIGHT_THROUGH",
    "SEQUENCE_INPUTS",
    "AtomTopology",
    "LmInputMode",
    "RoundedResidue",
    "SoftChannels",
    "SoftInputs",
    "SoftSequence",
    "apply_af3_soft_msa",
    "encode_soft_channel",
    "encode_soft_channels",
    "inject_soft_sequence",
    "materialize_soft_job",
    "prepare_soft_inputs",
    "resolve_soft_rows",
    "rounded",
    "rounded_metadata",
    "sequence_input",
    "straight_through",
    "straight_through_inputs",
    "update_profile_query",
]

SEQUENCE_INPUTS = ("residues", "alignment", "profile")

DEFAULT_STRAIGHT_THROUGH = frozenset({"profile"})


def rounded(x: jax.Array) -> jax.Array:
    return jax.nn.one_hot(x.argmax(-1), x.shape[-1], dtype=x.dtype)


@jax.custom_jvp
def straight_through(x: jax.Array) -> jax.Array:
    """:func:`rounded` ``x`` in the forward pass, exactly, and ``x``'s own gradient in the backward pass."""
    return rounded(x)


@straight_through.defjvp
def _straight_through_jvp(primals: tuple, tangents: tuple) -> tuple:
    (x,), (dx,) = primals, tangents
    return rounded(x), dx


_apply_straight_through = straight_through


def straight_through_inputs(names: Any) -> frozenset[str]:
    """Validated names of the sequence inputs to feed straight-through (rounded forward, soft gradient)."""
    found = frozenset(names)
    if unknown := sorted(found - set(SEQUENCE_INPUTS)):
        raise ValueError(f"unknown sequence inputs {unknown}; choose from {SEQUENCE_INPUTS}")
    return found


def sequence_input(
    probabilities: jax.Array, name: str, straight_through_inputs: frozenset[str], columns: Any, width: int
) -> jax.Array:
    """`[L, width]`: the design's sequence as the model's input `name` (one of `SEQUENCE_INPUTS`)."""
    return encode_soft_channel(probabilities, name, straight_through_inputs, columns, width)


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


def _update_msa(msa: MSA | None, sequence: str) -> MSA | None:
    if msa is None:
        return None
    return MSA(_update_a3m_query(msa.unpaired, sequence), _update_a3m_query(msa.paired, sequence))


def materialize_soft_job(
    job: Assembly, soft: SoftInputs
) -> tuple[Assembly, tuple[RoundedResidue, ...], dict[tuple[str, int], np.ndarray]]:
    assigned = resolved_chain_ids(job)
    chain_owner: dict[str, tuple[int, object]] = {}
    for entry_idx, (entry, cids) in enumerate(zip(job.components, assigned, strict=True)):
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
    for entry, cids in zip(job.components, assigned, strict=True):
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
                    msa=_update_msa(entry.msa, seq),
                )
            )
        else:
            for cid, seq in per_chain_seqs:
                new_entries.append(
                    replace(
                        entry,
                        chain_ids=(cid,),
                        copies=None,
                        sequence=seq,
                        msa=_update_msa(entry.msa, seq),
                    )
                )
    return replace(job, components=tuple(new_entries)), tuple(rounded), probs_by_pos


def prepare_soft_inputs[P: PreparedJob](
    job: Assembly | P,
    soft: SoftInputs,
    featurize: Callable[[Assembly], P],
) -> tuple[P, tuple[RoundedResidue, ...], dict[tuple[str, int], np.ndarray]]:
    if isinstance(job, PreparedJob):
        if soft.atom_topology == "argmax":
            raise ValueError("soft_inputs with atom_topology='argmax' requires an Assembly, not a prebuilt JobFeatures")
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


class SoftChannels(NamedTuple):
    residues: jax.Array
    alignment: jax.Array
    profile: jax.Array


def encode_soft_channel(
    probs: jax.Array | np.ndarray,
    channel: str,
    straight_through: Collection[str],
    aa_columns: Sequence[int] | jax.Array | np.ndarray,
    vocab_size: int,
) -> jax.Array:
    """Encode `[K, 20]` probabilities into `[K, vocab_size]` preserving floating dtype for one forward channel."""
    if channel not in SEQUENCE_INPUTS:
        raise ValueError(f"unknown sequence input {channel!r}; choose from {SEQUENCE_INPUTS}")
    p = jnp.asarray(probs)
    if not jnp.issubdtype(p.dtype, jnp.floating):
        p = p.astype(jnp.float32)
    if channel in straight_through:
        p = _apply_straight_through(p)
    return jnp.zeros((p.shape[0], vocab_size), dtype=p.dtype).at[:, jnp.asarray(aa_columns, dtype=jnp.int32)].set(p)


def encode_soft_channels(
    probs: jax.Array | np.ndarray,
    soft: SoftInputs | Collection[str],
    aa_columns: Sequence[int] | jax.Array | np.ndarray,
    vocab_size: int,
    *,
    residues_vocab: int | None = None,
) -> SoftChannels:
    st = soft.straight_through if isinstance(soft, SoftInputs) else soft
    res_vocab = vocab_size if residues_vocab is None else residues_vocab
    return SoftChannels(
        residues=encode_soft_channel(probs, "residues", st, aa_columns, res_vocab),
        alignment=encode_soft_channel(probs, "alignment", st, aa_columns, vocab_size),
        profile=encode_soft_channel(probs, "profile", st, aa_columns, vocab_size),
    )


def update_profile_query(
    profile: jax.Array | np.ndarray,
    rows: jax.Array | np.ndarray,
    old_query: jax.Array | np.ndarray,
    new_profile: jax.Array | np.ndarray,
    denom: jax.Array | np.ndarray | float | int,
) -> jax.Array:
    """Replace the query row's contribution to `profile` at `rows`, clamped so entries stay nonnegative."""
    new_p = jnp.asarray(new_profile)
    dtype = new_p.dtype if jnp.issubdtype(new_p.dtype, jnp.floating) else jnp.float32
    out = jnp.asarray(profile, dtype=dtype)
    idx = jnp.asarray(rows, dtype=jnp.int32)
    old_q = jnp.asarray(old_query, dtype=dtype)
    scale = jnp.maximum(jnp.asarray(denom, dtype=dtype), jnp.asarray(1.0, dtype=dtype))
    if scale.ndim == 1:
        scale = scale[:, None]
    weight = jnp.minimum(jnp.asarray(1.0, dtype=dtype) / scale, jnp.sum(out[idx] * old_q, axis=-1, keepdims=True))
    return out.at[idx].set(out[idx] + weight * (new_p.astype(dtype) - old_q))


def inject_soft_sequence(
    residues: jax.Array | np.ndarray,
    msa: jax.Array | np.ndarray | None,
    profile: jax.Array | np.ndarray | None,
    rows: jax.Array | np.ndarray,
    channels: SoftChannels,
    *,
    denom: jax.Array | np.ndarray | float | int = 1.0,
    query_entries: jax.Array | None = None,
    replace_profile: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Inject encoded soft ``SoftChannels`` into `(residues, msa, profile)` at `rows`."""
    idx = jnp.asarray(rows, dtype=jnp.int32)
    res_dtype = channels.residues.dtype
    res_arr = jnp.asarray(residues)
    res_oh = (
        jax.nn.one_hot(res_arr, channels.residues.shape[-1], dtype=res_dtype)
        if res_arr.ndim == 1
        else res_arr.astype(res_dtype)
    )
    updated_residues = res_oh.at[idx].set(channels.residues)
    if msa is None:
        updated_profile = (
            None
            if profile is None
            else jnp.asarray(profile, dtype=channels.profile.dtype).at[idx].set(channels.profile)
        )
        return updated_residues, None, updated_profile
    aln_dtype = channels.alignment.dtype
    msa_arr = jnp.asarray(msa)
    msa_oh = (
        jax.nn.one_hot(msa_arr, channels.alignment.shape[-1], dtype=aln_dtype)
        if msa_arr.ndim == 2
        else msa_arr.astype(aln_dtype)
    )
    if query_entries is not None:
        updated_msa = msa_oh.at[:, idx].set(jnp.where(query_entries[..., None], channels.alignment, msa_oh[:, idx]))
    else:
        updated_msa = msa_oh.at[0, idx].set(channels.alignment)
    if profile is None:
        updated_profile = None
    elif replace_profile:
        updated_profile = jnp.asarray(profile, dtype=channels.profile.dtype).at[idx].set(channels.profile)
    else:
        updated_profile = update_profile_query(profile, idx, msa_oh[0, idx], channels.profile, denom)
    return updated_residues, updated_msa, updated_profile


def rounded_metadata(rounded: Sequence[RoundedResidue], base: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Attach serialized ``rounded_residues`` to a ``Prediction.metadata`` mapping when non-empty."""
    meta: dict[str, Any] = {} if base is None else dict(base)
    if rounded:
        meta["rounded_residues"] = [r.as_dict() for r in rounded]
    return meta


def apply_af3_soft_msa(
    job: PreparedJob,
    msa_int: jax.Array | np.ndarray,
    profile: jax.Array | np.ndarray,
    rows: jax.Array | np.ndarray,
    aln_enc: jax.Array | np.ndarray,
    prof_enc: jax.Array | np.ndarray,
    *,
    n_real_msa: int,
    gap_token: int = 31,
    vocab_size: int = 32,
) -> tuple[jax.Array, jax.Array]:
    """Inject soft query alignment & profile updates into AF3-style `[p_msa; u_msa]` MSAs."""
    aln_arr = jnp.asarray(aln_enc)
    prof_arr = jnp.asarray(prof_enc)
    dtype = aln_arr.dtype if jnp.issubdtype(aln_arr.dtype, jnp.floating) else jnp.float32
    msa_int_np = np.asarray(msa_int, dtype=np.int32)
    msa_oh = jax.nn.one_hot(jnp.asarray(msa_int_np), vocab_size, dtype=dtype)
    token_mask = job.token_mask
    real_cols = np.flatnonzero(token_mask)
    alloc_to_real = np.full(len(token_mask), -1, dtype=np.intp)
    alloc_to_real[real_cols] = np.arange(len(real_cols), dtype=np.intp)
    asym_id = job.asym_id
    mol_types = job.token_mol_type
    msa_real = msa_int_np[:n_real_msa]
    protein_chains = sorted({int(asym_id[i]) for i in range(job.n_token) if str(mol_types[i]) == "protein"})
    unique_protein_seqs = {tuple(msa_real[0, real_cols[asym_id == c]].tolist()) for c in protein_chains}
    need_pairing = len(unique_protein_seqs) > 1

    rows_np = np.asarray(rows, dtype=np.int32)
    rows_idx = jnp.asarray(rows_np, dtype=jnp.int32)
    old_query = msa_oh[0, rows_idx]
    prof_np = np.asarray(profile, dtype=np.float32)
    denoms = np.ones(len(rows_np), dtype=np.float32)
    dup_indices: list[int] = []

    chain_depth_cache: dict[int, tuple[int, bool]] = {}
    for k, r in enumerate(rows_np.tolist()):
        real_idx = int(alloc_to_real[r])
        if real_idx < 0:
            raise ValueError(f"soft sequence row {r} points to a padded token")
        aid = int(asym_id[real_idx])
        if aid not in chain_depth_cache:
            chain_cols = real_cols[asym_id == aid]
            dup_query = (
                not need_pairing
                and n_real_msa >= 2
                and bool(np.array_equal(msa_real[1, chain_cols], msa_real[0, chain_cols]))
            )
            if dup_query:
                depth = max(int(np.sum(np.any(msa_real[1:, chain_cols] != gap_token, axis=1))), 1)
            elif not need_pairing:
                depth = 1
            else:
                q_one_hot = np.eye(vocab_size, dtype=np.float32)[msa_real[0, chain_cols]]
                if np.allclose(prof_np[chain_cols], q_one_hot, atol=1e-5):
                    depth = 1
                else:
                    depth = max(int(np.sum(np.any(msa_real[:, chain_cols] != gap_token, axis=1))), 1)
            chain_depth_cache[aid] = (depth, dup_query)
        depth, dup_query = chain_depth_cache[aid]
        if dup_query:
            dup_indices.append(k)
        denoms[k] = float(depth)

    msa_oh = msa_oh.at[0, rows_idx].set(aln_arr.astype(dtype))
    if dup_indices:
        dup_k = np.asarray(dup_indices, dtype=np.int32)
        msa_oh = msa_oh.at[1, rows_idx[dup_k]].set(aln_arr[dup_k].astype(dtype))
    updated_profile = update_profile_query(profile, rows_idx, old_query, prof_arr, denoms)
    return msa_oh, updated_profile
