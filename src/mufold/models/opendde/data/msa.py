import string
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mufold.models.opendde.data.constants import (
    GAP_RESTYPE,
    MSA_DNA_TO_ID,
    MSA_PROTEIN_TO_ID,
    MSA_RNA_TO_ID,
    N_RESTYPES,
)
from mufold.models.opendde.data.structure import MolType
from mufold.msa import has_pairing_keys, pairing_key, parse_fasta

__all__ = [
    "Alignment",
    "ChainMsa",
    "alignment_from_a3m",
    "assemble_msa",
    "encode_alignment",
    "species_ids",
    "token_columns",
]

_ALPHABETS: dict[str, dict[str, int]] = {
    "protein": MSA_PROTEIN_TO_ID,
    "dna": MSA_DNA_TO_ID,
    "rna": MSA_RNA_TO_ID,
}
_LOWERCASE = str.maketrans("", "", string.ascii_lowercase)
# Deletion counts are squashed into [0, 1) before the model sees them.
_DELETION_SCALE = 3.0


@dataclass(frozen=True, slots=True)
class Alignment:
    msa: np.ndarray
    deletions: np.ndarray

    def __post_init__(self) -> None:
        if self.msa.shape != self.deletions.shape:
            raise ValueError(f"{self.msa.shape=} does not match {self.deletions.shape=}")

    @property
    def depth(self) -> int:
        return self.msa.shape[0]

    @property
    def n_res(self) -> int:
        return self.msa.shape[1]


def encode_alignment(sequences: Sequence[str], mol_type: MolType) -> tuple[np.ndarray, np.ndarray]:
    """Encode aligned sequences into residue ids and per-position deletion counts."""
    try:
        alphabet = _ALPHABETS[mol_type]
    except KeyError:
        raise ValueError(f"{mol_type!r} has no alignment alphabet") from None
    if not sequences:
        return np.zeros((0, 0), np.int32), np.zeros((0, 0), np.int32)

    # ASCII lookup: -1 marks a character that is an insertion, not a column.
    lookup = np.full(128, -1, np.int32)
    for char, value in alphabet.items():
        lookup[ord(char)] = value

    n_res = sum(1 for char in sequences[0] if char in alphabet)
    msa = np.full((len(sequences), n_res), GAP_RESTYPE, np.int32)
    deletions = np.zeros((len(sequences), n_res), np.int32)

    for row, sequence in enumerate(sequences):
        codes = np.frombuffer(sequence.encode("ascii", errors="replace"), np.uint8)
        mapped = lookup[codes]
        aligned = mapped >= 0
        # Insertions before each aligned column, from the running count of
        # non-column characters.
        before = np.cumsum(~aligned)[aligned]
        counts = np.diff(before, prepend=0)

        keep = min(int(aligned.sum()), n_res)
        msa[row, :keep] = mapped[aligned][:keep]
        deletions[row, :keep] = counts[:keep]
    return msa, deletions


def alignment_from_a3m(
    a3m: str,
    mol_type: MolType,
    *,
    max_depth: int | None = None,
    deduplicate: bool = True,
) -> Alignment:
    sequences, _ = parse_fasta(a3m)
    if deduplicate:
        seen: set[str] = set()
        unique = []
        for sequence in sequences:
            key = sequence.translate(_LOWERCASE)
            if key not in seen:
                seen.add(key)
                unique.append(sequence)
        sequences = unique
    if max_depth is not None:
        sequences = sequences[:max_depth]

    msa, deletions = encode_alignment(sequences, mol_type)
    return Alignment(msa=msa, deletions=deletions)


def query_only(sequence: str, mol_type: MolType) -> Alignment:
    msa, deletions = encode_alignment([sequence], mol_type)
    return Alignment(msa=msa, deletions=deletions)



_POLYMERS = ("protein", "rna", "dna")
MAX_MSA_SIZE = 16384
MAX_PAIRED_PER_SPECIES = 600


@dataclass(frozen=True, slots=True)
class ChainMsa:
    mol_type: str
    sequence: str
    unpaired: str = ""
    paired: str = ""


def species_ids(descriptions: Sequence[str]) -> list[str]:
    return [pairing_key(d) or "" for d in descriptions]


def _paired_species_ids(sequences: Sequence[str], descriptions: Sequence[str]) -> list[str]:
    """Species/pairing keys for a paired alignment: explicit header keys, or 1-based row indices when unkeyed."""
    if len(sequences) <= 1:
        return [""] * len(sequences)
    if has_pairing_keys(descriptions):
        return ["", *(pairing_key(d) or "" for d in descriptions[1:])]
    return ["", *(str(k) if s and not (set(s) <= {"-"}) else "" for k, s in enumerate(sequences[1:], start=1))]


@dataclass(slots=True)
class _Block:
    msa: np.ndarray
    deletions: np.ndarray
    species: np.ndarray  # object array of str


def _with_newline(a3m: str) -> str:
    return a3m if not a3m or a3m.endswith("\n") else a3m + "\n"


def _records(
    query: str, mol_type: str, a3m: str, *, dedup: bool, depth_limit: int | None = None
) -> tuple[list[str], list[str]]:
    """Parse, truncate, deduplicate, default to the query, verify."""
    sequences, descriptions = parse_fasta(a3m)
    if depth_limit and 0 < depth_limit < len(sequences):
        sequences, descriptions = sequences[:depth_limit], descriptions[:depth_limit]
    if dedup:
        seen: set[str] = set()
        kept_seqs, kept_descs = [], []
        for seq, desc in zip(sequences, descriptions, strict=True):
            key = seq.translate(_LOWERCASE)
            if key not in seen:
                seen.add(key)
                kept_seqs.append(seq)
                kept_descs.append(desc)
        sequences, descriptions = kept_seqs, kept_descs
    sequences = sequences or [query]
    descriptions = descriptions or ["Original query"]
    if mol_type in _POLYMERS:
        # Only the width is checked: the file need not repeat the query verbatim.
        width = encode_alignment([query], mol_type)[0].shape
        if encode_alignment([sequences[0]], mol_type)[0].shape != width:
            raise ValueError(f"MSA query/size mismatch for a {mol_type} chain")
    elif sequences[0] != query:
        raise ValueError("MSA query mismatch for a non-polymer chain")
    return sequences, descriptions


def _raw_msa(
    query: str,
    mol_type: str,
    a3m: str,
    *,
    dedup: bool,
    depth_limit: int | None = None,
    paired: bool = False,
) -> _Block:
    sequences, descriptions = _records(query, mol_type, a3m, dedup=dedup, depth_limit=depth_limit)
    # Non-polymers are encoded with the protein alphabet: "X" is the unknown residue.
    msa, deletions = encode_alignment(sequences, mol_type if mol_type in _POLYMERS else "protein")
    ids = _paired_species_ids(sequences, descriptions) if paired else species_ids(descriptions)
    return _Block(msa, deletions, np.array(ids, dtype=object))


def _pair_by_species(paired: list[_Block], max_paired: int, max_per_species: int) -> list[_Block]:
    chain_species_map: list[dict[str, np.ndarray]] = []
    counts: dict[str, int] = {}
    min_hits: dict[str, int] = {}
    for block in paired:
        ids = block.species
        if ids.size == 0 or (ids.size == 1 and not ids[0]):
            chain_species_map.append({})
            continue
        order = ids.argsort()
        ids, rows = ids[order], np.arange(len(block.species))[order]
        species, first = np.unique(ids, return_index=True)
        mapping = dict(zip(species, np.split(rows, first[1:]), strict=True))
        chain_species_map.append(mapping)
        for sp in species:
            counts[sp] = counts.get(sp, 0) + 1
        for sp, idxs in mapping.items():
            min_hits[sp] = min(min_hits.get(sp, max_per_species), len(idxs))

    ranked: dict[int, list[str]] = {}
    for sp, count in counts.items():
        if sp and count > 1:
            ranked.setdefault(count, []).append(sp)

    pair_idxs = [np.zeros((1, len(paired)), dtype=np.int32)]  # the query always pairs
    total = 0
    for count in sorted(ranked, reverse=True):
        blocks = []
        for sp in ranked[count]:
            n = min_hits[sp]
            blocks.append(
                np.stack(
                    [m[sp][:n] if sp in m else np.full(n, -1, dtype=np.int32) for m in chain_species_map],
                    axis=1,
                )
            )
        rows = np.concatenate(blocks, axis=0)
        rank = np.sum(np.log(np.abs(rows.astype(np.float32)) + 1e-10), axis=1)
        pair_idxs.append(rows[np.argsort(rank)])
        total += rows.shape[0]
        if total >= max_paired:
            break
    final = np.concatenate(pair_idxs, axis=0)[:max_paired]

    out = []
    for i, block in enumerate(paired):
        sel = final[:, i]
        # Index -1 selects an appended padding row: gaps, no deletions.
        msa = np.concatenate([block.msa, np.full((1, block.msa.shape[1]), GAP_RESTYPE)])
        dels = np.concatenate([block.deletions, np.zeros((1, block.msa.shape[1]), np.int32)])
        out.append(_Block(msa[sel], dels[sel], block.species))
    return out


def assemble_msa(
    chains: Sequence[ChainMsa],
    token_columns: np.ndarray,
    *,
    msa_pair_as_unpair: bool = True,
    max_msa_size: int = MAX_MSA_SIZE,
    max_paired_per_species: int = MAX_PAIRED_PER_SPECIES,
    depth_limit: int | None = None,
) -> dict[str, np.ndarray]:
    """Per-chain alignments -> MSA features."""
    if not chains:
        raise ValueError("no alignments to assemble")
    need_pairing = len({c.sequence for c in chains if c.mol_type == "protein"}) > 1

    unpaired, paired, profiles, deletion_means = [], [], [], []
    for chain in chains:
        u_a3m, p_a3m = _with_newline(chain.unpaired), _with_newline(chain.paired)
        if msa_pair_as_unpair and p_a3m:
            seqs, descs = _records(chain.sequence, chain.mol_type, p_a3m + u_a3m, dedup=True)
            u_a3m = "".join(f">{d}\n{q}\n" for q, d in zip(seqs, descs, strict=True))
        polymer = chain.mol_type in _POLYMERS
        skip = not polymer or len(chain.sequence) <= 4
        if polymer:
            up = _raw_msa(
                chain.sequence,
                chain.mol_type,
                u_a3m if not skip and chain.mol_type in ("protein", "rna") else "",
                dedup=True,
                depth_limit=depth_limit,
            )
            pp = _raw_msa(
                chain.sequence,
                chain.mol_type,
                p_a3m if not skip and need_pairing and chain.mol_type == "protein" else "",
                dedup=False,
                paired=True,
            )
        else:
            up = pp = _raw_msa(chain.sequence, "ligand", "", dedup=False)
        unpaired.append(up)
        paired.append(pp)
        n_cols = up.msa.shape[1]
        flat = (np.arange(n_cols, dtype=np.int32)[None, :] * N_RESTYPES + up.msa.astype(np.int32)).ravel()
        counts = np.bincount(flat, minlength=n_cols * N_RESTYPES).reshape(n_cols, N_RESTYPES)
        profiles.append((counts / up.msa.shape[0]).astype(np.float32))
        deletion_means.append(np.mean(up.deletions, axis=0))

    max_paired = max_msa_size // 2
    if need_pairing:
        paired = _pair_by_species(paired, max_paired, max_paired_per_species)
        for i, (up, pp) in enumerate(zip(unpaired, paired, strict=True)):
            seen = {row.tobytes() for row in pp.msa.astype(np.int8)}
            keep = [j for j, row in enumerate(up.msa.astype(np.int8)) if row.tobytes() not in seen]
            unpaired[i] = _Block(up.msa[keep], up.deletions[keep], up.species[keep])

    # Drop paired rows that are gaps in every chain.
    non_gap = np.any(np.concatenate([pp.msa for pp in paired], axis=1) != GAP_RESTYPE, axis=1)
    paired = [_Block(pp.msa[non_gap], pp.deletions[non_gap], pp.species) for pp in paired]

    # Crop: paired rows first, then as many unpaired rows as fit.
    n_paired = [min(pp.msa.shape[0], max_paired) for pp in paired]
    n_unpaired = [max(0, min(up.msa.shape[0], max_msa_size - n)) for up, n in zip(unpaired, n_paired, strict=True)]
    paired = [_Block(pp.msa[:n], pp.deletions[:n], pp.species) for pp, n in zip(paired, n_paired, strict=True)]
    unpaired = [_Block(up.msa[:n], up.deletions[:n], up.species) for up, n in zip(unpaired, n_unpaired, strict=True)]

    depth = max(up.msa.shape[0] for up in unpaired)

    def side_by_side(blocks: list[np.ndarray], pad: int) -> np.ndarray:
        return np.concatenate(
            [np.pad(b, ((0, depth - b.shape[0]), (0, 0)), constant_values=pad) for b in blocks],
            axis=1,
        )

    u_msa = side_by_side([up.msa for up in unpaired], GAP_RESTYPE)
    u_dels = side_by_side([up.deletions for up in unpaired], 0)
    p_depth = max(pp.msa.shape[0] for pp in paired)
    p_msa = np.concatenate([pp.msa for pp in paired], axis=1)[:p_depth]
    p_dels = np.concatenate([pp.deletions for pp in paired], axis=1)[:p_depth]
    msa = np.concatenate([p_msa, u_msa], axis=0)
    deletions = np.concatenate([p_dels, u_dels], axis=0)

    # Non-protein chains: rows that are gaps across the whole chain show the query.
    start = 0
    for chain, up in zip(chains, unpaired, strict=True):
        cols = np.arange(start, start + up.msa.shape[1])
        start += up.msa.shape[1]
        if chain.mol_type != "protein" and cols.size:
            gap_rows = np.flatnonzero(np.all(msa[:, cols] == GAP_RESTYPE, axis=1))
            msa[np.ix_(gap_rows, cols)] = msa[0, cols]

    msa = np.clip(msa[:, token_columns], -128, 127).astype(np.int8).astype(np.int64)
    deletions = np.clip(deletions[:, token_columns], -128, 127).astype(np.int8).astype(np.float32)
    profile = np.concatenate(profiles)[token_columns]
    deletion_mean = np.concatenate(deletion_means)[token_columns]
    return {
        "msa": np.eye(N_RESTYPES, dtype=np.float32)[msa],
        "msa_mask": np.ones(msa.shape, np.float32),
        "deletion_matrix": deletions,
        "has_deletion": np.clip(deletions, 0.0, 1.0)[..., None],
        "deletion_value": (np.arctan(deletions / _DELETION_SCALE) * (2.0 / np.pi)).astype(np.float32)[..., None],
        "profile": profile.astype(np.float32),
        "deletion_mean": deletion_mean.astype(np.float32)[..., None],
    }


def token_columns(asym_id: np.ndarray, residue_index: np.ndarray, sequences: Sequence[str]) -> np.ndarray:
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in sequences])])
    columns = []
    for aid, res in zip(asym_id.tolist(), residue_index.tolist(), strict=True):
        within = 1 <= res <= len(sequences[aid])
        columns.append(offsets[aid] + (res - 1 if within else 0))
    return np.asarray(columns, np.int64)
