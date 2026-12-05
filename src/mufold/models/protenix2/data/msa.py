import string
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mufold.models.protenix2.data.constants import GAP, MSA_DNA_TO_ID, MSA_PROTEIN_TO_ID, MSA_RNA_TO_ID, N_RESTYPES
from mufold.msa import has_pairing_keys, pairing_key

__all__ = [
    "MAX_MSA_SIZE",
    "MAX_PAIRED_PER_SPECIES",
    "ChainMsa",
    "assemble_msa",
    "map_to_standard",
    "parse_fasta",
    "species_ids",
]

MAX_MSA_SIZE = 16384
MAX_PAIRED_PER_SPECIES = 600
_POLYMERS = ("protein", "rna", "dna")
_ALPHABETS: dict[str, dict[str, int]] = {"protein": MSA_PROTEIN_TO_ID, "rna": MSA_RNA_TO_ID, "dna": MSA_DNA_TO_ID}
_LOWERCASE = str.maketrans("", "", string.ascii_lowercase)
_QUERY_DESCRIPTION = "Original query"
_MIN_ALIGNED_LENGTH = 4  # chains of at most this many tokens get no alignment


@dataclass(frozen=True, slots=True)
class ChainMsa:
    mol_type: str
    sequence: str
    chain_id: str
    unpaired: str = ""
    paired: str = ""


def parse_fasta(text: str) -> tuple[list[str], list[str]]:
    sequences: list[str] = []
    descriptions: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            descriptions.append(line[1:])
            sequences.append("")
        elif sequences:
            sequences[-1] += line
    return sequences, descriptions


def species_ids(descriptions: Sequence[str]) -> list[str]:
    return [pairing_key(description) or "" for description in descriptions]


def _paired_species_ids(sequences: Sequence[str], descriptions: Sequence[str]) -> list[str]:
    """Species/pairing keys for a paired alignment: explicit header keys, or 1-based row indices when unkeyed."""
    if len(sequences) <= 1:
        return [""] * len(sequences)
    if has_pairing_keys(descriptions):
        return ["", *(pairing_key(d) or "" for d in descriptions[1:])]
    return ["", *(str(k) if s and not (set(s) <= {"-"}) else "" for k, s in enumerate(sequences[1:], start=1))]


def _encode(sequences: Sequence[str], mol_type: str) -> tuple[np.ndarray, np.ndarray]:
    """Residue ids and the insertions before each column."""
    alphabet = _ALPHABETS[mol_type]
    if not sequences:
        return np.zeros((0, 0), np.int32), np.zeros((0, 0), np.int32)
    lookup = np.full(128, -1, np.int32)
    for char, value in alphabet.items():
        lookup[ord(char)] = value
    columns = sum(1 for char in sequences[0] if char in alphabet)
    msa = np.zeros((len(sequences), columns), np.int32)
    deletions = np.zeros((len(sequences), columns), np.int32)
    for row, sequence in enumerate(sequences):
        mapped = lookup[np.frombuffer(sequence.encode("ascii"), np.uint8)]
        aligned = mapped >= 0
        before = np.cumsum(~aligned)[aligned]
        counts = np.diff(before, prepend=0)
        n = min(int(aligned.sum()), columns)
        msa[row, :n] = mapped[aligned][:n]
        deletions[row, :n] = counts[:n]
    return msa, deletions


@dataclass(slots=True)
class _RawMsa:
    """An alignment's rows and headers, deduplicated on request, never empty."""

    query: str
    mol_type: str
    sequences: list[str]
    descriptions: list[str]

    @classmethod
    def make(
        cls, query: str, mol_type: str, sequences: Sequence[str], descriptions: Sequence[str], *, dedup: bool
    ) -> "_RawMsa":
        sequences, descriptions = list(sequences), list(descriptions)
        if dedup:  # on the aligned columns: rows differing only in insertions are one
            seen: set[str] = set()
            kept_sequences, kept_descriptions = [], []
            for sequence, description in zip(sequences, descriptions, strict=False):
                key = sequence.translate(_LOWERCASE)
                if key not in seen:
                    seen.add(key)
                    kept_sequences.append(sequence)
                    kept_descriptions.append(description)
            sequences, descriptions = kept_sequences, kept_descriptions
        sequences = sequences or [query]
        descriptions = descriptions or [_QUERY_DESCRIPTION]
        if mol_type in _POLYMERS:
            # Only the width is checked: the alignment need not repeat the query verbatim.
            if _encode([query], mol_type)[0].shape != _encode([sequences[0]], mol_type)[0].shape:
                raise ValueError(f"MSA query/size mismatch for a {mol_type} chain")
        elif sequences[0] != query:
            raise ValueError(f"MSA query mismatch for a {mol_type} chain")
        return cls(query, mol_type, sequences, descriptions)

    @classmethod
    def from_a3m(cls, query: str, mol_type: str, a3m: str, *, dedup: bool) -> "_RawMsa":
        sequences, descriptions = parse_fasta(a3m)
        return cls.make(query, mol_type, sequences, descriptions, dedup=dedup)

    def to_a3m(self) -> str:
        return "\n".join(f">{d}\n{s}" for d, s in zip(self.descriptions, self.sequences, strict=True)) + "\n"

    def featurize(self, *, paired: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        msa, deletions = _encode(self.sequences, self.mol_type)
        ids = _paired_species_ids(self.sequences, self.descriptions) if paired else species_ids(self.descriptions)
        return msa, deletions, np.array(ids, dtype=object)


def _newline(a3m: str | None) -> str | None:
    return a3m + "\n" if a3m and not a3m.endswith("\n") else a3m


def chain_msa(
    mol_type: str,
    sequence: str,
    chain_id: str,
    *,
    unpaired: str | None = None,
    paired: str | None = None,
    pair_as_unpair: bool = True,
) -> ChainMsa:
    paired, unpaired = _newline(paired), _newline(unpaired)
    if pair_as_unpair and paired:
        merged = _RawMsa.from_a3m(sequence, mol_type, paired + (unpaired or ""), dedup=True)
        unpaired = merged.to_a3m()
    return ChainMsa(mol_type, sequence, chain_id, unpaired or "", paired or "")


def _pair_by_species(
    species: list[np.ndarray], max_paired: int, max_per_species: int, active: Sequence[bool]
) -> np.ndarray:
    """Returns row indices by paired row and chain. Missing rows use -1."""
    maps: list[dict[str, np.ndarray]] = []
    counts: dict[str, int] = {}
    min_hits: dict[str, int] = {}
    for ids, is_active in zip(species, active, strict=True):
        if ids.size == 0 or (ids.size == 1 and not ids[0]) or not is_active:
            maps.append({})
            continue
        order = ids.argsort()
        rows = np.arange(len(ids))[order]
        names, first = np.unique(ids[order], return_index=True)
        mapping = dict(zip(names, np.split(rows, first[1:]), strict=True))
        maps.append(mapping)
        for name in names:
            counts[name] = counts.get(name, 0) + 1
        for name, hits in mapping.items():
            min_hits[name] = min(min_hits.get(name, max_per_species), len(hits))

    ranked: dict[int, list[str]] = {}
    for name, count in counts.items():
        if name and count > 1:
            ranked.setdefault(count, []).append(name)

    blocks = [np.zeros((1, len(species)), np.int32)]  # the query always pairs
    total = 0
    for count in sorted(ranked, reverse=True):
        rows = np.concatenate(
            [
                np.stack(
                    [m[name][: min_hits[name]] if name in m else np.full(min_hits[name], -1, np.int32) for m in maps],
                    axis=1,
                )
                for name in ranked[count]
            ],
            axis=0,
        )
        rank = np.sum(np.log(np.abs(rows.astype(np.float32)) + 1e-10), axis=1)
        blocks.append(rows[np.argsort(rank)])
        total += rows.shape[0]
        if total >= max_paired:
            break
    return np.concatenate(blocks, axis=0)[:max_paired]


def map_to_standard(asym_id: np.ndarray, residue_index: np.ndarray, sequences: Sequence[str]) -> np.ndarray:
    lookup: dict[tuple[int, int], int] = {}
    for aid, sequence in enumerate(sequences):
        for res in range(1, len(sequence) + 1):
            lookup[(aid, res)] = len(lookup)
    return np.array(
        [
            lookup.get((a, r), lookup.get((a, 1), -1))
            for a, r in zip(asym_id.tolist(), residue_index.tolist(), strict=True)
        ],
        np.int64,
    )


def assemble_msa(
    chains: Sequence[ChainMsa],
    columns: np.ndarray,
    *,
    max_msa_size: int = MAX_MSA_SIZE,
    max_paired_per_species: int = MAX_PAIRED_PER_SPECIES,
) -> dict[str, np.ndarray]:
    """Per-chain alignments to features on the token axis."""
    if not chains:
        raise ValueError("no chains to align (the reference fails here too)")
    need_pairing = len({c.sequence for c in chains if c.mol_type == "protein"}) > 1
    active = [True] * len(chains)  # every chain of the metadata takes part (``active_chain_ids``)

    unpaired, paired, species = [], [], []
    profiles, deletion_means = [], []
    for chain in chains:
        polymer = chain.mol_type in _POLYMERS
        skip = not polymer or len(chain.sequence) <= _MIN_ALIGNED_LENGTH
        if polymer:
            up = _RawMsa.from_a3m(
                chain.sequence,
                chain.mol_type,
                chain.unpaired if not skip and chain.mol_type in ("protein", "rna") else "",
                dedup=True,
            )
            pp = _RawMsa.from_a3m(
                chain.sequence,
                chain.mol_type,
                chain.paired if not skip and need_pairing and chain.mol_type == "protein" else "",
                dedup=False,
            )
        else:  # ligand placeholders: the query alone, in the protein alphabet ("X" is unknown)
            up = pp = _RawMsa.make(chain.sequence, "protein", [], [], dedup=False)
        u_msa, u_del, _ = up.featurize()
        p_msa, p_del, p_species = pp.featurize(paired=True)
        unpaired.append([u_msa, u_del])
        paired.append([p_msa, p_del])
        species.append(p_species)
        n_cols = u_msa.shape[1]
        flat = (np.arange(n_cols, dtype=np.int32)[None, :] * N_RESTYPES + u_msa.astype(np.int32)).ravel()
        counts = np.bincount(flat, minlength=n_cols * N_RESTYPES).reshape(n_cols, N_RESTYPES)
        profiles.append((counts / u_msa.shape[0]).astype(np.float32))
        deletion_means.append(np.mean(u_del, axis=0))

    max_paired = max_msa_size // 2
    if need_pairing:
        selection = _pair_by_species(species, max_paired, max_paired_per_species, active)
        for i, (p_msa, p_del) in enumerate(paired):
            index = selection[:, i]
            paired[i] = [
                np.concatenate([p_msa, np.full((1, p_msa.shape[1]), GAP, p_msa.dtype)])[index],
                np.concatenate([p_del, np.zeros((1, p_del.shape[1]), p_del.dtype)])[index],
            ]
        # ``cleanup_unpaired_features``: unpaired rows already among the paired ones go.
        for i, ((u_msa, u_del), (p_msa, _)) in enumerate(zip(unpaired, paired, strict=True)):
            seen = {row.tobytes() for row in p_msa.astype(np.int8)}
            keep = [j for j, row in enumerate(u_msa.astype(np.int8)) if row.tobytes() not in seen]
            unpaired[i] = [u_msa[keep], u_del[keep]]

    # ``filter_all_gapped_rows``.
    non_gap = np.any(np.concatenate([p[0] for p, a in zip(paired, active, strict=True) if a], axis=1) != GAP, axis=1)
    paired = [[p_msa[non_gap], p_del[non_gap]] for p_msa, p_del in paired]

    # Crop: paired rows first, then as many unpaired rows as fit.
    blocks_u, blocks_p = [], []
    for (u_msa, u_del), (p_msa, p_del) in zip(unpaired, paired, strict=True):
        n_paired = min(p_msa.shape[0], max_paired)
        n_unpaired = max(0, min(u_msa.shape[0], max_msa_size - n_paired))
        blocks_u.append((u_msa[:n_unpaired], u_del[:n_unpaired]))
        blocks_p.append((p_msa[:n_paired], p_del[:n_paired]))

    depth = max(u.shape[0] for u, _ in blocks_u)

    def side_by_side(arrays: list[np.ndarray], fill: int) -> np.ndarray:
        return np.concatenate([np.pad(a, ((0, depth - a.shape[0]), (0, 0)), constant_values=fill) for a in arrays], 1)

    msa = np.concatenate(
        [np.concatenate([p for p, _ in blocks_p], axis=1), side_by_side([u for u, _ in blocks_u], GAP)], axis=0
    )
    deletions = np.concatenate(
        [np.concatenate([d for _, d in blocks_p], axis=1), side_by_side([d for _, d in blocks_u], 0)], axis=0
    )

    # The "forward compatibility patch": non-protein chains show their query where all-gap.
    start = 0
    for chain in chains:
        cols = np.arange(start, start + len(chain.sequence))
        start += len(chain.sequence)
        if chain.mol_type != "protein" and cols.size:
            gap_rows = np.flatnonzero(np.all(msa[:, cols] == GAP, axis=1))
            msa[np.ix_(gap_rows, cols)] = msa[0, cols]

    msa = np.clip(msa[:, columns], -128, 127).astype(np.int8)
    deletions = np.clip(deletions[:, columns], -128, 127).astype(np.int8)
    # 256-entry lookup table matches float64 arctan -> float32 bit-for-bit without allocating a float64 copy.
    del_lut = (np.arctan(np.arange(256, dtype=np.uint8).view(np.int8) / 3.0) * (2.0 / np.pi)).astype(np.float32)
    return {
        "msa": msa.astype(np.int64),
        "has_deletion": (deletions > 0).astype(np.float32),
        "deletion_value": del_lut[deletions.view(np.uint8)],
        "profile": np.concatenate(profiles)[columns].astype(np.float32),
        "deletion_mean": np.concatenate(deletion_means)[columns].astype(np.float32),
    }
