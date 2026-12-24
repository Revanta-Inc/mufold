from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from mufold.job import RNA, Assembly, Protein, resolved_chain_ids
from mufold.models.promera.data.ccd import DNA, PROTEIN, STD_TYPES, TOKENS, rname_to_token
from mufold.models.promera.data.ccd import RNA as RNA_TYPE
from mufold.models.promera.data.conditioning import DistanceConditioning
from mufold.models.promera.data.msa import MSA, Taxonomy, chain_msa, dummy_msa, encode_letters, pair_msas
from mufold.models.promera.data.structure import Chain, Residue, Structure, build_structure, to_atom_array
from mufold.msa import parse_fasta
from mufold.prepared import PreparedJob

__all__ = [
    "ATOM_KEYS",
    "MODEL_KEYS",
    "JobFeatures",
    "features_for_job",
    "featurize",
    "finalize_feats",
    "load_msas",
    "pad_atoms",
    "pad_features",
]

NUM_TOKENS = len(TOKENS)

# data.utils._atom_keys: per-atom arrays, padded along axis 0.
ATOM_KEYS = (
    "ref_pos",
    "ref_element",
    "ref_charge",
    "ref_space_uid",
    "ref_hydrogens",
    "atom_to_token",
    "ref_atom_name_chars",
    "atom_pad_mask",
    "atom_coords",
    "atom_resolved_mask",
    "atom_is_protein",
    "atom_is_rna",
    "atom_is_dna",
    "atom_is_ligand",
    "atom_is_std",
    "atom_supervise",
)

# Features the network reads; everything else stays host-side.
MODEL_KEYS = (
    *ATOM_KEYS,
    "restype",
    "profile",
    "deletion_mean",
    "is_epitope",
    "is_std",
    "asym_id",
    "entity_id",
    "sym_id",
    "cyclic_period",
    "residue_index",
    "token_index",
    "token_bonds",
    "token_pad_mask",
    "token_to_rep_atom",
    "msa",
    "msa_mask",
    "msa_paired",
    "deletion_value",
    "has_deletion",
    "frames_mask",
)


def _rep_atom(rname: str) -> str:
    if rname in ("GLY", "UNK"):
        return "CA"
    if rname in ("A", "G", "DA", "DG"):
        return "C4"
    if rname in ("C", "U", "DC", "DT"):
        return "C2"
    if rname in ("N", "DN"):
        return "C1'"
    return "CB"


def _conformer(residue: Residue, rng: np.random.RandomState) -> np.ndarray:
    """Centers coordinates, adds standard Gaussian noise, then rotates uniformly."""
    pos = residue.template.coord
    pos = pos - pos.mean(0)
    pos = pos + rng.randn(3) * 1.0
    # Rotation.random's legacy path: a normalized Gaussian quaternion.
    return pos @ Rotation.from_quat(rng.normal(size=4)).as_matrix().T


def _name_chars(name: str) -> list[int]:
    if len(name) > 4:
        raise ValueError(f"atom name {name!r} is longer than 4 characters")
    return [ord(c) - 32 for c in name] + [0] * (4 - len(name))


def _parse_a3m(text: str | None) -> tuple[list[str], list[str]] | None:
    if not text:
        return None
    seqs, descs = parse_fasta(text)
    return (seqs, descs) if seqs else None


def load_msas(
    job: Assembly,
    structure: Structure,
    taxonomy: Taxonomy | None = None,
    *,
    use_rna_msa: bool | None = None,
) -> dict[str, MSA]:
    """Each chain's alignment from the job's A3M text, or the query alone if it has none."""
    if use_rna_msa is None:
        use_rna_msa = any(
            isinstance(e, RNA) and bool(e.unpaired_msa and e.unpaired_msa.strip()) for e in job.components
        )
    assigned_ids = resolved_chain_ids(job)
    entries = {
        chain_id: entry for entry, entry_ids in zip(job.components, assigned_ids, strict=True) for chain_id in entry_ids
    }
    species_ids: dict[str, int] = {}
    out = {}
    for chain in structure.chains:
        entry = entries[chain.asym_id]
        unpaired = paired = None
        if isinstance(entry, Protein):
            unpaired = _parse_a3m(entry.unpaired_msa)
            paired = _parse_a3m(entry.paired_msa)
        elif isinstance(entry, RNA) and use_rna_msa:
            unpaired = _parse_a3m(entry.unpaired_msa)
        out[chain.asym_id] = (
            chain_msa(unpaired, paired, chain.type, taxonomy, species_ids=species_ids)
            if unpaired is not None or paired is not None
            else dummy_msa(chain.seq)
        )
    return out


def featurize(
    structure: Structure,
    msas: dict[str, MSA],
    *,
    rng: np.random.RandomState,
    pairing: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    feats: dict[str, Any] = defaultdict(list)
    asym_ids = [c.asym_id for c in structure.chains]
    entity_ids = list(dict.fromkeys(c.entity_id for c in structure.chains))
    sym_ids: dict[Any, list[str]] = defaultdict(list)
    for chain in structure.chains:
        sym_ids[chain.entity_id].append(chain.asym_id)

    tokens: list[tuple[Chain, Residue, int]] = []  # (chain, residue, rep atom)
    token_of: dict[tuple[str, int, str], int] = {}  # (asym_id, ridx, atom) -> token
    n_atoms = 0
    uid = 0
    for chain in structure.chains:
        for residue in chain.residues:
            t = residue.template
            aidx = n_atoms + np.arange(len(t))
            n_atoms += len(t)
            std = chain.is_std(residue)
            if std:
                tidx = np.full(len(t), len(tokens))
                rep = t.index(_rep_atom(residue.name))
                tokens.append((chain, residue, rep))
                reps = [aidx[rep]]
            else:
                tidx = len(tokens) + np.arange(len(t))
                tokens.extend((chain, residue, k) for k in range(len(t)))
                reps = aidx.tolist()
            for k, name in enumerate(t.atom_name.tolist()):
                token_of[(chain.asym_id, residue.index, name)] = int(tidx[k])

            feats["ref_pos"].extend(_conformer(residue, rng))
            feats["ref_element"].extend(t.atomic_number.tolist())
            feats["ref_charge"].extend(t.charge.tolist())
            feats["ref_hydrogens"].extend(t.n_hydrogens.tolist())
            feats["ref_atom_name"].extend(t.atom_name.tolist())
            feats["ref_space_uid"].extend([uid] * len(t))
            uid += 1
            if not std and len(t.bonds):
                feats["token_bonds"].extend(
                    zip(tidx[t.bonds[:, 0]].tolist(), tidx[t.bonds[:, 1]].tolist(), strict=True)
                )
            feats["atom_to_token"].extend(tidx.tolist())
            feats["token_to_rep_atom"].extend(reps)
            if std:
                frame = ("N", "CA", "C") if chain.type == PROTEIN else ("C1'", "C3'", "C4'")
                feats["frames_idx"].append([int(aidx[t.index(a)]) for a in frame])
                feats["frames_mask"].append(True)
            else:
                feats["frames_idx"].extend([[0, 0, 0]] * len(t))
                feats["frames_mask"].extend([False] * len(t))
            feats["atom_coords"].extend(np.zeros((len(t), 3)))
            feats["atom_resolved_mask"].extend([False] * len(t))
    feats["ref_atom_name_chars"] = [_name_chars(n) for n in feats["ref_atom_name"]]

    for index, (chain, residue, _) in enumerate(tokens):
        feats["residue_index"].append(residue.index)
        feats["residue_name"].append(residue.name)
        feats["asym_id"].append(asym_ids.index(chain.asym_id))
        feats["entity_id"].append(entity_ids.index(chain.entity_id))
        feats["asym_id_"].append(chain.asym_id)
        feats["entity_id_"].append(chain.entity_id)
        feats["sym_id"].append(sym_ids[chain.entity_id].index(chain.asym_id))
        feats["cyclic_period"].append(len(chain.residues) if chain.cyclic else 0)
        feats["restype"].append(rname_to_token(residue.name, chain.type))
        feats["is_protein"].append(int(chain.type == PROTEIN))
        feats["is_rna"].append(int(chain.type == RNA_TYPE))
        feats["is_dna"].append(int(chain.type == DNA))
        feats["is_ligand"].append(int(chain.type not in STD_TYPES))
        feats["is_std"].append(chain.is_std(residue))
        feats["token_index"].append(index)

    feats = {key: np.array(value) for key, value in feats.items()}
    if "token_bonds" not in feats:
        feats["token_bonds"] = np.zeros((0, 2), dtype=int)

    # Schema connections only count when a ligand is on either end; cyclic polymers
    # add an explicit head-to-tail covalent bond between their terminal residues.
    extra = []
    for c in structure.connections:
        i = token_of.get((c.chain1, c.ridx1, c.aname1))
        j = token_of.get((c.chain2, c.ridx2, c.aname2))
        if i is not None and j is not None and (feats["is_ligand"][i] or feats["is_ligand"][j]):
            extra.append([i, j])
    for chain in structure.chains:
        if not chain.cyclic:
            continue
        forward, backward = ("C", "N") if chain.type == PROTEIN else ("O3'", "P")
        i = token_of.get((chain.asym_id, len(chain.residues), forward))
        j = token_of.get((chain.asym_id, 1, backward))
        if i is None or j is None:
            raise ValueError(
                f"cannot cyclize chain {chain.asym_id!r}: missing terminal atom {forward!r} "
                f"on residue {len(chain.residues)} or {backward!r} on residue 1"
            )
        extra.append([i, j])
    if extra:
        feats["token_bonds"] = np.concatenate([feats["token_bonds"], np.array(extra)])

    _add_msa_features(feats, structure, msas, pairing or pair_msas(msas))
    return feats


def _add_msa_features(
    feats: dict[str, Any],
    structure: Structure,
    msas: dict[str, MSA],
    pairing: tuple[np.ndarray, np.ndarray],
) -> None:
    rows, paired = pairing
    n_rows, n_tokens = len(rows), len(feats["restype"])
    # Rows a chain has no entry for keep token 0 (<pad>), not <gap>.
    feats["msa"] = np.zeros((n_rows, n_tokens), dtype=int)
    feats["msa_mask"] = np.ones((n_rows, n_tokens), dtype=bool)
    feats["msa_paired"] = np.zeros((n_rows, n_tokens), dtype=bool)
    deletions = np.zeros((n_rows, n_tokens), dtype=np.float32)
    feats["profile"] = np.zeros((n_tokens, NUM_TOKENS), dtype=np.float32)
    feats["deletion_mean"] = np.zeros(n_tokens, dtype=np.float32)

    for column, chain in enumerate(structure.chains):
        msa = msas[chain.asym_id]
        tokens = feats["asym_id"] == column
        ridx = feats["residue_index"][tokens] - 1
        seq_idx = rows[:, column]
        present = seq_idx != -1
        encoded = encode_letters(msa.letters, chain.type)
        feats["msa"][np.ix_(present, tokens)] = encoded[seq_idx[present]][:, ridx]
        deletions[np.ix_(present, tokens)] = msa.deletions[seq_idx[present]][:, ridx]
        feats["msa_paired"][:, tokens] = paired[:, column][:, None]
        feats["deletion_mean"][tokens] = msa.deletions.mean(0)[ridx]
        cols = encoded[:, ridx]
        n_cols = cols.shape[1]
        flat = (np.arange(n_cols, dtype=np.int32)[None, :] * NUM_TOKENS + cols.astype(np.int32)).ravel()
        counts = np.bincount(flat, minlength=n_cols * NUM_TOKENS).reshape(n_cols, NUM_TOKENS)
        feats["profile"][tokens] = (counts / cols.shape[0]).astype(np.float32)

    feats["has_deletion"] = deletions > 0
    feats["deletion_value"] = np.float32(2 / np.pi) * np.arctan(deletions / np.float32(3))


def finalize_feats(feats: dict[str, Any]) -> dict[str, Any]:
    """Masks, dense token bonds, atom flags."""
    feats["atom_pad_mask"] = np.ones_like(feats["ref_element"])
    feats["token_pad_mask"] = np.ones_like(feats["restype"])
    feats["is_epitope"] = np.zeros_like(feats["restype"])
    n_tokens = len(feats["restype"])
    bond_mat = np.zeros((n_tokens, n_tokens), dtype=int)
    bonds = np.asarray(feats["token_bonds"]).reshape(-1, 2)
    bond_mat[bonds[:, 0], bonds[:, 1]] = 1
    bond_mat[bonds[:, 1], bonds[:, 0]] = 1
    feats["token_bonds"] = bond_mat
    a2t = feats["atom_to_token"]
    for kind in ("protein", "rna", "dna", "ligand"):
        feats[f"atom_is_{kind}"] = feats[f"is_{kind}"][a2t]
    feats["atom_is_std"] = feats["is_std"][a2t]
    return feats


def pad_atoms(feats: dict[str, Any], multiple: int = 32) -> dict[str, Any]:
    pad = -len(feats["ref_pos"]) % multiple
    out = dict(feats)
    for key in ATOM_KEYS:
        if key in feats and isinstance(feats[key], np.ndarray):
            v = feats[key]
            out[key] = np.concatenate([v, np.zeros((pad, *v.shape[1:]), v.dtype)])
    return out


ATOM_PAD_MULTIPLE = 32

_TOKEN_KEYS = frozenset(
    {
        "restype",
        "profile",
        "deletion_mean",
        "is_epitope",
        "is_std",
        "asym_id",
        "entity_id",
        "sym_id",
        "cyclic_period",
        "residue_index",
        "token_index",
        "token_pad_mask",
        "token_to_rep_atom",
        "frames_mask",
    }
)
_PAIR_KEYS = frozenset({"token_bonds", "distogram_emb", "distogram_mask"})
_MSA_KEYS = frozenset({"msa", "msa_mask", "msa_paired", "deletion_value", "has_deletion"})
_ATOM_KEY_SET = frozenset(ATOM_KEYS)


def pad_features(
    features: Mapping[str, np.ndarray],
    *,
    tokens: int,
    atoms: int,
    msa_rows: int | None = None,
) -> dict[str, np.ndarray]:
    if atoms % ATOM_PAD_MULTIPLE:
        raise ValueError(f"atoms must be a multiple of {ATOM_PAD_MULTIPLE}, got {atoms}")
    n_tokens = len(features["token_index"])
    n_atoms = len(features["ref_pos"])
    n_rows = int(np.shape(features["msa"])[0]) if "msa" in features else 0
    rows = n_rows if msa_rows is None else msa_rows
    if tokens < n_tokens or atoms < n_atoms or (msa_rows is not None and msa_rows < n_rows):
        raise ValueError(
            f"cannot pad {n_tokens} tokens, {n_atoms} atoms and {n_rows} alignment rows down to "
            f"{tokens}, {atoms} and {msa_rows}"
        )

    out: dict[str, np.ndarray] = {}
    for name, value in features.items():
        arr = np.asarray(value)
        if name in _TOKEN_KEYS:
            shape = (tokens, *arr.shape[1:])
        elif name in _ATOM_KEY_SET:
            shape = (atoms, *arr.shape[1:])
        elif name in _PAIR_KEYS:
            shape = (tokens, tokens, *arr.shape[2:])
        elif name in _MSA_KEYS:
            shape = (rows, tokens, *arr.shape[2:])
        else:
            raise ValueError(f"cannot pad the feature {name!r}: classify it in mufold.models.promera.data.features")
        padded = np.zeros(shape, arr.dtype)
        padded[tuple(slice(0, n) for n in arr.shape)] = arr
        out[name] = padded

    if tokens > n_tokens:
        extra = np.arange(tokens - n_tokens, dtype=out["token_index"].dtype)
        out["token_index"][n_tokens:] = n_tokens + extra
        out["asym_id"][n_tokens:] = out["asym_id"][:n_tokens].max(initial=-1) + 1 + extra
        out["entity_id"][n_tokens:] = out["entity_id"][:n_tokens].max(initial=-1) + 1 + extra
        out["residue_index"][n_tokens:] = 1

    if atoms > n_atoms:
        out["ref_space_uid"][n_atoms:] = -1 - np.arange(atoms - n_atoms, dtype=out["ref_space_uid"].dtype)
        out["atom_to_token"][n_atoms:] = tokens - 1

    return out


def to_model_dtypes(feats: Mapping[str, Any], *, keys: Sequence[str] = MODEL_KEYS) -> dict[str, np.ndarray]:
    """collate's casts: floats to float32, ints to int32 (int64 in torch)."""
    out = {}
    for key in keys:
        if key not in feats:  # training-only labels such as atom_supervise
            continue
        v = np.asarray(feats[key])
        if v.dtype.kind == "f":
            v = v.astype(np.float32)
        elif v.dtype.kind in "iu":
            v = v.astype(np.int32)
        out[key] = v
    return out


@dataclass(frozen=True, slots=True)
class JobFeatures(PreparedJob):
    structure: Structure
    host: dict[str, Any]  # unpadded, full precision, with names and ids


def features_for_job(
    job: Assembly,
    *,
    rng: np.random.RandomState | None = None,
    taxonomy: Taxonomy | None = None,
    use_rna_msa: bool | None = None,
    epitopes: Mapping[str, Sequence[int]] | None = None,
    conditioning: DistanceConditioning | None = None,
) -> JobFeatures:
    structure = build_structure(job)
    by_id = {chain.asym_id: chain for chain in structure.chains}
    validated_epitopes: dict[str, tuple[int, ...]] = {}
    if epitopes:
        for chain_id, positions in epitopes.items():
            chain = by_id.get(chain_id)
            if chain is None:
                raise ValueError(f"epitope specifies unknown chain {chain_id!r}")
            if chain.type != PROTEIN:
                raise ValueError(f"epitope chain {chain_id!r} is not a protein")
            pos_list: list[int] = []
            for position in positions:
                if (
                    isinstance(position, bool)
                    or not isinstance(position, (int, np.integer))
                    or not 1 <= int(position) <= len(chain.residues)
                ):
                    raise ValueError(f"chain {chain_id!r}: epitope position {position!r} is outside the sequence")
                pos_list.append(int(position))
            if pos_list:
                validated_epitopes[chain_id] = tuple(pos_list)

    msas = load_msas(job, structure, taxonomy, use_rna_msa=use_rna_msa)
    host = featurize(structure, msas, rng=rng or np.random.RandomState())
    host = finalize_feats(host)
    for chain_id, pos_tuple in validated_epitopes.items():
        selected = np.asarray(pos_tuple)
        host["is_epitope"][(host["asym_id_"] == chain_id) & np.isin(host["residue_index"], selected)] = 1
    host["msa_depth"] = {cid: len(msa.letters) for cid, msa in msas.items()}
    features = to_model_dtypes(pad_atoms(host))
    if conditioning is not None:
        features |= conditioning.features(len(features["restype"]))
    return JobFeatures(
        features,
        to_atom_array(structure, host["ref_pos"]),
        structure,
        host,
        components=structure.components,
    )
