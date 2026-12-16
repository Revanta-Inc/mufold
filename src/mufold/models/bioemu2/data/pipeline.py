import functools
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

import numpy as np
from biotite.structure import AtomArray, connect_via_residue_names

from mufold.job import Assembly as MuFoldAssembly
from mufold.models.bioemu2.data.job import Assembly, Protein, chains_for_job, coerce_job
from mufold.msa import parse_fasta, split_insertions
from mufold.padding import PadTo
from mufold.prepared import PreparedJob

# BioEmu2 and Boltz use this token order; the shared design alphabet is different.
TOKEN_LETTERS = "ARNDCQEGHILKMFPSTWYVX"
TOKEN_IDS = {letter: i + 2 for i, letter in enumerate(TOKEN_LETTERS)}
RES_NAMES = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "UNK",
)
THREE_LETTER = dict(zip(TOKEN_LETTERS, RES_NAMES, strict=True))
_TEMPLATE_KEYS = {**THREE_LETTER, "X": "UNK_PROT"}


@functools.cache
def polymer_templates() -> dict[str, dict[str, np.ndarray]]:
    templates = files("mufold.models.bioemu2.data").joinpath("polymer_templates.npz")
    with templates.open("rb") as handle, np.load(handle) as arrays:
        result = {}
        for letter, name in _TEMPLATE_KEYS.items():
            template = {
                key: arrays[f"{name}.{key}"] for key in ("template_coords", "element", "charge", "name_encoding")
            }
            names = ["".join(chr(int(c) + 32) for c in row).strip() for row in template["name_encoding"]]
            keep = np.asarray(names) != "OXT"
            result[letter] = {key: value[keep] for key, value in template.items()}
    return result


@dataclass(frozen=True, slots=True)
class JobFeatures(PreparedJob):
    chains: tuple[tuple[Protein, str, int, int], ...]
    _atom_token_key = "token_idx_at_atom"

    @property
    def n_allocated_atom(self) -> int:
        return len(self.features["template_coords"])

    @property
    def n_allocated_token(self) -> int:
        return len(self.features["token_pad_mask"])

    @property
    def token_mol_type(self) -> np.ndarray:
        return np.full(self.n_token, "protein")


def _rows(text: str | None, sequence: str, max_rows: int) -> list[str]:
    rows = parse_fasta(text)[0] if text else [sequence]
    if not rows or "".join(c for c in rows[0] if not c.islower() and c not in "-.").upper() != sequence:
        raise ValueError("MSA query must match the protein sequence")
    return rows[:max_rows]


def _encode_rows(rows: Sequence[str], length: int) -> tuple[np.ndarray, np.ndarray]:
    # Retain duplicate rows because row indices encode cross-chain pairing.
    encoded, deletion = [], []
    for row in rows:
        letters, counts = split_insertions(row)
        if len(letters) != length:
            raise ValueError("every MSA row must have the protein's aligned length")
        encoded.append([1 if c == "-" else TOKEN_IDS.get(c, 22) for c in letters])
        deletion.append(counts)
    return np.asarray(encoded, np.int64), np.asarray(deletion, np.int64)


def msa_features(chains: tuple[tuple[Protein, str, int, int], ...], *, max_rows: int = 4092) -> dict[str, np.ndarray]:
    if max_rows < 1:
        raise ValueError("msa_max_rows must be positive")
    proteins = [p for p, _, _, _ in chains]
    heteromeric = len({p.sequence for p in proteins}) > 1
    paired = heteromeric and any(p.paired_msa is not None for p in proteins)
    if paired and not all(p.paired_msa is not None for p in proteins):
        raise ValueError("paired alignments must be supplied for every protein chain")
    unpaired = [_rows(p.unpaired_msa, p.sequence, max_rows) for p in proteins]
    if paired:
        paired_rows = [[s for s in _rows(p.paired_msa, p.sequence, 8193)[1:] if s.replace("-", "")] for p in proteins]
        depth = min(max_rows - 1, min(map(len, paired_rows)))
        combined = [
            [p.sequence, *pairs[:depth], *rows[1 : max_rows - depth]]
            for p, pairs, rows in zip(proteins, paired_rows, unpaired, strict=True)
        ]
        alignments = [_encode_rows(rows, len(p.sequence)) for p, rows in zip(proteins, combined, strict=True)]
        n_rows = min(max_rows, max(len(a) for a, _ in alignments))
        paired_flags = np.arange(n_rows) <= depth
    else:
        alignments = [_encode_rows(rows, len(p.sequence)) for p, rows in zip(proteins, unpaired, strict=True)]
        n_rows = min(max_rows, min(len(a) for a, _ in alignments))
        homomeric = not heteromeric and len(proteins) > 1
        paired_flags = np.ones(n_rows, bool) if homomeric else np.arange(n_rows) == 0
    n = sum(len(p.sequence) for p in proteins)
    msa, deletion = np.ones((n_rows, n), np.int64), np.zeros((n_rows, n), np.float32)
    start = 0
    for p, (encoded, counts) in zip(proteins, alignments, strict=True):
        stop, depth = start + len(p.sequence), min(n_rows, len(encoded))
        msa[:depth, start:stop] = encoded[:depth]
        deletion[:depth, start:stop] = counts[:depth]
        start = stop
    one_hot = np.eye(33, dtype=np.int64)[msa]
    values = np.float32(np.pi / 2) * np.arctan(deletion / np.float32(3))
    return {
        "msa": one_hot,
        "msa_paired": np.broadcast_to(paired_flags[:, None], msa.shape).astype(np.int64).copy(),
        "deletion_value": values,
        "has_deletion": deletion > 0,
        "deletion_mean": values.mean(0),
        "profile": one_hot.astype(np.float32).mean(0),
        "msa_mask": np.ones(msa.shape, np.int64),
    }


def features_for_job(
    job: Assembly | MuFoldAssembly, *, mode: str = "equilibrium", window_size: int = 32, msa_max_rows: int = 4092
) -> JobFeatures:
    if mode not in ("equilibrium", "structure"):
        raise ValueError("mode must be 'equilibrium' or 'structure'")
    if window_size < 2 or window_size % 2:
        raise ValueError("window_size must be positive and even")
    native_job = coerce_job(job)
    chains, templates = chains_for_job(native_job), polymer_templates()
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("template_coords", "element", "charge", "name_encoding")}
    owners, restypes, asym, entity, sym, centers, disto = [], [], [], [], [], [], []
    chain_ids, res_ids, res_names, atom_names, atom_entity = [], [], [], [], []
    offset, token = 0, 0
    for chain_index, (protein, chain, ent, symmetry) in enumerate(chains):
        for local, letter in enumerate(protein.sequence):
            template = templates[letter]
            names = ["".join(chr(int(c) + 32) for c in row).strip() for row in template["name_encoding"]]
            size = len(names)
            for key in parts:
                parts[key].append(template[key])
            owners.extend([token] * size)
            restypes.extend([TOKEN_IDS[letter]] * size)
            asym.append(chain_index)
            entity.append(ent)
            sym.append(symmetry)
            centers.append(offset + names.index("CA"))
            disto.append(offset + names.index("CA" if letter == "G" else "CB"))
            chain_ids.extend([chain] * size)
            res_ids.extend([local + 1] * size)
            res_names.extend([THREE_LETTER[letter]] * size)
            atom_names.extend(names)
            atom_entity.extend([str(ent + 1)] * size)
            offset += size
            token += 1
    n_atoms, n = offset, token
    allocated = ((n_atoms + window_size - 1) // window_size) * window_size

    def atom_pad(value: np.ndarray, fill: int = 0) -> np.ndarray:
        return np.pad(value, [(0, allocated - n_atoms), *[(0, 0)] * (value.ndim - 1)], constant_values=fill)

    f = {k: atom_pad(np.concatenate(v)) for k, v in parts.items()}
    mask = np.arange(allocated) < n_atoms
    atom_owners = atom_pad(np.asarray(owners, np.int64), -1)
    f.update(
        coords=np.zeros((allocated, 3), np.float32),
        atom_mask=mask.copy(),
        atom_pad_mask=mask,
        residue_idx=atom_owners.copy(),
        residue_type=atom_pad(np.asarray(restypes, np.int64)),
        token_idx_at_atom=atom_owners.copy(),
        ref_space_uid=atom_owners.copy(),
        token_pad_mask=np.ones(n, bool),
        asym_id=np.asarray(asym, np.int64),
        entity_id=np.asarray(entity, np.int64),
        sym_id=np.asarray(sym, np.int64),
        residue_index=np.arange(n, dtype=np.int64),
        res_type=np.asarray(restypes, np.int64)[centers],
        token_center_atom_index=np.asarray(centers, np.int64),
        distogram_index=np.asarray(disto, np.int64),
        mol_type=atom_pad(np.zeros(n_atoms, np.int64)),
        token_bonds=np.zeros((n, n, 1), np.float32),
        pocket_feature=np.zeros(n, np.int64),
        contact_conditioning=np.broadcast_to(np.asarray([1, 0, 0, 0, 0], np.int64), (n, n, 5)).copy(),
        contact_threshold=np.zeros((n, n), np.float32),
        method_feature=np.full(n, 4 if mode == "equilibrium" else 7, np.int64),
        coords_cond=np.zeros((allocated, 3), np.float32),
        dt=np.zeros(1, np.float32),
        is_dynamics_conditioned=np.zeros(1, bool),
        num_residues=np.asarray([n], np.int64),
        num_tokens=np.asarray([n], np.int64),
        num_nodes=np.asarray([n_atoms], np.int64),
        bond_pad_mask=np.zeros((2, 0), bool),
        bond_index=np.zeros((2, 0), np.int64),
        template_bond_index=np.zeros((2, 0), np.int64),
        bond_type=np.zeros(0, np.int64),
    )
    f.update(msa_features(chains, max_rows=msa_max_rows))
    atoms = AtomArray(n_atoms)
    atoms.coord = np.zeros((n_atoms, 3), np.float32)
    atoms.chain_id, atoms.res_id = np.asarray(chain_ids), np.asarray(res_ids)
    atoms.res_name, atoms.atom_name = np.asarray(res_names), np.asarray(atom_names)
    symbols = {6: "C", 7: "N", 8: "O", 16: "S"}
    atoms.element = np.asarray([symbols[int(x)] for x in f["element"][:n_atoms]])
    atoms.set_annotation("entity_id", np.asarray(atom_entity))
    atoms.set_annotation("mol_type", np.full(n_atoms, "protein"))
    atoms.bonds = connect_via_residue_names(atoms)
    return JobFeatures(native_job.name, f, atoms, chains)


def pad_features(prepared: JobFeatures, pad_to: PadTo, *, window_size: int = 32) -> JobFeatures:
    n_tok = prepared.n_allocated_token
    n_atom = prepared.n_allocated_atom
    n_msa = int(prepared.features["msa"].shape[0])
    target_tok = pad_to.tokens
    target_atom = pad_to.atoms
    target_msa = n_msa if pad_to.msa_rows is None else pad_to.msa_rows
    if target_tok < n_tok:
        raise ValueError(f"PadTo.tokens={target_tok} is smaller than job's {n_tok} tokens")
    if target_atom < n_atom:
        raise ValueError(f"PadTo.atoms={target_atom} is smaller than job's {n_atom} allocated atoms")
    if target_atom % window_size:
        raise ValueError(f"PadTo.atoms={target_atom} must be a multiple of {window_size} for BioEmu2")
    if target_msa < n_msa:
        raise ValueError(f"PadTo.msa_rows={target_msa} is smaller than job's {n_msa} MSA rows")
    dtok = target_tok - n_tok
    datom = target_atom - n_atom
    dmsa = target_msa - n_msa
    if dtok == 0 and datom == 0 and dmsa == 0:
        return prepared

    def pad1(arr: np.ndarray, extra: int, value: Any = 0) -> np.ndarray:
        if extra == 0:
            return arr
        return np.pad(arr, [(0, extra), *[(0, 0)] * (arr.ndim - 1)], constant_values=value)

    def pad2(arr: np.ndarray, e0: int, e1: int, value: Any = 0) -> np.ndarray:
        if e0 == 0 and e1 == 0:
            return arr
        return np.pad(arr, [(0, e0), (0, e1), *[(0, 0)] * (arr.ndim - 2)], constant_values=value)

    f = dict(prepared.features)
    for key, fill in (
        ("template_coords", 0.0),
        ("element", 0),
        ("charge", 0),
        ("name_encoding", 0),
        ("coords", 0.0),
        ("coords_cond", 0.0),
        ("atom_mask", False),
        ("atom_pad_mask", False),
        ("residue_idx", -1),
        ("residue_type", 0),
        ("token_idx_at_atom", -1),
        ("ref_space_uid", -1),
        ("mol_type", 0),
    ):
        f[key] = pad1(f[key], datom, fill)
    mode_val = int(f["method_feature"][0]) if len(f["method_feature"]) else 4
    for key, fill in (
        ("token_pad_mask", False),
        ("asym_id", 0),
        ("entity_id", 0),
        ("sym_id", 0),
        ("residue_index", 0),
        ("res_type", 0),
        ("token_center_atom_index", 0),
        ("distogram_index", 0),
        ("pocket_feature", 0),
        ("method_feature", mode_val),
        ("deletion_mean", 0.0),
        ("profile", 0.0),
    ):
        f[key] = pad1(f[key], dtok, fill)
    for key in ("token_bonds", "contact_conditioning", "contact_threshold"):
        f[key] = pad2(f[key], dtok, dtok, 0)
    for key, fill in (
        ("msa", 0),
        ("msa_paired", 0),
        ("deletion_value", 0.0),
        ("has_deletion", False),
        ("msa_mask", 0),
    ):
        f[key] = pad2(f[key], dmsa, dtok, fill)
    return JobFeatures(prepared.name, f, prepared.atom_array, prepared.chains)
