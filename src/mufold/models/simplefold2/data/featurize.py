import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg

from mufold.atom_array import AtomArray
from mufold.ccd import Component
from mufold.job import Assembly, Protein
from mufold.models.simplefold2.confidence.metrics import build_ref_conformer_frames
from mufold.models.simplefold2.data.ccd import CCDEntry, one_letter_for_ccd
from mufold.models.simplefold2.data.constants import (
    AF3_TOKEN_TO_IDX,
    AF3_TOKENS,
    ATOMIC_NUMBERS,
    DNA_PURINES,
    DNA_PYRIMIDINES,
    PROTEIN_3TO1,
    RNA_PURINES,
    RNA_PYRIMIDINES,
    UNK_TOKEN_IDX,
)
from mufold.models.simplefold2.data.msa import parse_a3m_text
from mufold.models.simplefold2.data.structure import ChainSpec, StructureBundle, build_structure
from mufold.padding import PadTo
from mufold.prepared import PreparedJob

__all__ = [
    "JobFeatures",
    "aggregate_chirality_to_tokens",
    "features_for_job",
    "graph_laplacian_features",
    "pad_features",
]

_PROTEIN_FRAME = ("N", "CA", "C")
_NUCLEIC_FRAME = ("C1'", "C3'", "C4'")
_PEPTIDE_SYMBOLS = frozenset("ACDEFGHIKLMNPQRSTVWYBXZ")
_NUCLEIC_SYMBOLS = frozenset("ACGTN")
_TOKEN_KEYS = (
    "asym_id", "entity_id", "is_atomized", "is_dna", "is_ligand", "is_protein", "is_rna",
    "residue_index", "restype", "sym_id", "token_bonds_laplacian", "token_chiral_feats",
    "token_rep_atom_idxs", "token_pad_mask",
)  # fmt: skip
_ATOM_KEYS = (
    "atom_to_token_map", "atom_to_tokatom_idx", "is_atomized_atom_level", "ref_atom_name_chars",
    "ref_charge", "ref_element", "ref_mask", "ref_pos", "ref_pos_angstrom", "ref_space_uid",
    "resolved_atom_mask", "atom_pad_mask",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class JobFeatures(PreparedJob):
    """Prepared SimpleFold2 features, polymer sequences, per-chain MSAs, and frames."""

    chains: tuple[ChainSpec, ...] = ()
    full_seqs: Mapping[str, str] = field(default_factory=dict)
    seq_gather_idxs: Mapping[str, np.ndarray] = field(default_factory=dict)
    seq_scatter_idxs: Mapping[str, np.ndarray] = field(default_factory=dict)
    prot_seq: str = ""
    chain_msas: Mapping[str, np.ndarray] = field(default_factory=dict)
    frame_atom_index: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int64))
    has_frame: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=bool))

    _atom_token_key = "atom_to_token_map"
    _atom_mask_key = "atom_pad_mask"
    _token_mask_key = "token_pad_mask"
    _mol_type_key = "mol_type"
    _asym_id_key = "asym_id"
    _residue_index_key = "residue_index"
    _entity_id_key = "entity_id"


def _encode_atom_names_indices(atom_names: np.ndarray) -> np.ndarray:
    padded = "".join(str(name).ljust(4)[:4] for name in atom_names)
    return (
        np.clip(np.frombuffer(padded.encode("ascii"), np.uint8).astype(np.int32) - 32, 0, 63)
        .astype(np.uint8)
        .reshape(len(atom_names), 4)
    )


def _encode_elements_indices(elements: np.ndarray) -> np.ndarray:
    return np.array(
        [z if 0 <= (z := ATOMIC_NUMBERS.get(str(el).upper(), 0)) < 128 else 0 for el in elements], dtype=np.uint8
    )


def aggregate_chirality_to_tokens(
    atom_to_token_map: np.ndarray,
    n_tokens: int,
    is_ligand_per_token: np.ndarray,
    chiral_atom_center_idxs: np.ndarray | None,
    chiral_atom_is_r: np.ndarray | None,
    *,
    include_non_ligand: bool = False,
) -> np.ndarray:
    """Per-token ``(T, 4)`` float32 chirality one-hot ``[no_chiral, R, S, mixed]``."""
    out = np.zeros((n_tokens, 4), dtype=np.float32)
    if chiral_atom_center_idxs is None or chiral_atom_is_r is None or len(chiral_atom_center_idxs) == 0:
        out[:, 0] = 1.0
        return out
    center_tokens = atom_to_token_map[chiral_atom_center_idxs].astype(np.int64)
    is_r = np.asarray(chiral_atom_is_r, dtype=bool)
    if not include_non_ligand:
        keep = np.asarray(is_ligand_per_token, dtype=bool)[center_tokens]
        center_tokens, is_r = center_tokens[keep], is_r[keep]
    if len(center_tokens) == 0:
        out[:, 0] = 1.0
        return out
    counts = np.bincount(center_tokens, minlength=n_tokens)
    r_count = np.bincount(center_tokens, weights=is_r.astype(np.float64), minlength=n_tokens)
    s_count = counts - r_count
    has = counts > 0
    out[:, 0] = (~has).astype(np.float32)
    out[:, 1] = (has & (s_count == 0)).astype(np.float32)
    out[:, 2] = (has & (r_count == 0)).astype(np.float32)
    out[:, 3] = (has & (r_count > 0) & (s_count > 0)).astype(np.float32)
    return out


def graph_laplacian_features(token_bonds: np.ndarray, entity_id: np.ndarray, *, n_eigenfuncs: int = 256) -> np.ndarray:
    """Generalized graph Laplacian eigenvectors per entity, matching SimpleFold2's ``GraphLaplacian``."""
    n_tokens = token_bonds.shape[0]
    laplacian_vec = np.zeros((n_tokens, n_eigenfuncs), dtype=np.float32)
    if not np.any(token_bonds):
        return laplacian_vec

    rows, cols = np.nonzero(token_bonds)
    by_entity: dict[int, list[int]] = {}
    for idx in range(len(rows)):
        if (e1 := int(entity_id[rows[idx]])) == int(entity_id[cols[idx]]):
            by_entity.setdefault(e1, []).append(idx)

    for eidxs in by_entity.values():
        sub_r, sub_c = rows[eidxs], cols[eidxs]
        lo, hi = int(min(sub_r.min(), sub_c.min())), int(max(sub_r.max(), sub_c.max()))
        n = hi - lo + 1
        sr, sc = sub_r - lo, sub_c - lo
        adj = np.zeros((n, n), dtype=np.float32)
        np.add.at(adj, (sr, sc), 1.0)
        deg_mat = np.diag((adj + np.eye(n, dtype=np.float32) * np.float32(1e-2)).sum(axis=1))
        deg_unreg = np.zeros(n, dtype=np.float32)
        np.add.at(deg_unreg, sr, 1.0)
        evals, evecs = scipy.linalg.eigh(np.diag(deg_unreg) - adj, b=deg_mat)
        k = min(n - 1, n_eigenfuncs)
        laplacian_vec[lo : hi + 1, :k] = np.real(evecs[:, np.argsort(evals)][:, 1 : 1 + k]).astype(
            np.float32
        ) * math.sqrt(n)

    laplacian_vec[~((token_bonds.sum(axis=1) > 0) & (token_bonds.sum(axis=0) > 0))] = 0.0
    return laplacian_vec


def _rep_atom_and_frame(
    idxs: np.ndarray, atom_names: np.ndarray, res_name: str, mol_type: str, is_atomized: bool
) -> tuple[int, tuple[int, int, int]]:
    first = int(idxs[0])
    if is_atomized or len(idxs) == 1:
        return first, (0, first, 0)
    nmap = {str(nm): int(i) for nm, i in zip(atom_names[idxs], idxs, strict=True)}
    if mol_type == "protein":
        rep = nmap.get("CA", first) if res_name == "GLY" else nmap.get("CB", nmap.get("CA", first))
    elif res_name in RNA_PURINES or res_name in DNA_PURINES:
        rep = nmap.get("C4", first)
    elif res_name in RNA_PYRIMIDINES or res_name in DNA_PYRIMIDINES:
        rep = nmap.get("C2", first)
    else:
        rep = first
    triple = _PROTEIN_FRAME if mol_type == "protein" else _NUCLEIC_FRAME
    frame = (
        (nmap[triple[0]], nmap[triple[1]], nmap[triple[2]])
        if mol_type != "ligand" and all(t in nmap for t in triple)
        else (0, first, 0)
    )
    return rep, frame


def _ligand_token_type(component: Component) -> str:
    return "protein" if component.comp_type.upper() == "PEPTIDE-LIKE" else component.mol_type()


def _chain_sequence(chain: ChainSpec, entries: Mapping[str, CCDEntry]) -> tuple[str, np.ndarray]:
    """One letter per polymer-type residue, and which residues of the chain have one."""
    is_ligand = chain.mol_type == "ligand"
    kinds = [entries[code].component.mol_type() if is_ligand else chain.mol_type for code in chain.residues]
    has_letter = np.array([kind != "ligand" for kind in kinds])
    is_pep = 2 * kinds.count("protein") > has_letter.sum()
    any_sym, symbols = ("X", _PEPTIDE_SYMBOLS) if is_pep else ("N", _NUCLEIC_SYMBOLS)
    subs = {"U": "C", "O": "K"} if is_pep else {"U": "T"}
    out = []
    for code, kind in zip(chain.residues, kinds, strict=True):
        if kind != "ligand":
            olc = (entries[code].component.one_letter_code or one_letter_for_ccd(code) or "").upper()
            c = subs.get(olc, olc)
            out.append(c if c in symbols and (kind == "protein") == is_pep else any_sym)
    return "".join(out), has_letter


def _build_tokens(bundle: StructureBundle) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_atoms = len(bundle.atom_array)
    atom_to_token = np.empty(n_atoms, dtype=np.int32)
    atom_to_tokatom = np.empty(n_atoms, dtype=np.int32)
    starts, stops = [], []
    uid = bundle.ref_space_uid
    res_bounds = np.flatnonzero(np.r_[True, uid[1:] != uid[:-1], True])
    tok = 0
    for lo, hi in itertools.pairwise(res_bounds):
        if bool(bundle.is_atomized[lo]):
            for a in range(int(lo), int(hi)):
                atom_to_token[a], atom_to_tokatom[a] = tok, 0
                starts.append(a)
                stops.append(a + 1)
                tok += 1
        else:
            atom_to_token[lo:hi] = tok
            atom_to_tokatom[lo:hi] = np.arange(int(hi - lo), dtype=np.int32)
            starts.append(int(lo))
            stops.append(int(hi))
            tok += 1
    return atom_to_token, atom_to_tokatom, np.array(starts, np.int64), np.array(stops, np.int64)


def features_for_job(
    job: Assembly,
    *,
    smiles_seed: int = 0,
    smiles_to_ccd: bool = True,
    ref_scale: float = 5.0,
    chirality_include_non_ligand: bool = False,
) -> JobFeatures:
    """Build unpadded SimpleFold2 model features, PLM sequence maps, MSAs, and frames from an ``Assembly``."""
    bundle = build_structure(job, smiles_seed=smiles_seed, smiles_to_ccd=smiles_to_ccd)
    aa: AtomArray = bundle.atom_array
    n_atoms = len(aa)
    atom_to_token, atom_to_tokatom, token_starts, token_stops = _build_tokens(bundle)
    n_tokens = len(token_starts)

    token_mol_type = np.array(
        [
            _ligand_token_type(bundle.entries[str(code)].component) if kind == "ligand" else kind
            for code, kind in zip(aa.res_name[token_starts], bundle.atom_mol_type[token_starts], strict=True)
        ]
    )
    is_protein, is_dna, is_rna, is_ligand = (token_mol_type == t for t in ("protein", "dna", "rna", "ligand"))
    is_atomized = bundle.is_atomized[token_starts]
    entity_id = bundle.atom_entity_id[token_starts].astype(np.int32)
    asym_id = bundle.atom_asym_id[token_starts].astype(np.int32)
    sym_id = bundle.atom_sym_id[token_starts].astype(np.int32)
    residue_index = bundle.within_chain_res_idx[token_starts].astype(np.int32)

    restype_idx = np.array(
        [AF3_TOKEN_TO_IDX.get(str(code), UNK_TOKEN_IDX) for code in aa.res_name[token_starts]], dtype=np.int64
    )
    restype = np.eye(len(AF3_TOKENS), dtype=np.float32)[restype_idx]

    rep_idxs = np.empty(n_tokens, dtype=np.int32)
    raw_frames = np.empty((n_tokens, 3), dtype=np.int64)
    for t in range(n_tokens):
        idxs = np.arange(token_starts[t], token_stops[t], dtype=np.int64)
        rep_idxs[t], raw_frames[t] = _rep_atom_and_frame(
            idxs, aa.atom_name, str(aa.res_name[token_starts[t]]), str(token_mol_type[t]), bool(is_atomized[t])
        )

    chiral_idxs, chiral_is_r = [], []
    uid = bundle.ref_space_uid
    res_bounds = np.flatnonzero(np.r_[True, uid[1:] != uid[:-1], True])
    for lo, hi in itertools.pairwise(res_bounds):
        entry = bundle.entries.get(str(aa.res_name[lo]))
        if entry is None or not entry.chiral_centers:
            continue
        res_names = aa.atom_name[lo:hi]
        for target_atom, is_r in entry.chiral_centers:
            if len(matches := np.flatnonzero(res_names == target_atom)):
                chiral_idxs.append(int(lo + matches[0]))
                chiral_is_r.append(is_r)

    chiral_center_arr, chiral_is_r_arr = np.array(chiral_idxs, np.int64), np.array(chiral_is_r, bool)
    token_chiral_feats = aggregate_chirality_to_tokens(
        atom_to_token,
        n_tokens,
        is_ligand,
        chiral_center_arr,
        chiral_is_r_arr,
        include_non_ligand=chirality_include_non_ligand,
    )

    token_bonds = np.zeros((n_tokens, n_tokens), dtype=bool)
    if aa.bonds is not None and aa.bonds.get_bond_count() > 0:
        pairs = aa.bonds.as_array()[:, :2].astype(np.int64)
        ti, tj = atom_to_token[pairs[:, 0]], atom_to_token[pairs[:, 1]]
        token_bonds[ti, tj] = token_bonds[tj, ti] = True
    np.fill_diagonal(token_bonds, False)
    token_bonds[np.outer(~is_atomized, ~is_atomized)] = False
    token_bonds_laplacian = graph_laplacian_features(token_bonds, entity_id, n_eigenfuncs=256)

    full_seqs, seq_gather_idxs, seq_scatter_idxs, chain_msas = {}, {}, {}, {}
    token_chains = aa.chain_id[token_starts]
    for chain in bundle.chains:
        seq, has_letter = _chain_sequence(chain, bundle.entries)
        if not seq:
            continue
        tok_pos = np.flatnonzero(token_chains == chain.chain_id)
        tok_pos = tok_pos[has_letter[residue_index[tok_pos]]]
        full_seqs[chain.chain_id], seq_scatter_idxs[chain.chain_id] = seq, tok_pos
        seq_gather_idxs[chain.chain_id] = (np.cumsum(has_letter) - 1)[residue_index[tok_pos]]
        entry_obj = job.components[chain.entry_index]
        if (
            isinstance(entry_obj, Protein)
            and entry_obj.unpaired_msa
            and (msa_arr := parse_a3m_text(entry_obj.unpaired_msa)).shape[0] > 0
        ):
            chain_msas[chain.chain_id] = msa_arr

    prot_parts: list[str] = []
    if n_tokens > 0:
        curr_ent = int(entity_id[0])
        for t in range(n_tokens):
            if int(entity_id[t]) != curr_ent:
                prot_parts.append(":")
                curr_ent = int(entity_id[t])
            prot_parts.append(PROTEIN_3TO1.get(AF3_TOKENS[int(restype_idx[t])] if bool(is_protein[t]) else "UNK", "X"))

    ref_frames, has_frame = build_ref_conformer_frames(
        bundle.ref_pos, bundle.ref_space_uid, raw_frames, atom_to_token, asym_id, ref_mask=bundle.ref_mask
    )

    features: dict[str, np.ndarray] = {
        "asym_id": asym_id,
        "atom_to_token_map": atom_to_token,
        "atom_to_tokatom_idx": atom_to_tokatom,
        "chiral_atom_center_idxs": chiral_center_arr,
        "chiral_atom_is_r": chiral_is_r_arr,
        "entity_id": entity_id,
        "is_atomized": is_atomized,
        "is_atomized_atom_level": bundle.is_atomized,
        "is_dna": is_dna,
        "is_ligand": is_ligand,
        "is_protein": is_protein,
        "is_rna": is_rna,
        "max_num_tokens": np.array(n_tokens, dtype=np.int32),
        "ref_atom_name_chars": _encode_atom_names_indices(aa.atom_name),
        "ref_charge": bundle.ref_charge.astype(np.float32),
        "ref_element": _encode_elements_indices(aa.element),
        "ref_mask": bundle.ref_mask,
        "ref_pos": (bundle.ref_pos / np.float32(ref_scale)).astype(np.float32),
        "ref_pos_angstrom": bundle.ref_pos.astype(np.float32),
        "ref_space_uid": bundle.ref_space_uid.astype(np.int32),
        "residue_index": residue_index,
        "resolved_atom_mask": np.ones(n_atoms, dtype=bool),
        "restype": restype,
        "sym_id": sym_id,
        "token_bonds_laplacian": token_bonds_laplacian,
        "token_chiral_feats": token_chiral_feats,
        "token_rep_atom_idxs": rep_idxs,
        "token_pad_mask": np.ones(n_tokens, dtype=bool),
        "atom_pad_mask": np.ones(n_atoms, dtype=bool),
    }
    return JobFeatures(
        features=features,
        atom_array=aa,
        components=bundle.components,
        chains=bundle.chains,
        full_seqs=full_seqs,
        seq_gather_idxs=seq_gather_idxs,
        seq_scatter_idxs=seq_scatter_idxs,
        prot_seq="".join(prot_parts),
        chain_msas=chain_msas,
        frame_atom_index=ref_frames,
        has_frame=has_frame,
    )


def _pad_axis0(arr: np.ndarray, target: int) -> np.ndarray:
    if target == arr.shape[0]:
        return arr
    out = np.zeros((target, *arr.shape[1:]), dtype=arr.dtype)
    out[: arr.shape[0]] = arr
    return out


def pad_features(
    features: Mapping[str, np.ndarray],
    pad_to: PadTo | None = None,
    *,
    tokens: int | None = None,
    atoms: int | None = None,
) -> dict[str, np.ndarray]:
    """Pad token and atom feature axes to fixed bucket sizes without changing ``max_num_tokens``."""
    n_tok, n_atom = len(features["residue_index"]), len(features["ref_pos"])
    t_target = tokens if tokens is not None else (pad_to.tokens if pad_to is not None else n_tok)
    a_target = atoms if atoms is not None else (pad_to.atoms if pad_to is not None else n_atom)
    if t_target < n_tok or a_target < n_atom:
        raise ValueError(f"cannot pad ({n_tok} tokens, {n_atom} atoms) down to ({t_target}, {a_target})")

    out = dict(features)
    for k in _TOKEN_KEYS:
        if k in out:
            out[k] = _pad_axis0(out[k], t_target)
    for k in _ATOM_KEYS:
        if k in out:
            out[k] = _pad_axis0(out[k], a_target)
    if a_target > n_atom and "ref_space_uid" in out:
        out["ref_space_uid"] = out["ref_space_uid"].copy()
        out["ref_space_uid"][n_atom:] = -np.arange(1, a_target - n_atom + 1, dtype=out["ref_space_uid"].dtype)
    return out
