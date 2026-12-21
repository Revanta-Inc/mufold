from collections.abc import Mapping
from typing import Any

import numpy as np

from mufold.job import Assembly
from mufold.models.nesso1.data import const
from mufold.models.nesso1.data.ccd import CCDMol
from mufold.models.nesso1.data.structure import Target, build_structure
from mufold.models.nesso1.data.tokenize import Tokenized, tokenize_structure

__all__ = [
    "ATOMS_PER_WINDOW",
    "CONFORMER_SEED",
    "ESM_EMB_DIM",
    "atom_features",
    "augment_ref_pos",
    "convert_atom_name",
    "esm_features",
    "features_for_job",
    "featurize",
    "random_rotations",
    "token_features",
]

ATOMS_PER_WINDOW = 32
ESM_EMB_DIM = 1280

#: ``InferenceDataset.__getitem__`` builds ``RandomState(idx)``; one job is index 0.
CONFORMER_SEED = 0


def _one_hot(index: np.ndarray, num_classes: int) -> np.ndarray:
    return np.eye(num_classes, dtype=np.int64)[np.asarray(index, np.int64)]


def _pad_dim(data: np.ndarray, dim: int, pad_len: int, value: float = 0.0) -> np.ndarray:
    """Pad `data` on the right of axis `dim`."""
    if pad_len == 0:
        return data
    width = [(0, 0)] * data.ndim
    width[dim] = (0, pad_len)
    return np.pad(data, width, constant_values=value)


def convert_atom_name(name: str) -> tuple[int, int, int, int]:
    chars = [ord(c) - 32 for c in name]
    return tuple(chars + [0] * (4 - len(chars)))  # ty: ignore[invalid-explicit-return]


# Token features ----------------------------------------------------------------------------------


def token_features(data: Tokenized) -> dict[str, np.ndarray]:
    """`process_token_features` with `max_tokens=None` and no pocket conditioning."""
    token_data = data.tokens
    n_tokens = len(token_data)

    bonds = np.zeros((n_tokens, n_tokens), np.float32)
    bonds_type = np.zeros((n_tokens, n_tokens), np.int64)
    tok_to_idx = {int(tok["token_idx"]): idx for idx, tok in enumerate(token_data)}
    for bond in data.bonds:
        i = tok_to_idx[int(bond["token_1"])]
        j = tok_to_idx[int(bond["token_2"])]
        bonds[i, j] = bonds[j, i] = 1.0
        bonds_type[i, j] = bonds_type[j, i] = int(bond["type"])

    pocket = np.zeros((n_tokens, len(const.pocket_contact_info)), np.float32)
    pocket[:, const.pocket_contact_info["UNSPECIFIED"]] = 1.0

    return {
        "token_index": np.arange(n_tokens, dtype=np.int64),
        "residue_index": token_data["res_idx"].astype(np.int64),
        "asym_id": token_data["asym_id"].astype(np.int64),
        "entity_id": token_data["entity_id"].astype(np.int64),
        "sym_id": token_data["sym_id"].astype(np.int64),
        "mol_type": token_data["mol_type"].astype(np.int64),
        "res_type": _one_hot(token_data["res_type"], const.num_tokens),
        "token_bonds": bonds[..., None],
        "type_bonds": bonds_type,
        "token_pad_mask": np.ones(n_tokens, np.float32),
        "token_disto_mask": token_data["disto_mask"].astype(np.float32),
        "pocket_feature": pocket,
    }


# Atom features -----------------------------------------------------------------------------------


def random_rotations(n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw uniformly distributed rotation matrices."""
    quat = rng.standard_normal((n, 4))
    norm = np.sqrt((quat * quat).sum(1))
    quat = quat / np.where(quat[:, 0] < 0, -norm, norm)[:, None]
    r, i, j, k = quat.T
    two_s = 2.0 / (quat * quat).sum(-1)
    return np.stack(
        [
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ],
        axis=-1,
    ).reshape(n, 3, 3)


def augment_ref_pos(
    ref_pos: np.ndarray,
    ref_space_uid: np.ndarray,
    resolved_mask: np.ndarray,
    *,
    rng: np.random.Generator,
    augment: bool = True,
) -> np.ndarray:
    out = np.array(ref_pos, np.float32, copy=True)
    for i in range(int(ref_space_uid.max()) + 1 if len(ref_space_uid) else 0):
        included = ref_space_uid == i
        if not included.any() or not resolved_mask[included].any():
            continue
        group = out[included].astype(np.float32)
        mask = resolved_mask[included][:, None].astype(np.float32)
        group = group - (group * mask).sum(0, keepdims=True) / mask.sum(0, keepdims=True)
        if augment:
            group = group @ random_rotations(1, rng)[0]
            group = group + rng.standard_normal((1, 3))
        out[included] = group.astype(np.float32)
    return out


def _atom_name_to_index(molecules: Mapping[str, CCDMol], res_name: str) -> dict[str, int]:
    return molecules[res_name].name_to_index


def atom_features(
    data: Tokenized,
    molecules: Mapping[str, CCDMol],
    *,
    conformer_seed: int = CONFORMER_SEED,
    augment: bool = True,
    augment_rng: np.random.Generator | None = None,
    atoms_per_window_queries: int = ATOMS_PER_WINDOW,
) -> dict[str, np.ndarray]:
    tokens = data.tokens
    structure = data.structure
    offset = int(structure.ensemble[0]["atom_coord_idx"])
    random = np.random.RandomState(conformer_seed)

    names: list[tuple[int, int, int, int]] = []
    elements: list[int] = []
    charges: list[float] = []
    chiralities: list[int] = []
    hybridizations: list[int] = []
    conformer_parts: list[np.ndarray] = []
    space_uid: list[int] = []
    atom_to_token_list: list[int] = []
    coord_parts: list[np.ndarray] = []
    resolved_parts: list[np.ndarray] = []

    chain_res_ids: dict[tuple[int, int], int] = {}
    res_index_to_conf_id: dict[tuple[int, int], int] = {}

    for token_id, token in enumerate(tokens):
        res_name = str(token["res_name"])
        key = (int(token["asym_id"]), int(token["res_idx"]))
        if key not in chain_res_ids:
            chain_res_ids[key] = len(chain_res_ids)

        start = int(token["atom_idx"])
        end = start + int(token["atom_num"])
        valid = [start + i for i, a in enumerate(structure.atoms[start:end]) if a["element"] != 1]
        token_atoms = structure.atoms[valid]
        n_atoms = len(valid)

        space_uid.extend([chain_res_ids[key]] * n_atoms)
        atom_to_token_list.extend([token_id] * n_atoms)
        names.extend(convert_atom_name(str(a["name"]).strip()) for a in token_atoms)

        mol = molecules[res_name]
        by_name = _atom_name_to_index(molecules, res_name)
        ref = [by_name[str(a["name"]).strip()] for a in token_atoms]
        elements.extend(int(mol.element[i]) for i in ref)
        charges.extend(float(mol.charge[i]) for i in ref)
        chiralities.extend(int(mol.chirality[i]) for i in ref)
        hybridizations.extend(int(mol.hybridization[i]) for i in ref)

        if mol.num_conformers:
            if key not in res_index_to_conf_id:
                res_index_to_conf_id[key] = random.randint(0, mol.num_conformers)
            conf_id = min(res_index_to_conf_id[key], mol.num_conformers - 1)
            conformer_parts.append(mol.conformers[conf_id][ref].astype(np.float32))
        else:
            conformer_parts.append(random.randn(n_atoms, 3).astype(np.float32))

        coord_parts.append(structure.coords[offset + np.array(valid)]["coords"][np.newaxis])
        resolved_parts.append(token_atoms["is_present"].copy())

    num_atoms = len(atom_to_token_list)
    n_tokens = len(tokens)

    resolved_mask = np.concatenate(resolved_parts).astype(np.float32)
    ref_space_uid = np.asarray(space_uid, np.int64)
    ref_pos = np.concatenate(conformer_parts, axis=0).astype(np.float32)
    coords = np.concatenate(coord_parts, axis=1).astype(np.float32)

    # Center the (all-zero, at inference) ground-truth coordinates.
    center = (coords * resolved_mask[None, :, None]).sum(axis=1)
    center = center / max(float(resolved_mask.sum()), 1.0)
    coords = coords - center[:, None]

    rng = augment_rng if augment_rng is not None else np.random.default_rng(CONFORMER_SEED)
    ref_pos = augment_ref_pos(ref_pos, ref_space_uid, resolved_mask, rng=rng, augment=augment)

    name_chars = _one_hot(np.asarray(names, np.int64), 64).reshape(num_atoms, -1)
    features = {
        "ref_pos": ref_pos,
        "atom_resolved_mask": resolved_mask,
        "ref_atom_name_chars": name_chars,
        "ref_element": _one_hot(np.asarray(elements, np.int64), const.num_elements),
        "ref_charge": np.asarray(charges, np.float32),
        "ref_chirality": np.asarray(chiralities, np.int64),
        "ref_hybridization": np.asarray(hybridizations, np.int64),
        "ref_space_uid": ref_space_uid,
        "coords": coords,
        "atom_pad_mask": np.ones(num_atoms, np.float32),
        "atom_to_token": _one_hot(np.asarray(atom_to_token_list, np.int64), n_tokens),
    }

    window = atoms_per_window_queries
    pad_len = ((num_atoms - 1) // window + 1) * window - num_atoms
    if pad_len == 0:
        return features
    # ``coords`` carries a leading ensemble axis, so its atom axis is 1.
    return {k: _pad_dim(v, 1 if k == "coords" else 0, pad_len) for k, v in features.items()}


# ESM features ------------------------------------------------------------------------------------


def esm_features(
    data: Tokenized,
    embeddings: Mapping[str, np.ndarray],
    *,
    esm_emb_dim: int = ESM_EMB_DIM,
) -> dict[str, np.ndarray]:
    """Supply each chain’s embeddings with BOS and EOS rows included. Only residue embeddings are scattered onto protein
    tokens.
    """
    tokens = data.tokens
    s_esm = np.zeros((len(tokens), esm_emb_dim), np.float32)
    for chain in data.structure.chains:
        if int(chain["mol_type"]) != const.chain_type_ids["PROTEIN"]:
            continue
        mask = (tokens["asym_id"] == chain["asym_id"]) & (tokens["mol_type"] == 0)
        if not np.any(mask):
            continue
        name = str(chain["name"]).strip()
        if name not in embeddings:
            raise ValueError(f"ESM embedding not found for chain {name!r}")
        chain_esm = np.asarray(embeddings[name], np.float32)
        if chain_esm.ndim == 3 and chain_esm.shape[0] == 1:
            chain_esm = chain_esm[0]
        chain_esm = chain_esm[1:-1]  # strip BOS/EOS
        if int(chain["res_num"]) != chain_esm.shape[0]:
            raise ValueError("ESM embedding length does not match chain length")
        s_esm[mask] = chain_esm[tokens["res_idx"][mask].astype(np.int64)]
    return {"s_esm": s_esm}


# Entry points ------------------------------------------------------------------------------------


def featurize(
    target: Target,
    *,
    embeddings: Mapping[str, np.ndarray],
    conformer_seed: int = CONFORMER_SEED,
    augment: bool = True,
    augment_rng: np.random.Generator | None = None,
    atoms_per_window_queries: int = ATOMS_PER_WINDOW,
) -> dict[str, np.ndarray]:
    tokens, bonds = tokenize_structure(target.structure)
    data = Tokenized(tokens, bonds, target.structure, target.record)
    features: dict[str, Any] = {
        **esm_features(data, embeddings),
        **token_features(data),
        **atom_features(
            data,
            target.molecules,
            conformer_seed=conformer_seed,
            augment=augment,
            augment_rng=augment_rng,
            atoms_per_window_queries=atoms_per_window_queries,
        ),
    }
    # ``InferenceDataset.__getitem__`` adds this after the featurizer runs.
    binder = target.record.binder_asym_id
    if binder is not None:
        features["affinity_token_mask"] = (features["asym_id"] == binder).astype(np.float32)
    else:
        nonpolymer = const.chain_type_ids["NONPOLYMER"]
        features["affinity_token_mask"] = (features["mol_type"] == nonpolymer).astype(np.float32)
    return features


def features_for_job(
    job: Assembly,
    *,
    esm: Mapping[str, np.ndarray] | None = None,
    ccd: Any = None,
    conformer_seed: int = CONFORMER_SEED,
    augment: bool = True,
    augment_rng: np.random.Generator | None = None,
    atoms_per_window_queries: int = ATOMS_PER_WINDOW,
    affinity_binder: str | None = None,
) -> dict[str, np.ndarray]:
    target = build_structure(job, ccd=ccd, esm=esm, affinity_binder=affinity_binder)
    by_chain = {
        chain: target.entity_to_esm[entity]
        for chain, entity in target.chain_to_entity.items()
        if entity in target.entity_to_esm
    }
    return featurize(
        target,
        embeddings=by_chain,
        conformer_seed=conformer_seed,
        augment=augment,
        augment_rng=augment_rng,
        atoms_per_window_queries=atoms_per_window_queries,
    )
