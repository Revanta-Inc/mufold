from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mufold.job import Assembly
from mufold.models.promera.data.ccd import PROTEIN
from mufold.models.promera.data.conditioning import DistanceConditioning
from mufold.models.promera.data.features import (
    ATOM_KEYS,
    ATOM_PAD_MULTIPLE,
    featurize,
    finalize_feats,
    load_msas,
    pad_atoms,
)
from mufold.models.promera.data.features import MODEL_KEYS as _PROMERA_MODEL_KEYS
from mufold.models.promera.data.features import pad_features as _promera_pad_features
from mufold.models.promera.data.features import to_model_dtypes as _promera_to_model_dtypes
from mufold.models.promera.data.msa import Taxonomy
from mufold.models.promera.data.structure import Structure, build_structure, to_atom_array
from mufold.models.promera2.data.esmc import (
    ESMC_PAD_TOKEN_ID,
    LmInputs,
    featurize_esmc_input,
)
from mufold.prepared import PreparedJob

__all__ = [
    "ATOM_KEYS",
    "ATOM_PAD_MULTIPLE",
    "LM_BUCKET",
    "MODEL_KEYS",
    "JobFeatures",
    "features_for_job",
    "lm_bucket",
    "lm_inputs",
    "pad_features",
    "to_model_dtypes",
]

MODEL_KEYS = (
    *_PROMERA_MODEL_KEYS,
    "is_anti_epitope",
    "esmc_input_ids",
    "esmc_sequence_id",
    "esmc_crop_to_input",
)

_PROMERA2_ONLY_KEYS = frozenset({"is_anti_epitope", "esmc_input_ids", "esmc_sequence_id", "esmc_crop_to_input"})
LM_BUCKET = 64


def lm_bucket(length: int) -> int:
    return -(-length // LM_BUCKET) * LM_BUCKET


def _validate_residue_map(
    structure: Structure, positions_by_chain: Mapping[str, Sequence[int]] | None, *, label: str
) -> dict[str, tuple[int, ...]]:
    by_id = {chain.asym_id: chain for chain in structure.chains}
    validated: dict[str, tuple[int, ...]] = {}
    if not positions_by_chain:
        return validated
    for chain_id, positions in positions_by_chain.items():
        chain = by_id.get(chain_id)
        if chain is None:
            raise ValueError(f"{label} specifies unknown chain {chain_id!r}")
        if chain.type != PROTEIN:
            raise ValueError(f"{label} chain {chain_id!r} is not a protein")
        pos_list: list[int] = []
        for position in positions:
            if (
                isinstance(position, bool)
                or not isinstance(position, (int, np.integer))
                or not 1 <= int(position) <= len(chain.residues)
            ):
                raise ValueError(f"chain {chain_id!r}: {label} position {position!r} is outside the sequence")
            pos_list.append(int(position))
        if pos_list:
            validated[chain_id] = tuple(pos_list)
    return validated


def to_model_dtypes(feats: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Cast floats to float32 and integers to int32 (matching Promera's model array contract)."""
    return _promera_to_model_dtypes(feats, keys=MODEL_KEYS)


def pad_features(
    features: Mapping[str, np.ndarray],
    *,
    tokens: int,
    atoms: int,
    msa_rows: int | None = None,
    lm_length: int | None = None,
) -> dict[str, np.ndarray]:
    base = {k: v for k, v in features.items() if k not in _PROMERA2_ONLY_KEYS}
    out = _promera_pad_features(base, tokens=tokens, atoms=atoms, msa_rows=msa_rows)
    n_tokens = len(features["token_index"])

    if "is_anti_epitope" in features:
        anti = np.asarray(features["is_anti_epitope"])
        padded_anti = np.zeros((tokens, *anti.shape[1:]), anti.dtype)
        padded_anti[:n_tokens] = anti
        out["is_anti_epitope"] = padded_anti

    if "esmc_crop_to_input" in features:
        crop = np.asarray(features["esmc_crop_to_input"])
        padded_crop = np.full((tokens,), -1, crop.dtype)
        padded_crop[:n_tokens] = crop
        out["esmc_crop_to_input"] = padded_crop

    if "esmc_input_ids" in features and "esmc_sequence_id" in features:
        ids = np.asarray(features["esmc_input_ids"])
        seq_id = np.asarray(features["esmc_sequence_id"])
        target_lm = len(ids) if lm_length is None else lm_length
        if target_lm < len(ids):
            raise ValueError(f"cannot pad {len(ids)} ESM-C positions down to {target_lm}")
        if target_lm > len(ids):
            extra = target_lm - len(ids)
            ids = np.concatenate([ids, np.full(extra, ESMC_PAD_TOKEN_ID, ids.dtype)])
            seq_id = np.concatenate([seq_id, np.full(extra, -1, seq_id.dtype)])
        out["esmc_input_ids"] = ids
        out["esmc_sequence_id"] = seq_id

    return out


def lm_inputs(features: Mapping[str, np.ndarray], *, pad_to: int | None = None) -> LmInputs:
    """Extract ESM-C packed sequence inputs from a Promera-2 feature dictionary."""
    ids = np.asarray(features["esmc_input_ids"], dtype=np.int64)
    seq_id = np.asarray(features["esmc_sequence_id"], dtype=np.int64)
    crop = np.asarray(features["esmc_crop_to_input"], dtype=np.int64)
    result = LmInputs(ids, seq_id, crop, int((seq_id >= 0).sum()))
    return result if pad_to is None else result.pad(pad_to)


@dataclass(frozen=True, slots=True)
class JobFeatures(PreparedJob):
    structure: Structure
    host: dict[str, Any]  # unpadded, full precision, with names and ids

    @property
    def lm_pad_length(self) -> int:
        return lm_bucket(len(lm_inputs(self.features).lm_input_ids))


def features_for_job(
    job: Assembly,
    *,
    rng: np.random.RandomState | None = None,
    taxonomy: Taxonomy | None = None,
    use_rna_msa: bool | None = None,
    epitopes: Mapping[str, Sequence[int]] | None = None,
    anti_epitopes: Mapping[str, Sequence[int]] | None = None,
    conditioning: DistanceConditioning | None = None,
) -> JobFeatures:
    structure = build_structure(job)
    validated_epitopes = _validate_residue_map(structure, epitopes, label="epitope")
    validated_anti_epitopes = _validate_residue_map(structure, anti_epitopes, label="anti_epitope")

    msas = load_msas(job, structure, taxonomy, use_rna_msa=use_rna_msa)
    host = featurize(structure, msas, rng=rng or np.random.RandomState())
    host = finalize_feats(host)
    host["is_anti_epitope"] = np.zeros_like(host["restype"])
    for chain_id, pos_tuple in validated_epitopes.items():
        selected = np.asarray(pos_tuple)
        host["is_epitope"][(host["asym_id_"] == chain_id) & np.isin(host["residue_index"], selected)] = 1
    for chain_id, pos_tuple in validated_anti_epitopes.items():
        selected = np.asarray(pos_tuple)
        host["is_anti_epitope"][(host["asym_id_"] == chain_id) & np.isin(host["residue_index"], selected)] = 1
    host.update(featurize_esmc_input(structure, host))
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
