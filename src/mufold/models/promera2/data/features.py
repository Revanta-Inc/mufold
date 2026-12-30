from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mufold.job import Assembly
from mufold.models.esmc.tokenizer import EsmcTokenizer
from mufold.models.esmfold2.data.lm import LmInputs
from mufold.models.promera.data import features as promera
from mufold.models.promera.data.ccd import PROTEIN
from mufold.models.promera.data.conditioning import DistanceConditioning
from mufold.models.promera.data.msa import Taxonomy
from mufold.models.promera.data.structure import Structure

__all__ = ["ESMC_KEYS", "JobFeatures", "esmc_features", "features_for_job", "lm_inputs", "pad_features"]

ESMC_KEYS = ("esmc_input_ids", "esmc_sequence_id", "esmc_crop_to_input")
ESMC_MAX_RESIDUES = 2048  # the most residues of one chain that ESM-C is given
LM_BUCKET = 64


def esmc_features(
    structure: Structure, host: Mapping[str, Any], *, max_residues: int = ESMC_MAX_RESIDUES
) -> dict[str, np.ndarray]:
    """Every protein chain as `<cls> ... <eos>`, and each token's position in them (-1 for tokens ESM-C never sees)."""
    tokenizer = EsmcTokenizer()
    ids: list[int] = []
    sequence_id: list[int] = []
    position = np.full(len(host["restype"]), -1)
    proteins = [(asym, chain) for asym, chain in enumerate(structure.chains) if chain.type == PROTEIN]
    for index, (asym, chain) in enumerate(proteins):
        residue = host["residue_index"] - 1
        seen = (host["asym_id"] == asym) & (residue < max_residues)
        position[seen] = len(ids) + 1 + residue[seen]
        # X marks an unknown or designed residue.
        chain_ids = tokenizer.encode(chain.seq[:max_residues].replace("X", "<mask>"))
        ids += chain_ids
        sequence_id += [index] * len(chain_ids)
    if not proteins:  # ESM-C needs a nonempty input
        ids, sequence_id = tokenizer.encode(""), [0, 0]
    return dict(zip(ESMC_KEYS, (np.array(ids), np.array(sequence_id), position), strict=True))


def lm_inputs(features: Mapping[str, np.ndarray]) -> LmInputs:
    ids, sequence_id, position = (np.asarray(features[key], np.int64) for key in ESMC_KEYS)
    return LmInputs(ids, sequence_id, position, int((sequence_id >= 0).sum()))


def pad_features(
    features: Mapping[str, np.ndarray],
    *,
    tokens: int,
    atoms: int,
    msa_rows: int | None = None,
    lm_length: int | None = None,
) -> dict[str, np.ndarray]:
    lm = lm_inputs(features)
    if lm_length is not None:
        lm = lm.pad(lm_length)
    others = {key: value for key, value in features.items() if key not in ESMC_KEYS}
    out = promera.pad_features(others, tokens=tokens, atoms=atoms, msa_rows=msa_rows)
    position = np.pad(lm.token_lm_index, (0, tokens - len(lm.token_lm_index)), constant_values=-1)
    for key, value in zip(ESMC_KEYS, (lm.lm_input_ids, lm.lm_sequence_id, position), strict=True):
        out[key] = value.astype(np.int32)
    return out


@dataclass(frozen=True, slots=True)
class JobFeatures(promera.JobFeatures):
    @property
    def lm_pad_length(self) -> int:
        return -(-len(self.features["esmc_input_ids"]) // LM_BUCKET) * LM_BUCKET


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
    built = promera.features_for_job(
        job, rng=rng, taxonomy=taxonomy, use_rna_msa=use_rna_msa, epitopes=epitopes, conditioning=conditioning
    )
    extra = esmc_features(built.structure, built.host)
    extra["is_anti_epitope"] = promera.residue_mask(built.structure, built.host, anti_epitopes, "anti_epitope")
    return JobFeatures(
        built.features | {key: value.astype(np.int32) for key, value in extra.items()},
        built.atom_array,
        built.structure,
        built.host | extra,
        components=built.components,
    )
