"""Full-chain ESM-C inputs and crop-to-language-model alignment for Promera-2."""

from collections.abc import Mapping

import numpy as np

from mufold.models.esmc.tokenizer import SEQUENCE_VOCAB, EsmcTokenizer
from mufold.models.esmfold2.data.lm import LmInputs
from mufold.models.promera.data.ccd import PROTEIN
from mufold.models.promera.data.structure import Structure

__all__ = [
    "ESMC_CLS_TOKEN_ID",
    "ESMC_EOS_TOKEN_ID",
    "ESMC_MASK_TOKEN_ID",
    "ESMC_MAX_SEQUENCE_LENGTH",
    "ESMC_PAD_TOKEN_ID",
    "ESMC_SEQUENCE_TOKEN_IDS",
    "ESMC_UNK_TOKEN_ID",
    "LmInputs",
    "featurize_esmc_input",
]

ESMC_CLS_TOKEN_ID = EsmcTokenizer.cls_token_id
ESMC_PAD_TOKEN_ID = EsmcTokenizer.pad_token_id
ESMC_EOS_TOKEN_ID = EsmcTokenizer.eos_token_id
ESMC_UNK_TOKEN_ID = EsmcTokenizer.unk_token_id
ESMC_MASK_TOKEN_ID = EsmcTokenizer.mask_token_id
ESMC_MAX_SEQUENCE_LENGTH = 2048
ESMC_SEQUENCE_TOKEN_IDS: dict[str, int] = {token: idx for idx, token in enumerate(SEQUENCE_VOCAB[4:32], start=4)}


def _encode_sequence(sequence: str) -> np.ndarray:
    return np.fromiter(
        (ESMC_SEQUENCE_TOKEN_IDS.get(letter.upper(), ESMC_UNK_TOKEN_ID) for letter in sequence),
        dtype=np.int64,
        count=len(sequence),
    )


def _crop_aware_window(
    sequence_length: int,
    required_positions: np.ndarray,
    max_sequence_length: int,
) -> tuple[int, int]:
    """Choose the window of a long chain that covers the most cropped residues."""
    if sequence_length <= max_sequence_length:
        return 0, sequence_length

    positions = np.unique(np.asarray(required_positions, dtype=np.int64))
    positions = positions[(positions >= 0) & (positions < sequence_length)]
    if positions.size == 0:
        return 0, max_sequence_length

    left = 0
    best_left = 0
    best_right = 0
    for right in range(len(positions)):
        while positions[right] - positions[left] >= max_sequence_length:
            left += 1
        if right - left > best_right - best_left:
            best_left, best_right = left, right

    covered_min = int(positions[best_left])
    covered_max = int(positions[best_right])
    covered_span = covered_max - covered_min + 1
    slack = max_sequence_length - covered_span
    start = covered_min - slack // 2
    start = min(max(start, 0), sequence_length - max_sequence_length)
    return start, start + max_sequence_length


def featurize_esmc_input(
    structure: Structure,
    token_features: Mapping[str, np.ndarray],
    *,
    max_sequence_length: int = ESMC_MAX_SEQUENCE_LENGTH,
) -> dict[str, np.ndarray]:
    """Pack full protein chains wrapped in `<cls> ... <eos>` and map each structure token to its LM position."""
    num_tokens = len(token_features["restype"])
    crop_to_input = np.full(num_tokens, -1, dtype=np.int64)

    packed_ids: list[np.ndarray] = []
    packed_sequence_ids: list[np.ndarray] = []
    cursor = 0
    protein_sequence_id = 0

    for numeric_asym_id, chain in enumerate(structure.chains):
        if chain.type != PROTEIN:
            continue
        sequence = str(chain.seq)
        token_mask = (np.asarray(token_features["asym_id"]) == numeric_asym_id) & np.asarray(
            token_features["is_protein"], dtype=bool
        )
        residue_index = np.asarray(token_features["residue_index"])[token_mask]
        positions = residue_index.astype(np.int64) - 1
        if np.any(positions < 0) or np.any(positions >= len(sequence)):
            raise ValueError(
                f"Cropped residue index outside full sequence for chain "
                f"{chain.asym_id!r}: sequence length={len(sequence)}, "
                f"indices={residue_index.tolist()}"
            )

        window_start, window_end = _crop_aware_window(len(sequence), positions, max_sequence_length)
        residue_ids = _encode_sequence(sequence[window_start:window_end])
        # X marks an unknown or designed residue and is shown to ESM-C as <mask>.
        residue_ids[residue_ids == ESMC_SEQUENCE_TOKEN_IDS["X"]] = ESMC_MASK_TOKEN_ID

        wrapped = np.concatenate(
            [
                np.array([ESMC_CLS_TOKEN_ID], dtype=np.int64),
                residue_ids,
                np.array([ESMC_EOS_TOKEN_ID], dtype=np.int64),
            ]
        )
        packed_ids.append(wrapped)
        packed_sequence_ids.append(np.full(len(wrapped), protein_sequence_id, dtype=np.int64))

        # +1 skips this chain's leading <cls>. Multi-atom modified residues share one residue position.
        in_window = (positions >= window_start) & (positions < window_end)
        token_indices = np.flatnonzero(token_mask)
        crop_to_input[token_indices[in_window]] = cursor + 1 + positions[in_window] - window_start

        cursor += len(wrapped)
        protein_sequence_id += 1

    if packed_ids:
        input_ids = np.concatenate(packed_ids)
        sequence_id = np.concatenate(packed_sequence_ids)
    else:
        # A ligand-only example still needs a nonempty input accepted by ESM-C.
        input_ids = np.array([ESMC_CLS_TOKEN_ID, ESMC_EOS_TOKEN_ID], dtype=np.int64)
        sequence_id = np.zeros(2, dtype=np.int64)

    return {
        "esmc_input_ids": input_ids,
        "esmc_sequence_id": sequence_id,
        "esmc_crop_to_input": crop_to_input,
    }
