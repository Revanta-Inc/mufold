from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from jaxtyping import Int

from mufold.models.esmfold2.data.constants import MOL_TYPE_PROTEIN

__all__ = ["BOS_ID", "EOS_ID", "LM_MASK_TOKEN_ID", "PAD_ID", "LmInputs", "lm_inputs"]

BOS_ID = 0
PAD_ID = 1
EOS_ID = 2
LM_MASK_TOKEN_ID = 32


@dataclass(frozen=True, slots=True)
class LmInputs:
    lm_input_ids: Int[np.ndarray, " lm_len"]
    lm_sequence_id: Int[np.ndarray, " lm_len"]
    token_lm_index: Int[np.ndarray, " n_token"]
    length: int

    def pad(self, size: int) -> "LmInputs":
        """The same input padded (PAD ids, sequence id -1) to `size` positions, for a static shape under jit."""
        if size < len(self.lm_input_ids):
            raise ValueError(f"cannot pad the {len(self.lm_input_ids)} positions of the ESM-C input down to {size}")
        extra = size - len(self.lm_input_ids)
        if extra == 0:
            return self
        return LmInputs(
            np.concatenate([self.lm_input_ids, np.full(extra, PAD_ID, np.int64)]),
            np.concatenate([self.lm_sequence_id, np.full(extra, -1, np.int64)]),
            self.token_lm_index,
            self.length,
        )


def _residue_per_token(features: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The protein tokens, collapsed to one entry per residue."""
    input_ids, asym_id, residue_index, mol_type = (
        np.asarray(features[k]) for k in ("input_ids", "asym_id", "residue_index", "mol_type")
    )
    token_mask = np.asarray(features.get("token_attention_mask", np.ones(len(input_ids), bool)), bool)
    protein = np.flatnonzero((mol_type == MOL_TYPE_PROTEIN) & token_mask)
    asym, residue = asym_id[protein], residue_index[protein]
    keys = asym.astype(np.int64) * (int(residue.max()) + 1 if len(residue) else 1) + residue
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    order = np.argsort(first)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    return protein, input_ids[protein][first[order]], asym[first[order]], remap[inverse.reshape(-1)]


def _layout(ids: np.ndarray, asym: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`[BOS] chain 1 [EOS BOS] chain 2 ... [EOS]` over the residues, chains in ascending `asym_id`."""
    parts = [np.array([BOS_ID], np.int64)]
    position = np.empty(len(ids), np.int64)
    cursor = 1
    chains = np.unique(asym)
    for i, chain in enumerate(chains):
        in_chain = np.flatnonzero(asym == chain)
        parts.append(ids[in_chain].astype(np.int64))
        position[in_chain] = np.arange(cursor, cursor + len(in_chain))
        cursor += len(in_chain)
        if i < len(chains) - 1:
            parts.append(np.array([EOS_ID, BOS_ID], np.int64))
            cursor += 2
    parts.append(np.array([EOS_ID], np.int64))
    return np.concatenate(parts), position


def lm_inputs(
    features: Mapping[str, np.ndarray],
    *,
    pad_to: int | None = None,
    lm_mask_pct: float = 0.0,
    rng: np.random.Generator | None = None,
    uniform: np.ndarray | None = None,
) -> LmInputs:
    protein, ids, asym, residue_of_token = _residue_per_token(features)
    lm, lm_position = _layout(ids, asym)
    length = len(lm)

    token_lm_index = np.full(len(features["input_ids"]), -1, np.int64)
    token_lm_index[protein] = lm_position[residue_of_token]
    sequence_id = (np.cumsum(lm == BOS_ID) - 1).astype(np.int64)

    if lm_mask_pct > 0.0:
        if uniform is None:
            if rng is None:
                raise ValueError("lm_mask_pct > 0 needs `rng` or `uniform` to draw the masked positions")
            uniform = rng.random(length, dtype=np.float32)
        if len(uniform) < length:
            raise ValueError(f"need at least {length} uniform draws, got {len(uniform)}")
        special = (lm == BOS_ID) | (lm == EOS_ID)
        # Compare both the draw and the threshold in float32.
        drawn = np.asarray(uniform, np.float32)[:length]
        lm = np.where((drawn < np.float32(lm_mask_pct)) & ~special, LM_MASK_TOKEN_ID, lm)
    result = LmInputs(lm, sequence_id, token_lm_index, length)
    return result if pad_to is None else result.pad(pad_to)
