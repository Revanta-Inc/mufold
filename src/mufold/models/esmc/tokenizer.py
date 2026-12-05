import re
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from mufold.alphabet import AMINO_ACIDS as AMINO_ACIDS

SEQUENCE_VOCAB = (
    "<cls>",
    "<pad>",
    "<eos>",
    "<unk>",
    "L",
    "A",
    "G",
    "V",
    "S",
    "E",
    "R",
    "T",
    "I",
    "D",
    "P",
    "K",
    "Q",
    "N",
    "F",
    "Y",
    "M",
    "H",
    "W",
    "C",
    "X",
    "B",
    "U",
    "Z",
    "O",
    ".",
    "-",
    "|",
    "<mask>",
)
_TOKEN_TO_ID = {token: i for i, token in enumerate(SEQUENCE_VOCAB)}
_PATTERN = re.compile(r"<cls>|<pad>|<eos>|<unk>|<mask>|[\s\S]")


def amino_acid_probabilities(probabilities: Array, *, alphabet: str = AMINO_ACIDS) -> Array:
    if probabilities.shape[-1] != len(alphabet) or len(set(alphabet)) != len(alphabet):
        raise ValueError("Last dimension must match the unique letters in alphabet")
    ids = jnp.asarray([_TOKEN_TO_ID[letter] for letter in alphabet])
    return jnp.zeros((*probabilities.shape[:-1], 64), probabilities.dtype).at[..., ids].set(probabilities)


class EsmcTokenizer:
    cls_token_id = bos_token_id = 0
    pad_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    chain_break_token_id = 31
    mask_token_id = 32
    vocab_size = len(SEQUENCE_VOCAB)
    all_special_ids = (0, 1, 2, 3, 31, 32)

    def get_vocab(self) -> dict[str, int]:
        return dict(_TOKEN_TO_ID)

    def convert_tokens_to_ids(self, tokens: str | Sequence[str]) -> int | list[int]:
        if isinstance(tokens, str):
            return _TOKEN_TO_ID.get(tokens, self.unk_token_id)
        return [_TOKEN_TO_ID.get(token, self.unk_token_id) for token in tokens]

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        ids = [_TOKEN_TO_ID.get(token, self.unk_token_id) for token in _PATTERN.findall(text)]
        return [self.cls_token_id, *ids, self.eos_token_id] if add_special_tokens else ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        # Decoded tokens are separated by spaces.
        return " ".join(
            SEQUENCE_VOCAB[int(i)]
            for i in ids
            if 0 <= int(i) < self.vocab_size and (not skip_special_tokens or int(i) not in self.all_special_ids)
        )

    def batch_decode(self, ids: Sequence[Sequence[int]], *, skip_special_tokens: bool = False) -> list[str]:
        return [self.decode(row, skip_special_tokens=skip_special_tokens) for row in ids]

    def __call__(
        self,
        text: str | Sequence[str],
        *,
        padding: bool | str = False,
        truncation: bool = False,
        max_length: int | None = None,
        add_special_tokens: bool = True,
        return_tensors: str | None = None,
    ) -> dict[str, Any]:
        single = isinstance(text, str)
        sequences = [text] if single else list(text)
        if not sequences:
            raise ValueError("Cannot tokenize an empty batch")
        encoded = [self.encode(s, add_special_tokens=add_special_tokens) for s in sequences]
        if truncation:
            if max_length is None or max_length < (2 if add_special_tokens else 0):
                raise ValueError("Truncation requires max_length large enough for special tokens")
            encoded = [
                [*row[: max_length - 1], self.eos_token_id]
                if add_special_tokens and len(row) > max_length
                else row[:max_length]
                for row in encoded
            ]
        strategy = _padding_strategy(padding)
        target = max_length if strategy == "max_length" else max(map(len, encoded))
        if strategy == "max_length" and target is None:
            raise ValueError("padding='max_length' requires max_length")
        masks = [[1] * len(row) for row in encoded]
        if strategy != "do_not_pad":
            assert target is not None
            for row, mask in zip(encoded, masks, strict=True):
                count = max(0, target - len(row))
                row.extend([self.pad_token_id] * count)
                mask.extend([0] * count)
        result = {"input_ids": encoded, "attention_mask": masks}
        if return_tensors is not None:
            if return_tensors not in ("np", "jax"):
                raise ValueError("return_tensors must be 'np' or 'jax'")
            if len({len(row) for row in encoded}) != 1:
                raise ValueError("Unequal sequence lengths require padding=True")
            result = {key: np.asarray(value, dtype=np.int32) for key, value in result.items()}
            return jax.tree.map(jnp.asarray, result) if return_tensors == "jax" else result
        return {key: value[0] for key, value in result.items()} if single else result


def _padding_strategy(padding: bool | str) -> str:
    if isinstance(padding, bool):
        return "longest" if padding else "do_not_pad"
    if padding in ("longest", "max_length", "do_not_pad"):
        return padding
    raise ValueError(f"padding must be True, False, 'longest', 'max_length' or 'do_not_pad', not {padding!r}")
