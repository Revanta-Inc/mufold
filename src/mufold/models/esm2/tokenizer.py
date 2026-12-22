import re
from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from mufold.alphabet import AMINO_ACIDS as AMINO_ACIDS

__all__ = [
    "AMINO_ACIDS",
    "VOCAB",
    "Esm2Tokenizer",
    "amino_acid_probabilities",
    "one_hot",
]

VOCAB = (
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
    "<null_1>",
    "<mask>",
)

_TOKEN_TO_ID = {token: i for i, token in enumerate(VOCAB)}
_SPECIAL = tuple(t for t in VOCAB if t.startswith("<") and t.endswith(">"))
_PATTERN = re.compile("|".join(re.escape(t) for t in _SPECIAL) + r"|\S")


class Esm2Tokenizer:
    cls_token_id = bos_token_id = 0
    pad_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    mask_token_id = 32
    vocab_size = len(VOCAB)

    def get_vocab(self) -> dict[str, int]:
        return dict(_TOKEN_TO_ID)

    def encode(self, sequence: str, *, add_special_tokens: bool = True) -> list[int]:
        ids = [_TOKEN_TO_ID.get(t, self.unk_token_id) for t in _PATTERN.findall(sequence)]
        return [self.cls_token_id, *ids, self.eos_token_id] if add_special_tokens else ids

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(VOCAB[int(i)] for i in ids if 0 <= int(i) < self.vocab_size)

    def __call__(
        self,
        sequence: str,
        *,
        add_special_tokens: bool = True,
        return_tensors: str | None = None,
    ) -> dict[str, list[int]] | dict[str, np.ndarray] | dict[str, Array]:
        ids = self.encode(sequence, add_special_tokens=add_special_tokens)
        mask = [1] * len(ids)
        if return_tensors is None:
            return {"input_ids": ids, "attention_mask": mask}
        if return_tensors == "np":
            return {
                "input_ids": np.asarray([ids], dtype=np.int32),
                "attention_mask": np.asarray([mask], dtype=np.int32),
            }
        if return_tensors == "jax":
            return {
                "input_ids": jnp.asarray([ids], dtype=jnp.int32),
                "attention_mask": jnp.asarray([mask], dtype=jnp.int32),
            }
        raise ValueError("return_tensors must be 'np' or 'jax'")


def one_hot(input_ids: Int[Array, " l"]) -> Float[Array, "l 33"]:
    return jnp.eye(len(VOCAB), dtype=jnp.float32)[input_ids]


def amino_acid_probabilities(
    probabilities: Float[Array, "... k"], *, alphabet: str = AMINO_ACIDS, width: int = len(VOCAB)
) -> Float[Array, "... {width}"]:
    if probabilities.shape[-1] != len(alphabet) or len(set(alphabet)) != len(alphabet):
        raise ValueError("The last axis must match the unique letters in alphabet")
    ids = jnp.asarray([_TOKEN_TO_ID[letter] for letter in alphabet])
    zeros = jnp.zeros((*probabilities.shape[:-1], width), probabilities.dtype)
    return zeros.at[..., ids].set(probabilities)
