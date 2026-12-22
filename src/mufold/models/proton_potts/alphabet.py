from collections.abc import Sequence

import numpy as np

from mufold.models.mpnn.input import THREE_TO_ONE

TOKENS = (*THREE_TO_ONE, "UNK", "HIS-P", "HIS-S", "HIS-A", "ASP-P", "ASP-D", "ASP-A", "GLU-P", "GLU-D", "GLU-A")
TOKEN_TO_IDX = {token: i for i, token in enumerate(TOKENS)}
CANONICAL = tuple(THREE_TO_ONE.get(token.split("-")[0], "X") for token in TOKENS)
TITRATABLE = ("HIS", "ASP", "GLU")
DEP_MAP = {"HIS-P": ("HIS-S",), "ASP-P": ("ASP-D",), "GLU-P": ("GLU-D",)}
FORBIDDEN = ("UNK", "HIS-A", "ASP-A", "GLU-A")


def encode(tokens: Sequence[str]) -> np.ndarray:
    try:
        return np.asarray([TOKEN_TO_IDX[token] for token in tokens], dtype=np.int32)
    except KeyError as exc:
        raise ValueError(f"Unknown EV6 token {exc.args[0]!r}") from exc


def decode(sequence: np.ndarray) -> str:
    return "".join(CANONICAL[int(i)] for i in sequence)


def valid_tokens(forbidden: Sequence[str] = FORBIDDEN) -> np.ndarray:
    indices = encode(("UNK", *forbidden))
    valid = np.ones(len(TOKENS), bool)
    valid[indices] = False
    if not valid.any():
        raise ValueError("At least one token must be allowed")
    return valid
