import numpy as np
import pytest

from mufold.models.esm2 import VOCAB, Esm2Tokenizer

from ._fixtures import load_fixture, needs


@needs("tokenizer")
def test_matches_the_released_tokenizer():
    fx = load_fixture("tokenizer", "esm2")
    tokenizer = Esm2Tokenizer()
    assert [str(t) for t in fx["vocab.tokens"]] == list(VOCAB)
    special = ("cls_token_id", "pad_token_id", "eos_token_id", "unk_token_id", "mask_token_id")
    assert [getattr(tokenizer, name) for name in special] == fx["special.ids"].tolist()
    for index, text in enumerate(fx["in.strings"]):
        np.testing.assert_array_equal(tokenizer.encode(str(text)), fx[f"out.{index}"])


def test_whitespace_is_dropped_and_unknown_letters_keep_their_position():
    assert Esm2Tokenizer().encode("<mask> A\ncd-\n") == [0, 32, 5, 3, 3, 30, 2]


def test_call_adds_the_reference_batch_axis():
    out = Esm2Tokenizer()("ACD", return_tensors="np")
    assert np.asarray(out["input_ids"]).shape == (1, 5)
    np.testing.assert_array_equal(out["attention_mask"], np.ones((1, 5), np.int32))
    with pytest.raises(ValueError, match="return_tensors"):
        Esm2Tokenizer()("ACD", return_tensors="pt")
