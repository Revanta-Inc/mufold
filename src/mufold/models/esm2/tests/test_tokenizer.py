import numpy as np
import pytest

from mufold.models.esm2 import VOCAB, Esm2Tokenizer

from ._fixtures import load_fixture, needs


@needs("tokenizer")
def test_vocabulary_matches_the_released_tokenizer():
    fx = load_fixture("tokenizer", "esm2")
    tokens = [str(t) for t in fx["vocab.tokens"]]
    assert tokens == list(VOCAB)
    np.testing.assert_array_equal(fx["vocab.ids"], np.arange(len(VOCAB)))
    cls, pad, eos, unk, mask = fx["special.ids"]
    assert (cls, pad, eos, unk, mask) == (
        Esm2Tokenizer.cls_token_id,
        Esm2Tokenizer.pad_token_id,
        Esm2Tokenizer.eos_token_id,
        Esm2Tokenizer.unk_token_id,
        Esm2Tokenizer.mask_token_id,
    )


@needs("tokenizer")
def test_encodings_match_the_released_tokenizer():
    fx = load_fixture("tokenizer", "esm2")
    tokenizer = Esm2Tokenizer()
    for index, text in enumerate(fx["in.strings"]):
        np.testing.assert_array_equal(tokenizer.encode(str(text)), fx[f"out.{index}"])


def test_special_token_strings_are_single_tokens():
    assert Esm2Tokenizer().encode("<mask>A", add_special_tokens=False) == [32, 5]


def test_call_adds_the_reference_batch_axis():
    out = Esm2Tokenizer()("ACD", return_tensors="np")
    assert np.asarray(out["input_ids"]).shape == (1, 5)
    np.testing.assert_array_equal(out["attention_mask"], np.ones((1, 5), np.int32))
    with pytest.raises(ValueError, match="return_tensors"):
        Esm2Tokenizer()("ACD", return_tensors="pt")
