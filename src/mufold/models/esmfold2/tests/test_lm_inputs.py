import json
from typing import cast

import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.esmc.model import EsmcModel, EsmcOutput
from mufold.models.esmfold2.data import LmInputs, features_for_job, lm_inputs
from mufold.models.esmfold2.model.lm import lm_hidden_states
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.models.esmfold2.tests._jobs import ccd_fixture, job_from_spec  # noqa: F401

AREA = "lm"
N_STATES, WIDTH = 3, 4
FEATURES = ("input_ids", "asym_id", "residue_index", "mol_type", "token_attention_mask")

pytestmark = fx_.needs(AREA)

CASES = fx_.names(AREA)


class TokenStates:
    def __call__(self, *, input_ids, sequence_id, output_hidden_states, remat=False, inputs_embeds=None):
        assert output_hidden_states
        assert inputs_embeds is None
        layer = jnp.arange(1, N_STATES + 1, dtype=jnp.float32)[:, None, None, None]
        column = jnp.arange(WIDTH, dtype=jnp.float32)[None, None, None, :]
        position = jnp.arange(input_ids.shape[1], dtype=jnp.float32)[None, None, :, None]
        ids = input_ids.astype(jnp.float32)[None, :, :, None]
        seq = sequence_id.astype(jnp.float32)[None, :, :, None]
        states = layer * (ids * 0.5 + column * 0.25 + position * 0.125 + seq * 1.5)
        return EsmcOutput(last_hidden_state=states[-1], hidden_states=states)


def case(name: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    fx = fx_.load_fixture(AREA, name)
    features = {k: fx[f"in.{k}"] for k in FEATURES}
    return features, fx, json.loads(str(fx["cfg"]))


def round_up(n: int, multiple: int | None) -> int:
    return n if not multiple else -(-n // multiple) * multiple


def build(features: dict[str, np.ndarray], fx: dict[str, np.ndarray], cfg: dict) -> LmInputs:
    return lm_inputs(
        features,
        pad_to=round_up(lm_inputs(features).length, cfg["pad_to_multiple"]),
        lm_mask_pct=cfg["lm_mask_pct"],
        uniform=fx.get("in.uniform"),
    )


def port(name: str) -> tuple[LmInputs, dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    features, fx, cfg = case(name)
    return build(features, fx, cfg), features, fx, cfg


@pytest.mark.parametrize("name", CASES)
def test_lm_input_matches_the_reference(name):
    lm, _, fx, _ = port(name)
    for got, key in ((lm.lm_input_ids, "out.lm_input_ids"), (lm.lm_sequence_id, "out.lm_sequence_id")):
        assert got.shape == fx[key].shape, key
        assert got.dtype == fx[key].dtype, key
        np.testing.assert_array_equal(got, fx[key], err_msg=key)


@pytest.mark.parametrize("name", CASES)
def test_gathered_states_match_the_reference(name):
    lm, features, fx, _ = port(name)
    got = lm_hidden_states(
        cast(EsmcModel, TokenStates()),
        jnp.asarray(lm.lm_input_ids),
        jnp.asarray(lm.lm_sequence_id),
        jnp.asarray(lm.token_lm_index),
    )
    want = fx["out.lm_hidden_states"]
    assert got.shape == want.shape == (len(features["input_ids"]), N_STATES, WIDTH)
    np.testing.assert_array_equal(np.asarray(got), want)


@pytest.mark.parametrize("name", [n for n in CASES if json.loads(str(fx_.load_fixture(AREA, n)["cfg"]))["spec"]])
def test_input_built_from_our_pipeline_features_matches_the_reference(name, ccd):
    _, fx, cfg = case(name)
    lm = build(features_for_job(job_from_spec(cfg["spec"]), ccd=ccd).features, fx, cfg)
    np.testing.assert_array_equal(lm.lm_input_ids, fx["out.lm_input_ids"])
    np.testing.assert_array_equal(lm.lm_sequence_id, fx["out.lm_sequence_id"])


def test_padded_length_does_not_change_the_gathered_states():
    features, fx, _ = case("heteromer")
    states = []
    for pad_to in (None, 128, 200):
        lm = lm_inputs(features, pad_to=pad_to)
        out = lm_hidden_states(
            cast(EsmcModel, TokenStates()),
            jnp.asarray(lm.lm_input_ids),
            jnp.asarray(lm.lm_sequence_id),
            jnp.asarray(lm.token_lm_index),
        )
        states.append(np.asarray(out))
    for other in states[1:]:
        np.testing.assert_array_equal(other, states[0])
    np.testing.assert_array_equal(states[0], fx["out.lm_hidden_states"])


def test_pad_to_shorter_than_the_input_is_refused():
    features, _, _ = case("heteromer")
    with pytest.raises(ValueError, match="down to 10"):
        lm_inputs(features, pad_to=10)


def test_masked_out_padding_tokens_that_look_like_protein_are_ignored():
    padded_features, _, _ = case("padded_tokens")
    plain_features, _, _ = case("ligands_modified_dna")
    lm, plain = lm_inputs(padded_features), lm_inputs(plain_features)
    np.testing.assert_array_equal(lm.lm_input_ids, plain.lm_input_ids)
    assert (lm.token_lm_index[-5:] == -1).all()
    no_mask = {k: v for k, v in padded_features.items() if k != "token_attention_mask"}
    assert lm_inputs(no_mask).length == lm.length + 1


def test_masking_with_an_rng_is_reproducible_and_has_the_requested_rate():
    features, _, _ = case("long")
    draws = [lm_inputs(features, lm_mask_pct=0.3, rng=np.random.default_rng(seed)) for seed in (0, 0, 1)]
    np.testing.assert_array_equal(draws[0].lm_input_ids, draws[1].lm_input_ids)
    assert not np.array_equal(draws[0].lm_input_ids, draws[2].lm_input_ids)
    residues = int(((draws[0].lm_input_ids != 0) & (draws[0].lm_input_ids != 2)).sum())
    rates = [
        (lm_inputs(features, lm_mask_pct=0.3, rng=np.random.default_rng(seed)).lm_input_ids == 32).sum() / residues
        for seed in range(40)
    ]
    assert 0.25 < np.mean(rates) < 0.35
    assert not (lm_inputs(features).lm_input_ids == 32).any()
    with pytest.raises(ValueError, match="needs `rng` or `uniform`"):
        lm_inputs(features, lm_mask_pct=0.3)
    with pytest.raises(ValueError, match="uniform draws"):
        lm_inputs(features, lm_mask_pct=0.3, uniform=np.zeros(3, np.float32))
