from typing import Any

import pytest

from mufold.models.alphafold2.config import Config
from mufold.models.alphafold2.model.attention import (
    Attention,
    GlobalAttention,
    MSAColumnAttention,
    MSAColumnGlobalAttention,
    MSARowAttentionWithPairBias,
    TriangleAttention,
)
from mufold.models.alphafold2.tests.parity import assert_close, build, load_fixture, parity
from mufold.tests._fixtures import highest_precision as highest_precision

TOL: dict[str, Any] = {"atol": 1e-6, "rtol": 1e-6}


@parity("attention")
@parity("attention_ungated")
def _attention(name: str) -> None:
    f = load_fixture(name)
    cfg = Config(f.extra["config"])
    q, m = f.inputs["q_data"], f.inputs["m_data"]
    module = build(lambda key: Attention(cfg, q.shape[-1], m.shape[-1], f.extra["output_dim"], key=key), f)
    out = module(q, m, f.inputs["mask"], f.inputs.get("bias"))
    assert_close(out, f.output, **TOL, what=name)


def test_attention():
    _attention("attention")


def test_attention_ungated():
    _attention("attention_ungated")


@parity("global_attention")
def test_global_attention():
    f = load_fixture("global_attention")
    cfg = Config(f.extra["config"])
    q = f.inputs["q_data"]
    module = build(
        lambda key: GlobalAttention(cfg, q.shape[-1], q.shape[-1], f.extra["output_dim"], key=key),
        f,
    )
    out = module(q, f.inputs["m_data"], f.inputs["q_mask"])
    assert_close(out, f.output, **TOL)


@parity("msa_row_attention_with_pair_bias")
def test_msa_row_attention_with_pair_bias():
    f = load_fixture("msa_row_attention_with_pair_bias")
    c = f.config.model.embeddings_and_evoformer
    module = build(
        lambda key: MSARowAttentionWithPairBias(
            c.evoformer.msa_row_attention_with_pair_bias, c.msa_channel, c.pair_channel, key=key
        ),
        f,
    )
    out = module(f.inputs["msa_act"], f.inputs["msa_mask"], f.inputs["pair_act"])
    assert_close(out, f.output, **TOL)


@parity("msa_column_attention")
def test_msa_column_attention():
    f = load_fixture("msa_column_attention")
    c = f.config.model.embeddings_and_evoformer
    module = build(lambda key: MSAColumnAttention(c.evoformer.msa_column_attention, c.msa_channel, key=key), f)
    assert_close(module(f.inputs["msa_act"], f.inputs["msa_mask"]), f.output, **TOL)


@parity("msa_column_global_attention")
def test_msa_column_global_attention():
    f = load_fixture("msa_column_global_attention")
    c = f.config.model.embeddings_and_evoformer
    module = build(
        lambda key: MSAColumnGlobalAttention(c.evoformer.msa_column_attention, c.extra_msa_channel, key=key),
        f,
    )
    assert_close(module(f.inputs["msa_act"], f.inputs["msa_mask"]), f.output, **TOL)


@parity("triangle_attention_starting_node")
@parity("triangle_attention_ending_node")
def _triangle_attention(name: str) -> None:
    f = load_fixture(name)
    c = f.config.model.embeddings_and_evoformer
    module = build(lambda key: TriangleAttention(c.evoformer[name], c.pair_channel, key=key), f)
    out = module(f.inputs["pair_act"], f.inputs["pair_mask"])
    assert_close(out, f.output, **TOL, what=name)


@pytest.mark.parametrize("node", ["starting", "ending"])
def test_triangle_attention(node: str):
    _triangle_attention(f"triangle_attention_{node}_node")
