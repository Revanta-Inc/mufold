import functools
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists, join

from mufold.convert.load import tree_keys
from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.model.evoformer import (
    EvoformerIteration,
    OuterProductMean,
    Transition,
    TriangleMultiplication,
    evoformer_stack,
    run_evoformer_stack,
)
from mufold.models.alphafold2.nn import bfloat16_params, haiku_key, load_params
from mufold.models.alphafold2.tests.parity import Fixture, assert_close, build, load_fixture, parity
from mufold.nn.triangle import triangle_multiplicative_update
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import repo_path

TOL: dict[str, Any] = {"atol": 1e-6, "rtol": 1e-6}
# Block-level checks compound attention roundoff.
BLOCK_TOL: dict[str, Any] = {"atol": 1e-5, "rtol": 1e-6}
WEIGHTS = repo_path("alphafold2")

TRIANGLE_MULTIPLICATIONS = [
    f"evoformer_{fused}triangle_multiplication_{direction}"
    for fused in ("", "fused_")
    for direction in ("outgoing", "incoming")
]


def _evoformer_config(f: Fixture):
    return f.config.model.embeddings_and_evoformer.evoformer


def _build_transition(f: Fixture) -> Transition:
    cfg = _evoformer_config(f)[f.scope]
    return build(lambda key: Transition(cfg, f.inputs["act"].shape[-1], key=key), f)


@parity("evoformer_msa_transition")
@parity("evoformer_pair_transition")
def _transition(name: str) -> None:
    f = load_fixture(name)
    out = _build_transition(f)(f.inputs["act"], f.inputs["mask"])
    assert_close(out, f.output, **TOL, what=name)


@pytest.mark.parametrize("kind", ["msa", "pair"])
def test_transition(kind: str):
    _transition(f"evoformer_{kind}_transition")


def test_transition_ignores_mask():
    f = load_fixture("evoformer_msa_transition")
    masked = f.inputs["mask"] == 0
    assert masked.any()
    assert (np.abs(f.output[masked]).max(axis=-1) > 1e-3).all()
    module = _build_transition(f)
    np.testing.assert_array_equal(module(f.inputs["act"], f.inputs["mask"]), module(f.inputs["act"], None))


def _build_outer_product_mean(f: Fixture) -> OuterProductMean:
    cfg = _evoformer_config(f).outer_product_mean
    c_m = f.inputs["act"].shape[-1]
    return build(lambda key: OuterProductMean(cfg, c_m, f.output.shape[-1], key=key), f)


@parity("evoformer_outer_product_mean")
def test_outer_product_mean(on_cpu):
    f = load_fixture("evoformer_outer_product_mean")
    out = _build_outer_product_mean(f)(f.inputs["act"], f.inputs["mask"])
    assert_close(out, f.output, **TOL)


def test_outer_product_mean_uncovered_pair_is_bias_over_epsilon():
    f = load_fixture("evoformer_outer_product_mean")
    mask = f.inputs["mask"]
    uncovered = np.einsum("si,sj->ij", mask, mask) == 0
    assert uncovered.any()
    output_b = f.params["outer_product_mean//output_b"]
    expected = np.broadcast_to(output_b / np.float32(1e-3), f.output.shape)
    assert_close(f.output[uncovered], expected[uncovered], atol=0, rtol=1e-6, what="reference")
    out = np.asarray(_build_outer_product_mean(f)(f.inputs["act"], mask))
    assert_close(out[uncovered], expected[uncovered], atol=0, rtol=1e-6, what="port")


def _build_triangle_multiplication(f: Fixture) -> TriangleMultiplication:
    cfg = _evoformer_config(f)[f.scope]
    return build(lambda key: TriangleMultiplication(cfg, f.inputs["act"].shape[-1], key=key), f)


@parity("evoformer_triangle_multiplication_outgoing")
@parity("evoformer_triangle_multiplication_incoming")
@parity("evoformer_fused_triangle_multiplication_outgoing")
@parity("evoformer_fused_triangle_multiplication_incoming")
def _triangle_multiplication(name: str) -> None:
    f = load_fixture(name)
    module = _build_triangle_multiplication(f)
    assert module.fused == ("fused" in name)
    assert module.outgoing == name.endswith("outgoing")
    masked = f.inputs["mask"] == 0
    assert masked.any(), name
    for kernel in ("xla", "auto"):
        out = module(f.inputs["act"], f.inputs["mask"], kernel=kernel)
        assert_close(out, f.output, **TOL, what=f"{name} kernel={kernel}")
        assert (np.abs(np.asarray(out)[masked]).max(axis=-1) > 1e-3).all(), f"{name} kernel={kernel}"


@pytest.mark.parametrize("name", TRIANGLE_MULTIPLICATIONS)
def test_triangle_multiplication(name: str, on_cpu):
    _triangle_multiplication(name)


@pytest.mark.parametrize("name", TRIANGLE_MULTIPLICATIONS)
def test_shared_triangle_update_matches_module(name: str, on_cpu):
    f = load_fixture(name)
    module = _build_triangle_multiplication(f)
    act, mask = f.inputs["act"], f.inputs["mask"]
    shared = module.shared_update(act, mask, kernel="xla")
    assert_close(shared, module(act, mask, kernel="xla"), **TOL, what="shared vs module")
    assert_close(shared, f.output, **TOL, what="shared vs reference")


@pytest.mark.parametrize("name", [n for n in TRIANGLE_MULTIPLICATIONS if n.endswith("incoming")])
def test_shared_triangle_update_incoming_needs_swapped_halves(name: str):
    f = load_fixture(name)
    weights = _build_triangle_multiplication(f).shared_weights()
    h = weights["p_in_bias"].shape[0] // 2
    for k in ("p_in_weight", "p_in_bias", "g_in_weight", "g_in_bias"):
        weights[k] = jnp.concatenate([weights[k][h:], weights[k][:h]], axis=0)
    unswapped = triangle_multiplicative_update(
        f.inputs["act"], f.inputs["mask"], outgoing=False, kernel="xla", **weights
    )
    assert np.abs(np.asarray(unswapped) - f.output).max() > 1e-1


def _make_iteration(f: Fixture, key: jax.Array) -> EvoformerIteration:
    c = f.config.model.embeddings_and_evoformer
    return EvoformerIteration(
        c.evoformer,
        f.inputs["msa_act"].shape[-1],
        c.pair_channel,
        is_extra_msa=f.scope == "extra_msa_stack",
        key=key,
    )


def _iteration_args(f: Fixture, dtype=jnp.float32) -> tuple[jax.Array, ...]:
    names = ("msa_act", "pair_act", "msa_mask", "pair_mask")
    return tuple(jnp.asarray(f.inputs[n], dtype) for n in names)


@parity("evoformer_iteration")
@parity("evoformer_extra_msa_iteration")
@parity("evoformer_iteration_multimer")
def _iteration(name: str) -> None:
    f = load_fixture(name)
    module = build(functools.partial(_make_iteration, f), f)
    assert (module.msa_column_global_attention is not None) == (f.scope == "extra_msa_stack")
    msa, pair = module(*_iteration_args(f))
    assert_close(msa, f.outputs["msa"], **BLOCK_TOL, what=f"{name} msa")
    assert_close(pair, f.outputs["pair"], **BLOCK_TOL, what=f"{name} pair")


@pytest.mark.parametrize(
    "name", ["evoformer_iteration", "evoformer_extra_msa_iteration", "evoformer_iteration_multimer"]
)
def test_evoformer_iteration(name: str):
    _iteration(name)


BF16 = "evoformer_extra_msa_iteration_multimer_bf16"


def _bf16_block(f: Fixture) -> EvoformerIteration:
    return bfloat16_params(build(functools.partial(_make_iteration, f), f))


@parity(BF16)
def test_evoformer_iteration_multimer_bf16(on_cpu):
    f = load_fixture(BF16)
    assert f.extra["bfloat16"]
    assert f.scope == "extra_msa_stack"
    msa, pair = _bf16_block(f)(*_iteration_args(f, jnp.bfloat16))
    assert msa.dtype == pair.dtype == jnp.bfloat16
    assert_close(msa.astype(jnp.float32), f.outputs["msa"], atol=0, rtol=0, what="msa")
    assert_close(pair.astype(jnp.float32), f.outputs["pair"], atol=0, rtol=0, what="pair")


def _build_stack(f: Fixture) -> EvoformerIteration:
    c = f.config.model.embeddings_and_evoformer
    return build(
        lambda key: evoformer_stack(
            c.evoformer,
            f.inputs["msa_act"].shape[-1],
            c.pair_channel,
            f.extra["num_block"],
            is_extra_msa=f.scope == "extra_msa_stack",
            key=key,
        ),
        f,
    )


@parity("evoformer_extra_msa_stack")
def test_evoformer_stack(on_cpu):
    name = "evoformer_extra_msa_stack"
    f = load_fixture(name)
    stack = _build_stack(f)
    assert stack.pair_transition.transition1.weights.shape[0] == f.extra["num_block"]
    msa, pair = run_evoformer_stack(stack, *_iteration_args(f))
    assert_close(msa, f.outputs["msa"], **BLOCK_TOL, what=f"{name} msa")
    assert_close(pair, f.outputs["pair"], **BLOCK_TOL, what=f"{name} pair")


EVOFORMER = "alphafold/alphafold_iteration/evoformer"


def _real_stack(model: str, stack: str) -> tuple[EvoformerIteration, str, str | Path]:
    path = join(WEIGHTS, f"params_{model}.safetensors")
    if not exists(path):
        pytest.skip(f"{path} not present")
    c = model_config(model).model.embeddings_and_evoformer
    extra = stack == "extra_msa_stack"
    shaped = eqx.filter_eval_shape(
        evoformer_stack,
        c.evoformer,
        c.extra_msa_channel if extra else c.msa_channel,
        c.pair_channel,
        c.extra_msa_stack_num_block if extra else c.evoformer_num_block,
        is_extra_msa=extra,
        key=jax.random.key(0),
    )
    return shaped, f"{EVOFORMER}/{stack}", path


@pytest.mark.parametrize("model", ["model_1_ptm", "model_1_multimer_v3"])
@pytest.mark.parametrize("stack", ["evoformer_iteration", "extra_msa_stack"])
def test_real_checkpoint_loads_strict(model: str, stack: str):
    import tensorferry as tf

    shaped, scope, path = _real_stack(model, stack)
    loaded = load_params(shaped, path, scope=scope, strict=True, as_numpy=True)
    in_scope = {k for k in tf.index(str(path)) if k.startswith(scope + "/")}
    rendered = {k for k, _ in tree_keys(loaded, key_fn=functools.partial(haiku_key, scope=scope))}
    assert rendered == in_scope
    n_block = model_config(model).model.embeddings_and_evoformer[
        "extra_msa_stack_num_block" if stack == "extra_msa_stack" else "evoformer_num_block"
    ]
    fused = "multimer" in model
    tri = loaded.triangle_multiplication_outgoing
    assert tri.fused == fused
    assert (tri.projection is not None) == fused
    assert tri.gating_linear.weights.shape == (n_block, 128, 128)
    assert loaded.outer_product_mean_first == fused
