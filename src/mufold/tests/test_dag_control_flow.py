"""Tests for ``GradOp`` (``"op": "grad"``) and 1-RPC ``loop`` / ``map`` + ``grad`` workflows."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mufold.ir as ir
from mufold.dag_exec import LoopEvent, MissingFunctionsError, execute_dag
from mufold.models.boltz2.stages import Boltz2Stages
from mufold.models.boltz2.tests.test_stages import _synthetic_job, _synthetic_model
from mufold.stages import StageExecutorCache
from mufold.tests.test_dag_exec import _dag, _fn, _SpyStageCache, _st, _ToyStages


@pytest.fixture(scope="module")
def boltz2_stages() -> Boltz2Stages:
    return Boltz2Stages(_synthetic_model(), _synthetic_job(), precision="fp32", kernel="xla", binding="fold")


def test_one_rpc_steering_loop_with_grad_op_boltz2_parity_and_zero_recompiles(boltz2_stages: Boltz2Stages) -> None:
    """1-RPC steering loop: ``LoopOp`` -> ``GradOp(Boltz2 trunk_step + distogram + loss)`` -> ``adam_step``."""
    fn_cache, spy = ir.FunctionCache(), _SpyStageCache()
    init = boltz2_stages.initial_handles()
    s0, z0, emb = init["s_init"], init["z_init"], init["embedded"]
    params0 = 0.05 * jax.random.normal(jax.random.key(101), z0.shape, dtype=jnp.float32)
    m0, v0 = jnp.zeros_like(params0), jnp.zeros_like(params0)
    w_disto = 0.02 * jax.random.normal(jax.random.key(102), (8, 8, 64), dtype=jnp.float32)

    apply_pert_fn = ir.trace(lambda z, p: z + p, name="apply_pert")(z0, params0)
    loss_fn = ir.trace(
        lambda d, w, p: jnp.mean((d - w) ** 2) + 0.1 * jnp.sum(p * p),
        name="steer_loss",
    )(w_disto, w_disto, params0)

    def adam_step(
        p: jax.Array, m: jax.Array, v: jax.Array, g: jax.Array, step_i: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        b1, b2, lr, eps = jnp.float32(0.9), jnp.float32(0.999), jnp.float32(0.15), jnp.float32(1e-8)
        t = step_i + jnp.int32(1)
        m_n = b1 * m + (jnp.float32(1.0) - b1) * g
        v_n = b2 * v + (jnp.float32(1.0) - b2) * (g * g)
        t_f = t.astype(jnp.float32)
        m_hat = m_n / (jnp.float32(1.0) - b1**t_f)
        v_hat = v_n / (jnp.float32(1.0) - b2**t_f)
        p_n = p - lr * m_hat / (jnp.sqrt(v_hat) + eps)
        return p_n, m_n, v_n, t, t >= jnp.int32(3)

    adam_ir = ir.trace(adam_step, name="adam_step")(params0, m0, v0, params0, jnp.int32(0))

    dag: dict[str, Any] = {
        "ir_version": 1,
        "inputs": {
            "s0": "hs",
            "z0": "hz",
            "emb": "he",
            "p0": "hp",
            "m0": "hm",
            "v0": "hv",
            "i0": "hi",
            "wd": "hwd",
        },
        "ops": [
            {
                "op": "loop",
                "max_iters": 5,
                "carry": {"p": "p0", "m": "m0", "v": "v0", "step_i": "i0"},
                "carry_next": {"p": "p_next", "m": "m_next", "v": "v_next", "step_i": "i_next"},
                "body": {
                    "ops": [
                        {
                            "op": "grad",
                            "body": {
                                "ops": [
                                    _fn(apply_pert_fn, ["z0", "p"], ["z_pert"]),
                                    _st("trunk_step", {"s": "s0", "z": "z_pert", "embedded": "emb"}, {"z": "z1"}),
                                    _st("distogram", {"z": "z1"}, {"distogram_logits": "d1"}),
                                    _fn(loss_fn, ["d1", "wd", "p"], ["loss_inner"]),
                                ],
                                "outputs": ["loss_inner"],
                            },
                            "grad_of": "loss_inner",
                            "grad_out": {"p": "g_p"},
                            "out": ["step_loss"],
                        },
                        _fn(
                            adam_ir, ["p", "m", "v", "g_p", "step_i"], ["p_next", "m_next", "v_next", "i_next", "done"]
                        ),
                    ]
                },
                "stop_if": "done",
                "track_best": {"var": "step_loss", "mode": "min"},
                "history": ["step_loss"],
                "out": {"p": "best_p", "step_loss": "loss_hist"},
            }
        ],
        "outputs": ["best_p", "loss_hist"],
        "fetch": ["best_p", "loss_hist"],
    }

    inputs = {"hs": s0, "hz": z0, "he": emb, "hp": params0, "hm": m0, "hv": v0, "hi": jnp.int32(0), "hwd": w_disto}
    events: list[LoopEvent] = []
    res = execute_dag(
        dag,
        inputs=inputs,
        bindings={"fold": boltz2_stages},
        fn_cache=fn_cache,
        stage_cache=spy,
        on_event=events.append,
    )

    # Manual Python reference loop with jax.value_and_grad.
    f_trunk, f_disto = boltz2_stages.stage_callable("trunk_step"), boltz2_stages.stage_callable("distogram")

    def ref_loss_fn(p_in: jax.Array) -> jax.Array:
        z1 = f_trunk({"s": s0, "z": z0 + p_in, "embedded": emb})["z"]
        d1 = f_disto({"z": z1})["distogram_logits"]
        return jnp.mean((d1 - w_disto) ** 2) + 0.1 * jnp.sum(p_in * p_in)

    ref_p, ref_m, ref_v, ref_i = params0, m0, v0, jnp.int32(0)
    ref_losses: list[jax.Array] = []
    ref_best_loss, ref_best_p = float("inf"), ref_p
    for _ in range(5):
        l_val, g_val = jax.value_and_grad(ref_loss_fn)(ref_p)
        ref_losses.append(l_val)
        ref_p, ref_m, ref_v, ref_i, done = adam_step(ref_p, ref_m, ref_v, g_val, ref_i)
        if float(l_val) < ref_best_loss:
            ref_best_loss, ref_best_p = float(l_val), ref_p
        if bool(done):
            break

    assert [(e.op_index, e.iteration, e.stopped) for e in events] == [(0, 0, False), (0, 1, False), (0, 2, True)]
    assert events[-1].best_score == pytest.approx(ref_best_loss, abs=1e-4)
    np.testing.assert_allclose(res.fetched["loss_hist"], jnp.stack(ref_losses), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(res.fetched["best_p"], ref_best_p, atol=1e-4, rtol=1e-4)
    assert spy.calls.count(("fwd_with_res", "trunk_step")) == 3
    assert spy.calls.count(("bwd_from_res", "trunk_step")) == 3
    assert spy.calls.count(("fwd_with_res", "distogram")) == 3
    assert spy.calls.count(("bwd_from_res", "distogram")) == 3

    # Re-running the full 1-RPC loop with new initial parameters triggers 0 stage recompilations.
    compiles_after_first = spy.compile_count
    res2 = execute_dag(
        dag,
        inputs={**inputs, "hp": -params0},
        bindings={"fold": boltz2_stages},
        fn_cache=fn_cache,
        stage_cache=spy,
    )
    assert spy.compile_count == compiles_after_first
    assert res2.fetched["loss_hist"].shape == (3,)


def test_one_rpc_microbatched_map_with_grad_op_simplex_apgm_parity() -> None:
    """1-RPC ``MapOp(microbatch_size=1)`` running ``GradOp`` per candidate, matching ``vmap(value_and_grad)``."""
    toy = _ToyStages(binding="toy", seed=110)
    fn_cache, spy = ir.FunctionCache(), _SpyStageCache()

    batch_logits = jax.random.normal(jax.random.key(111), (4, 4), dtype=jnp.float32)
    target = jax.random.normal(jax.random.key(112), (4,), dtype=jnp.float32)
    softmax_fn = ir.trace(lambda x: jax.nn.softmax(x, axis=-1), name="simplex_proj")(batch_logits[0])
    loss_fn = ir.trace(lambda h, tgt: jnp.sum((h - tgt) ** 2), name="cand_loss")(target, target)

    dag = _dag(
        {"logits": "hl", "target": "ht"},
        [
            {
                "op": "map",
                "xs": {"cand": "logits"},
                "microbatch_size": 1,
                "body": {
                    "ops": [
                        {
                            "op": "grad",
                            "body": {
                                "ops": [
                                    _fn(softmax_fn, ["cand"], ["probs"]),
                                    _st("encode", {"x": "probs"}, {"h": "h1", "embedded": "emb"}),
                                    _st("step", {"h": "h1", "embedded": "emb"}, {"h": "h2"}),
                                    _fn(loss_fn, ["h2", "target"], ["l_inner"]),
                                ],
                                "outputs": ["l_inner"],
                            },
                            "grad_of": "l_inner",
                            "grad_out": {"cand": "g_cand"},
                            "out": ["cand_loss"],
                        }
                    ],
                    "outputs": ["cand_loss", "g_cand"],
                },
                "out": ["losses", "grads"],
            }
        ],
        outputs=["losses", "grads"],
        fetch=["losses", "grads"],
    )

    res = execute_dag(
        dag,
        inputs={"hl": batch_logits, "ht": target},
        bindings={"toy": toy},
        fn_cache=fn_cache,
        stage_cache=spy,
    )

    f_enc, f_step = toy.stage_callable("encode"), toy.stage_callable("step")

    def single_loss(cand: jax.Array) -> jax.Array:
        e = f_enc({"x": jax.nn.softmax(cand, axis=-1)})
        h2 = f_step({"h": e["h"], "embedded": e["embedded"]})["h"]
        return jnp.sum((h2 - target) ** 2)

    ref_losses, ref_grads = jax.vmap(jax.value_and_grad(single_loss))(batch_logits)
    np.testing.assert_allclose(res.fetched["losses"], ref_losses, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(res.fetched["grads"], ref_grads, atol=1e-5, rtol=1e-5)
    assert spy.calls.count(("fwd_with_res", "encode")) == 4
    assert spy.calls.count(("bwd_from_res", "encode")) == 4
    assert spy.calls.count(("fwd_with_res", "step")) == 4
    assert spy.calls.count(("bwd_from_res", "step")) == 4

    # Second call with a larger batch size (B=6) still triggers 0 stage recompilations.
    compiles_before = spy.compile_count
    batch6 = jax.random.normal(jax.random.key(113), (6, 4), dtype=jnp.float32)
    res6 = execute_dag(
        dag, inputs={"hl": batch6, "ht": target}, bindings={"toy": toy}, fn_cache=fn_cache, stage_cache=spy
    )
    assert spy.compile_count == compiles_before
    ref_l6, ref_g6 = jax.vmap(jax.value_and_grad(single_loss))(batch6)
    np.testing.assert_allclose(res6.fetched["losses"], ref_l6, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(res6.fetched["grads"], ref_g6, atol=1e-5, rtol=1e-5)


def test_top_level_grad_op_opt_step_cotangents_vjp_budget_and_missing_fn() -> None:
    toy = _ToyStages(binding="toy", seed=120)
    fn_cache, spy = ir.FunctionCache(), _SpyStageCache()
    x, ct_val, coords = (jax.random.normal(jax.random.key(k), (4,), dtype=jnp.float32) for k in (121, 122, 123))

    loss_fn = ir.trace(lambda h: jnp.sum(h * h), name="sq_l")(x)
    sgd_fn = ir.trace(lambda p, g: p - 0.1 * g, name="sgd_step")(x, x)
    f_enc, f_step, f_sc = (toy.stage_callable(s) for s in ("encode", "step", "score"))

    # 1. Top-level GradOp (empty out) + sgd_step in 1 RPC.
    dag_sgd = _dag(
        {"x": "hx"},
        [
            {
                "op": "grad",
                "body": {
                    "ops": [
                        _st("encode", {"x": "x"}, {"h": "h1", "embedded": "emb"}),
                        _st("step", {"h": "h1", "embedded": "emb"}, {"h": "h2"}),
                        _fn(loss_fn, ["h2"], ["l"]),
                    ],
                    "outputs": [],
                },
                "grad_of": "l",
                "grad_out": {"x": "g_x"},
                "out": [],
            },
            _fn(sgd_fn, ["x", "g_x"], ["x_new"]),
        ],
        outputs=["x_new", "g_x"],
    )
    res_sgd = execute_dag(dag_sgd, inputs={"hx": x}, bindings={"toy": toy}, fn_cache=fn_cache, stage_cache=spy)
    ref_g = jax.grad(lambda v: jnp.sum(f_step(f_enc({"x": v}))["h"] ** 2))(x)
    np.testing.assert_allclose(res_sgd.outputs["g_x"], ref_g, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(res_sgd.outputs["x_new"], x - 0.1 * ref_g, atol=1e-5, rtol=1e-5)

    # 2. GradOp with cotangents + outer wrt + inner wrt + disconnected wrt -> exact zeros.
    dag_ct = _dag(
        {"x": "hx", "coords": "hc", "ct": "hct"},
        [
            {
                "op": "grad",
                "body": {
                    "ops": [
                        _st("encode", {"x": "x"}, {"h": "h1", "embedded": "emb"}),
                        _st("score", {"h": "h1", "coords": "coords"}, {"val": "v"}),
                    ],
                    "outputs": ["v"],
                },
                "cotangents": {"v": "ct"},
                "grad_out": {"x": "gx", "h1": "gh1", "coords": "gcoords"},
                "out": ["val_out"],
            }
        ],
        outputs=["val_out", "gx", "gh1", "gcoords"],
    )
    res_ct = execute_dag(
        dag_ct, inputs={"hx": x, "hc": coords, "hct": ct_val}, bindings={"toy": toy}, fn_cache=fn_cache, stage_cache=spy
    )
    ref_ct_gx = jax.grad(lambda v: jnp.sum(f_sc({"h": f_enc({"x": v})["h"], "coords": coords})["val"] * ct_val))(x)
    np.testing.assert_allclose(res_ct.outputs["gx"], ref_ct_gx, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(res_ct.outputs["gh1"], jnp.cos(f_enc({"x": x})["h"]) * ct_val, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(res_ct.outputs["gcoords"], jnp.zeros_like(coords))

    # 3. Global max_saved_vjp_stages budget: honored per GradOp and restored across LoopOp iterations!
    loop_grad_dag = _dag(
        {"x": "hx"},
        [
            {
                "op": "loop",
                "max_iters": 3,
                "carry": {"p": "x"},
                "carry_next": {"p": "p_next"},
                "body": {
                    "ops": [
                        {
                            "op": "grad",
                            "body": {
                                "ops": [
                                    _st("encode", {"x": "p"}, {"h": "h1", "embedded": "emb"}),
                                    _st("step", {"h": "h1", "embedded": "emb"}, {"h": "h2"}),
                                    _fn(loss_fn, ["h2"], ["l"]),
                                ]
                            },
                            "grad_of": "l",
                            "grad_out": {"p": "gp"},
                            "out": [],
                        },
                        _fn(sgd_fn, ["p", "gp"], ["p_next"]),
                    ]
                },
                "out": {"p": "p_final"},
            }
        ],
        outputs=["p_final"],
    )
    spy.calls.clear()
    res_b1 = execute_dag(
        loop_grad_dag,
        inputs={"hx": x},
        bindings={"toy": toy},
        fn_cache=fn_cache,
        stage_cache=spy,
        max_saved_vjp_stages=1,
    )
    assert spy.calls.count(("fwd_with_res", "step")) == 3
    assert spy.calls.count(("bwd_from_res", "step")) == 3
    assert spy.calls.count(("remat_vjp", "encode")) == 3
    assert ("fwd_with_res", "encode") not in spy.calls

    spy.calls.clear()
    res_b0 = execute_dag(
        loop_grad_dag,
        inputs={"hx": x},
        bindings={"toy": toy},
        fn_cache=fn_cache,
        stage_cache=spy,
        max_saved_vjp_stages=0,
    )
    assert [k for k, _ in spy.calls if k == "fwd_with_res"] == []
    assert spy.calls.count(("remat_vjp", "step")) == 3
    assert spy.calls.count(("remat_vjp", "encode")) == 3
    np.testing.assert_allclose(res_b1.outputs["p_final"], res_b0.outputs["p_final"], atol=1e-5, rtol=1e-5)

    # 4. Missing FnId inside GradOp.body raises MissingFunctionsError before running any stage.
    spy.calls.clear()
    miss_grad = _dag(
        {"x": "hx"},
        [
            _st("encode", {"x": "x"}, {"h": "h0"}),
            {
                "op": "grad",
                "body": {"ops": [_fn("ghost_grad:aaaaaaaa", ["h0"], ["l"])]},
                "grad_of": "l",
                "grad_out": {"h0": "gh"},
                "out": [],
            },
        ],
        outputs=["gh"],
    )
    with pytest.raises(MissingFunctionsError) as exc_info:
        execute_dag(miss_grad, inputs={"hx": x}, bindings={"toy": toy}, fn_cache=fn_cache, stage_cache=spy)
    assert exc_info.value.missing_functions == ("ghost_grad:aaaaaaaa",)
    assert spy.calls == []


def test_first_order_ad_guard_rejects_active_grad_op_and_allows_inactive() -> None:
    toy = _ToyStages(binding="toy", seed=130)
    fn_cache, stage_cache = ir.FunctionCache(), StageExecutorCache()
    x, y = jax.random.normal(jax.random.key(131), (4,)), jax.random.normal(jax.random.key(132), (4,))
    loss_fn = ir.trace(lambda v: jnp.sum(v * v), name="sq_guard")(x)
    dot_fn = ir.trace(lambda a, b: jnp.sum(a * b), name="dot_guard")(x, y)
    sgd_fn = ir.trace(lambda p, g: p - 0.1 * g, name="sgd_guard")(x, x)
    inner_grad = {
        "op": "grad",
        "body": {"ops": [_fn(loss_fn, ["x"], ["l_in"])], "outputs": ["l_in"]},
        "grad_of": "l_in",
        "grad_out": {"x": "g_x"},
        "out": ["l_val"],
    }

    # 1. Outer DagIR differentiating through GradOp.grad_out -> rejected.
    with pytest.raises(ValueError, match="second-order differentiation through GradOp is not supported"):
        execute_dag(
            _dag({"x": "hx"}, [inner_grad, _fn(loss_fn, ["g_x"], ["outer_l"])], grad_of="outer_l", grad_wrt=["x"]),
            inputs={"hx": x},
            bindings={"toy": toy},
            fn_cache=fn_cache,
            stage_cache=stage_cache,
        )

    # 2. Outer DagIR differentiating through GradOp.out -> rejected (never silently dropped).
    with pytest.raises(ValueError, match="second-order differentiation through GradOp is not supported"):
        execute_dag(
            _dag({"x": "hx"}, [inner_grad], grad_of="l_val", grad_wrt=["x"]),
            inputs={"hx": x},
            bindings={"toy": toy},
            fn_cache=fn_cache,
            stage_cache=stage_cache,
        )

    # 3. Outer GradOp differentiating through nested GradOp -> rejected.
    nested_grad = _dag(
        {"x": "hx"},
        [
            {
                "op": "grad",
                "body": {"ops": [inner_grad, _fn(loss_fn, ["g_x"], ["outer_l"])]},
                "grad_of": "outer_l",
                "grad_out": {"x": "g2_x"},
                "out": [],
            }
        ],
        outputs=["g2_x"],
    )
    with pytest.raises(ValueError, match="second-order differentiation through GradOp is not supported"):
        execute_dag(nested_grad, inputs={"hx": x}, bindings={"toy": toy}, fn_cache=fn_cache, stage_cache=stage_cache)

    # 4. Outer DagIR differentiating through LoopOp containing GradOp on active path -> rejected.
    loop_grad_outer_ad = _dag(
        {"x": "hx"},
        [
            {
                "op": "loop",
                "max_iters": 2,
                "carry": {"p": "x"},
                "carry_next": {"p": "p_next"},
                "body": {
                    "ops": [
                        {
                            "op": "grad",
                            "body": {"ops": [_fn(loss_fn, ["p"], ["l_in"])]},
                            "grad_of": "l_in",
                            "grad_out": {"p": "gp"},
                            "out": [],
                        },
                        _fn(sgd_fn, ["p", "gp"], ["p_next"]),
                    ]
                },
                "out": {"p": "p_out"},
            },
            _fn(loss_fn, ["p_out"], ["outer_l"]),
        ],
        grad_of="outer_l",
        grad_wrt=["x"],
    )
    with pytest.raises(ValueError, match="second-order differentiation through GradOp is not supported"):
        execute_dag(
            loop_grad_outer_ad, inputs={"hx": x}, bindings={"toy": toy}, fn_cache=fn_cache, stage_cache=stage_cache
        )

    # 5. Inactive GradOp in an outer AD DagIR succeeds cleanly (grad w.r.t. y while GradOp only reads x).
    inactive_dag = _dag(
        {"x": "hx", "y": "hy"},
        [inner_grad, _fn(dot_fn, ["g_x", "y"], ["outer_l"])],
        outputs=["g_x", "outer_l"],
        grad_of="outer_l",
        grad_wrt=["y"],
    )
    res_inact = execute_dag(
        inactive_dag, inputs={"hx": x, "hy": y}, bindings={"toy": toy}, fn_cache=fn_cache, stage_cache=stage_cache
    )
    np.testing.assert_allclose(res_inact.outputs["g_x"], 2.0 * x, atol=1e-5)
    np.testing.assert_allclose(res_inact.grads["y"], 2.0 * x, atol=1e-5)
