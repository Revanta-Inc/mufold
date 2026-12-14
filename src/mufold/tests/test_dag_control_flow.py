"""Tests for ``GradOp`` (``"op": "grad"``) and 1-RPC ``loop`` / ``map`` + ``grad`` workflows."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mufold.ir as ir
from mufold.dag_exec import LoopEvent, MissingFunctionsError
from mufold.models.boltz2.stages import Boltz2Stages
from mufold.models.boltz2.tests.test_stages import _synthetic_job, _synthetic_model
from mufold.tests.test_dag_exec import _dag, _fn, _grad, _loop, _make_runner, _map, _st, _ToyStages


@pytest.fixture(scope="module")
def boltz2_stages() -> Boltz2Stages:
    return Boltz2Stages(_synthetic_model(), _synthetic_job(), precision="fp32", kernel="xla", binding="fold")


def test_one_rpc_steering_loop_with_grad_op_boltz2_parity_and_zero_recompiles(boltz2_stages: Boltz2Stages) -> None:
    run, _, spy = _make_runner({"fold": boltz2_stages})
    init = boltz2_stages.initial_handles()
    s0, z0, emb = init["s_init"], init["z_init"], init["embedded"]
    params0 = 0.05 * jax.random.normal(jax.random.key(101), z0.shape, dtype=jnp.float32)
    m0, v0 = jnp.zeros_like(params0), jnp.zeros_like(params0)
    w_disto = 0.02 * jax.random.normal(jax.random.key(102), (8, 8, 64), dtype=jnp.float32)

    apply_pert_fn = ir.trace(lambda z, p: z + p, name="apply_pert")(z0, params0)
    loss_fn = ir.trace(lambda d, w, p: jnp.mean((d - w) ** 2) + 0.1 * jnp.sum(p * p), name="steer_loss")(
        w_disto, w_disto, params0
    )

    def adam_step(
        p: jax.Array, m: jax.Array, v: jax.Array, g: jax.Array, step_i: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        b1, b2, lr, eps = jnp.float32(0.9), jnp.float32(0.999), jnp.float32(0.15), jnp.float32(1e-8)
        t = step_i + jnp.int32(1)
        m_n, v_n = b1 * m + (jnp.float32(1.0) - b1) * g, b2 * v + (jnp.float32(1.0) - b2) * (g * g)
        t_f = t.astype(jnp.float32)
        p_n = p - lr * (m_n / (jnp.float32(1.0) - b1**t_f)) / (jnp.sqrt(v_n / (jnp.float32(1.0) - b2**t_f)) + eps)
        return p_n, m_n, v_n, t, t >= jnp.int32(3)

    adam_ir = ir.trace(adam_step, name="adam_step")(params0, m0, v0, params0, jnp.int32(0))
    dag = _dag(
        {"s0": "hs", "z0": "hz", "emb": "he", "p0": "hp", "m0": "hm", "v0": "hv", "i0": "hi", "wd": "hwd"},
        [
            _loop(
                5,
                {"p": "p0", "m": "m0", "v": "v0", "step_i": "i0"},
                {"p": "p_next", "m": "m_next", "v": "v_next", "step_i": "i_next"},
                [
                    _grad(
                        [
                            _fn(apply_pert_fn, ["z0", "p"], ["z_pert"]),
                            _st("trunk_step", {"s": "s0", "z": "z_pert", "embedded": "emb"}, {"z": "z1"}),
                            _st("distogram", {"z": "z1"}, {"distogram_logits": "d1"}),
                            _fn(loss_fn, ["d1", "wd", "p"], ["loss_inner"]),
                        ],
                        {"p": "g_p"},
                        body_out=["loss_inner"],
                        out=["step_loss"],
                        grad_of="loss_inner",
                    ),
                    _fn(adam_ir, ["p", "m", "v", "g_p", "step_i"], ["p_next", "m_next", "v_next", "i_next", "done"]),
                ],
                {"p": "best_p", "step_loss": "loss_hist"},
                stop_if="done",
                track_best={"var": "step_loss", "mode": "min"},
                history=["step_loss"],
            )
        ],
        outputs=["best_p", "loss_hist"],
        fetch=["best_p", "loss_hist"],
    )

    inputs = {"hs": s0, "hz": z0, "he": emb, "hp": params0, "hm": m0, "hv": v0, "hi": jnp.int32(0), "hwd": w_disto}
    events: list[LoopEvent] = []
    res = run(dag, inputs, on_event=events.append)

    f_trunk, f_disto = boltz2_stages.stage_callable("trunk_step"), boltz2_stages.stage_callable("distogram")

    def ref_loss_fn(p_in: jax.Array) -> jax.Array:
        d1 = f_disto({"z": f_trunk({"s": s0, "z": z0 + p_in, "embedded": emb})["z"]})["distogram_logits"]
        return jnp.mean((d1 - w_disto) ** 2) + 0.1 * jnp.sum(p_in * p_in)

    ref_p, ref_m, ref_v, ref_i = params0, m0, v0, jnp.int32(0)
    ref_losses, ref_best_loss, ref_best_p = [], float("inf"), ref_p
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
    for pair in (
        ("fwd_with_res", "trunk_step"),
        ("bwd_from_res", "trunk_step"),
        ("fwd_with_res", "distogram"),
        ("bwd_from_res", "distogram"),
    ):
        assert spy.calls.count(pair) == 3

    compiles_after = spy.compile_count
    res2 = run(dag, {**inputs, "hp": -params0})
    assert spy.compile_count == compiles_after
    assert res2.fetched["loss_hist"].shape == (3,)


def test_one_rpc_microbatched_map_with_grad_op_parity() -> None:
    toy = _ToyStages(binding="toy", seed=110)
    run, _, spy = _make_runner({"toy": toy})
    batch4 = jax.random.normal(jax.random.key(111), (4, 4), dtype=jnp.float32)
    target = jax.random.normal(jax.random.key(112), (4,), dtype=jnp.float32)
    softmax_fn = ir.trace(lambda x: jax.nn.softmax(x, axis=-1), name="simplex_proj")(batch4[0])
    loss_fn = ir.trace(lambda h, tgt: jnp.sum((h - tgt) ** 2), name="cand_loss")(target, target)

    dag = _dag(
        {"logits": "hl", "target": "ht"},
        [
            _map(
                {"cand": "logits"},
                [
                    _grad(
                        [
                            _fn(softmax_fn, ["cand"], ["probs"]),
                            _st("encode", {"x": "probs"}, {"h": "h1", "embedded": "emb"}),
                            _st("step", {"h": "h1", "embedded": "emb"}, {"h": "h2"}),
                            _fn(loss_fn, ["h2", "target"], ["l_inner"]),
                        ],
                        {"cand": "g_cand"},
                        body_out=["l_inner"],
                        out=["cand_loss"],
                        grad_of="l_inner",
                    )
                ],
                ["cand_loss", "g_cand"],
                ["losses", "grads"],
                microbatch_size=1,
            )
        ],
        outputs=["losses", "grads"],
        fetch=["losses", "grads"],
    )

    f_enc, f_step = toy.stage_callable("encode"), toy.stage_callable("step")

    def single_loss(cand: jax.Array) -> jax.Array:
        return jnp.sum((f_step(f_enc({"x": jax.nn.softmax(cand, axis=-1)}))["h"] - target) ** 2)

    res = run(dag, {"hl": batch4, "ht": target})
    ref_l, ref_g = jax.vmap(jax.value_and_grad(single_loss))(batch4)
    np.testing.assert_allclose(res.fetched["losses"], ref_l, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(res.fetched["grads"], ref_g, atol=1e-5, rtol=1e-5)
    for pair in (
        ("fwd_with_res", "encode"),
        ("bwd_from_res", "encode"),
        ("fwd_with_res", "step"),
        ("bwd_from_res", "step"),
    ):
        assert spy.calls.count(pair) == 4

    compiles_before = spy.compile_count
    batch6 = jax.random.normal(jax.random.key(113), (6, 4), dtype=jnp.float32)
    res6 = run(dag, {"hl": batch6, "ht": target})
    ref_l6, ref_g6 = jax.vmap(jax.value_and_grad(single_loss))(batch6)
    assert spy.compile_count == compiles_before
    np.testing.assert_allclose(res6.fetched["losses"], ref_l6, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(res6.fetched["grads"], ref_g6, atol=1e-5, rtol=1e-5)


def test_top_level_grad_op_cotangents_vjp_budget_and_missing_fn() -> None:
    toy = _ToyStages(binding="toy", seed=120)
    run, _, spy = _make_runner({"toy": toy})
    x, ct_val, coords = (jax.random.normal(jax.random.key(k), (4,), dtype=jnp.float32) for k in (121, 122, 123))
    loss_fn = ir.trace(lambda h: jnp.sum(h * h), name="sq_l")(x)
    sgd_fn = ir.trace(lambda p, g: p - 0.1 * g, name="sgd_step")(x, x)
    f_enc, f_step, f_sc = (toy.stage_callable(s) for s in ("encode", "step", "score"))

    enc_step_ops = [
        _st("encode", {"x": "x"}, {"h": "h1", "embedded": "emb"}),
        _st("step", {"h": "h1", "embedded": "emb"}, {"h": "h2"}),
        _fn(loss_fn, ["h2"], ["l"]),
    ]
    res_sgd = run(
        _dag(
            {"x": "hx"},
            [_grad(enc_step_ops, {"x": "g_x"}, grad_of="l"), _fn(sgd_fn, ["x", "g_x"], ["x_new"])],
            outputs=["x_new", "g_x"],
        ),
        {"hx": x},
    )
    ref_g = jax.grad(lambda v: jnp.sum(f_step(f_enc({"x": v}))["h"] ** 2))(x)
    np.testing.assert_allclose(res_sgd.outputs["g_x"], ref_g, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(res_sgd.outputs["x_new"], x - 0.1 * ref_g, atol=1e-5, rtol=1e-5)

    res_ct = run(
        _dag(
            {"x": "hx", "coords": "hc", "ct": "hct"},
            [
                _grad(
                    [
                        _st("encode", {"x": "x"}, {"h": "h1", "embedded": "emb"}),
                        _st("score", {"h": "h1", "coords": "coords"}, {"val": "v"}),
                    ],
                    {"x": "gx", "h1": "gh1", "coords": "gcoords"},
                    body_out=["v"],
                    out=["val_out"],
                    cotangents={"v": "ct"},
                )
            ],
            outputs=["val_out", "gx", "gh1", "gcoords"],
        ),
        {"hx": x, "hc": coords, "hct": ct_val},
    )
    ref_ct_gx = jax.grad(lambda v: jnp.sum(f_sc({"h": f_enc({"x": v})["h"], "coords": coords})["val"] * ct_val))(x)
    np.testing.assert_allclose(res_ct.outputs["gx"], ref_ct_gx, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(res_ct.outputs["gh1"], jnp.cos(f_enc({"x": x})["h"]) * ct_val, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(res_ct.outputs["gcoords"], jnp.zeros_like(coords))

    # Global max_saved_vjp_stages budget is honored per GradOp and restored across LoopOp iterations.
    loop_grad_dag = _dag(
        {"x": "hx"},
        [
            _loop(
                3,
                {"p": "x"},
                {"p": "p_next"},
                [
                    _grad(
                        [
                            _st("encode", {"x": "p"}, {"h": "h1", "embedded": "emb"}),
                            _st("step", {"h": "h1", "embedded": "emb"}, {"h": "h2"}),
                            _fn(loss_fn, ["h2"], ["l"]),
                        ],
                        {"p": "gp"},
                        grad_of="l",
                    ),
                    _fn(sgd_fn, ["p", "gp"], ["p_next"]),
                ],
                {"p": "p_final"},
            )
        ],
        outputs=["p_final"],
    )
    spy.calls.clear()
    res_b1 = run(loop_grad_dag, {"hx": x}, max_saved_vjp_stages=1)
    assert (
        spy.calls.count(("fwd_with_res", "step")),
        spy.calls.count(("bwd_from_res", "step")),
        spy.calls.count(("remat_vjp", "encode")),
    ) == (3, 3, 3)
    assert ("fwd_with_res", "encode") not in spy.calls

    spy.calls.clear()
    res_b0 = run(loop_grad_dag, {"hx": x}, max_saved_vjp_stages=0)
    assert [k for k, _ in spy.calls if k == "fwd_with_res"] == []
    assert (spy.calls.count(("remat_vjp", "step")), spy.calls.count(("remat_vjp", "encode"))) == (3, 3)
    np.testing.assert_allclose(res_b1.outputs["p_final"], res_b0.outputs["p_final"], atol=1e-5, rtol=1e-5)

    spy.calls.clear()
    miss_grad = _dag(
        {"x": "hx"},
        [
            _st("encode", {"x": "x"}, {"h": "h0"}),
            _grad([_fn("ghost_grad:aaaaaaaa", ["h0"], ["l"])], {"h0": "gh"}, grad_of="l"),
        ],
        outputs=["gh"],
    )
    with pytest.raises(MissingFunctionsError) as exc_info:
        run(miss_grad, {"hx": x})
    assert exc_info.value.missing_functions == ("ghost_grad:aaaaaaaa",)
    assert spy.calls == []


def test_first_order_ad_guard_rejects_active_grad_op_and_allows_inactive() -> None:
    toy = _ToyStages(binding="toy", seed=130)
    run, _, _ = _make_runner({"toy": toy})
    x, y = jax.random.normal(jax.random.key(131), (4,)), jax.random.normal(jax.random.key(132), (4,))
    loss_fn = ir.trace(lambda v: jnp.sum(v * v), name="sq_guard")(x)
    dot_fn = ir.trace(lambda a, b: jnp.sum(a * b), name="dot_guard")(x, y)
    sgd_fn = ir.trace(lambda p, g: p - 0.1 * g, name="sgd_guard")(x, x)
    inner_grad = _grad([_fn(loss_fn, ["x"], ["l_in"])], {"x": "g_x"}, body_out=["l_in"], out=["l_val"], grad_of="l_in")

    bad_dags = (
        _dag({"x": "hx"}, [inner_grad, _fn(loss_fn, ["g_x"], ["outer_l"])], grad_of="outer_l", grad_wrt=["x"]),
        _dag({"x": "hx"}, [inner_grad], grad_of="l_val", grad_wrt=["x"]),
        _dag(
            {"x": "hx"},
            [_grad([inner_grad, _fn(loss_fn, ["g_x"], ["outer_l"])], {"x": "g2_x"}, grad_of="outer_l")],
            outputs=["g2_x"],
        ),
        _dag(
            {"x": "hx"},
            [
                _loop(
                    2,
                    {"p": "x"},
                    {"p": "p_next"},
                    [
                        _grad([_fn(loss_fn, ["p"], ["l_in"])], {"p": "gp"}, grad_of="l_in"),
                        _fn(sgd_fn, ["p", "gp"], ["p_next"]),
                    ],
                    {"p": "p_out"},
                ),
                _fn(loss_fn, ["p_out"], ["outer_l"]),
            ],
            grad_of="outer_l",
            grad_wrt=["x"],
        ),
    )
    for bad in bad_dags:
        with pytest.raises(ValueError, match="second-order differentiation through GradOp is not supported"):
            run(bad, {"hx": x})

    res_inact = run(
        _dag(
            {"x": "hx", "y": "hy"},
            [inner_grad, _fn(dot_fn, ["g_x", "y"], ["outer_l"])],
            outputs=["g_x", "outer_l"],
            grad_of="outer_l",
            grad_wrt=["y"],
        ),
        {"hx": x, "hy": y},
    )
    np.testing.assert_allclose(res_inact.outputs["g_x"], 2.0 * x, atol=1e-5)
    np.testing.assert_allclose(res_inact.grads["y"], 2.0 * x, atol=1e-5)
