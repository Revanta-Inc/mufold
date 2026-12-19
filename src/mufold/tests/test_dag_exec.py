"""Tests for ``mufold.dag_exec``: multi-pass ``2F + 1B`` AD, cross-binding, ``loop``, ``map``, and caching."""

import json
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax

import mufold.ir as ir
from mufold.dag_exec import DagResult, LoopEvent, MissingFunctionsError, execute_dag
from mufold.models.boltz2.stages import Boltz2Stages
from mufold.models.boltz2.tests.test_stages import _synthetic_job, _synthetic_model
from mufold.nn.precision import Precision
from mufold.progress import AbortController, Aborted, track_progress
from mufold.stages import ModelStages, OpaqueHandle, PortSpec, StageExecutorCache, StageSpec, unwrap_opaque


def _fn(fn: Any, args: Sequence[str], out: Sequence[str], const_values: dict[str, Any] | None = None) -> dict[str, Any]:
    op: dict[str, Any] = {
        "op": "call_fn",
        "fn": fn.document() if isinstance(fn, ir.FunctionIR) else fn,
        "args": list(args),
        "out": list(out),
    }
    if const_values is not None:
        op["const_values"] = const_values
    return op


def _st(stage: str, args: dict[str, str], out: dict[str, str], *, binding: str | None = None) -> dict[str, Any]:
    op: dict[str, Any] = {"op": "call_stage", "stage": stage, "args": args, "out": out}
    if binding is not None:
        op["binding"] = binding
    return op


def _dag(inputs: dict[str, str], ops: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
    return {"ir_version": 1, "inputs": inputs, "ops": ops, **kw}


def _loop(
    max_iters: int,
    carry: dict[str, str],
    carry_next: dict[str, str],
    ops: list[dict[str, Any]],
    out: dict[str, str],
    **kw: Any,
) -> dict[str, Any]:
    return {
        "op": "loop",
        "max_iters": max_iters,
        "carry": carry,
        "carry_next": carry_next,
        "body": {"ops": ops},
        "out": out,
        **kw,
    }


def _map(
    xs: dict[str, str], ops: list[dict[str, Any]], body_out: Sequence[str], out: Sequence[str], **kw: Any
) -> dict[str, Any]:
    return {"op": "map", "xs": xs, "body": {"ops": ops, "outputs": list(body_out)}, "out": list(out), **kw}


def _grad(
    ops: list[dict[str, Any]],
    grad_out: dict[str, str],
    *,
    body_out: Sequence[str] = (),
    out: Sequence[str] = (),
    **kw: Any,
) -> dict[str, Any]:
    body: dict[str, Any] = {"ops": ops}
    if body_out:
        body["outputs"] = list(body_out)
    return {"op": "grad", "body": body, "grad_out": grad_out, "out": list(out), **kw}


class _ToyStages:
    model_id: str = "toy_dag"
    precision: Precision = "fp32"

    def __init__(self, *, dim: int = 4, binding: str = "toy", seed: int = 0) -> None:
        self.binding = binding
        self.bucket_key: Hashable = (dim, seed)
        self.w1 = 0.3 * jax.random.normal(jax.random.key(seed), (dim, dim))
        self.w2 = 0.3 * jax.random.normal(jax.random.key(seed + 1), (dim, dim))
        self.bias = 0.1 * jax.random.normal(jax.random.key(seed + 2), (dim,))

    def stages(self) -> dict[str, StageSpec]:
        d = int(self.w1.shape[0])

        def f(name: str, diff: bool = True) -> PortSpec:
            return PortSpec(name, shape=(d,), dtype="f32", differentiable=diff)

        def emb(opt: bool = False) -> PortSpec:
            return PortSpec("embedded", opaque=True, opaque_kind="embedded", differentiable=True, optional=opt)

        return {
            "encode": StageSpec("encode", args=(f("x"),), out=(f("h"), emb())),
            "step": StageSpec("step", args=(f("h"), emb(True)), out=(f("h"), f("aux"))),
            "batch_step": StageSpec(
                "batch_step",
                args=(PortSpec("h", dtype="f32", differentiable=True),),
                out=(PortSpec("h", dtype="f32", differentiable=True),),
            ),
            "score": StageSpec("score", args=(f("h"), f("coords", False)), out=(f("val"), f("unused"))),
            "non_diff": StageSpec("non_diff", args=(f("h", False),), out=(f("y", False),), supports_vjp=False),
        }

    def stage_callable(
        self, name: str, *, params: Mapping[str, Any] | None = None
    ) -> Callable[[dict[str, Any]], dict[str, Any]]:
        w1, w2, bias, binding = self.w1, self.w2, self.bias, self.binding

        def run(args: dict[str, Any]) -> dict[str, Any]:
            if name == "encode":
                x = args["x"]
                return {
                    "h": jnp.tanh(x @ w1 + bias),
                    "embedded": OpaqueHandle("embedded", binding, {"shift": 0.5 * x, "tag": 3}),
                }
            if name == "step":
                shift = (
                    unwrap_opaque(args["embedded"], kind="embedded", binding=binding)["shift"]
                    if "embedded" in args
                    else 0.0
                )
                out = jnp.tanh((args["h"] + shift) @ w2) + 0.5 * (args["h"] + shift)
                return {"h": out, "aux": 2.0 * out}
            if name == "batch_step":
                return {"h": jnp.tanh(args["h"] @ w2) + 0.5 * args["h"]}
            if name == "score":
                return {
                    "val": jnp.sin(args["h"]) + 0.25 * jax.lax.stop_gradient(args["coords"]),
                    "unused": args["h"] * 0.0,
                }
            if name == "non_diff":
                return {"y": args["h"] + 1.0}
            raise KeyError(name)

        return run

    def initial_handles(self) -> dict[str, Any]:
        return {}

    def metadata(self) -> dict[str, Any]:
        return {"dim": int(self.w1.shape[0])}


class _SpyStageCache(StageExecutorCache):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, str]] = []

    def run_fwd_fast(self, stages, name, args, *, params=None, out_ports=None):
        self.calls.append(("fwd_fast", name))
        return super().run_fwd_fast(stages, name, args, params=params, out_ports=out_ports)

    def run_fwd_with_res(self, stages, name, args, *, params=None, wrt=None, out_ports=None):
        self.calls.append(("fwd_with_res", name))
        return super().run_fwd_with_res(stages, name, args, params=params, wrt=wrt, out_ports=out_ports)

    def run_bwd_from_res(self, vjp_handle, out_cotangents):
        self.calls.append(("bwd_from_res", vjp_handle.stage_name))
        return super().run_bwd_from_res(vjp_handle, out_cotangents)

    def run_remat_vjp(self, stages, name, args, out_cotangents, *, params=None, wrt=None):
        self.calls.append(("remat_vjp", name))
        return super().run_remat_vjp(stages, name, args, out_cotangents, params=params, wrt=wrt)


def _make_runner(
    bindings: Mapping[str, ModelStages],
) -> tuple[Callable[..., DagResult], ir.FunctionCache, _SpyStageCache]:
    fc, spy = ir.FunctionCache(), _SpyStageCache()

    def run(dag: Any, inputs: Mapping[str, Any], **kw: Any) -> DagResult:
        return execute_dag(
            dag,
            inputs=inputs,
            bindings=kw.pop("bindings", bindings),
            fn_cache=kw.pop("fn_cache", fc),
            stage_cache=kw.pop("stage_cache", spy),
            **kw,
        )

    return run, fc, spy


@pytest.fixture(scope="module")
def boltz2_fold() -> Boltz2Stages:
    return Boltz2Stages(_synthetic_model(), _synthetic_job(), precision="fp32", kernel="xla", binding="fold")


def test_boltz2_multipass_dag_2f1b_ad_parity_zero_stage_recompiles_and_remat(boltz2_fold: Boltz2Stages) -> None:
    run, _, spy = _make_runner({"fold": boltz2_fold})
    probs = jax.nn.softmax(jax.random.normal(jax.random.key(1), (8, 20)), axis=-1)
    delta_z = 0.05 * jax.random.normal(jax.random.key(2), (8, 8, 8))
    coords = 3.0 * jax.random.normal(jax.random.key(3), (1, 32, 3))
    w_disto = jax.random.normal(jax.random.key(4), (8, 8, 64))
    w_plddt = jax.random.normal(jax.random.key(5), (1, 8))

    pre_fn = ir.trace(lambda p: jax.nn.softmax(p, axis=-1), name="norm_p")(probs)
    edit_a = ir.trace(lambda z, dz: z + dz, name="edit_z_a")(delta_z, delta_z)
    edit_b = ir.trace(lambda z, dz: z + 2.0 * jnp.tanh(dz), name="edit_z_b")(delta_z, delta_z)
    loss_fn = ir.trace(lambda d, pl, wd, wp: jnp.sum(d * wd) + jnp.sum(pl * wp), name="loss_fn")(
        w_disto, w_plddt, w_disto, w_plddt
    )

    def make_dag(edit_ir: ir.FunctionIR) -> dict[str, Any]:
        return _dag(
            {"raw_p": "h_p", "dz": "h_dz", "coords": "h_coords", "wd": "h_wd", "wp": "h_wp"},
            [
                _fn(pre_fn, ["raw_p"], ["probs"]),
                _st("embed_sequence", {"res_probs": "probs"}, {"embedded": "emb"}),
                _st("trunk_step", {"embedded": "emb"}, {"s": "s1", "z": "z1"}),
                _fn(edit_ir, ["z1", "dz"], ["z1_ed"]),
                _st("trunk_step", {"s": "s1", "z": "z1_ed", "embedded": "emb"}, {"s": "s2", "z": "z2"}),
                _st("distogram", {"z": "z2"}, {"distogram_logits": "d2"}),
                _st(
                    "confidence",
                    {"s": "s2", "z": "z2", "embedded": "emb", "coords": "coords", "distogram_logits": "d2"},
                    {"plddt_token": "plddt"},
                ),
                _fn(loss_fn, ["d2", "plddt", "wd", "wp"], ["loss"]),
                _st("distogram", {"z": "z1"}, {"distogram_logits": "d1_aux"}),  # inactive -> fwd_fast
            ],
            outputs=["loss", "d1_aux"],
            fetch=["loss"],
            grad_of="loss",
            grad_wrt=["raw_p", "dz", "coords"],
            release=["h_old"],
        )

    inputs = {"h_p": probs, "h_dz": delta_z, "h_coords": coords, "h_wd": w_disto, "h_wp": w_plddt}
    res_a = run(make_dag(edit_a), inputs)

    f_emb, f_trunk, f_disto, f_conf = (
        boltz2_fold.stage_callable(s) for s in ("embed_sequence", "trunk_step", "distogram", "confidence")
    )

    def ref_loss(raw_p: jax.Array, dz: jax.Array) -> jax.Array:
        emb = f_emb({"res_probs": jax.nn.softmax(raw_p, axis=-1)})["embedded"]
        t1 = f_trunk({"embedded": emb})
        t2 = f_trunk({"s": t1["s"], "z": t1["z"] + dz, "embedded": emb})
        d2 = f_disto({"z": t2["z"]})["distogram_logits"]
        pl = f_conf({"s": t2["s"], "z": t2["z"], "embedded": emb, "coords": coords, "distogram_logits": d2})[
            "plddt_token"
        ]
        return jnp.sum(d2 * w_disto) + jnp.sum(pl * w_plddt)

    ref_val, (ref_gp, ref_gdz) = jax.value_and_grad(ref_loss, argnums=(0, 1))(probs, delta_z)
    np.testing.assert_allclose(res_a.fetched["loss"], ref_val, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(res_a.grads["raw_p"], ref_gp, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(res_a.grads["dz"], ref_gdz, atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(res_a.grads["coords"], jnp.zeros_like(coords))
    assert isinstance(res_a.fetched["loss"], np.ndarray)
    assert res_a.released == ("h_old",)
    assert spy.calls.count(("fwd_with_res", "trunk_step")) == 2
    assert spy.calls.count(("bwd_from_res", "trunk_step")) == 2
    assert ("fwd_fast", "distogram") in spy.calls
    assert ("remat_vjp", "trunk_step") not in spy.calls

    compiles_before = spy.compile_count
    res_b = run(make_dag(edit_b), inputs)
    assert spy.compile_count == compiles_before
    assert not np.allclose(res_b.grads["dz"], res_a.grads["dz"])

    spy.calls.clear()
    res_remat = run(make_dag(edit_a), inputs, max_saved_vjp_stages=1)
    assert [n for k, n in spy.calls if k == "fwd_with_res"] == ["confidence"]
    assert [n for k, n in spy.calls if k == "bwd_from_res"] == ["confidence"]
    assert [n for k, n in spy.calls if k == "remat_vjp"] == ["distogram", "trunk_step", "trunk_step", "embed_sequence"]
    np.testing.assert_allclose(res_remat.grads["raw_p"], ref_gp, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(res_remat.grads["dz"], ref_gdz, atol=1e-4, rtol=1e-4)


def test_cross_binding_ad_cotangents_opaque_isolation_and_release_order() -> None:
    fold, conf = _ToyStages(binding="fold", seed=10), _ToyStages(binding="conf", seed=20)
    run, _, _ = _make_runner({"fold": fold, "conf": conf})
    x, coords, ct_val, ct_aux = (jax.random.normal(jax.random.key(k), (4,)) for k in (11, 12, 13, 14))
    scale_fn = ir.trace(lambda h: 1.5 * h + 0.1, name="bridge")(x)
    loss_fn = ir.trace(lambda v: jnp.sum(v * v), name="sq_loss")(x)

    dag = _dag(
        {"x": "hx", "coords": "hc"},
        [
            _st("encode", {"x": "x"}, {"h": "h1", "embedded": "emb"}, binding="fold"),
            _st("step", {"h": "h1", "embedded": "emb"}, {"h": "h2"}, binding="fold"),
            _fn(scale_fn, ["h2"], ["h_bridge"]),
            _st("score", {"h": "h_bridge", "coords": "coords"}, {"val": "sc"}, binding="conf"),
            _fn(loss_fn, ["sc"], ["loss"]),
        ],
        outputs=["loss", "emb"],
        grad_of="loss",
        grad_wrt=["x", "coords"],
    )
    res = run(dag, {"hx": x, "hc": coords})
    f_enc, f_step, f_sc = fold.stage_callable("encode"), fold.stage_callable("step"), conf.stage_callable("score")

    def ref(xin: jax.Array) -> jax.Array:
        v = f_sc({"h": 1.5 * f_step(f_enc({"x": xin}))["h"] + 0.1, "coords": coords})["val"]
        return jnp.sum(v * v)

    np.testing.assert_allclose(res.grads["x"], jax.grad(ref)(x), atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(res.grads["coords"], jnp.zeros_like(coords))

    # General cotangents + intermediate/disconnected grad_wrt + pre-op vs post-op release ordering.
    events: list[tuple[str, Any]] = []

    class _OrderSpy(_SpyStageCache):
        def run_fwd_with_res(self, stages, name, args, *, params=None, wrt=None, out_ports=None):
            events.append(("stage", name))
            return super().run_fwd_with_res(stages, name, args, params=params, wrt=wrt, out_ports=out_ports)

    ct_dag = _dag(
        {"x": "hx", "coords": "hc", "ct_val": "hcv", "ct_aux": "hca"},
        [
            _st("encode", {"x": "x"}, {"h": "h1", "embedded": "emb"}),
            _st("step", {"h": "h1", "embedded": "emb"}, {"h": "h2", "aux": "aux"}),
            _st("score", {"h": "h2", "coords": "coords"}, {"val": "val"}),
        ],
        outputs=["val", "aux"],
        cotangents={"val": "ct_val", "aux": "ct_aux"},
        grad_wrt=["x", "h2", "coords"],
        release=["h_dead", "hx"],
    )
    res_ct = run(
        ct_dag,
        {"hx": x, "hc": coords, "hcv": ct_val, "hca": ct_aux, "h_dead": x},
        bindings={"fold": fold},
        stage_cache=_OrderSpy(),
        on_release=lambda ids: events.append(("release", tuple(ids))),
    )
    f_sc_fold = fold.stage_callable("score")

    def ref_ct(xin: jax.Array) -> jax.Array:
        st = f_step(f_enc({"x": xin}))
        return jnp.sum(f_sc_fold({"h": st["h"], "coords": coords})["val"] * ct_val) + jnp.sum(st["aux"] * ct_aux)

    np.testing.assert_allclose(res_ct.grads["x"], jax.grad(ref_ct)(x), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(res_ct.grads["h2"], jnp.cos(f_step(f_enc({"x": x}))["h"]) * ct_val, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(res_ct.grads["coords"], jnp.zeros_like(coords))
    assert events[0] == ("release", ("h_dead",))
    assert events[-1] == ("release", ("hx",))
    assert any(k == "stage" for k, _ in events[1:-1])

    for bad_dag, binds, pat in (
        (
            _dag(
                {"x": "hx"},
                [
                    _st("encode", {"x": "x"}, {"h": "h1", "embedded": "emb"}, binding="fold"),
                    _st("step", {"h": "h1", "embedded": "emb"}, {"h": "h2"}, binding="conf"),
                ],
                outputs=["h2"],
            ),
            {"fold": fold, "conf": conf},
            "cross-binding",
        ),
        (
            _dag({"x": "hx"}, [_st("encode", {"x": "x"}, {"h": "h1"})], outputs=["h1"]),
            {"fold": fold, "conf": conf},
            "single binding",
        ),
        (
            _dag({"x": "hx"}, [_st("encode", {"x": "x"}, {"embedded": "emb"})], fetch=["emb"]),
            {"fold": fold},
            "OpaqueHandle",
        ),
    ):
        with pytest.raises(ValueError, match=pat):
            run(bad_dag, {"hx": x}, bindings=binds)


def test_loop_control_flow_events_abort_outer_ad_and_edge_cases() -> None:
    toy = _ToyStages(binding="toy", seed=40)
    run, _, spy = _make_runner({"toy": toy})
    x0 = jnp.array([1.0, -2.0, 0.5, -0.5], dtype=jnp.float32)
    step_fn = ir.trace(
        lambda x, i: (x - 0.5, jnp.sum((x - 0.5) ** 2), i + jnp.int32(1), (i + jnp.int32(1)) >= jnp.int32(4)),
        name="opt_step",
    )(x0, jnp.int32(0))

    def loop_dag(mode: str, *, stop: bool) -> dict[str, Any]:
        kw: dict[str, Any] = {"track_best": {"var": "score", "mode": mode}, "history": ["score"]}
        if stop:
            kw["stop_if"] = "done"
        return _dag(
            {"x0": "hx", "i0": "hi"},
            [
                _loop(
                    6,
                    {"c_x": "x0", "c_i": "i0"},
                    {"c_x": "x_next", "c_i": "i_next"},
                    [_fn(step_fn, ["c_x", "c_i"], ["x_next", "score", "i_next", "done"])],
                    {"c_x": "best_x", "score": "score_hist"},
                    **kw,
                )
            ],
            outputs=["best_x", "score_hist"],
            fetch=["best_x", "score_hist"],
        )

    base_in = {"hx": x0, "hi": jnp.int32(0)}
    events: list[LoopEvent] = []
    res_min = run(loop_dag("min", stop=True), base_in, on_event=events.append)
    assert [(e.op_index, e.iteration, e.max_iters, e.stopped) for e in events] == [
        (0, 0, 6, False),
        (0, 1, 6, False),
        (0, 2, 6, False),
        (0, 3, 6, True),
    ]
    best_min = int(np.argmin(res_min.fetched["score_hist"]))
    np.testing.assert_allclose(res_min.fetched["best_x"], x0 - 0.5 * (best_min + 1), atol=1e-5)
    assert events[-1].best_score == pytest.approx(float(res_min.fetched["score_hist"][best_min]))

    res_max = run(loop_dag("max", stop=False), base_in)
    np.testing.assert_allclose(
        res_max.fetched["best_x"], x0 - 0.5 * (int(np.argmax(res_max.fetched["score_hist"])) + 1), atol=1e-5
    )

    ctrl, seen = AbortController(), 0

    def abort_after_two(_: LoopEvent) -> None:
        nonlocal seen
        seen += 1
        if seen == 2:
            ctrl.abort("stop now")

    with track_progress(signal=ctrl.signal), pytest.raises(Aborted, match="stop now"):
        run(loop_dag("min", stop=False), base_in, on_event=abort_after_two)
    assert seen == 2

    # Outer AD through LoopOp with track_best, history, and closure alpha.
    h0, alpha = jax.random.normal(jax.random.key(41), (4,)), jnp.array(0.3, dtype=jnp.float32)
    mix_fn = ir.trace(lambda h, a: (h * (1.0 + a), jnp.sum((h * (1.0 + a) - 0.2) ** 2)), name="mix_loop")(h0, alpha)
    agg_fn = ir.trace(lambda hf, hist: jnp.sum(hf * hf) + 0.25 * jnp.sum(hist), name="agg_loop")(h0, jnp.zeros((3, 4)))
    diff_dag = _dag(
        {"h0": "hh", "alpha": "ha"},
        [
            _loop(
                3,
                {"c": "h0"},
                {"c": "c_next"},
                [_st("step", {"h": "c"}, {"h": "c_s"}), _fn(mix_fn, ["c_s", "alpha"], ["c_next", "sc"])],
                {"c": "h_best", "c_next": "h_hist"},
                track_best={"var": "sc", "mode": "min"},
                history=["c_next"],
            ),
            _fn(agg_fn, ["h_best", "h_hist"], ["loss"]),
        ],
        outputs=["loss"],
        grad_of="loss",
        grad_wrt=["h0", "alpha"],
    )
    res_ad = run(diff_dag, {"hh": h0, "ha": alpha})
    f_step = toy.stage_callable("step")

    def ref_loop(h_in: jax.Array, a_in: jax.Array) -> jax.Array:
        c, hist, scores = h_in, [], []
        for _ in range(3):
            c = f_step({"h": c})["h"] * (1.0 + a_in)
            hist.append(c)
            scores.append(jnp.sum((c - 0.2) ** 2))
        stacked = jnp.stack(hist, axis=0)
        return jnp.sum(stacked[jnp.argmin(jnp.stack(scores))] ** 2) + 0.25 * jnp.sum(stacked)

    ref_gh, ref_ga = jax.grad(ref_loop, argnums=(0, 1))(h0, alpha)
    np.testing.assert_allclose(res_ad.grads["h0"], ref_gh, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(res_ad.grads["alpha"], ref_ga, atol=1e-5, rtol=1e-5)

    # Iter-0 stop_if + track_best + history under outer AD, and non-diff carry overwrite avoiding fwd_with_res.
    iter0_fn = ir.trace(lambda c: (c * 2.0, jnp.sum(c * c), jnp.bool_(True)), name="stop_iter0")(h0)
    agg1_fn = ir.trace(lambda hf, hist: jnp.sum(hf * hf) + 0.5 * jnp.sum(hist), name="agg_1")(h0, jnp.zeros((1, 4)))
    res_i0 = run(
        _dag(
            {"x": "hx"},
            [
                _loop(
                    5,
                    {"c": "x"},
                    {"c": "cn"},
                    [_fn(iter0_fn, ["c"], ["cn", "sc", "done"])],
                    {"c": "best_c", "cn": "hist_c"},
                    stop_if="done",
                    track_best={"var": "sc", "mode": "min"},
                    history=["cn"],
                ),
                _fn(agg1_fn, ["best_c", "hist_c"], ["loss"]),
            ],
            outputs=["hist_c"],
            grad_of="loss",
            grad_wrt=["x"],
        ),
        {"hx": h0},
    )
    assert res_i0.outputs["hist_c"].shape == (1, 4)
    np.testing.assert_allclose(res_i0.grads["x"], 8.0 * h0 + jnp.ones_like(h0), atol=1e-5)

    sum_fn = ir.trace(lambda v: jnp.sum(v * v), name="sum_loop")(h0)
    spy.calls.clear()
    res_ow = run(
        _dag(
            {"x": "hx"},
            [
                _loop(2, {"c": "x"}, {"c": "cn"}, [_st("non_diff", {"h": "c"}, {"y": "cn"})], {"c": "xf"}),
                _fn(sum_fn, ["xf"], ["loss"]),
            ],
            outputs=["loss"],
            grad_of="loss",
            grad_wrt=["x"],
        ),
        {"hx": h0},
    )
    assert spy.calls == [("fwd_fast", "non_diff"), ("fwd_fast", "non_diff")]
    np.testing.assert_array_equal(res_ow.grads["x"], jnp.zeros_like(h0))

    bad_nested = loop_dag("min", stop=False)
    bad_nested["ops"][0]["body"].update({"grad_of": "score", "grad_wrt": ["c_x"]})
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        run(bad_nested, base_in)


def test_map_microbatched_axes_nondivisible_and_outer_ad_vjp() -> None:
    toy = _ToyStages(binding="toy", seed=50)
    run, _, _ = _make_runner({"toy": toy})
    xs_a, xs_b = jax.random.normal(jax.random.key(51), (5, 4)), jax.random.normal(jax.random.key(52), (4, 5))
    scale = jnp.array(0.7, dtype=jnp.float32)

    elem_fn = ir.trace(lambda a, b, s: (a + b) * s, name="elem_add")(xs_a[0], xs_b[:, 0], scale)
    sum5_fn = ir.trace(lambda y: jnp.sum(y * y), name="map_loss")(xs_a)
    res1 = run(
        _dag(
            {"A": "hA", "B": "hB", "scale": "hs"},
            [
                _map(
                    {"a": "A", "b": "B"},
                    [_fn(elem_fn, ["a", "b", "scale"], ["ab"]), _st("step", {"h": "ab"}, {"h": "yi"})],
                    ["yi"],
                    ["Y"],
                    axes={"a": 0, "b": -1},
                    microbatch_size=1,
                ),
                _fn(sum5_fn, ["Y"], ["loss"]),
            ],
            outputs=["Y", "loss"],
            grad_of="loss",
            grad_wrt=["A", "B", "scale"],
        ),
        {"hA": xs_a, "hB": xs_b, "hs": scale},
    )
    f_step = toy.stage_callable("step")
    v1, g1 = jax.value_and_grad(
        lambda a, b, s: jnp.sum(jax.vmap(lambda ai, bi: f_step({"h": (ai + bi) * s})["h"], in_axes=(0, -1))(a, b) ** 2),
        argnums=(0, 1, 2),
    )(xs_a, xs_b, scale)
    np.testing.assert_allclose(res1.outputs["loss"], v1, atol=1e-5, rtol=1e-5)
    for k, ref_g in zip(("A", "B", "scale"), g1, strict=True):
        np.testing.assert_allclose(res1.grads[k], ref_g, atol=1e-5, rtol=1e-5)

    # microbatch_size=2 with custom axes, non-divisible N=5, stage AD, and scalar chunk output guard.
    res2 = run(
        _dag(
            {"X": "hX"},
            [
                _map({"xc": "X"}, [_st("batch_step", {"h": "xc"}, {"h": "yc"})], ["yc"], ["Y"], microbatch_size=2),
                _fn(sum5_fn, ["Y"], ["loss"]),
            ],
            outputs=["Y", "loss"],
            grad_of="loss",
            grad_wrt=["X"],
        ),
        {"hX": xs_a},
    )
    f_bstep = toy.stage_callable("batch_step")
    np.testing.assert_allclose(
        res2.grads["X"], jax.grad(lambda z: jnp.sum(f_bstep({"h": z})["h"] ** 2))(xs_a), atol=1e-5, rtol=1e-5
    )

    xs_a4, xs_b4 = xs_a[:4], xs_b[:, :4]
    chunk_fn = ir.trace(lambda a, b, s: jnp.tanh(a + jnp.swapaxes(b, 0, 1)) * s, name="chunk_op")(
        xs_a4[:2], xs_b4[:, :2], scale
    )
    sum4_fn = ir.trace(lambda y: jnp.sum(y * y), name="map_loss4")(xs_a4)
    res_ax = run(
        _dag(
            {"A": "hA", "B": "hB", "scale": "hs"},
            [
                _map(
                    {"a": "A", "b": "B"},
                    [_fn(chunk_fn, ["a", "b", "scale"], ["yc"])],
                    ["yc"],
                    ["Y"],
                    axes={"a": 0, "b": -1},
                    microbatch_size=2,
                ),
                _fn(sum4_fn, ["Y"], ["loss"]),
            ],
            outputs=["Y", "loss"],
            grad_of="loss",
            grad_wrt=["A", "B", "scale"],
        ),
        {"hA": xs_a4, "hB": xs_b4, "hs": scale},
    )
    _, g_ax = jax.value_and_grad(
        lambda a, b, s: jnp.sum((jnp.tanh(a + jnp.swapaxes(b, 0, 1)) * s) ** 2), argnums=(0, 1, 2)
    )(xs_a4, xs_b4, scale)
    for k, ref_g in zip(("A", "B", "scale"), g_ax, strict=True):
        np.testing.assert_allclose(res_ax.grads[k], ref_g, atol=1e-5, rtol=1e-5)

    bad_chunk_fn = ir.trace(lambda xc: jnp.sum(xc), name="bad_chunk_scalar")(xs_a[:2])
    with pytest.raises(ValueError, match="ndim >= 1"):
        run(
            _dag(
                {"X": "hX"},
                [_map({"xc": "X"}, [_fn(bad_chunk_fn, ["xc"], ["sc"])], ["sc"], ["Y"], microbatch_size=2)],
                outputs=["Y"],
            ),
            {"hX": xs_a4},
        )


def test_wire_json_bytes_function_caching_and_missing_functions_error() -> None:
    toy = _ToyStages(binding="toy", seed=60)
    run, fn_cache, spy = _make_runner({"toy": toy})
    x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    scale_ir = ir.trace(lambda v: v * 2.0, name="scale")(x)
    shift_ir = ir.trace(lambda v: v + 1.0, name="shift")(x)

    cold_bytes = json.dumps(
        _dag(
            {"x": "hx"},
            [_fn("loc_scale", ["x"], ["y1"]), _fn(shift_ir, ["y1"], ["y2"])],
            functions={"loc_scale": scale_ir.document()},
            outputs=["y2"],
            fetch=["y2"],
        )
    ).encode("utf-8")
    res1 = run(cold_bytes, {"hx": x})
    np.testing.assert_allclose(res1.fetched["y2"], x * 2.0 + 1.0, atol=1e-6)
    scale_id, shift_id = res1.cached_functions
    assert scale_id.startswith("scale:")
    assert shift_id.startswith("shift:")

    compiles_before = fn_cache.compile_count
    ck_s, ck_sh = next(iter(scale_ir.const_values)), next(iter(shift_ir.const_values))
    warm_bytes = json.dumps(
        _dag(
            {"x": "hx"},
            [
                _fn(scale_id, ["x"], ["y1"], {ck_s: {"encoding": "scalar", "value": 3.0}}),
                _fn(shift_id, ["y1"], ["y2"], {ck_sh: {"encoding": "scalar", "value": 5.0}}),
            ],
            outputs=["y2"],
            fetch=["y2"],
        )
    ).encode("utf-8")
    res2 = run(warm_bytes, {"hx": x})
    assert fn_cache.compile_count == compiles_before
    assert res2.cached_functions == ()
    np.testing.assert_allclose(res2.fetched["y2"], x * 3.0 + 5.0, atol=1e-6)

    spy.calls.clear()
    miss_dag = _dag(
        {"x": "hx"},
        [
            _st("encode", {"x": "x"}, {"h": "h1"}),
            _fn("ghost_a:aaaaaaaa", ["h1"], ["y1"]),
            _fn("ghost_b:bbbbbbbb", ["y1"], ["y2"]),
        ],
        outputs=["y2"],
    )
    with pytest.raises(MissingFunctionsError) as exc_info:
        run(miss_dag, {"hx": x})
    assert exc_info.value.missing_functions == ("ghost_a:aaaaaaaa", "ghost_b:bbbbbbbb")
    assert spy.calls == []

    # Missing FnIds inside nested LoopOp/MapOp raise before registering inline/local FunctionIRs.
    fresh_cache = ir.FunctionCache()
    nested_miss = _dag(
        {"x": "hx", "xs": "hxs"},
        [
            _fn(shift_ir, ["x"], ["x1"]),
            _loop(2, {"c": "x1"}, {"c": "cn"}, [_fn("ghost_loop:aaaaaaaa", ["c"], ["cn"])], {"c": "lx"}),
            _map({"a": "xs"}, [_fn("ghost_map:bbbbbbbb", ["a"], ["m"])], ["m"], ["mx"]),
        ],
        functions={"loc": scale_ir.document()},
        outputs=["lx", "mx"],
    )
    with pytest.raises(MissingFunctionsError) as nested_exc:
        run(nested_miss, {"hx": x, "hxs": jnp.stack([x, x])}, fn_cache=fresh_cache)
    assert nested_exc.value.missing_functions == ("ghost_loop:aaaaaaaa", "ghost_map:bbbbbbbb")
    assert len(fresh_cache) == 0
    assert fresh_cache.compile_count == 0


def test_ad_guards_unused_wrt_identity_multi_out_and_vjp_budget() -> None:
    toy = _ToyStages(binding="toy", seed=70)
    run, _, spy = _make_runner({"toy": toy})
    x = jax.random.normal(jax.random.key(71), (4,))
    s0, key0 = jnp.array(1.5, dtype=jnp.float32), jax.random.key(72)
    sum_fn = ir.trace(lambda v: jnp.sum(v * v), name="sum_sq")(x)
    id_fn = ir.trace(lambda v: v + 1.0, name="add1")(x)
    multi_fn = ir.trace(lambda v: (v * 2.0, v * 3.0, jnp.arange(4, dtype=jnp.int32)), name="multi_out")(x)

    res_unused = run(
        _dag(
            {"x": "hx"},
            [
                _st("encode", {"x": "x"}, {"h": "h1"}),
                _st("step", {"h": "h1"}, {"h": "h2", "aux": "dead_aux"}),
                _fn(sum_fn, ["h2"], ["loss"]),
            ],
            outputs=["loss"],
            grad_of="loss",
            grad_wrt=["dead_aux", "x"],
        ),
        {"hx": x},
    )
    np.testing.assert_array_equal(res_unused.grads["dead_aux"], jnp.zeros_like(x))

    res_id = run(_dag({"s": "hs"}, [], outputs=["s"], grad_of="s", grad_wrt=["s"]), {"hs": s0})
    np.testing.assert_allclose(res_id.grads["s"], jnp.ones_like(s0))

    spy.calls.clear()
    res_nd = run(
        _dag(
            {"x": "hx"},
            [_st("non_diff", {"h": "x"}, {"y": "y"}), _fn(sum_fn, ["y"], ["loss"])],
            outputs=["loss"],
            grad_of="loss",
            grad_wrt=["x"],
        ),
        {"hx": x},
    )
    assert spy.calls == [("fwd_fast", "non_diff")]
    np.testing.assert_array_equal(res_nd.grads["x"], jnp.zeros_like(x))

    emb_op = _st("encode", {"x": "x"}, {"embedded": "emb"})
    for bad_dag, bad_in, pat in (
        (_dag({"x": "hx"}, [], grad_of="x", grad_wrt=["x"]), {"hx": x}, "0-D floating"),
        (_dag({"i": "hi"}, [], grad_of="i", grad_wrt=["i"]), {"hi": jnp.int32(1)}, "grad_wrt"),
        (
            _dag({"x": "hx", "k": "hk"}, [_fn(sum_fn, ["x"], ["loss"])], grad_of="loss", grad_wrt=["k"]),
            {"hx": x, "hk": key0},
            "grad_wrt",
        ),
        (
            _dag({"x": "hx", "ct": "hct"}, [], cotangents={"x": "ct"}, grad_wrt=["x"]),
            {"hx": x, "hct": jnp.ones((3,), jnp.float32)},
            "shape mismatch",
        ),
        (
            _dag({"x": "hx", "ct": "hct"}, [], cotangents={"x": "ct"}, grad_wrt=["x"]),
            {"hx": x, "hct": jnp.ones((4,), jnp.int32)},
            "floating-point",
        ),
        (
            _dag({"x": "hx", "ct": "hct"}, [emb_op], cotangents={"emb": "ct"}, grad_wrt=["x"]),
            {"hx": x, "hct": x},
            "OpaqueHandle",
        ),
        (_dag({"x": "hx"}, [emb_op, _fn(id_fn, ["emb"], ["y"])], outputs=["y"]), {"hx": x}, "OpaqueHandle"),
        (_dag({"x": "hx"}, [emb_op, _map({"e": "emb"}, [], ["e"], ["me"])], outputs=["me"]), {"hx": x}, "OpaqueHandle"),
    ):
        with pytest.raises(ValueError, match=pat):
            run(bad_dag, bad_in)

    res_multi = run(
        _dag(
            {"x": "hx"},
            [_fn(multi_fn, ["x"], ["a", "b_unused", "idx_out"]), _fn(sum_fn, ["a"], ["loss"])],
            outputs=["loss", "idx_out"],
            grad_of="loss",
            grad_wrt=["x"],
        ),
        {"hx": x},
    )
    np.testing.assert_allclose(res_multi.grads["x"], 8.0 * x, atol=1e-5)

    loop_4 = _dag(
        {"x": "hx"},
        [
            _loop(4, {"c": "x"}, {"c": "cn"}, [_st("step", {"h": "c"}, {"h": "cn"})], {"c": "xf"}),
            _fn(sum_fn, ["xf"], ["loss"]),
        ],
        outputs=["loss"],
        grad_of="loss",
        grad_wrt=["x"],
    )
    f_step = toy.stage_callable("step")

    def ref_4(xin: jax.Array) -> jax.Array:
        c = xin
        for _ in range(4):
            c = f_step({"h": c})["h"]
        return jnp.sum(c * c)

    ref_g4 = jax.grad(ref_4)(x)
    for budget, exp_res, exp_remat in ((0, 0, 4), (1, 1, 3)):
        spy.calls.clear()
        res_b = run(loop_4, {"hx": x}, max_saved_vjp_stages=budget)
        assert spy.calls.count(("fwd_with_res", "step")) == exp_res
        assert spy.calls.count(("bwd_from_res", "step")) == exp_res
        assert spy.calls.count(("remat_vjp", "step")) == exp_remat
        np.testing.assert_allclose(res_b.grads["x"], ref_g4, atol=1e-5)


def test_grad_op_allow_fp8_and_stage_array_residency(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``allow_fp8(False)`` gating and stage-array residency across DAG, Loop, Map, fan-in AD, and Session."""
    from mufold.dag import Session

    seen_fp8: list[bool] = []

    class _Fp8SpyStages(_ToyStages):
        def stage_callable(self, name: str, *, params: Mapping[str, Any] | None = None) -> Callable[..., Any]:
            base = super().stage_callable(name, params=params)
            return lambda args: (seen_fp8.append(hpf_jax.fp8_allowed()), base(args))[1]

    run, _, _ = _make_runner({"toy": _Fp8SpyStages(binding="toy", seed=80)})
    x = jax.random.normal(jax.random.key(81), (4,))
    xs_batch = jax.random.normal(jax.random.key(82), (2, 4))
    loss_fn = ir.trace(lambda a, b: jnp.sum(a * a + b * b), name="fanin_sq")(x, x)
    loop_step_fn = ir.trace(lambda v: (v * 0.9, jnp.sum(v * v)), name="lstep")(x)

    run(_dag({"x": "hx"}, [_st("step", {"h": "x"}, {"h": "y"})], outputs=["y"]), {"hx": x})
    assert seen_fp8 == [True]

    seen_fp8.clear()
    grad_dag = _dag(
        {"x": "hx", "xs": "hxs"},
        [
            _st("step", {"h": "x"}, {"h": "probe"}),
            {
                "op": "grad",
                "body": {
                    "ops": [
                        _st("step", {"h": "probe"}, {"h": "h1"}),
                        _st("step", {"h": "probe"}, {"h": "h2"}),
                        _fn(loss_fn, ["h1", "h2"], ["loss"]),
                    ],
                    "outputs": ["loss"],
                },
                "grad_of": "loss",
                "grad_out": {"probe": "g_probe"},
                "out": ["loss_out"],
            },
            _loop(
                2,
                {"c": "probe"},
                {"c": "c_next"},
                [_st("step", {"h": "c"}, {"h": "cs"}), _fn(loop_step_fn, ["cs"], ["c_next", "sc"])],
                {"c": "l_best", "c_next": "l_hist"},
                track_best={"var": "sc", "mode": "min"},
                history=["c_next"],
            ),
            _map({"el": "xs"}, [_st("step", {"h": "el"}, {"h": "me"})], ["me"], ["m_out"]),
        ],
        outputs=["loss_out", "g_probe", "l_hist", "m_out"],
        fetch=["loss_out"],
    )
    res = run(grad_dag, {"hx": x, "hxs": xs_batch})
    assert seen_fp8
    assert all(flag is False for flag in seen_fp8)

    class _StageBuf:
        def __init__(self, arr: jax.Array) -> None:
            self._arr, self.shape, self.ndim, self.dtype = arr, arr.shape, arr.ndim, arr.dtype

        def __getitem__(self, idx: Any) -> "_StageBuf":
            return _StageBuf(self._arr[idx])

    host_copies: list[tuple[int, ...]] = []
    o_is, o_abs, o_np, o_cat = (
        hpf_jax.is_stage_array,
        hpf_jax.to_abstract,
        hpf_jax.to_numpy,
        hpf_jax.concat_arrays,
    )
    monkeypatch.setattr(hpf_jax, "is_stage_array", lambda v: isinstance(v, _StageBuf) or o_is(v))
    monkeypatch.setattr(
        hpf_jax,
        "to_abstract",
        lambda t: jax.tree.map(
            lambda v: jax.ShapeDtypeStruct(v.shape, v.dtype) if isinstance(v, _StageBuf) else o_abs(v), t
        ),
    )
    monkeypatch.setattr(
        hpf_jax,
        "to_numpy",
        lambda t: jax.tree.map(
            lambda v: (host_copies.append(v.shape), np.asarray(v._arr))[1] if isinstance(v, _StageBuf) else o_np(v), t
        ),
    )
    monkeypatch.setattr(
        hpf_jax,
        "concat_arrays",
        lambda xs, axis=0: _StageBuf(jnp.concatenate([v._arr for v in xs], axis=axis))
        if any(isinstance(v, _StageBuf) for v in xs)
        else o_cat(xs, axis=axis),
    )

    def _wrap_jit(base: Any) -> Any:
        def dec(fn: Any = None, *, compiler_options: Any = None) -> Any:
            def mk(t: Any) -> Any:
                c = base(t, compiler_options=compiler_options)
                return lambda *a, **kw: jax.tree.map(
                    lambda v: _StageBuf(v) if isinstance(v, jax.Array) else v,
                    c(
                        *jax.tree.map(lambda v: v._arr if isinstance(v, _StageBuf) else v, a),
                        **jax.tree.map(lambda v: v._arr if isinstance(v, _StageBuf) else v, kw),
                    ),
                )

            return mk if fn is None else mk(fn)

        return dec

    monkeypatch.setattr(hpf_jax, "jit", _wrap_jit(hpf_jax.jit))
    monkeypatch.setattr(hpf_jax, "filter_jit", _wrap_jit(hpf_jax.filter_jit))

    res_stage = execute_dag(
        grad_dag,
        inputs={"hx": _StageBuf(x), "hxs": _StageBuf(xs_batch)},
        bindings={"toy": _ToyStages(binding="toy", seed=80)},
        fn_cache=ir.FunctionCache(),
        stage_cache=StageExecutorCache(),
    )
    for k in ("loss_out", "g_probe", "l_hist", "m_out"):
        assert isinstance(res_stage.outputs[k], _StageBuf)
    # to_numpy called ONLY for 2 scalar track_best scores + 1 scalar parsed.fetch['loss_out'].
    assert host_copies == [(), (), ()]
    np.testing.assert_allclose(res_stage.fetched["loss_out"], res.fetched["loss_out"], atol=1e-5, rtol=1e-5)
    for k in ("g_probe", "l_hist", "m_out"):
        np.testing.assert_allclose(res_stage.outputs[k]._arr, res.outputs[k], atol=1e-5, rtol=1e-5)

    # Verify Session.trace(stage_array) works with zero host copy, and 64-bit stage arrays are validated.
    host_copies.clear()
    with Session.local(_ToyStages(binding="toy", seed=80)) as sess:
        traced = sess.trace(lambda v: v + 1.0)(_StageBuf(x))
        assert len(traced.dag_ir.ops) == 1
        assert host_copies == []

        class _Bad64StageBuf(_StageBuf):
            def __init__(self, np_arr: np.ndarray) -> None:
                self._np = np_arr
                self.shape, self.ndim, self.dtype = np_arr.shape, np_arr.ndim, np_arr.dtype

        monkeypatch.setattr(hpf_jax, "is_stage_array", lambda v: isinstance(v, (_StageBuf, _Bad64StageBuf)) or o_is(v))
        monkeypatch.setattr(
            hpf_jax,
            "to_numpy",
            lambda t: jax.tree.map(lambda v: v._np if isinstance(v, _Bad64StageBuf) else o_np(v), t),
        )
        with pytest.raises(ValueError, match="overflows int32"):
            sess.put(_Bad64StageBuf(np.array([2**40], dtype=np.int64)))
        with pytest.raises(ValueError, match="float64"):
            sess.put(_Bad64StageBuf(np.array([1.0], dtype=np.float64)))
