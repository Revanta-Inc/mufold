"""Tests for ``mufold.dag_exec``: multi-pass ``2F + 1B`` AD, cross-binding, ``loop``, ``map``, and caching."""

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mufold.ir as ir
from mufold.dag_exec import LoopEvent, MissingFunctionsError, execute_dag
from mufold.models.boltz2.stages import Boltz2Stages
from mufold.models.boltz2.tests.test_stages import _synthetic_job, _synthetic_model
from mufold.progress import AbortController, Aborted, track_progress
from mufold.stages import OpaqueHandle, PortSpec, StageExecutorCache, StageSpec, unwrap_opaque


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


class _ToyStages:
    """Fast deterministic ``ModelStages`` with differentiable + non-differentiable ports and opaque handles."""

    model_id, precision = "toy_dag", "fp32"

    def __init__(self, *, dim: int = 4, binding: str = "toy", seed: int = 0) -> None:
        self.binding, self.bucket_key = binding, (dim, seed)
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


@pytest.fixture(scope="module")
def boltz2_pair() -> tuple[Boltz2Stages, Boltz2Stages]:
    model, job = _synthetic_model(), _synthetic_job()
    return (
        Boltz2Stages(model, job, precision="fp32", kernel="xla", binding="fold"),
        Boltz2Stages(model, job, precision="fp32", kernel="xla", binding="conf"),
    )


def test_boltz2_multipass_dag_2f1b_ad_parity_zero_stage_recompiles_and_remat(
    boltz2_pair: tuple[Boltz2Stages, Boltz2Stages],
) -> None:
    fold, conf = boltz2_pair
    fn_cache, stage_cache = ir.FunctionCache(), _SpyStageCache()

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
        conf_args = {"s": "s2", "z": "z2", "embedded": "emb", "coords": "coords", "distogram_logits": "d2"}
        return {
            "ir_version": 1,
            "inputs": {"raw_p": "h_p", "dz": "h_dz", "coords": "h_coords", "wd": "h_wd", "wp": "h_wp"},
            "ops": [
                _fn(pre_fn, ["raw_p"], ["probs"]),
                _st("embed_sequence", {"res_probs": "probs"}, {"embedded": "emb"}),
                _st("trunk_step", {"embedded": "emb"}, {"s": "s1", "z": "z1"}),
                _fn(edit_ir, ["z1", "dz"], ["z1_ed"]),
                _st("trunk_step", {"s": "s1", "z": "z1_ed", "embedded": "emb"}, {"s": "s2", "z": "z2"}),
                _st("distogram", {"z": "z2"}, {"distogram_logits": "d2"}),
                _st("confidence", conf_args, {"plddt_token": "plddt"}),
                _fn(loss_fn, ["d2", "plddt", "wd", "wp"], ["loss"]),
                _st("distogram", {"z": "z1"}, {"distogram_logits": "d1_aux"}),  # inactive -> fwd_fast
            ],
            "outputs": ["loss", "d1_aux"],
            "fetch": ["loss"],
            "grad_of": "loss",
            "grad_wrt": ["raw_p", "dz", "coords"],
            "release": ["h_old"],
        }

    inputs = {"h_p": probs, "h_dz": delta_z, "h_coords": coords, "h_wd": w_disto, "h_wp": w_plddt}
    res_a = execute_dag(
        make_dag(edit_a), inputs=inputs, bindings={"fold": fold}, fn_cache=fn_cache, stage_cache=stage_cache
    )

    f_emb, f_trunk, f_disto, f_conf = (
        fold.stage_callable(s) for s in ("embed_sequence", "trunk_step", "distogram", "confidence")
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
    assert stage_cache.calls.count(("fwd_with_res", "trunk_step")) == 2
    assert stage_cache.calls.count(("bwd_from_res", "trunk_step")) == 2
    assert ("fwd_fast", "distogram") in stage_cache.calls
    assert ("remat_vjp", "trunk_step") not in stage_cache.calls

    compiles_before = stage_cache.compile_count
    res_b = execute_dag(
        make_dag(edit_b), inputs=inputs, bindings={"fold": fold}, fn_cache=fn_cache, stage_cache=stage_cache
    )
    assert stage_cache.compile_count == compiles_before
    assert not np.allclose(res_b.grads["dz"], res_a.grads["dz"])

    stage_cache.calls.clear()
    res_remat = execute_dag(
        make_dag(edit_a),
        inputs=inputs,
        bindings={"fold": fold},
        fn_cache=fn_cache,
        stage_cache=stage_cache,
        max_saved_vjp_stages=1,
    )
    assert [n for k, n in stage_cache.calls if k == "fwd_with_res"] == ["confidence"]
    assert [n for k, n in stage_cache.calls if k == "bwd_from_res"] == ["confidence"]
    assert [n for k, n in stage_cache.calls if k == "remat_vjp"] == [
        "distogram",
        "trunk_step",
        "trunk_step",
        "embed_sequence",
    ]
    np.testing.assert_allclose(res_remat.grads["raw_p"], ref_gp, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(res_remat.grads["dz"], ref_gdz, atol=1e-4, rtol=1e-4)

    bad_b2 = {
        "ir_version": 1,
        "inputs": {"p": "h_p"},
        "ops": [
            _st("embed_sequence", {"res_probs": "p"}, {"embedded": "e"}, binding="fold"),
            _st("trunk_step", {"embedded": "e"}, {"z": "z1"}, binding="conf"),
        ],
        "outputs": ["z1"],
    }
    with pytest.raises(ValueError, match="cross-binding"):
        execute_dag(
            bad_b2,
            inputs={"h_p": probs},
            bindings={"fold": fold, "conf": conf},
            fn_cache=fn_cache,
            stage_cache=stage_cache,
        )


def test_cross_binding_ad_opaque_isolation_and_fetch_guard() -> None:
    fold, conf = _ToyStages(binding="fold", seed=10), _ToyStages(binding="conf", seed=20)
    fn_cache, stage_cache = ir.FunctionCache(), StageExecutorCache()
    x, coords = jax.random.normal(jax.random.key(11), (4,)), jax.random.normal(jax.random.key(12), (4,))
    scale_fn = ir.trace(lambda h: 1.5 * h + 0.1, name="bridge")(x)
    loss_fn = ir.trace(lambda v: jnp.sum(v * v), name="sq_loss")(x)

    dag = {
        "ir_version": 1,
        "inputs": {"x": "hx", "coords": "hc"},
        "ops": [
            _st("encode", {"x": "x"}, {"h": "h1", "embedded": "emb"}, binding="fold"),
            _st("step", {"h": "h1", "embedded": "emb"}, {"h": "h2"}, binding="fold"),
            _fn(scale_fn, ["h2"], ["h_bridge"]),
            _st("score", {"h": "h_bridge", "coords": "coords"}, {"val": "sc"}, binding="conf"),
            _fn(loss_fn, ["sc"], ["loss"]),
        ],
        "outputs": ["loss", "emb"],
        "grad_of": "loss",
        "grad_wrt": ["x", "coords"],
    }
    res = execute_dag(
        dag,
        inputs={"hx": x, "hc": coords},
        bindings={"fold": fold, "conf": conf},
        fn_cache=fn_cache,
        stage_cache=stage_cache,
    )
    f_enc, f_step, f_sc = fold.stage_callable("encode"), fold.stage_callable("step"), conf.stage_callable("score")

    def ref(xin: jax.Array) -> jax.Array:
        e = f_enc({"x": xin})
        v = f_sc({"h": 1.5 * f_step({"h": e["h"], "embedded": e["embedded"]})["h"] + 0.1, "coords": coords})["val"]
        return jnp.sum(v * v)

    np.testing.assert_allclose(res.grads["x"], jax.grad(ref)(x), atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(res.grads["coords"], jnp.zeros_like(coords))

    bad_opaque = {
        "ir_version": 1,
        "inputs": {"x": "hx"},
        "ops": [
            _st("encode", {"x": "x"}, {"h": "h1", "embedded": "emb"}, binding="fold"),
            _st("step", {"h": "h1", "embedded": "emb"}, {"h": "h2"}, binding="conf"),
        ],
        "outputs": ["h2"],
    }
    with pytest.raises(ValueError, match="cross-binding"):
        execute_dag(
            bad_opaque,
            inputs={"hx": x},
            bindings={"fold": fold, "conf": conf},
            fn_cache=fn_cache,
            stage_cache=stage_cache,
        )

    ambig = {"ir_version": 1, "inputs": {"x": "hx"}, "ops": [_st("encode", {"x": "x"}, {"h": "h1"})], "outputs": ["h1"]}
    with pytest.raises(ValueError, match="single binding"):
        execute_dag(
            ambig, inputs={"hx": x}, bindings={"fold": fold, "conf": conf}, fn_cache=fn_cache, stage_cache=stage_cache
        )

    fetch_op = {
        "ir_version": 1,
        "inputs": {"x": "hx"},
        "ops": [_st("encode", {"x": "x"}, {"embedded": "emb"})],
        "fetch": ["emb"],
    }
    with pytest.raises(ValueError, match="OpaqueHandle"):
        execute_dag(fetch_op, inputs={"hx": x}, bindings={"fold": fold}, fn_cache=fn_cache, stage_cache=stage_cache)


def test_general_cotangents_and_disconnected_grad_wrt() -> None:
    toy = _ToyStages(binding="toy", seed=30)
    fn_cache, stage_cache = ir.FunctionCache(), _SpyStageCache()
    x, coords, ct_val, ct_aux = (jax.random.normal(jax.random.key(k), (4,)) for k in (31, 32, 33, 34))

    dag = {
        "ir_version": 1,
        "inputs": {"x": "hx", "coords": "hc", "ct_val": "hcv", "ct_aux": "hca"},
        "ops": [
            _st("encode", {"x": "x"}, {"h": "h1", "embedded": "emb"}),
            _st("step", {"h": "h1", "embedded": "emb"}, {"h": "h2", "aux": "aux"}),
            _st("score", {"h": "h2", "coords": "coords"}, {"val": "val"}),
        ],
        "outputs": ["val", "aux"],
        "cotangents": {"val": "ct_val", "aux": "ct_aux"},
        "grad_wrt": ["x", "h2", "coords"],
    }
    res = execute_dag(
        dag,
        inputs={"hx": x, "hc": coords, "hcv": ct_val, "hca": ct_aux},
        bindings={"toy": toy},
        fn_cache=fn_cache,
        stage_cache=stage_cache,
    )
    f_enc, f_step, f_sc = (toy.stage_callable(s) for s in ("encode", "step", "score"))

    def ref(xin: jax.Array) -> jax.Array:
        e = f_enc({"x": xin})
        st = f_step({"h": e["h"], "embedded": e["embedded"]})
        return jnp.sum(f_sc({"h": st["h"], "coords": coords})["val"] * ct_val) + jnp.sum(st["aux"] * ct_aux)

    np.testing.assert_allclose(res.grads["x"], jax.grad(ref)(x), atol=1e-5, rtol=1e-5)
    h2_ref = f_step({"h": f_enc({"x": x})["h"], "embedded": f_enc({"x": x})["embedded"]})["h"]
    np.testing.assert_allclose(res.grads["h2"], jnp.cos(h2_ref) * ct_val, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(res.grads["coords"], jnp.zeros_like(coords))


def test_loop_carry_stop_if_track_best_history_events_abort_and_outer_ad() -> None:
    toy = _ToyStages(binding="toy", seed=40)
    fn_cache, stage_cache = ir.FunctionCache(), StageExecutorCache()
    x0 = jnp.array([1.0, -2.0, 0.5, -0.5], dtype=jnp.float32)
    step_fn = ir.trace(
        lambda x, i: (x - 0.5, jnp.sum((x - 0.5) ** 2), i + jnp.int32(1), (i + jnp.int32(1)) >= jnp.int32(4)),
        name="opt_step",
    )(x0, jnp.int32(0))

    def loop_dag(mode: str, *, stop: bool) -> dict[str, Any]:
        op: dict[str, Any] = {
            "op": "loop",
            "max_iters": 6,
            "carry": {"c_x": "x0", "c_i": "i0"},
            "carry_next": {"c_x": "x_next", "c_i": "i_next"},
            "body": {"ops": [_fn(step_fn, ["c_x", "c_i"], ["x_next", "score", "i_next", "done"])]},
            "track_best": {"var": "score", "mode": mode},
            "history": ["score"],
            "out": {"c_x": "best_x", "score": "score_hist"},
        }
        if stop:
            op["stop_if"] = "done"
        return {
            "ir_version": 1,
            "inputs": {"x0": "hx", "i0": "hi"},
            "ops": [op],
            "outputs": ["best_x", "score_hist"],
            "fetch": ["best_x", "score_hist"],
        }

    events: list[LoopEvent] = []
    res_min = execute_dag(
        loop_dag("min", stop=True),
        inputs={"hx": x0, "hi": jnp.int32(0)},
        bindings={"toy": toy},
        fn_cache=fn_cache,
        stage_cache=stage_cache,
        on_event=events.append,
    )
    assert [(e.op_index, e.iteration, e.max_iters, e.stopped) for e in events] == [
        (0, 0, 6, False),
        (0, 1, 6, False),
        (0, 2, 6, False),
        (0, 3, 6, True),
    ]
    best_min = int(np.argmin(res_min.fetched["score_hist"]))
    np.testing.assert_allclose(res_min.fetched["best_x"], x0 - 0.5 * (best_min + 1), atol=1e-5)
    assert events[-1].best_score == pytest.approx(float(res_min.fetched["score_hist"][best_min]))

    res_max = execute_dag(
        loop_dag("max", stop=False),
        inputs={"hx": x0, "hi": jnp.int32(0)},
        bindings={"toy": toy},
        fn_cache=fn_cache,
        stage_cache=stage_cache,
    )
    best_max = int(np.argmax(res_max.fetched["score_hist"]))
    np.testing.assert_allclose(res_max.fetched["best_x"], x0 - 0.5 * (best_max + 1), atol=1e-5)

    ctrl, seen = AbortController(), 0

    def abort_after_two(_: LoopEvent) -> None:
        nonlocal seen
        seen += 1
        if seen == 2:
            ctrl.abort("stop now")

    with track_progress(signal=ctrl.signal), pytest.raises(Aborted, match="stop now"):
        execute_dag(
            loop_dag("min", stop=False),
            inputs={"hx": x0, "hi": jnp.int32(0)},
            bindings={"toy": toy},
            fn_cache=fn_cache,
            stage_cache=stage_cache,
            on_event=abort_after_two,
        )
    assert seen == 2

    h0, alpha = jax.random.normal(jax.random.key(41), (4,)), jnp.array(0.3, dtype=jnp.float32)
    mix_fn = ir.trace(lambda h, a: (h * (1.0 + a), jnp.sum((h * (1.0 + a) - 0.2) ** 2)), name="mix_loop")(h0, alpha)
    agg_fn = ir.trace(lambda hf, hist: jnp.sum(hf * hf) + 0.25 * jnp.sum(hist), name="agg_loop")(h0, jnp.zeros((3, 4)))
    diff_dag = {
        "ir_version": 1,
        "inputs": {"h0": "hh", "alpha": "ha"},
        "ops": [
            {
                "op": "loop",
                "max_iters": 3,
                "carry": {"c": "h0"},
                "carry_next": {"c": "c_next"},
                "body": {
                    "ops": [_st("step", {"h": "c"}, {"h": "c_s"}), _fn(mix_fn, ["c_s", "alpha"], ["c_next", "sc"])]
                },
                "track_best": {"var": "sc", "mode": "min"},
                "history": ["c_next"],
                "out": {"c": "h_best", "c_next": "h_hist"},
            },
            _fn(agg_fn, ["h_best", "h_hist"], ["loss"]),
        ],
        "outputs": ["loss"],
        "grad_of": "loss",
        "grad_wrt": ["h0", "alpha"],
    }
    res_ad = execute_dag(
        diff_dag, inputs={"hh": h0, "ha": alpha}, bindings={"toy": toy}, fn_cache=fn_cache, stage_cache=stage_cache
    )
    f_step = toy.stage_callable("step")

    def ref_loop(h_in: jax.Array, a_in: jax.Array) -> jax.Array:
        c, hist, scores = h_in, [], []
        for _ in range(3):
            c = f_step({"h": c})["h"] * (1.0 + a_in)
            hist.append(c)
            scores.append(jnp.sum((c - 0.2) ** 2))
        stacked = jnp.stack(hist, axis=0)
        best_i = jnp.argmin(jnp.stack(scores))
        return jnp.sum(stacked[best_i] ** 2) + 0.25 * jnp.sum(stacked)

    ref_gh, ref_ga = jax.grad(ref_loop, argnums=(0, 1))(h0, alpha)
    np.testing.assert_allclose(res_ad.grads["h0"], ref_gh, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(res_ad.grads["alpha"], ref_ga, atol=1e-5, rtol=1e-5)

    bad_nested = loop_dag("min", stop=False)
    bad_nested["ops"][0]["body"].update({"grad_of": "score", "grad_wrt": ["c_x"]})
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        execute_dag(
            bad_nested,
            inputs={"hx": x0, "hi": jnp.int32(0)},
            bindings={"toy": toy},
            fn_cache=fn_cache,
            stage_cache=stage_cache,
        )


def test_map_microbatched_axes_and_outer_ad_vjp() -> None:
    toy = _ToyStages(binding="toy", seed=50)
    fn_cache, stage_cache = ir.FunctionCache(), StageExecutorCache()
    xs_a, xs_b = jax.random.normal(jax.random.key(51), (5, 4)), jax.random.normal(jax.random.key(52), (4, 5))
    scale = jnp.array(0.7, dtype=jnp.float32)

    elem_fn = ir.trace(lambda a, b, s: (a + b) * s, name="elem_add")(xs_a[0], xs_b[:, 0], scale)
    sum_fn = ir.trace(lambda y: jnp.sum(y * y), name="map_loss")(xs_a)
    dag_mb1 = {
        "ir_version": 1,
        "inputs": {"A": "hA", "B": "hB", "scale": "hs"},
        "ops": [
            {
                "op": "map",
                "xs": {"a": "A", "b": "B"},
                "axes": {"a": 0, "b": -1},
                "microbatch_size": 1,
                "body": {
                    "ops": [_fn(elem_fn, ["a", "b", "scale"], ["ab"]), _st("step", {"h": "ab"}, {"h": "yi"})],
                    "outputs": ["yi"],
                },
                "out": ["Y"],
            },
            _fn(sum_fn, ["Y"], ["loss"]),
        ],
        "outputs": ["Y", "loss"],
        "grad_of": "loss",
        "grad_wrt": ["A", "B", "scale"],
    }
    res1 = execute_dag(
        dag_mb1,
        inputs={"hA": xs_a, "hB": xs_b, "hs": scale},
        bindings={"toy": toy},
        fn_cache=fn_cache,
        stage_cache=stage_cache,
    )
    f_step = toy.stage_callable("step")

    def ref1(a_in: jax.Array, b_in: jax.Array, s_in: jax.Array) -> jax.Array:
        return jnp.sum(jax.vmap(lambda ai, bi: f_step({"h": (ai + bi) * s_in})["h"], in_axes=(0, -1))(a_in, b_in) ** 2)

    v1, (ga1, gb1, gs1) = jax.value_and_grad(ref1, argnums=(0, 1, 2))(xs_a, xs_b, scale)
    np.testing.assert_allclose(res1.outputs["loss"], v1, atol=1e-5, rtol=1e-5)
    for k, ref_g in (("A", ga1), ("B", gb1), ("scale", gs1)):
        np.testing.assert_allclose(res1.grads[k], ref_g, atol=1e-5, rtol=1e-5)

    xs_a4, xs_b4 = xs_a[:4], xs_b[:, :4]
    chunk_fn = ir.trace(lambda a, b, s: jnp.tanh(a + jnp.swapaxes(b, 0, 1)) * s, name="chunk_op")(
        xs_a4[:2], xs_b4[:, :2], scale
    )
    sum4_fn = ir.trace(lambda y: jnp.sum(y * y), name="map_loss4")(xs_a4)
    dag_mb2 = {
        "ir_version": 1,
        "inputs": {"A": "hA", "B": "hB", "scale": "hs"},
        "ops": [
            {
                "op": "map",
                "xs": {"a": "A", "b": "B"},
                "axes": {"a": 0, "b": -1},
                "microbatch_size": 2,
                "body": {"ops": [_fn(chunk_fn, ["a", "b", "scale"], ["yc"])], "outputs": ["yc"]},
                "out": ["Y"],
            },
            _fn(sum4_fn, ["Y"], ["loss"]),
        ],
        "outputs": ["Y", "loss"],
        "grad_of": "loss",
        "grad_wrt": ["A", "B", "scale"],
    }
    res2 = execute_dag(
        dag_mb2,
        inputs={"hA": xs_a4, "hB": xs_b4, "hs": scale},
        bindings={"toy": toy},
        fn_cache=fn_cache,
        stage_cache=stage_cache,
    )
    v2, (ga2, gb2, gs2) = jax.value_and_grad(
        lambda a, b, s: jnp.sum((jnp.tanh(a + jnp.swapaxes(b, 0, 1)) * s) ** 2), argnums=(0, 1, 2)
    )(xs_a4, xs_b4, scale)
    np.testing.assert_allclose(res2.outputs["loss"], v2, atol=1e-5, rtol=1e-5)
    for k, ref_g in (("A", ga2), ("B", gb2), ("scale", gs2)):
        np.testing.assert_allclose(res2.grads[k], ref_g, atol=1e-5, rtol=1e-5)


def test_wire_json_bytes_function_caching_and_missing_functions_error() -> None:
    toy = _ToyStages(binding="toy", seed=60)
    fn_cache, stage_cache = ir.FunctionCache(), StageExecutorCache()
    x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    scale_ir = ir.trace(lambda v: v * 2.0, name="scale")(x)
    shift_ir = ir.trace(lambda v: v + 1.0, name="shift")(x)

    cold_bytes = json.dumps(
        {
            "ir_version": 1,
            "inputs": {"x": "hx"},
            "functions": {"loc_scale": scale_ir.document()},
            "ops": [_fn("loc_scale", ["x"], ["y1"]), _fn(shift_ir, ["y1"], ["y2"])],
            "outputs": ["y2"],
            "fetch": ["y2"],
        }
    ).encode("utf-8")
    res1 = execute_dag(cold_bytes, inputs={"hx": x}, bindings={"toy": toy}, fn_cache=fn_cache, stage_cache=stage_cache)
    np.testing.assert_allclose(res1.fetched["y2"], x * 2.0 + 1.0, atol=1e-6)
    scale_id, shift_id = res1.cached_functions
    assert scale_id.startswith("scale:")
    assert shift_id.startswith("shift:")

    compiles_before = fn_cache.compile_count
    ck_s, ck_sh = next(iter(scale_ir.const_values)), next(iter(shift_ir.const_values))
    warm_bytes = json.dumps(
        {
            "ir_version": 1,
            "inputs": {"x": "hx"},
            "ops": [
                _fn(scale_id, ["x"], ["y1"], {ck_s: {"encoding": "scalar", "value": 3.0}}),
                _fn(shift_id, ["y1"], ["y2"], {ck_sh: {"encoding": "scalar", "value": 5.0}}),
            ],
            "outputs": ["y2"],
            "fetch": ["y2"],
        }
    ).encode("utf-8")
    res2 = execute_dag(warm_bytes, inputs={"hx": x}, bindings={"toy": toy}, fn_cache=fn_cache, stage_cache=stage_cache)
    assert fn_cache.compile_count == compiles_before
    assert res2.cached_functions == ()
    np.testing.assert_allclose(res2.fetched["y2"], x * 3.0 + 5.0, atol=1e-6)

    spy = _SpyStageCache()
    miss_dag = {
        "ir_version": 1,
        "inputs": {"x": "hx"},
        "ops": [
            _st("encode", {"x": "x"}, {"h": "h1"}),
            _fn("ghost_a:aaaaaaaa", ["h1"], ["y1"]),
            _fn("ghost_b:bbbbbbbb", ["y1"], ["y2"]),
        ],
        "outputs": ["y2"],
    }
    with pytest.raises(MissingFunctionsError) as exc_info:
        execute_dag(miss_dag, inputs={"hx": x}, bindings={"toy": toy}, fn_cache=fn_cache, stage_cache=spy)
    assert exc_info.value.missing_functions == ("ghost_a:aaaaaaaa", "ghost_b:bbbbbbbb")
    assert spy.calls == []

    # Missing FnIds inside nested LoopOp and MapOp raise before registering inline/local FunctionIRs.
    fresh_cache = ir.FunctionCache()
    nested_miss = {
        "ir_version": 1,
        "inputs": {"x": "hx", "xs": "hxs"},
        "functions": {"loc": scale_ir.document()},
        "ops": [
            _fn(shift_ir, ["x"], ["x1"]),
            {
                "op": "loop",
                "max_iters": 2,
                "carry": {"c": "x1"},
                "carry_next": {"c": "cn"},
                "body": {"ops": [_fn("ghost_loop:aaaaaaaa", ["c"], ["cn"])]},
                "out": {"c": "lx"},
            },
            {
                "op": "map",
                "xs": {"a": "xs"},
                "body": {"ops": [_fn("ghost_map:bbbbbbbb", ["a"], ["m"])], "outputs": ["m"]},
                "out": ["mx"],
            },
        ],
        "outputs": ["lx", "mx"],
    }
    with pytest.raises(MissingFunctionsError) as nested_exc:
        execute_dag(
            nested_miss,
            inputs={"hx": x, "hxs": jnp.stack([x, x])},
            bindings={"toy": toy},
            fn_cache=fresh_cache,
            stage_cache=spy,
        )
    assert nested_exc.value.missing_functions == ("ghost_loop:aaaaaaaa", "ghost_map:bbbbbbbb")
    assert len(fresh_cache) == 0
    assert fresh_cache.compile_count == 0


def test_ad_validation_guards_unused_wrt_identity_and_vjp_budget() -> None:
    toy = _ToyStages(binding="toy", seed=70)
    fn_cache, spy = ir.FunctionCache(), _SpyStageCache()
    x = jax.random.normal(jax.random.key(71), (4,))
    s0 = jnp.array(1.5, dtype=jnp.float32)
    key0 = jax.random.key(72)
    sum_fn = ir.trace(lambda v: jnp.sum(v * v), name="sum_sq")(x)
    id_fn = ir.trace(lambda v: v + 1.0, name="add1")(x)
    multi_fn = ir.trace(lambda v: (v * 2.0, v * 3.0, jnp.arange(4, dtype=jnp.int32)), name="multi_out")(x)

    # 1. Disconnected unused CallStageOp output in grad_wrt returns exact zeros_like (no KeyError).
    res_unused = execute_dag(
        {
            "ir_version": 1,
            "inputs": {"x": "hx"},
            "ops": [
                _st("encode", {"x": "x"}, {"h": "h1"}),
                _st("step", {"h": "h1"}, {"h": "h2", "aux": "dead_aux"}),
                _fn(sum_fn, ["h2"], ["loss"]),
            ],
            "outputs": ["loss"],
            "grad_of": "loss",
            "grad_wrt": ["dead_aux", "x"],
        },
        inputs={"hx": x},
        bindings={"toy": toy},
        fn_cache=fn_cache,
        stage_cache=spy,
    )
    np.testing.assert_array_equal(res_unused.grads["dead_aux"], jnp.zeros_like(x))

    # 2. Identity grad_of == grad_wrt (0 ops) and supports_vjp=False blocking AD.
    res_id = execute_dag(
        {"ir_version": 1, "inputs": {"s": "hs"}, "ops": [], "outputs": ["s"], "grad_of": "s", "grad_wrt": ["s"]},
        inputs={"hs": s0},
        bindings={"toy": toy},
        fn_cache=fn_cache,
        stage_cache=spy,
    )
    np.testing.assert_allclose(res_id.grads["s"], jnp.ones_like(s0))

    spy.calls.clear()
    res_nd = execute_dag(
        {
            "ir_version": 1,
            "inputs": {"x": "hx"},
            "ops": [_st("non_diff", {"h": "x"}, {"y": "y"}), _fn(sum_fn, ["y"], ["loss"])],
            "outputs": ["loss"],
            "grad_of": "loss",
            "grad_wrt": ["x"],
        },
        inputs={"hx": x},
        bindings={"toy": toy},
        fn_cache=fn_cache,
        stage_cache=spy,
    )
    assert spy.calls == [("fwd_fast", "non_diff")]
    np.testing.assert_array_equal(res_nd.grads["x"], jnp.zeros_like(x))

    # 3. Validation errors: invalid grad_of, invalid cotangents, prng_key grad_wrt, OpaqueHandle in CallFn/Map.
    emb_op = _st("encode", {"x": "x"}, {"embedded": "emb"})
    map_emb = {"op": "map", "xs": {"e": "emb"}, "body": {"ops": [], "outputs": ["e"]}, "out": ["me"]}
    for bad_dag, bad_in, pat in [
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
        (_dag({"x": "hx"}, [emb_op, map_emb], outputs=["me"]), {"hx": x}, "OpaqueHandle"),
    ]:
        with pytest.raises(ValueError, match=pat):
            execute_dag(bad_dag, inputs=bad_in, bindings={"toy": toy}, fn_cache=fn_cache, stage_cache=spy)

    # 4. Multi-output CallFnOp AD with partial cotangents & mixed float/non-float outputs.
    res_multi = execute_dag(
        _dag(
            {"x": "hx"},
            [_fn(multi_fn, ["x"], ["a", "b_unused", "idx_out"]), _fn(sum_fn, ["a"], ["loss"])],
            outputs=["loss", "idx_out"],
            grad_of="loss",
            grad_wrt=["x"],
        ),
        inputs={"hx": x},
        bindings={"toy": toy},
        fn_cache=fn_cache,
        stage_cache=spy,
    )
    np.testing.assert_allclose(res_multi.grads["x"], 8.0 * x, atol=1e-5)

    # 5. max_saved_vjp_stages=0 (all remat) and global budget max_saved_vjp_stages=1 inside a 4-iter active LoopOp.
    loop_4 = {
        "ir_version": 1,
        "inputs": {"x": "hx"},
        "ops": [
            {
                "op": "loop",
                "max_iters": 4,
                "carry": {"c": "x"},
                "carry_next": {"c": "cn"},
                "body": {"ops": [_st("step", {"h": "c"}, {"h": "cn"})]},
                "out": {"c": "xf"},
            },
            _fn(sum_fn, ["xf"], ["loss"]),
        ],
        "outputs": ["loss"],
        "grad_of": "loss",
        "grad_wrt": ["x"],
    }
    f_step = toy.stage_callable("step")

    def ref_4(xin: jax.Array) -> jax.Array:
        c = xin
        for _ in range(4):
            c = f_step({"h": c})["h"]
        return jnp.sum(c * c)

    ref_g4 = jax.grad(ref_4)(x)
    spy.calls.clear()
    res_b0 = execute_dag(
        loop_4, inputs={"hx": x}, bindings={"toy": toy}, fn_cache=fn_cache, stage_cache=spy, max_saved_vjp_stages=0
    )
    assert [k for k, _ in spy.calls if k == "fwd_with_res"] == []
    assert [k for k, _ in spy.calls if k == "remat_vjp"] == ["remat_vjp"] * 4
    np.testing.assert_allclose(res_b0.grads["x"], ref_g4, atol=1e-5)

    spy.calls.clear()
    res_b1 = execute_dag(
        loop_4, inputs={"hx": x}, bindings={"toy": toy}, fn_cache=fn_cache, stage_cache=spy, max_saved_vjp_stages=1
    )
    assert [k for k, _ in spy.calls if k == "fwd_with_res"] == ["fwd_with_res"]
    assert [k for k, _ in spy.calls if k == "bwd_from_res"] == ["bwd_from_res"]
    assert [k for k, _ in spy.calls if k == "remat_vjp"] == ["remat_vjp"] * 3
    np.testing.assert_allclose(res_b1.grads["x"], ref_g4, atol=1e-5)


def test_loop_iter0_stop_best0_overwritten_carry_and_nondivisible_map_edge_cases() -> None:
    toy = _ToyStages(binding="toy", seed=80)
    fn_cache, spy = ir.FunctionCache(), _SpyStageCache()
    x = jax.random.normal(jax.random.key(81), (4,))
    sum_fn = ir.trace(lambda v: jnp.sum(v * v), name="sum_e")(x)

    # 1. LoopOp breaking at iter 0 (stop_if=True) + track_best picking iter 0 with history under outer AD.
    iter0_fn = ir.trace(lambda c: (c * 2.0, jnp.sum(c * c), jnp.bool_(True)), name="stop_iter0")(x)
    agg1_fn = ir.trace(lambda hf, hist: jnp.sum(hf * hf) + 0.5 * jnp.sum(hist), name="agg_1")(x, jnp.zeros((1, 4)))
    res_i0 = execute_dag(
        {
            "ir_version": 1,
            "inputs": {"x": "hx"},
            "ops": [
                {
                    "op": "loop",
                    "max_iters": 5,
                    "carry": {"c": "x"},
                    "carry_next": {"c": "cn"},
                    "body": {"ops": [_fn(iter0_fn, ["c"], ["cn", "sc", "done"])]},
                    "stop_if": "done",
                    "track_best": {"var": "sc", "mode": "min"},
                    "history": ["cn"],
                    "out": {"c": "best_c", "cn": "hist_c"},
                },
                _fn(agg1_fn, ["best_c", "hist_c"], ["loss"]),
            ],
            "outputs": ["hist_c"],
            "grad_of": "loss",
            "grad_wrt": ["x"],
        },
        inputs={"hx": x},
        bindings={"toy": toy},
        fn_cache=fn_cache,
        stage_cache=spy,
    )
    assert res_i0.outputs["hist_c"].shape == (1, 4)
    np.testing.assert_allclose(res_i0.grads["x"], 8.0 * x + jnp.ones_like(x), atol=1e-5)

    # 2. LoopOp overwriting carry with non-diff stage avoids spurious fwd_with_res.
    spy.calls.clear()
    res_ow = execute_dag(
        {
            "ir_version": 1,
            "inputs": {"x": "hx"},
            "ops": [
                {
                    "op": "loop",
                    "max_iters": 2,
                    "carry": {"c": "x"},
                    "carry_next": {"c": "cn"},
                    "body": {"ops": [_st("non_diff", {"h": "c"}, {"y": "cn"})]},
                    "out": {"c": "xf"},
                },
                _fn(sum_fn, ["xf"], ["loss"]),
            ],
            "outputs": ["loss"],
            "grad_of": "loss",
            "grad_wrt": ["x"],
        },
        inputs={"hx": x},
        bindings={"toy": toy},
        fn_cache=fn_cache,
        stage_cache=spy,
    )
    assert spy.calls == [("fwd_fast", "non_diff"), ("fwd_fast", "non_diff")]
    np.testing.assert_array_equal(res_ow.grads["x"], jnp.zeros_like(x))

    # 3. MapOp AD with non-divisible N=5, microbatch_size=2 using variable-batch stage + invalid chunk output check.
    xs5 = jax.random.normal(jax.random.key(82), (5, 4))
    sum5_fn = ir.trace(lambda y: jnp.sum(y * y), name="sum5")(xs5)
    res_mb5 = execute_dag(
        {
            "ir_version": 1,
            "inputs": {"X": "hX"},
            "ops": [
                {
                    "op": "map",
                    "xs": {"xc": "X"},
                    "microbatch_size": 2,
                    "body": {"ops": [_st("batch_step", {"h": "xc"}, {"h": "yc"})], "outputs": ["yc"]},
                    "out": ["Y"],
                },
                _fn(sum5_fn, ["Y"], ["loss"]),
            ],
            "outputs": ["Y", "loss"],
            "grad_of": "loss",
            "grad_wrt": ["X"],
        },
        inputs={"hX": xs5},
        bindings={"toy": toy},
        fn_cache=fn_cache,
        stage_cache=spy,
    )
    f_bstep = toy.stage_callable("batch_step")
    ref_g5 = jax.grad(lambda z: jnp.sum(f_bstep({"h": z})["h"] ** 2))(xs5)
    np.testing.assert_allclose(res_mb5.grads["X"], ref_g5, atol=1e-5, rtol=1e-5)

    bad_chunk_fn = ir.trace(lambda xc: jnp.sum(xc), name="bad_chunk_scalar")(xs5[:2])
    with pytest.raises(ValueError, match="ndim >= 1"):
        execute_dag(
            {
                "ir_version": 1,
                "inputs": {"X": "hX"},
                "ops": [
                    {
                        "op": "map",
                        "xs": {"xc": "X"},
                        "microbatch_size": 2,
                        "body": {"ops": [_fn(bad_chunk_fn, ["xc"], ["sc"])], "outputs": ["sc"]},
                        "out": ["Y"],
                    }
                ],
                "outputs": ["Y"],
            },
            inputs={"hX": xs5[:4]},
            bindings={"toy": toy},
            fn_cache=fn_cache,
            stage_cache=spy,
        )
