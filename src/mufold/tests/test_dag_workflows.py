"""End-to-end workflow parity & SDK tests for ``mufold.dag`` (fixture-free synthetic Boltz-2 + dummy stages)."""

import gc
import subprocess
import sys
from collections.abc import Callable, Hashable, Mapping
from pathlib import Path
from typing import Any, Protocol, TypedDict, cast, overload

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mufold.dag as dag
from mufold.dag import Handle, LocalBackend, Session
from mufold.dag_exec import execute_dag
from mufold.design.structure import BinderTargetContact, structure_output_from_metadata
from mufold.ir.decode import FunctionCache
from mufold.ir.schema import CallStageOp, DagIR
from mufold.models.boltz2.design import BoltzDesignLoss
from mufold.models.boltz2.stages import Boltz2Stages, Boltz2StagesProxy
from mufold.models.boltz2.tests.test_stages import _synthetic_job, _synthetic_model
from mufold.nn.precision import Precision
from mufold.stages import OpaqueHandle, PortSpec, StageExecutorCache, StageSpec, unwrap_opaque


@pytest.fixture(scope="module")
def boltz2_stages() -> Boltz2Stages:
    return Boltz2Stages(_synthetic_model(), _synthetic_job(), precision="fp32", kernel="xla", binding="fold")


def test_between_recycle_pair_edit_sample_confidence_and_dce(boltz2_stages: Boltz2Stages) -> None:
    """Plain JAX pair edit -> trunk -> sample -> confidence with logit DCE & JSON roundtrip."""
    with Session.local(boltz2_stages) as session:
        fold = session.stage_proxy
        init = session.initial_handles()
        key = jax.random.key(42)
        pair_bias = 0.05 * jax.random.normal(jax.random.key(7), (8, 8, 8))

        def workflow(emb: Any, bias: Any, sample_key: Any, *, keep_logits: bool = False) -> tuple[Any, Any]:
            t1 = fold.trunk_step(embedded=emb)
            t2 = fold.trunk_step(s=t1["s"], z=t1["z"] + 0.5 * jnp.tanh(bias), embedded=emb)
            coords = fold.sample(s=t2["s"], z=t2["z"], embedded=emb, key=sample_key, num_samples=2, steps=2)["coords"]
            conf = fold.confidence(s=t2["s"], z=t2["z"], embedded=emb, coords=coords, keep_logits=keep_logits)
            return conf["plddt_token"], conf["ptm"]

        for keep_logits in (False, True):
            traced = session.trace(workflow, fetch=True)(init["embedded"], pair_bias, key, keep_logits=keep_logits)
            assert DagIR.model_validate_json(traced.dag_ir.model_dump_json(exclude_none=True)) == traced.dag_ir
            conf_ops = [op for op in traced.dag_ir.ops if isinstance(op, CallStageOp) and op.stage == "confidence"]
            assert len(conf_ops) == 1
            assert set(conf_ops[0].out) == {"plddt_token", "ptm"}

        plddt_dag, ptm_dag = session.run(workflow, fetch=True)(init["embedded"], pair_bias, key, keep_logits=False)

    emb_ref = boltz2_stages.initial_handles()["embedded"]
    f_trunk = boltz2_stages.stage_callable("trunk_step")
    f_sample = boltz2_stages.stage_callable("sample", params={"num_samples": 2, "steps": 2})
    f_conf = boltz2_stages.stage_callable("confidence", params={"keep_logits": False})
    t1_ref = f_trunk({"embedded": emb_ref})
    t2_ref = f_trunk({"s": t1_ref["s"], "z": t1_ref["z"] + 0.5 * jnp.tanh(pair_bias), "embedded": emb_ref})
    coords_ref = f_sample({"s": t2_ref["s"], "z": t2_ref["z"], "embedded": emb_ref, "key": key})["coords"]
    conf_ref = f_conf({"s": t2_ref["s"], "z": t2_ref["z"], "embedded": emb_ref, "coords": coords_ref})

    np.testing.assert_allclose(plddt_dag, np.asarray(conf_ref["plddt_token"]), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(ptm_dag, np.asarray(conf_ref["ptm"]), atol=1e-4, rtol=1e-4)


def test_soft_sequence_binder_design_map_and_grad_parity(boltz2_stages: Boltz2Stages) -> None:
    """Soft-sequence ``embed_sequence -> trunk_step -> confidence`` inside ``dag.map`` + ``dag.value_and_grad``."""
    binder_rows = np.array([0, 1, 2, 3], dtype=np.int32)
    batch_probs = jax.nn.softmax(jax.random.normal(jax.random.key(19), (2, 4, 20)), axis=-1)
    coords = 3.5 * jax.random.normal(jax.random.key(23), (1, 32, 3))
    w_plddt = jax.random.normal(jax.random.key(29), (1, 8))
    w_disto = jax.random.normal(jax.random.key(31), (8, 8, 64))

    with jax.default_matmul_precision("highest"):
        with Session.local(boltz2_stages) as session:
            fold = session.stage_proxy

            def design_loss(res_probs: Any, x_coords: Any) -> jax.Array:
                emb = fold.embed_sequence(
                    res_probs=res_probs, rows=tuple(binder_rows.tolist()), straight_through=("residues",)
                )["embedded"]
                t = fold.trunk_step(embedded=emb, recycles=1, remat=True, fast_inference=False)
                conf = fold.confidence(
                    s=t["s"],
                    z=t["z"],
                    embedded=emb,
                    coords=x_coords,
                    distogram_logits=t["distogram_logits"],
                    keep_logits=False,
                    remat=True,
                    fast_inference=False,
                )
                return jnp.sum(t["distogram_logits"] * w_disto) + jnp.sum(conf["plddt_token"] * w_plddt)

            losses_dag, grads_dag = session.run(
                lambda bp, x_c: dag.map(dag.value_and_grad(lambda p: design_loss(p, x_c)), microbatch_size=1)(bp),
                fetch=True,
            )(batch_probs, coords)

        design = BoltzDesignLoss(
            boltz2_stages.model,
            boltz2_stages.job.features,
            binder_rows,
            output_loss=BinderTargetContact(),
            recycling_steps=0,
            kernel="xla",
            trunk_precision="fp32",
            remat=True,
            straight_through=("residues",),
        )

        def ref_loss(p: jax.Array) -> jax.Array:
            feats, trunk = design.trunk(p, key=jax.random.key(0))
            conf = boltz2_stages.model.confidence(
                feats, trunk, coords, kernel="xla", remat=True, padded=False, keep_pair_logits=False
            )
            return jnp.sum(trunk.pdistogram * w_disto) + jnp.sum(conf["plddt"] * w_plddt)

        ref_losses, ref_grads = jax.vmap(jax.value_and_grad(ref_loss))(batch_probs)
    np.testing.assert_allclose(losses_dag, np.asarray(ref_losses), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(grads_dag, np.asarray(ref_grads), atol=1e-4, rtol=1e-4)


def test_guided_diffusion_rollout_and_denoise_vjp(boltz2_stages: Boltz2Stages) -> None:
    """Guided diffusion via ``dag.loop(denoise + jax.grad(potential))`` and ``dag.value_and_grad`` on ``denoise``."""
    target_coords = 2.0 * jax.random.normal(jax.random.key(51), (1, 32, 3))
    x0 = 3.0 * jax.random.normal(jax.random.key(53), (1, 32, 3))
    sigmas = jnp.array([2.0, 1.0, 0.5], dtype=jnp.float32)

    def potential(coords: jax.Array) -> jax.Array:
        return jnp.mean(jnp.square(coords - target_coords))

    with Session.local(boltz2_stages) as session:
        fold = session.stage_proxy
        init = session.initial_handles()

        def guided_rollout(s: Any, z: Any, emb: Any, x_init: Any) -> tuple[Any, Any]:
            diff_ctx = fold.prepare_diffusion(s=s, z=z, embedded=emb)["diff_ctx"]

            def step(carry: Any) -> tuple[Any, dict[str, jax.Array]]:
                x, idx = carry
                sigma = jax.lax.dynamic_slice(sigmas, (idx,), (1,))
                x_den = fold.denoise(diff_ctx=diff_ctx, x_noisy=x, sigma=sigma)["x_denoised"]
                return (x_den - jnp.float32(0.25) * jax.grad(potential)(x_den), idx + jnp.int32(1)), {
                    "energy": potential(x_den)
                }

            (x_final, _), hist = dag.loop(step, (x_init, jnp.int32(0)), max_iters=3)
            return x_final, hist["energy"]

        x_final_dag, energies_dag = session.run(guided_rollout, fetch=True)(
            init["s_init"], init["z_init"], init["embedded"], x0
        )

        def denoise_grad(s: Any, z: Any, emb: Any, x_noisy: Any) -> tuple[Any, Any]:
            diff_ctx = fold.prepare_diffusion(s=s, z=z, embedded=emb)["diff_ctx"]
            return dag.value_and_grad(
                lambda xn: potential(
                    fold.denoise(diff_ctx=diff_ctx, x_noisy=xn, sigma=jnp.array([1.2], jnp.float32))["x_denoised"]
                )
            )(x_noisy)

        val_dag, gx_dag = session.run(denoise_grad, fetch=True)(init["s_init"], init["z_init"], init["embedded"], x0)

    raw_init = boltz2_stages.initial_handles()
    ctx_ref = boltz2_stages.stage_callable("prepare_diffusion")(
        {"s": raw_init["s_init"], "z": raw_init["z_init"], "embedded": raw_init["embedded"]}
    )["diff_ctx"]
    f_den = boltz2_stages.stage_callable("denoise")

    x_ref, ref_energies = x0, []
    for i in range(3):
        x_den_r = f_den({"diff_ctx": ctx_ref, "x_noisy": x_ref, "sigma": sigmas[i : i + 1]})["x_denoised"]
        ref_energies.append(float(potential(x_den_r)))
        x_ref = x_den_r - jnp.float32(0.25) * jax.grad(potential)(x_den_r)

    np.testing.assert_allclose(x_final_dag, np.asarray(x_ref), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(energies_dag, np.array(ref_energies, dtype=np.float32), atol=1e-4, rtol=1e-4)

    ref_val, ref_gx = jax.value_and_grad(
        lambda xn: potential(
            f_den({"diff_ctx": ctx_ref, "x_noisy": xn, "sigma": jnp.array([1.2], jnp.float32)})["x_denoised"]
        )
    )(x0)
    np.testing.assert_allclose(val_dag, np.asarray(ref_val), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(gx_dag, np.asarray(ref_gx), atol=1e-4, rtol=1e-4)


def test_retry_opaque_guards_affinity_cleanup_and_lazy_import(boltz2_stages: Boltz2Stages) -> None:
    """Verify MissingFunctionsError retry, OpaqueToken guards, affinity stage, cleanup, and lazy import."""
    backend = LocalBackend(boltz2_stages)
    with Session(backend) as session:
        fold = session.stage_proxy
        init = session.initial_handles()
        x_h = session.put(jnp.ones((8, 8, 8), jnp.float32))
        assert len(backend.handle_ids) == 4

        def scaled_disto(z: Any, dz: Any) -> Any:
            return fold.distogram(z=z + jnp.float32(0.1) * dz)["distogram_logits"]

        out1 = session.run(scaled_disto, fetch=True)(init["z_init"], x_h)
        assert backend.fn_cache.compile_count == 1
        assert session.trace(scaled_disto)(init["z_init"], x_h).dag_ir.functions is None

        # Evicting FunctionCache mid-session triggers transparent 1-shot retry and re-warms cache.
        backend.fn_cache.clear()
        out2 = session.run(scaled_disto, fetch=True)(init["z_init"], x_h)
        np.testing.assert_allclose(out2, out1, atol=1e-6, rtol=1e-6)
        assert backend.fn_cache.compile_count == 2
        assert session.trace(scaled_disto)(init["z_init"], x_h).dag_ir.functions is None

    assert backend.handle_ids == ()

    other = Boltz2Stages(boltz2_stages.model, boltz2_stages.job, precision="fp32", kernel="xla", binding="conf")
    with Session.local({"fold": boltz2_stages, "conf": other}) as multi:
        fold_b, conf_b = multi["fold"], multi["conf"]
        emb_h = multi.initial_handles("fold")["embedded"]
        assert isinstance(emb_h, Handle)
        assert emb_h.is_opaque
        bad_traces: list[tuple[type[Exception], str | None, Callable[[Any], Any]]] = [
            (TypeError, None, lambda e: e + 1.0),
            (TypeError, None, lambda e: jnp.add(e, 1.0)),
            (ValueError, "opaque handle", lambda e: jax.tree.map(lambda x: x + 1.0, e)),
            (ValueError, "does not accept an opaque handle", lambda e: fold_b.distogram(z=e)),
            (ValueError, "cross-binding opaque handle", lambda e: conf_b.trunk_step(embedded=e)),
            (ValueError, "unknown port or parameter", lambda e: fold_b.trunk_step(emb=e)),
        ]
        for exc, pat, bad_fn in bad_traces:
            with pytest.raises(exc, match=pat):
                multi.trace(bad_fn)(emb_h)

    aff_stages = Boltz2Stages(_synthetic_model(with_affinity=True), boltz2_stages.job, precision="fp32", kernel="xla")
    with Session.local(aff_stages) as aff_sess:
        ai = aff_sess.initial_handles()
        aff_dag = aff_sess.run(
            lambda s, z, e, c: aff_sess.stage_proxy.affinity(s=s, z=z, embedded=e, coords=c), fetch=True
        )(ai["s_init"], ai["z_init"], ai["embedded"], jnp.zeros((1, 32, 3), jnp.float32))
        assert aff_dag["affinity_pred_value"].shape == ()
        assert aff_dag["affinity_probability_binary"].shape == ()

    src_root = str(Path(dag.__file__).resolve().parents[1])
    code = (
        f"import sys; sys.path.insert(0, {src_root!r}); import mufold; "
        "eager = [m for m in sys.modules if m in ('jax', 'equinox') or m.startswith(('jax.', 'equinox.'))]; "
        "assert not eager, f'import mufold eagerly loaded {eager}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_combinators_jit_aliasing_and_kwargs_edge_cases(boltz2_stages: Boltz2Stages) -> None:
    """Cover grad multi-argnums/aliasing, map axes/microbatch/guards, loop no-aux/stop-history, @jax.jit, kwargs."""
    with Session.local(boltz2_stages) as session:
        backend = session.backend
        assert isinstance(backend, LocalBackend)
        fold = session.stage_proxy
        init = session.initial_handles()
        z_h, emb_h = init["z_init"], init["embedded"]
        dz_h = session.put(0.05 * jax.random.normal(jax.random.key(61), (8, 8, 8)))

        def grad_fn(a: Any, b: Any) -> Any:
            def f(x: Any, y: Any) -> tuple[jax.Array, jax.Array]:
                t = fold.trunk_step(embedded=emb_h, fast_inference=False)
                d = fold.distogram(z=t["z"] + x + y)["distogram_logits"]
                return jnp.sum(jnp.square(d)), jnp.mean(d)

            return dag.grad(f, argnums=(0, 1), has_aux=True)(a, b)

        (ga, gb), aux_mean = session.run(grad_fn, fetch=True, release=[dz_h])(dz_h, dz_h)
        assert dz_h.id not in backend.handle_ids
        assert aux_mean.shape == ()
        np.testing.assert_allclose(ga, gb, atol=1e-5, rtol=1e-5)

        xs = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
        mapped_neg = session.run(
            lambda arr, sc: dag.map(lambda col, s: col * s + 1.0, in_axes=(-1, None), microbatch_size=1)(arr, sc),
            fetch=True,
        )(xs, jnp.array(2.0, dtype=jnp.float32))
        np.testing.assert_allclose(mapped_neg, np.asarray(xs.T * 2.0 + 1.0), atol=1e-6)

        batch_in = jnp.arange(12, dtype=jnp.float32).reshape(4, 3)
        np.testing.assert_allclose(
            session.run(lambda b: dag.map(lambda c: c * 3.0, in_axes=0, microbatch_size=2)(b), fetch=True)(batch_in),
            np.asarray(batch_in * 3.0),
            atol=1e-6,
        )

        d_in = {"a": jnp.arange(6, dtype=jnp.float32).reshape(3, 2), "b": jnp.array(10.0, jnp.float32)}
        np.testing.assert_allclose(
            session.run(lambda d: dag.map(lambda x: x["a"] + x["b"], in_axes={"a": 0, "b": None})(d), fetch=True)(d_in),
            np.asarray(d_in["a"] + 10.0),
            atol=1e-6,
        )

        x_end, c_end = session.run(
            lambda x, c: dag.loop(lambda carry: (carry[0] + carry[1], carry[1]), (x, c), max_iters=4), fetch=True
        )(jnp.float32(1.0), jnp.float32(2.5))
        np.testing.assert_allclose((x_end, c_end), (11.0, 2.5), atol=1e-6)

        @jax.jit
        def jitted_disto(z: Any) -> Any:
            return fold.distogram(z=z)["distogram_logits"]

        f_disto = boltz2_stages.stage_callable("distogram")
        z_init_ref = boltz2_stages.initial_handles()["z_init"]
        np.testing.assert_allclose(
            session.run(jitted_disto, fetch=True)(z_h),
            np.asarray(f_disto({"z": z_init_ref})["distogram_logits"]),
            atol=1e-5,
            rtol=1e-5,
        )

        z_probe = session.put(0.1 * jax.random.normal(jax.random.key(71), (8, 8, 8)))
        g_isolated = session.run(
            lambda x: dag.grad(
                lambda z_v: (
                    jnp.sum(fold.distogram(z=z_v)["distogram_logits"])
                    + jnp.sum(fold.distogram(z=z_probe)["distogram_logits"])
                )
            )(x),
            fetch=True,
        )(z_probe)
        g_ref = jax.grad(lambda z_v: jnp.sum(f_disto({"z": z_v})["distogram_logits"]))(
            jnp.asarray(session.fetch(z_probe))
        )
        np.testing.assert_allclose(g_isolated, np.asarray(g_ref), atol=1e-4, rtol=1e-4)

        def kw_workflow(*, z: Any, dz: Any, scale: float = 1.0) -> Any:
            return fold.distogram(z=z + jnp.float32(scale) * dz)["distogram_logits"]

        dz_np = np.full((8, 8, 8), 0.02, dtype=np.float32)
        assert len(session.trace(kw_workflow, fetch=True)(z=z_h, dz=dz_np, scale=0.5).dag_ir.inputs) == 2
        np.testing.assert_allclose(
            session.run(kw_workflow, fetch=True)(z=z_h, dz=dz_np, scale=0.5),
            np.asarray(f_disto({"z": z_init_ref + 0.5 * jnp.asarray(dz_np)})["distogram_logits"]),
            atol=1e-5,
            rtol=1e-5,
        )

        invalid_cases: list[tuple[type[Exception], str, Callable[[], Any]]] = [
            (
                ValueError,
                "cannot return an OpaqueToken",
                lambda: session.trace(lambda x, e: dag.map(lambda _, ei: ei, in_axes=(0, None))(x, e))(
                    jnp.ones((2, 3)), emb_h
                ),
            ),
            (
                ValueError,
                "does not evenly divide",
                lambda: session.trace(lambda x: dag.map(lambda c: c * 2.0, in_axes=0, microbatch_size=2)(x))(
                    jnp.ones((5, 3))
                ),
            ),
            (
                ValueError,
                "dynamic runtime length",
                lambda: session.trace(
                    lambda x: jnp.sum(
                        dag.loop(lambda c: (c + 1.0, {"val": c, "stop": c > 2.0}), x, max_iters=5)[1]["val"]
                    )
                )(jnp.float32(0.0)),
            ),
            (
                ValueError,
                "aliased OpaqueToken",
                lambda: session.trace(
                    lambda e: dag.grad(
                        lambda e1, e2: (
                            jnp.sum(fold.trunk_step(embedded=e1)["s"]) + jnp.sum(fold.trunk_step(embedded=e2)["s"])
                        ),
                        argnums=(0, 1),
                    )(e, e)
                )(emb_h),
            ),
            (TypeError, "ShapeDtypeStruct", lambda: backend.put(jax.ShapeDtypeStruct((2, 2), jnp.float32))),
        ]
        for exc, pat, fn_bad in invalid_cases:
            with pytest.raises(exc, match=pat):
                fn_bad()


class _DummyGenericStages:
    """Non-protein ``ModelStages`` testing ``PortSpec.default_initial`` and generic DAG ergonomics."""

    model_id: str = "dummy_generic"
    precision: Precision = "fp32"

    def __init__(self, binding: str = "mdl") -> None:
        self.binding = binding
        self.bucket_key: Hashable = ("dummy", 4)
        self._init_bias = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)

    def stages(self) -> dict[str, StageSpec]:
        return {
            "apply": StageSpec(
                "apply",
                args=(
                    PortSpec("x", shape=(4,), dtype="f32", differentiable=True),
                    PortSpec("ctx", opaque=True, opaque_kind="ctx", differentiable=True, default_initial=True),
                    PortSpec("gain", shape=(4,), dtype="f32", differentiable=True, default_initial=True),
                ),
                out=(PortSpec("y", shape=(4,), dtype="f32", differentiable=True),),
                default_params={"alpha": 1.0, "mode": "add"},
            ),
            "scale_only": StageSpec(
                "scale_only",
                args=(PortSpec("x", shape=(4,), dtype="f32", differentiable=True),),
                out=(PortSpec("y", shape=(4,), dtype="f32", differentiable=True),),
                default_params={"alpha": 1.0},
            ),
        }

    def stage_callable(
        self, name: str, *, params: Mapping[str, Any] | None = None
    ) -> Callable[[dict[str, Any]], dict[str, Any]]:
        cfg = {**self.stages()[name].default_params, **(params or {})}
        alpha, mode, binding = float(cfg["alpha"]), str(cfg.get("mode", "add")), self.binding

        def run(args: dict[str, Any]) -> dict[str, Any]:
            if name == "scale_only":
                return {"y": args["x"] * jnp.float32(alpha)}
            bias = unwrap_opaque(args["ctx"], kind="ctx", binding=binding)
            base = (args["x"] + bias) if mode == "add" else (args["x"] * bias)
            return {"y": base * args["gain"] * jnp.float32(alpha)}

        return run

    def initial_handles(self) -> dict[str, Any]:
        return {
            "ctx": OpaqueHandle("ctx", self.binding, self._init_bias),
            "gain": jnp.array([0.5, 1.0, 1.5, 2.0], dtype=jnp.float32),
        }

    def metadata(self) -> dict[str, Any]:
        return {"kind": "dummy"}


def test_model_agnostic_ergonomics_gc_reclamation_and_session_guards(boltz2_stages: Boltz2Stages) -> None:
    """Verify eager/traced ``StageBinding``, ``with_options``, closures, GC piggyback & pre-op release, and guards."""
    dummy = _DummyGenericStages()
    with pytest.raises(RuntimeError, match="detached"):
        Handle(id="h_det", shape=(), dtype="f32").fetch()

    with Session.local(dummy) as session:
        backend = session.backend
        assert isinstance(backend, LocalBackend)
        mdl = session.stage_proxy

        x0 = jnp.array([2.0, 1.0, 0.0, -1.0], dtype=jnp.float32)
        exp_default = (x0 + dummy._init_bias) * jnp.array([0.5, 1.0, 1.5, 2.0])
        y_traced = session.run(lambda x: mdl.apply(x=x)["y"], fetch=True)(x0)
        y_eager = mdl.apply(x=x0)["y"]
        assert isinstance(y_eager, Handle)
        np.testing.assert_allclose(y_eager.fetch(), exp_default, atol=1e-6)
        np.testing.assert_allclose(y_traced, exp_default, atol=1e-6)
        np.testing.assert_allclose(
            mdl.apply(x=x0, gain=jnp.ones((4,), jnp.float32))["y"].fetch(), x0 + dummy._init_bias, atol=1e-6
        )

        mdl_mul = session.binding("mdl", alpha=2.0, mode="mul")
        mdl_chained = mdl_mul.with_options(alpha=3.0)
        np.testing.assert_allclose(mdl_mul.scale_only(x=x0)["y"].fetch(), x0 * 2.0, atol=1e-6)
        np.testing.assert_allclose(
            mdl_mul.apply(x=x0)["y"].fetch(),
            (x0 * dummy._init_bias) * jnp.array([0.5, 1.0, 1.5, 2.0]) * 2.0,
            atol=1e-6,
        )
        np.testing.assert_allclose(mdl_chained.scale_only(x=x0)["y"].fetch(), x0 * 3.0, atol=1e-6)
        np.testing.assert_allclose(mdl_chained.scale_only(x=x0, alpha=5.0)["y"].fetch(), x0 * 5.0, atol=1e-6)
        np.testing.assert_allclose(mdl.scale_only(x=x0)["y"].fetch(), x0, atol=1e-6)
        with mdl.options(alpha=4.0):
            np.testing.assert_allclose(mdl.scale_only(x=x0)["y"].fetch(), x0 * 4.0, atol=1e-6)
        for bad_opt in (lambda: session.binding("mdl", nonexistent_param=1), lambda: mdl.with_options(bad=1)):
            with pytest.raises(ValueError, match="no stage parameter"):
                bad_opt()
        for raw_jax in (
            lambda: jax.jit(lambda x: mdl.scale_only(x=x)["y"])(x0),
            lambda: jax.grad(lambda x: jnp.sum(mdl.scale_only(x=x)["y"]))(x0),
        ):
            with pytest.raises(RuntimeError, match=r"must be traced via session\.run or @session\.fn"):
                raw_jax()

        shift_h = session.put(jnp.array([0.25, -0.5, 1.0, 0.5], dtype=jnp.float32))
        box = {"scale": session.put(jnp.float32(2.0))}
        assert shift_h == Handle(id=shift_h.id, shape=(4,), dtype="f32")
        assert hash(shift_h) == hash(Handle(id=shift_h.id, shape=(4,), dtype="f32"))
        assert np.allclose(shift_h.numpy(), [0.25, -0.5, 1.0, 0.5])
        assert box["scale"].item() == pytest.approx(2.0)

        def helper_shift(v: jax.Array) -> jax.Array:
            # Implicit closure handle rebinding (tested alongside explicit dag.ref() below).
            return (v + cast(Any, shift_h)) * box["scale"]

        @session.fn
        def closure_grad_loop(x_init: Any) -> Any:
            def step(v: Any) -> tuple[Any, dict[str, jax.Array]]:
                loss, g = dag.value_and_grad(lambda u: jnp.sum(jnp.square(mdl.apply(x=helper_shift(u))["y"])))(v)
                return v - jnp.float32(0.01) * g, {"loss": loss}

            return dag.loop(step, x_init, max_iters=2)

        _, hist_h = closure_grad_loop(x0)
        losses = hist_h["loss"].fetch()
        assert losses.shape == (2,)
        assert float(losses[1]) < float(losses[0])

        @session.fn(fetch=True)
        def closure_map(batch_x: Any) -> Any:
            return dag.map(lambda row: helper_shift(row) + mdl.scale_only(x=row)["y"])(batch_x)

        batch = jnp.stack([x0, x0 + 1.0])
        np.testing.assert_allclose(
            closure_map(batch),
            np.asarray((batch + jnp.array([0.25, -0.5, 1.0, 0.5])) * 2.0 + batch),
            atol=1e-5,
        )

        # Canonical Handle identity & initial handles survive GC until session.close().
        init_a, init_b = session.initial_handles(), session.initial_handles()
        assert init_a["ctx"] is init_b["ctx"]
        init_ids = {h.id for h in init_a.values()}
        del init_a, init_b
        gc.collect()
        session.flush_releases()
        assert init_ids <= set(backend.handle_ids)

        keep_h, tmp_h = session.put(jnp.float32(9.0)), session.put(jnp.float32(1.0))
        tmp_id = tmp_h.id
        del tmp_h
        gc.collect()

        seen_releases: list[tuple[str, ...]] = []
        orig_run_dag = backend.run_dag

        def _spy_run_dag(dag: DagIR, *, on_event: Any = None) -> Any:
            seen_releases.append(dag.release)
            return orig_run_dag(dag, on_event=on_event)

        backend.run_dag = _spy_run_dag  # type: ignore[method-assign]
        try:
            _ = mdl.scale_only(x=x0)
        finally:
            backend.run_dag = orig_run_dag  # type: ignore[method-assign]
        assert tmp_id in seen_releases[-1]
        assert tmp_id not in backend.handle_ids
        assert keep_h.id in backend.handle_ids

        tmp2_h = session.put(jnp.float32(2.0))
        tmp2_id = tmp2_h.id
        del tmp2_h
        gc.collect()
        assert tmp2_id in session.flush_releases()
        assert tmp2_id not in backend.handle_ids
        assert keep_h.item() == pytest.approx(9.0)

    for closed_op in (
        lambda: keep_h.fetch(),
        lambda: mdl.scale_only(x=x0),
        lambda: session.put(jnp.float32(1.0)),
        lambda: session.fetch(keep_h),
        lambda: session.run(lambda x: x)(x0),
        lambda: closure_map(batch),
        lambda: session.flush_releases(),
    ):
        with pytest.raises(RuntimeError, match="closed"):
            closed_op()

    with Session.local(dummy) as s1, Session.local(dummy) as s2:
        h1 = s1.put(jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32))
        _ = s2.put(jnp.array([9.0, 9.0, 9.0, 9.0], dtype=jnp.float32))  # collides on handle ID "h_0"
        mdl1, mdl2 = s1.stage_proxy, s2.stage_proxy
        for cross_op in (
            lambda: s2.fetch(h1),
            lambda: s2.release(h1),
            lambda: s2.run(lambda x: x + 1.0, fetch=True)(h1),
            lambda: s2.run(lambda x: x + h1, fetch=True)(x0),
            lambda: mdl2.scale_only(x=h1),
            lambda: s2.run(lambda x: mdl1.scale_only(x=x)["y"], fetch=True)(x0),
            lambda: s2.trace(lambda x: mdl1.scale_only(x=x)["y"])(x0),
        ):
            with pytest.raises(ValueError, match="different Session"):
                cross_op()

        # Closed-over init dict inside grad w.r.t. OpaqueToken: unused dict key must not alias wrt arg.
        init_d = s1.initial_handles()
        val_h, g_ctx_h = s1.run(
            lambda ctx_in: dag.value_and_grad(lambda c: jnp.sum(mdl1.apply(x=x0, ctx=c, gain=init_d["gain"])["y"]))(
                ctx_in
            )
        )(init_d["ctx"])
        assert np.isfinite(val_h.item())
        assert g_ctx_h.is_opaque

    # Pre-op VRAM reclamation: unreferenced release IDs freed before ops; referenced freed after.
    seen_during_op: dict[str, bool] = {}
    store: dict[str, Any] = {
        "h_used": jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32),
        "h_dead": jnp.array([5.0, 6.0, 7.0, 8.0], dtype=jnp.float32),
    }

    class _SpyPreReleaseStages(_DummyGenericStages):
        def stage_callable(
            self, name: str, *, params: Mapping[str, Any] | None = None
        ) -> Callable[[dict[str, Any]], dict[str, Any]]:
            base_fn = super().stage_callable(name, params=params)

            def run(args: dict[str, Any]) -> dict[str, Any]:
                seen_during_op["h_dead_present"] = "h_dead" in store
                seen_during_op["h_used_present"] = "h_used" in store
                return base_fn(args)

            return run

    pre_dag = DagIR.model_validate(
        {
            "ir_version": 1,
            "inputs": {"x": "h_used"},
            "ops": [
                {"op": "call_stage", "binding": "mdl", "stage": "scale_only", "args": {"x": "x"}, "out": {"y": "y"}}
            ],
            "outputs": ["y"],
            "release": ["h_dead", "h_used"],
        }
    )
    res_pre = execute_dag(
        pre_dag,
        inputs=store,
        bindings={"mdl": _SpyPreReleaseStages()},
        fn_cache=FunctionCache(),
        stage_cache=StageExecutorCache(),
    )
    assert res_pre.released == ("h_dead", "h_used")
    assert seen_during_op == {"h_dead_present": False, "h_used_present": True}
    assert not store

    class _NoFastStages(_DummyGenericStages):
        def stages(self) -> dict[str, StageSpec]:
            return {
                "plain": StageSpec(
                    "plain",
                    args=(PortSpec("x", shape=(4,), dtype="f32"),),
                    out=(PortSpec("y", shape=(4,), dtype="f32"),),
                    supports_fast_inference=False,
                )
            }

    with Session.local(_NoFastStages()) as s_nf:
        with pytest.raises(ValueError, match="no stage parameter"):
            s_nf.binding(fast_inference=False)
        with pytest.raises(ValueError, match="no stage parameter"), s_nf.stage_proxy.options(fast_inference=False):
            pass

    meta = boltz2_stages.metadata()
    logits = jnp.zeros((8, 8, 64), dtype=jnp.float32)
    assert structure_output_from_metadata(meta, logits).shared_contact_rows is True
    assert (
        structure_output_from_metadata(
            meta, logits, binder_rows=np.array([0, 1, 2, 3]), target_rows=np.array([4, 5, 6, 7])
        ).shared_contact_rows
        is False
    )


class _DummyOut[T](TypedDict):
    y: T


class _DummyProxy(Protocol):
    @overload
    def scale_only(self, *, x: jax.Array, alpha: float = ...) -> _DummyOut[jax.Array]: ...
    @overload
    def scale_only(self, *, x: Handle, alpha: float = ...) -> _DummyOut[Handle]: ...


class _HandleHolder:
    """Opaque box not walked by ``_bind_closed_handles``, exercising ``dag.ref()`` on raw ``Handle``s."""

    def __init__(self, handle: Handle) -> None:
        self.handle = handle


def test_dag_ref_and_typed_binding(boltz2_stages: Boltz2Stages) -> None:
    """Verify ``dag.ref()`` parity & guards and ``session.binding(..., as_type=...)``."""
    dummy = _DummyGenericStages()
    x0 = jnp.array([1.0, -2.0, 3.0, 0.5], dtype=jnp.float32)

    with Session.local(dummy) as s1, Session.local(dummy) as s2:
        bias_h = s1.put(jnp.array([0.5, 1.5, -1.0, 2.0], dtype=jnp.float32))
        gain_holder = _HandleHolder(s1.put(jnp.array([2.0, 0.5, 1.0, 3.0], dtype=jnp.float32)))
        opaque_h = s1.initial_handles()["ctx"]
        opaque_holder = _HandleHolder(opaque_h)
        other_h = s2.put(jnp.ones((4,), dtype=jnp.float32))
        other_holder = _HandleHolder(other_h)

        # Outside any trace -> RuntimeError.
        with pytest.raises(RuntimeError, match=r"dag\.ref\(\) can only be called inside"):
            dag.ref(bias_h)

        # Typed non-protein binding via as_type + default_options (both eager and traced).
        typed_mdl = s1.binding("mdl", as_type=_DummyProxy, alpha=2.0)
        eager_out = typed_mdl.scale_only(x=bias_h)["y"]
        assert isinstance(eager_out, Handle)
        np.testing.assert_allclose(eager_out.fetch(), np.array([1.0, 3.0, -2.0, 4.0], dtype=np.float32), atol=1e-6)

        @s1.fn(fetch=True)
        def affine_with_ref(x: jax.Array) -> jax.Array:
            shifted = typed_mdl.scale_only(x=x + dag.ref(bias_h))["y"]
            return shifted * dag.ref(gain_holder.handle)

        expected = (
            (x0 + jnp.array([0.5, 1.5, -1.0, 2.0], dtype=jnp.float32))
            * 2.0
            * jnp.array([2.0, 0.5, 1.0, 3.0], dtype=jnp.float32)
        )
        np.testing.assert_allclose(affine_with_ref(x0), np.asarray(expected), atol=1e-6)

        # Opaque handle (both auto-bound OpaqueToken and raw Handle) -> ValueError.
        with pytest.raises(ValueError, match=r"dag\.ref\(\) cannot convert an opaque Handle"):
            s1.trace(lambda x: x + dag.ref(opaque_h))(x0)
        with pytest.raises(ValueError, match=r"dag\.ref\(\) cannot convert an opaque Handle"):
            s1.trace(lambda x: x + dag.ref(opaque_holder.handle))(x0)

        # Cross-session handle (both closed-over and raw Handle) -> ValueError.
        with pytest.raises(ValueError, match="different Session"):
            s1.trace(lambda x: x + dag.ref(other_h))(x0)
        with pytest.raises(ValueError, match="different Session"):
            s1.trace(lambda x: x + dag.ref(other_holder.handle))(x0)

        # Non-Handle value inside trace -> TypeError.
        for bad_val in (x0, "not_a_handle"):
            with pytest.raises(TypeError, match=r"dag\.ref\(\) expected a Handle"):
                s1.trace(lambda x, v=bad_val: x + dag.ref(v))(x0)

    # Typed Boltz-2 proxy via session.binding(..., as_type=Boltz2StagesProxy).
    with Session.local(boltz2_stages) as session:
        fold = session.binding(as_type=Boltz2StagesProxy, fast_inference=False)
        eager_trunk = fold.trunk_step()
        assert isinstance(eager_trunk["z"], Handle)

        @session.fn(fetch=True)
        def traced_disto(s: jax.Array, z: jax.Array) -> jax.Array:
            t = fold.trunk_step(s=s, z=z)
            return fold.distogram(z=t["z"])["distogram_logits"]

        logits = traced_disto(eager_trunk["s"], eager_trunk["z"])
        assert logits.shape == (8, 8, 64)
