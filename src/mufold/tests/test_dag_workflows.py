"""Phase 5 end-to-end workflow parity & SDK tests for ``mufold.dag`` (fixture-free synthetic Boltz-2)."""

import gc
import math
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mufold.dag as dag
from mufold.dag import Handle, LocalBackend, LoopEvent, Session
from mufold.dag_exec import execute_dag
from mufold.design.structure import BinderTargetContact, PairContacts, StructureOutput, structure_output_from_metadata
from mufold.distributions import DistanceDistribution
from mufold.ir.decode import FunctionCache
from mufold.ir.schema import CallStageOp, DagIR
from mufold.models.boltz2.design import BoltzDesignLoss
from mufold.models.boltz2.stages import Boltz2Stages
from mufold.models.boltz2.tests.test_stages import _synthetic_job, _synthetic_model
from mufold.stages import OpaqueHandle, PortSpec, StageExecutorCache, StageSpec, unwrap_opaque
from mufold.steering import (
    _init_params,
    _jsd_distogram,
    _jsd_weights,
    _materialize_offset,
    _opt_step,
)


@pytest.fixture(scope="module")
def boltz2_stages() -> Boltz2Stages:
    return Boltz2Stages(_synthetic_model(), _synthetic_job(), precision="fp32", kernel="xla", binding="fold")


def _build_structure_output(disto_logits: jax.Array, meta: dict[str, Any]) -> StructureOutput:
    n = int(disto_logits.shape[0])
    rows = jnp.arange(n, dtype=jnp.int32)
    return StructureOutput(
        distogram_logits=disto_logits.astype(jnp.float32),
        distogram_bins=jnp.asarray(meta["distogram_bins"], dtype=jnp.float32),
        distogram_boundaries=jnp.asarray(meta["distogram_boundaries"], dtype=jnp.float32),
        full_sequence=jnp.zeros((n, 20), dtype=jnp.float32),
        residue_idx=jnp.asarray(meta["residue_index"], dtype=jnp.int32),
        asym_id=jnp.asarray(meta["asym_id"], dtype=jnp.int32),
        token_mask=jnp.asarray(meta["token_mask"], dtype=jnp.bool_),
        binder_rows=rows,
        target_rows=rows,
        shared_contact_rows=True,
    )


@pytest.mark.parametrize("rank", [None, 2])
def test_steering_round_parity_zero_stage_recompiles_and_warm_fn_reuse(
    boltz2_stages: Boltz2Stages,
    rank: int | None,
) -> None:
    """1-RPC steering round via ``dag.loop`` + ``dag.value_and_grad`` matches local JAX steering exactly."""
    with Session.local(boltz2_stages) as session:
        backend = session.backend
        assert isinstance(backend, LocalBackend)
        fold = session.stage_proxy
        meta = session.metadata()
        init = session.initial_handles()

        # Run 1 unsteered anchor pass to get anchor (s, z) and reference distogram.
        anchor = session.run(lambda emb: fold.trunk_step(embedded=emb, fast_inference=False))(init["embedded"])
        ref_disto = session.fetch(anchor["distogram_logits"])
        ref_probs = jax.nn.softmax(jnp.asarray(ref_disto, jnp.float32), axis=-1)

        tok_mask = np.asarray(meta["token_mask"], dtype=bool)
        asym_id = np.asarray(meta["asym_id"], dtype=np.int32)
        ref_dist = DistanceDistribution(
            logits=np.asarray(ref_disto, dtype=np.float32),
            bins=np.asarray(meta["distogram_bins"], dtype=np.float32),
            boundaries=np.asarray(meta["distogram_boundaries"], dtype=np.float32),
            token_index=np.asarray(meta["residue_index"], dtype=np.int32),
            token_mask=tok_mask,
            asym_id=asym_id,
        )
        jsd_w = jnp.asarray(_jsd_weights(ref_dist, entropy_weighting=True, interchain_weight=0.25))
        pair_mask = jnp.asarray((tok_mask[:, None] & tok_mask[None, :])[..., None])
        param_mask = pair_mask if rank is None else jnp.asarray(tok_mask[:, None, None])

        z0_arr = jnp.asarray(session.fetch(anchor["z"]), dtype=jnp.float32)
        elem_count = jnp.asarray(float(pair_mask.sum()) * z0_arr.shape[-1], dtype=jnp.float32)
        scale = jnp.asarray(0.5, dtype=jnp.float32)
        objective = PairContacts([(0, 4), (1, 5)], cutoff=8.0, target_probability=0.9)

        init_offset = _init_params(z0_arr, jnp.asarray(tok_mask), rank, jax.random.key(11))
        init_m = jax.tree.map(jnp.zeros_like, init_offset)
        init_v = jax.tree.map(lambda p: jnp.zeros((), dtype=jnp.float32), init_offset)
        carry_h = session.put((init_offset, init_m, init_v, jnp.float32(0.0)))

        def make_round_fn(
            *,
            lr: float,
            jsd_weight: float,
            reg_weight: float,
            stop_after: float,
            max_iters: int,
        ):
            def steering_round(s_a: Any, z_a: Any, emb: Any, init_carry: Any) -> Any:
                def loss_fn(offset: Any) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
                    delta = _materialize_offset(offset, pair_mask)
                    t1 = fold.trunk_step(s=s_a, z=z_a + scale * delta, embedded=emb, fast_inference=False)
                    task_loss, metrics = objective(
                        jnp.zeros((len(tok_mask), 20), jnp.float32),
                        _build_structure_output(t1["distogram_logits"], meta),
                        key=jax.random.key(0),
                    )
                    jsd = _jsd_distogram(ref_probs, t1["distogram_logits"], jsd_w)
                    reg = 0.5 * jnp.square(delta).sum() / elem_count
                    total = task_loss + jnp.float32(jsd_weight) * jsd + jnp.float32(reg_weight) * reg
                    sat = objective.margin_satisfied(metrics)
                    return total, (task_loss, jnp.bool_(False) if sat is None else sat)

                def step(carry: Any) -> tuple[Any, dict[str, jax.Array]]:
                    offset, m_buf, v_buf, step_idx = carry
                    (total, (task, sat)), grad_off = dag.value_and_grad(loss_fn, has_aux=True)(offset)
                    step_num = step_idx + jnp.float32(1.0)
                    lr_t = jnp.float32(lr) * (
                        jnp.float32(0.1)
                        + jnp.float32(0.45) * (jnp.float32(1.0) + jnp.cos(jnp.float32(math.pi) * step_idx / max_iters))
                    )
                    new_off, new_m, new_v = _opt_step(
                        offset, grad_off, m_buf, v_buf, param_mask, pair_mask, step_num, lr_t, 3.0
                    )
                    stop = sat | (step_num >= jnp.float32(stop_after))
                    return (new_off, new_m, new_v, step_num), {"total": total, "task": task, "stop": stop}

                return dag.loop(step, init_carry, max_iters=max_iters, track_best=("task", "min"))

            return steering_round

        events: list[LoopEvent] = []
        round1 = make_round_fn(lr=0.08, jsd_weight=0.3, reg_weight=0.05, stop_after=3.0, max_iters=5)
        best_carry_h, hist_h = session.run(round1, on_event=events.append)(
            anchor["s"], anchor["z"], init["embedded"], carry_h
        )
        best_carry_dag = session.fetch(best_carry_h)
        hist_dag = session.fetch(hist_h)

        # Stopped early on iteration 2 (step_num == 3.0) out of max_iters=5.
        assert len(events) == 3
        assert [e.stopped for e in events] == [False, False, True]
        assert all(e.best_score is not None and math.isfinite(e.best_score) for e in events)
        assert hist_dag["task"].shape == (3,)
        assert hist_dag["total"].shape == (3,)

        # Exact numerical parity against a manual local JAX optimization loop.
        trunk_fn = boltz2_stages.stage_callable("trunk_step", params={"fast_inference": False})
        s_ref = jnp.asarray(session.fetch(anchor["s"]), dtype=jnp.float32)
        z_ref = jnp.asarray(session.fetch(anchor["z"]), dtype=jnp.float32)
        emb_ref = boltz2_stages.initial_handles()["embedded"]

        def ref_loss_fn(offset: Any) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            delta = _materialize_offset(offset, pair_mask)
            t1 = trunk_fn({"s": s_ref, "z": z_ref + scale * delta, "embedded": emb_ref})
            task_loss, metrics = objective(
                jnp.zeros((len(tok_mask), 20), jnp.float32),
                _build_structure_output(t1["distogram_logits"], meta),
                key=jax.random.key(0),
            )
            jsd = _jsd_distogram(ref_probs, t1["distogram_logits"], jsd_w)
            reg = 0.5 * jnp.square(delta).sum() / elem_count
            total = task_loss + jnp.float32(0.3) * jsd + jnp.float32(0.05) * reg
            sat = objective.margin_satisfied(metrics)
            return total, (task_loss, jnp.bool_(False) if sat is None else sat)

        ref_off, ref_m, ref_v, ref_step = init_offset, init_m, init_v, jnp.float32(0.0)
        best_score = float("inf")
        best_ref_carry = (ref_off, ref_m, ref_v, ref_step)
        ref_tasks: list[float] = []
        ref_totals: list[float] = []
        for _ in range(5):
            (tot, (tsk, sat)), g = jax.value_and_grad(ref_loss_fn, has_aux=True)(ref_off)
            ref_step_next = ref_step + jnp.float32(1.0)
            lr_t = jnp.float32(0.08) * (
                jnp.float32(0.1) + jnp.float32(0.45) * (jnp.float32(1.0) + jnp.cos(jnp.float32(math.pi) * ref_step / 5))
            )
            ref_off, ref_m, ref_v = _opt_step(ref_off, g, ref_m, ref_v, param_mask, pair_mask, ref_step_next, lr_t, 3.0)
            ref_step = ref_step_next
            ref_tasks.append(float(tsk))
            ref_totals.append(float(tot))
            if float(tsk) < best_score:
                best_score = float(tsk)
                best_ref_carry = (ref_off, ref_m, ref_v, ref_step)
            if bool(sat) or float(ref_step) >= 3.0:
                break

        np.testing.assert_allclose(hist_dag["task"], np.array(ref_tasks, dtype=np.float32), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(hist_dag["total"], np.array(ref_totals, dtype=np.float32), atol=1e-4, rtol=1e-4)
        jax.tree.map(
            lambda a, b: np.testing.assert_allclose(a, np.asarray(b), atol=1e-4, rtol=1e-4),
            best_carry_dag,
            best_ref_carry,
        )

        # Round 2 with tweaked hyperparameters -> 0 stage recompiles AND 0 FunctionIR recompiles (warm FnId reuse)!
        stage_compiles_before = backend.stage_cache.compile_count
        fn_compiles_before = backend.fn_cache.compile_count
        round2 = make_round_fn(lr=0.04, jsd_weight=0.15, reg_weight=0.02, stop_after=2.0, max_iters=5)
        traced_r2 = session.trace(round2)(anchor["s"], anchor["z"], init["embedded"], best_carry_h)
        assert traced_r2.dag_ir.functions is None, "Warm round 2 should reference cached FnIds with zero inline IR"
        _ = session.run(round2, fetch=True)(anchor["s"], anchor["z"], init["embedded"], best_carry_h)
        assert backend.stage_cache.compile_count == stage_compiles_before
        assert backend.fn_cache.compile_count == fn_compiles_before


def test_between_recycle_pair_edit_sample_confidence_plain_jax_and_dce(boltz2_stages: Boltz2Stages) -> None:
    """100% plain JAX (zero combinators): pair edit -> trunk -> sample -> confidence with logit DCE & JSON."""
    with Session.local(boltz2_stages) as session:
        fold = session.stage_proxy
        init = session.initial_handles()
        key = jax.random.key(42)
        pair_bias = 0.05 * jax.random.normal(jax.random.key(7), (8, 8, 8))

        def workflow(emb: Any, bias: Any, sample_key: Any, *, keep_logits: bool = False) -> tuple[Any, Any]:
            t1 = fold.trunk_step(embedded=emb)
            z_edited = t1["z"] + 0.5 * jnp.tanh(bias)
            t2 = fold.trunk_step(s=t1["s"], z=z_edited, embedded=emb)
            coords = fold.sample(s=t2["s"], z=t2["z"], embedded=emb, key=sample_key, num_samples=2, steps=2)["coords"]
            conf = fold.confidence(s=t2["s"], z=t2["z"], embedded=emb, coords=coords, keep_logits=keep_logits)
            return conf["plddt_token"], conf["ptm"]

        # Verify DCE omits unused logit & summary ports under BOTH keep_logits=False and keep_logits=True!
        for keep_logits in (False, True):
            traced = session.trace(workflow, fetch=True)(init["embedded"], pair_bias, key, keep_logits=keep_logits)
            raw_json = traced.dag_ir.model_dump_json(exclude_none=True)
            assert DagIR.model_validate_json(raw_json) == traced.dag_ir

            conf_ops = [op for op in traced.dag_ir.ops if isinstance(op, CallStageOp) and op.stage == "confidence"]
            assert len(conf_ops) == 1
            assert set(conf_ops[0].out) == {"plddt_token", "ptm"}
            for pruned in ("pae_logits", "pde_logits", "plddt_logits", "resolved_logits", "pae", "pde", "iptm"):
                assert pruned not in conf_ops[0].out

        plddt_dag, ptm_dag = session.run(workflow, fetch=True)(init["embedded"], pair_bias, key, keep_logits=False)
        assert plddt_dag.shape == (2, 8)
        assert ptm_dag.shape == (2,)

        # Exact parity vs direct Boltz2Stages execution.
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
                    res_probs=res_probs,
                    rows=tuple(binder_rows.tolist()),
                    straight_through=("residues",),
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

            def batched_design(bp: Any, x_coords: Any) -> tuple[Any, Any]:
                vg = dag.value_and_grad(lambda p: design_loss(p, x_coords))
                return dag.map(vg, microbatch_size=1)(bp)

            losses_dag, grads_dag = session.run(batched_design, fetch=True)(batch_probs, coords)
            assert losses_dag.shape == (2,)
            assert grads_dag.shape == (2, 4, 20)

        # Exact parity against BoltzDesignLoss + jax.vmap(jax.value_and_grad(...)).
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


def test_guided_diffusion_rollout_ordinary_jax_grad_and_denoise_vjp(boltz2_stages: Boltz2Stages) -> None:
    """Guided diffusion rollout via ``dag.loop(denoise + jax.grad(potential))`` and ``dag.value_and_grad``."""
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
                # Ordinary jax.grad on a pure-JAX coordinate potential lowers directly inside CallFnOp!
                g_pot = jax.grad(potential)(x_den)
                x_next = x_den - jnp.float32(0.25) * g_pot
                return (x_next, idx + jnp.int32(1)), {"energy": potential(x_den)}

            (x_final, _), hist = dag.loop(step, (x_init, jnp.int32(0)), max_iters=3)
            return x_final, hist["energy"]

        x_final_dag, energies_dag = session.run(guided_rollout, fetch=True)(
            init["s_init"], init["z_init"], init["embedded"], x0
        )

        # Also test dag.value_and_grad through fold.denoise w.r.t. x_noisy!
        def denoise_potential_grad(s: Any, z: Any, emb: Any, x_noisy: Any) -> tuple[Any, Any]:
            diff_ctx = fold.prepare_diffusion(s=s, z=z, embedded=emb)["diff_ctx"]

            def loss_fn(xn: Any) -> jax.Array:
                xd = fold.denoise(diff_ctx=diff_ctx, x_noisy=xn, sigma=jnp.array([1.2], jnp.float32))["x_denoised"]
                return potential(xd)

            return dag.value_and_grad(loss_fn)(x_noisy)

        val_dag, gx_dag = session.run(denoise_potential_grad, fetch=True)(
            init["s_init"], init["z_init"], init["embedded"], x0
        )

    # Exact parity vs direct Boltz2Stages.
    raw_init = boltz2_stages.initial_handles()
    f_prep = boltz2_stages.stage_callable("prepare_diffusion")
    f_den = boltz2_stages.stage_callable("denoise")
    ctx_ref = f_prep({"s": raw_init["s_init"], "z": raw_init["z_init"], "embedded": raw_init["embedded"]})["diff_ctx"]

    x_ref = x0
    ref_energies: list[float] = []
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


def test_sdk_robustness_retry_opaque_guards_affinity_cleanup_and_lazy_import(boltz2_stages: Boltz2Stages) -> None:
    """Verify MissingFunctionsError retry, OpaqueToken guards, affinity stage, handle cleanup, and lazy import."""
    # 1. MissingFunctionsError transparent 1-shot retry + context manager handle cleanup.
    backend = LocalBackend(boltz2_stages)
    with Session(backend) as session:
        fold = session.stage_proxy
        init = session.initial_handles()
        x_h = session.put(jnp.ones((8, 8, 8), jnp.float32))
        assert len(backend.handle_ids) == 4  # s_init, z_init, embedded, x_h

        def scaled_disto(z: Any, dz: Any) -> Any:
            return fold.distogram(z=z + jnp.float32(0.1) * dz)["distogram_logits"]

        out1 = session.run(scaled_disto, fetch=True)(init["z_init"], x_h)
        assert backend.fn_cache.compile_count == 1
        assert session.trace(scaled_disto)(init["z_init"], x_h).dag_ir.functions is None

        # Evict backend FunctionCache mid-session -> Session.run must transparently retry once and succeed!
        backend.fn_cache.clear()
        out2 = session.run(scaled_disto, fetch=True)(init["z_init"], x_h)
        np.testing.assert_allclose(out2, out1, atol=1e-6, rtol=1e-6)
        assert backend.fn_cache.compile_count == 2
        # Subsequent call is warm again (0 inline functions).
        assert session.trace(scaled_disto)(init["z_init"], x_h).dag_ir.functions is None

    # Context manager exit released all owned handles!
    assert backend.handle_ids == ()

    # 2. OpaqueToken guards: rejected in arithmetic, CallFnOp, wrong port, and cross-binding right at trace time!
    other = Boltz2Stages(boltz2_stages.model, boltz2_stages.job, precision="fp32", kernel="xla", binding="conf")
    with Session.local({"fold": boltz2_stages, "conf": other}) as multi:
        fold_b, conf_b = multi["fold"], multi["conf"]
        fold_init = multi.initial_handles("fold")
        emb_h = fold_init["embedded"]
        assert isinstance(emb_h, Handle)
        assert emb_h.is_opaque

        with pytest.raises(TypeError):
            multi.trace(lambda e: e + 1.0)(emb_h)
        with pytest.raises(TypeError):
            multi.trace(lambda e: jnp.add(e, 1.0))(emb_h)
        with pytest.raises(ValueError, match="opaque handle"):
            multi.trace(lambda e: jax.tree.map(lambda x: x + 1.0, e))(emb_h)
        with pytest.raises(ValueError, match="does not accept an opaque handle"):
            multi.trace(lambda e: fold_b.distogram(z=e))(emb_h)
        with pytest.raises(ValueError, match="cross-binding opaque handle"):
            multi.trace(lambda e: conf_b.trunk_step(embedded=e))(emb_h)
        with pytest.raises(ValueError, match="unknown port or parameter"):
            multi.trace(lambda e: fold_b.trunk_step(emb=e))(emb_h)

    # 3. Affinity stage (9th Boltz-2 stage) tracing & execution parity.
    aff_stages = Boltz2Stages(_synthetic_model(with_affinity=True), boltz2_stages.job, precision="fp32", kernel="xla")
    coords = jnp.zeros((1, 32, 3), jnp.float32)
    with Session.local(aff_stages) as aff_sess:
        af = aff_sess.stage_proxy
        ai = aff_sess.initial_handles()
        aff_dag = aff_sess.run(lambda s, z, e, c: af.affinity(s=s, z=z, embedded=e, coords=c), fetch=True)(
            ai["s_init"], ai["z_init"], ai["embedded"], coords
        )
        assert aff_dag["affinity_pred_value"].shape == ()
        assert aff_dag["affinity_probability_binary"].shape == ()

    # 4. Lazy `import mufold` loads 0 jax / equinox modules.
    src_root = str(Path(dag.__file__).resolve().parents[1])
    code = (
        f"import sys; sys.path.insert(0, {src_root!r}); "
        "import mufold; "
        "eager = [m for m in sys.modules if m == 'jax' or m.startswith('jax.') "
        "or m == 'equinox' or m.startswith('equinox.')]; "
        "assert not eager, f'import mufold eagerly loaded {eager}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_combinator_edge_cases_grad_map_axes_loop_no_aux_and_closure_handles(boltz2_stages: Boltz2Stages) -> None:
    """Cover ``dag.grad`` multi-argnums/has_aux, ``dag.map`` negative/None axes & mb=2, no-aux loop, closure handles."""
    with Session.local(boltz2_stages) as session:
        backend = session.backend
        assert isinstance(backend, LocalBackend)
        fold = session.stage_proxy
        init = session.initial_handles()
        dz_h = session.put(0.05 * jax.random.normal(jax.random.key(61), (8, 8, 8)))

        # 1. Closure-captured Handle + dag.grad(argnums=(0, 1), has_aux=True) + explicit release.
        emb_h = init["embedded"]

        def grad_fn(a: Any, b: Any) -> Any:
            def f(x: Any, y: Any) -> tuple[jax.Array, jax.Array]:
                t = fold.trunk_step(embedded=emb_h, fast_inference=False)
                d = fold.distogram(z=t["z"] + x + y)["distogram_logits"]
                return jnp.sum(jnp.square(d)), jnp.mean(d)

            return dag.grad(f, argnums=(0, 1), has_aux=True)(a, b)

        (ga, gb), aux_mean = session.run(grad_fn, fetch=True, release=[dz_h])(dz_h, dz_h)
        assert dz_h.id not in backend.handle_ids
        np.testing.assert_allclose(ga, gb, atol=1e-5, rtol=1e-5)
        assert aux_mean.shape == ()

        # 2. dag.map with negative in_axes=-1, unmapped arg (None), and microbatch_size=2.
        xs = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)  # batch along axis -1 -> 4 items of shape (3,)
        scale = jnp.array(2.0, dtype=jnp.float32)

        def map_neg(arr: Any, sc: Any) -> Any:
            return dag.map(lambda col, s: col * s + 1.0, in_axes=(-1, None), microbatch_size=1)(arr, sc)

        mapped_neg = session.run(map_neg, fetch=True)(xs, scale)
        np.testing.assert_allclose(mapped_neg, np.asarray(xs.T * 2.0 + 1.0), atol=1e-6)

        def map_mb2(batch: Any) -> Any:
            return dag.map(lambda chunk: chunk * 3.0, in_axes=0, microbatch_size=2)(batch)

        batch_in = jnp.arange(12, dtype=jnp.float32).reshape(4, 3)
        mapped_mb2 = session.run(map_mb2, fetch=True)(batch_in)
        np.testing.assert_allclose(mapped_mb2, np.asarray(batch_in * 3.0), atol=1e-6)

        # 3. dag.loop without aux_dict AND with an unchanged carry leaf (exercises body-local identity op).
        def loop_no_aux(x: Any, c: Any) -> Any:
            return dag.loop(lambda carry: (carry[0] + carry[1], carry[1]), (x, c), max_iters=4)

        x_end, c_end = session.run(loop_no_aux, fetch=True)(jnp.float32(1.0), jnp.float32(2.5))
        np.testing.assert_allclose(x_end, 11.0, atol=1e-6)
        np.testing.assert_allclose(c_end, 2.5, atol=1e-6)


def test_review_regressions_jit_outvars_map_loop_grad_aliasing_and_kwargs(boltz2_stages: Boltz2Stages) -> None:
    """Cover P1 regressions: @jax.jit stage return, map/loop guards, grad aliasing, and kwargs."""
    with Session.local(boltz2_stages) as session:
        backend = session.backend
        assert isinstance(backend, LocalBackend)
        fold = session.stage_proxy
        init = session.initial_handles()
        z_h, emb_h = init["z_init"], init["embedded"]

        # 1. @jax.jit wrapping a stage_call_p whose output is returned directly.
        @jax.jit
        def jitted_disto(z: Any) -> Any:
            return fold.distogram(z=z)["distogram_logits"]

        j_out = session.run(jitted_disto, fetch=True)(z_h)
        ref_d = boltz2_stages.stage_callable("distogram")({"z": boltz2_stages.initial_handles()["z_init"]})[
            "distogram_logits"
        ]
        np.testing.assert_allclose(j_out, np.asarray(ref_d), atol=1e-5, rtol=1e-5)

        # 2. dag.map single-dict in_axes, OpaqueToken output rejection, and non-divisible mb > 1 with CallFnOp.
        d_in = {"a": jnp.arange(6, dtype=jnp.float32).reshape(3, 2), "b": jnp.array(10.0, jnp.float32)}
        d_out = session.run(lambda d: dag.map(lambda x: x["a"] + x["b"], in_axes={"a": 0, "b": None})(d), fetch=True)(
            d_in
        )
        np.testing.assert_allclose(d_out, np.asarray(d_in["a"] + 10.0), atol=1e-6)

        with pytest.raises(ValueError, match="cannot return an OpaqueToken"):
            session.trace(lambda x, e: dag.map(lambda _, e_in: e_in, in_axes=(0, None))(x, e))(jnp.ones((2, 3)), emb_h)

        with pytest.raises(ValueError, match="does not evenly divide"):
            session.trace(lambda x: dag.map(lambda c: c * 2.0, in_axes=0, microbatch_size=2)(x))(jnp.ones((5, 3)))

        # 3. Early-stopping loop dynamic-length history rejected in downstream CallFnOp (returning directly is allowed).
        def bad_stop_hist(x: Any) -> Any:
            _, hist = dag.loop(lambda c: (c + 1.0, {"val": c, "stop": c > 2.0}), x, max_iters=5)
            return jnp.sum(hist["val"])

        with pytest.raises(ValueError, match="dynamic runtime length"):
            session.trace(bad_stop_hist)(jnp.float32(0.0))

        # 4. dag.grad isolates wrt arg aliased with a closed-over handle_ref_p & rejects aliased wrt OpaqueToken.
        z_probe = session.put(0.1 * jax.random.normal(jax.random.key(71), (8, 8, 8)))

        def closed_alias_grad(x: Any) -> Any:
            def f(z_var: Any) -> jax.Array:
                d_var = fold.distogram(z=z_var)["distogram_logits"]
                d_closed = fold.distogram(z=z_probe)["distogram_logits"]
                return jnp.sum(d_var) + jnp.sum(d_closed)

            return dag.grad(f)(x)

        g_isolated = session.run(closed_alias_grad, fetch=True)(z_probe)
        f_disto = boltz2_stages.stage_callable("distogram")
        z_probe_arr = jnp.asarray(session.fetch(z_probe))
        g_ref = jax.grad(lambda z_var: jnp.sum(f_disto({"z": z_var})["distogram_logits"]))(z_probe_arr)
        np.testing.assert_allclose(g_isolated, np.asarray(g_ref), atol=1e-4, rtol=1e-4)

        with pytest.raises(ValueError, match="aliased OpaqueToken"):
            session.trace(
                lambda e: dag.grad(
                    lambda e1, e2: (
                        jnp.sum(fold.trunk_step(embedded=e1)["s"]) + jnp.sum(fold.trunk_step(embedded=e2)["s"])
                    ),
                    argnums=(0, 1),
                )(e, e)
            )(emb_h)

        # 5. Dynamic Handle & array kwargs + static config kwarg; put rejects ShapeDtypeStruct.
        def kw_workflow(*, z: Any, dz: Any, scale: float = 1.0) -> Any:
            return fold.distogram(z=z + jnp.float32(scale) * dz)["distogram_logits"]

        dz_np = np.full((8, 8, 8), 0.02, dtype=np.float32)
        traced_kw = session.trace(kw_workflow, fetch=True)(z=z_h, dz=dz_np, scale=0.5)
        assert len(traced_kw.dag_ir.inputs) == 2
        kw_out = session.run(kw_workflow, fetch=True)(z=z_h, dz=dz_np, scale=0.5)
        ref_kw = f_disto({"z": boltz2_stages.initial_handles()["z_init"] + 0.5 * jnp.asarray(dz_np)})[
            "distogram_logits"
        ]
        np.testing.assert_allclose(kw_out, np.asarray(ref_kw), atol=1e-5, rtol=1e-5)

        with pytest.raises(TypeError, match="ShapeDtypeStruct"):
            backend.put(jax.ShapeDtypeStruct((2, 2), jnp.float32))


class _DummyGenericStages:
    """Tiny non-protein ``ModelStages`` testing ``PortSpec.default_initial`` and generic DAG ergonomics."""

    model_id, precision = "dummy_generic", "fp32"

    def __init__(self, binding: str = "mdl") -> None:
        self.binding, self.bucket_key = binding, ("dummy", 4)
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
        alpha = float(cfg["alpha"])
        mode = str(cfg.get("mode", "add"))
        binding = self.binding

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


def test_model_agnostic_dag_ergonomics(boltz2_stages: Boltz2Stages) -> None:
    """Verify eager/traced ``StageBinding``, ``with_options``, GC piggyback release, pre-op reclamation, and guards."""
    dummy = _DummyGenericStages()
    assert dummy.stages()["apply"].arg_map["ctx"].document()["default_initial"] is True
    assert LocalBackend(dummy)._max_saved_vjp_stages == 1
    assert LocalBackend(dummy, max_saved_vjp_stages=None)._max_saved_vjp_stages is None

    # 1. Detached handle errors + equality/hash excludes weakref.
    detached = Handle(id="h_det", shape=(), dtype="f32")
    with pytest.raises(RuntimeError, match="detached"):
        detached.fetch()

    with Session.local(dummy) as session:
        backend = session.backend
        assert isinstance(backend, LocalBackend)
        assert backend._max_saved_vjp_stages == 1
        mdl = session.stage_proxy

        # 2. Eager vs traced StageBinding + PortSpec(default_initial=True) + session.binding(**opts) / with_options().
        x0 = jnp.array([2.0, 1.0, 0.0, -1.0], dtype=jnp.float32)
        exp_default = (x0 + dummy._init_bias) * jnp.array([0.5, 1.0, 1.5, 2.0])
        y_traced = session.run(lambda x: mdl.apply(x=x)["y"], fetch=True)(x0)
        y_eager = mdl.apply(x=x0)["y"]
        assert isinstance(y_eager, Handle)
        np.testing.assert_allclose(y_eager.fetch(), exp_default, atol=1e-6)
        np.testing.assert_allclose(y_traced, exp_default, atol=1e-6)
        # Explicit override wins over default_initial in both eager and traced calls.
        override_gain = jnp.ones((4,), dtype=jnp.float32)
        np.testing.assert_allclose(mdl.apply(x=x0, gain=override_gain)["y"].fetch(), x0 + dummy._init_bias, atol=1e-6)

        # session.binding(name, **default_options) and StageBinding.with_options(**defaults) compose immutably.
        mdl_mul = session.binding("mdl", alpha=2.0, mode="mul")
        mdl_chained = mdl_mul.with_options(alpha=3.0)
        exp_mul = (x0 * dummy._init_bias) * jnp.array([0.5, 1.0, 1.5, 2.0]) * 2.0
        np.testing.assert_allclose(mdl_mul.scale_only(x=x0)["y"].fetch(), x0 * 2.0, atol=1e-6)
        np.testing.assert_allclose(mdl_mul.apply(x=x0)["y"].fetch(), exp_mul, atol=1e-6)
        np.testing.assert_allclose(mdl_chained.scale_only(x=x0)["y"].fetch(), x0 * 3.0, atol=1e-6)
        np.testing.assert_allclose(mdl_chained.scale_only(x=x0, alpha=5.0)["y"].fetch(), x0 * 5.0, atol=1e-6)
        # Base binding unaffected by derived with_options bindings.
        np.testing.assert_allclose(mdl.scale_only(x=x0)["y"].fetch(), x0, atol=1e-6)
        with mdl.options(alpha=4.0):
            np.testing.assert_allclose(mdl.scale_only(x=x0)["y"].fetch(), x0 * 4.0, atol=1e-6)
        with pytest.raises(ValueError, match="no stage parameter"):
            session.binding("mdl", nonexistent_param=1)
        with pytest.raises(ValueError, match="no stage parameter"):
            mdl.with_options(nonexistent_param=1)

        # Raw jax.jit / jax.grad outside session.run raises actionable RuntimeError.
        with pytest.raises(RuntimeError, match=r"must be traced via session\.run or @session\.fn"):
            jax.jit(lambda x: mdl.scale_only(x=x)["y"])(x0)
        with pytest.raises(RuntimeError, match=r"must be traced via session\.run or @session\.fn"):
            jax.grad(lambda x: jnp.sum(mdl.scale_only(x=x)["y"]))(x0)

        # 3. Closure-captured Handles (direct, container, nested helper) across value_and_grad, loop, and map.
        shift_h = session.put(jnp.array([0.25, -0.5, 1.0, 0.5], dtype=jnp.float32))
        box = {"scale": session.put(jnp.float32(2.0))}
        assert hash(shift_h) == hash(Handle(id=shift_h.id, shape=(4,), dtype="f32"))
        assert shift_h == Handle(id=shift_h.id, shape=(4,), dtype="f32")
        assert shift_h.fetch().shape == (4,)
        assert np.allclose(shift_h.numpy(), [0.25, -0.5, 1.0, 0.5])
        assert box["scale"].item() == pytest.approx(2.0)

        def helper_shift(v: jax.Array) -> jax.Array:
            return (v + shift_h) * box["scale"]

        @session.fn
        def closure_grad_loop(x_init: Any) -> Any:
            def loss_fn(v: Any) -> jax.Array:
                return jnp.sum(jnp.square(mdl.apply(x=helper_shift(v))["y"]))

            def step(v: Any) -> tuple[Any, dict[str, jax.Array]]:
                loss, g = dag.value_and_grad(loss_fn)(v)
                return v - jnp.float32(0.01) * g, {"loss": loss}

            return dag.loop(step, x_init, max_iters=2)

        assert closure_grad_loop.__name__ == "closure_grad_loop"
        _, hist_h = closure_grad_loop(x0)
        assert hist_h["loss"].fetch().shape == (2,)
        assert float(hist_h["loss"].fetch()[1]) < float(hist_h["loss"].fetch()[0])

        @session.fn(fetch=True)
        def closure_map(batch_x: Any) -> Any:
            return dag.map(lambda row: helper_shift(row) + mdl.scale_only(x=row)["y"])(batch_x)

        batch = jnp.stack([x0, x0 + 1.0])
        np.testing.assert_allclose(
            closure_map(batch),
            np.asarray((batch + jnp.array([0.25, -0.5, 1.0, 0.5])) * 2.0 + batch),
            atol=1e-5,
        )

        # 4. GC-backed automatic piggyback release (0 extra RPCs), flush_releases(), and initial handles stay alive.
        init_a = session.initial_handles()
        init_b = session.initial_handles()
        assert init_a["ctx"] is init_b["ctx"]  # canonical Handle identity in _live_handles
        init_ids = {h.id for h in init_a.values()}
        del init_a, init_b
        gc.collect()
        session.flush_releases()
        assert init_ids <= set(backend.handle_ids)  # initial handles never auto-released until close()

        keep_h = session.put(jnp.float32(9.0))
        tmp_h = session.put(jnp.float32(1.0))
        tmp_id = tmp_h.id
        assert tmp_id in backend.handle_ids
        del tmp_h
        gc.collect()
        # Next eager call piggybacks tmp_id onto DagIR.release with 0 extra backend.release() RPCs!
        seen_releases: list[tuple[str, ...]] = []
        orig_run_dag = backend.run_dag

        def _spy_run_dag(dag_ir: DagIR, **kw: Any) -> Any:
            seen_releases.append(dag_ir.release)
            return orig_run_dag(dag_ir, **kw)

        backend.run_dag = _spy_run_dag  # type: ignore[method-assign]
        try:
            _ = mdl.scale_only(x=x0)
        finally:
            backend.run_dag = orig_run_dag  # type: ignore[method-assign]
        assert tmp_id in seen_releases[-1]
        assert tmp_id not in backend.handle_ids
        assert keep_h.id in backend.handle_ids

        # flush_releases() drains remaining GC'd temps immediately.
        tmp2_h = session.put(jnp.float32(2.0))
        tmp2_id = tmp2_h.id
        del tmp2_h
        gc.collect()
        assert tmp2_id in session.flush_releases()
        assert tmp2_id not in backend.handle_ids
        assert keep_h.item() == pytest.approx(9.0)

    # Closed session rejects handle fetch, eager binding calls, and all session operations.
    with pytest.raises(RuntimeError, match="closed"):
        keep_h.fetch()
    with pytest.raises(RuntimeError, match="closed"):
        mdl.scale_only(x=x0)
    with pytest.raises(RuntimeError, match="closed"):
        session.put(jnp.float32(1.0))
    with pytest.raises(RuntimeError, match="closed"):
        session.fetch(keep_h)
    with pytest.raises(RuntimeError, match="closed"):
        session.run(lambda x: x)(x0)
    with pytest.raises(RuntimeError, match="closed"):
        closure_map(batch)
    with pytest.raises(RuntimeError, match="closed"):
        session.flush_releases()

    # 5. Cross-session guards (handles + stage proxies), dead-dict-entry OpaqueToken grad, supports_fast_inference.
    with Session.local(dummy) as s1, Session.local(dummy) as s2:
        h1 = s1.put(jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32))
        _ = s2.put(jnp.array([9.0, 9.0, 9.0, 9.0], dtype=jnp.float32))  # collides on handle ID "h_0"
        mdl1, mdl2 = s1.stage_proxy, s2.stage_proxy
        with pytest.raises(ValueError, match="different Session"):
            s2.fetch(h1)
        with pytest.raises(ValueError, match="different Session"):
            s2.release(h1)
        with pytest.raises(ValueError, match="different Session"):
            s2.run(lambda x: x + 1.0, fetch=True)(h1)
        with pytest.raises(ValueError, match="different Session"):
            s2.run(lambda x: x + h1, fetch=True)(x0)
        with pytest.raises(ValueError, match="different Session"):
            mdl2.scale_only(x=h1)
        with pytest.raises(ValueError, match="different Session"):
            s2.run(lambda x: mdl1.scale_only(x=x)["y"], fetch=True)(x0)
        with pytest.raises(ValueError, match="different Session"):
            s2.trace(lambda x: mdl1.scale_only(x=x)["y"])(x0)

        # Closing over `init = s1.initial_handles()` inside grad w.r.t. OpaqueToken: unused dict key must not alias.
        init_d = s1.initial_handles()

        def grad_over_opaque(ctx_in: Any) -> Any:
            def loss_fn(c: Any) -> jax.Array:
                # Uses init_d["gain"] while differentiating w.r.t. ctx_in (same handle as unused init_d["ctx"]).
                return jnp.sum(mdl1.apply(x=x0, ctx=c, gain=init_d["gain"])["y"])

            return dag.value_and_grad(loss_fn)(ctx_in)

        val_h, g_ctx_h = s1.run(grad_over_opaque)(init_d["ctx"])
        assert np.isfinite(val_h.item())
        assert g_ctx_h.is_opaque

    # Pre-op VRAM reclamation in execute_dag: unreferenced release IDs freed BEFORE ops; referenced freed AFTER ops.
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
    assert "h_dead" not in store
    assert "h_used" not in store

    # supports_fast_inference=False rejects fast_inference in StageBinding.with_options() and options().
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

    # 6. Domain helpers: DistanceDistribution.from_metadata & structure_output_from_metadata.
    meta = boltz2_stages.metadata()
    logits = np.zeros((8, 8, 64), dtype=np.float32)
    dist = DistanceDistribution.from_metadata(meta, logits)
    assert dist.bins is not None
    assert dist.bins.shape == (64,)
    assert dist.boundaries is not None
    assert dist.boundaries.shape == (63,)
    sout = structure_output_from_metadata(meta, jnp.asarray(logits))
    assert sout.distogram_logits is not None
    assert sout.distogram_logits.shape == (8, 8, 64)
    assert sout.shared_contact_rows is True
    sout_split = structure_output_from_metadata(
        meta, jnp.asarray(logits), binder_rows=np.array([0, 1, 2, 3]), target_rows=np.array([4, 5, 6, 7])
    )
    assert sout_split.shared_contact_rows is False
