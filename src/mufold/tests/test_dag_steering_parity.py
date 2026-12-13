"""End-to-end numerical parity proof: client-only ``mufold.dag`` steering vs ``mufold.steering.steer``."""

import math
import time
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mufold.dag as dag
from mufold.dag import Handle, LocalBackend, LoopEvent, Session
from mufold.design.structure import (
    OutputLoss,
    PairContacts,
    PairDistanceRange,
    StructureOutput,
    _DistogramLoss,
    structure_output_from_metadata,
)
from mufold.distributions import DistanceDistribution
from mufold.models.boltz2.config import DiffusionConfig
from mufold.models.boltz2.data.features import JobFeatures
from mufold.models.boltz2.model.boltz2 import Boltz2, distogram_logits
from mufold.models.boltz2.sampler import sample as boltz_sample
from mufold.models.boltz2.stages import Boltz2Stages
from mufold.models.boltz2.steering import SteeringAdapter, embed_inputs
from mufold.models.boltz2.tests.test_stages import _synthetic_job, _synthetic_model
from mufold.nn.kernels import fast_inference
from mufold.nn.precision import Precision, autocast, precision_dtype
from mufold.padding import PadTo
from mufold.steering import (
    DEFAULT_STEERING_CONFIG,
    SteeringConfig,
    SteeringReport,
    TrunkState,
    _init_params,
    _jsd_distogram,
    _jsd_weights,
    _materialize_offset,
    _opt_step,
    _scoped_pair_mask,
    _validate_objective,
    steer,
)


def _norm_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return jax.tree.map(np.asarray, metrics)


def steer_via_dag(
    session: Session,
    objective: OutputLoss,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
    *,
    initial_carry: dict[str, Handle] | None = None,
    key: jax.Array | int = 0,
    binding: str | None = None,
) -> tuple[dict[str, Handle], SteeringReport]:
    """Client-only µIR (``mufold.dag``) implementation of ``mufold.steering.steer()``."""
    prng_key = jax.random.key(key) if isinstance(key, int) else key
    fold, meta = session.binding(binding), session.metadata(binding)

    with session.scope() as sc, fold.options(fast_inference=False):

        @session.fn
        def advance_step(s: Any, z: Any) -> dict[str, Any]:
            return fold.trunk_step(s=s, z=z)

        def advance(state: dict[str, Handle]) -> dict[str, Handle]:
            return advance_step(state["s"], state["z"])

        initial = session.run(lambda: fold.trunk_step())() if initial_carry is None else dict(initial_carry)
        z_shape, disto_shape = initial["z"].shape, initial["distogram_logits"].shape
        assert z_shape is not None
        assert disto_shape is not None
        n_tok, c_z, n_bins = int(z_shape[0]), int(z_shape[-1]), int(disto_shape[-1])

        mask_np = np.asarray(meta["token_mask"], dtype=bool)
        if not mask_np.any():
            raise ValueError("steering needs at least one real token")
        meta_dist = DistanceDistribution.from_metadata(meta, np.zeros((n_tok, n_tok, n_bins), dtype=np.float32))
        _validate_objective(objective, meta_dist)

        token_mask = jnp.asarray(mask_np)
        n_real = int(mask_np.sum())
        valid_pair_mask_np = (mask_np[:, None] & mask_np[None, :])[..., None]
        opt_pair_mask_np = np.asarray(_scoped_pair_mask(meta_dist, objective, config.pair_scope), dtype=bool)
        param_mask_np = opt_pair_mask_np if config.rank is None else mask_np[:, None, None]

        valid_pair_count = float(valid_pair_mask_np.sum())
        valid_elem_count = valid_pair_count * c_z
        opt_elem_count = float(opt_pair_mask_np.sum()) * c_z

        valid_pair_mask_h = session.put(valid_pair_mask_np)
        opt_pair_mask_h = session.put(opt_pair_mask_np)
        param_mask_h = session.put(param_mask_np)
        tol_enabled_h = session.put(jnp.bool_(config.tolerance is not None))

        def eval_obj(disto: jax.Array) -> tuple[jax.Array, dict[str, Any]]:
            out = structure_output_from_metadata(
                meta, disto, residue_idx=np.arange(n_tok, dtype=np.int32), shared_contact_rows=True
            )
            return objective(jnp.zeros((n_real, 20), dtype=jnp.float32), out, key=prng_key)

        def eval_task(disto: jax.Array) -> tuple[jax.Array, jax.Array]:
            loss_val, metrics = eval_obj(disto)
            sat = objective.margin_satisfied(metrics)
            return loss_val, jnp.bool_(False) if sat is None else sat

        @session.fn(fetch=True)
        def eval_host_fn(disto: jax.Array) -> tuple[jax.Array, dict[str, Any]]:
            return eval_obj(disto)

        def evaluate_host(state: dict[str, Handle]) -> tuple[float, dict[str, Any]]:
            loss_arr, metrics_arr = eval_host_fn(state["distogram_logits"])
            return float(np.asarray(loss_arr)), _norm_metrics(metrics_arr)

        @session.fn
        def compute_scale(z_arr: jax.Array) -> jax.Array:
            z0, v_elem = z_arr.astype(jnp.float32), jnp.float32(valid_elem_count)
            mean = jnp.where(valid_pair_mask_h, z0, jnp.float32(0.0)).sum() / v_elem
            s_val = jnp.sqrt(jnp.where(valid_pair_mask_h, jnp.square(z0 - mean), jnp.float32(0.0)).sum() / v_elem)
            return jnp.where(s_val > jnp.float32(0.0), s_val, jnp.float32(1.0))

        scale_h = compute_scale(initial["z"])
        scale_f = float(scale_h.item())

        before, metrics_before = evaluate_host(initial)
        if not math.isfinite(before):
            raise ValueError("initial steering loss is not finite")

        curve: list[float] = []
        timings: list[float] = []
        off_rms_sq: list[float] = []
        release_metrics: dict[int, dict[str, Any]] = {}
        updates, max_pair_rms, distogram_jsd = 0, 0.0, 0.0

        if config.steps:
            n_rounds = min(config.rounds, config.steps)
            base_steps, rem = divmod(config.steps, n_rounds)
            round_steps = [base_steps + (1 if r < rem else 0) for r in range(n_rounds)]
            lookaheads = config.lookahead_for(n_rounds)
            zero_states: list[dict[str, Handle]] = [initial]

            def zero_at(target_depth: int) -> dict[str, Handle]:
                while len(zero_states) <= target_depth:
                    zero_states.append(advance(zero_states[-1]))
                return zero_states[target_depth]

            use_jsd, use_reg = config.jsd_weight > 0, config.reg_weight > 0
            if use_jsd:
                jsd_w_h = session.run(
                    lambda logits: _jsd_weights(
                        DistanceDistribution.from_metadata(meta, logits),
                        config.jsd_entropy_weighting,
                        config.jsd_interchain_weight,
                    )
                )(initial["distogram_logits"])
            else:
                jsd_w_h = session.put(jnp.float32(0.0))

            cur_anchor = {"s": initial["s"], "z": initial["z"]}
            probed = zero_state = initial
            z_zero_template = jnp.zeros((n_tok, n_tok, c_z), dtype=jnp.float32)

            def execute_round(
                rnd: int,
                n_steps: int,
                la: int,
                anchor: dict[str, Handle],
                zero_disto_h: Handle,
            ) -> tuple[dict[str, Handle], dict[str, Handle], float, float, int, bool]:
                s_a_h, z_a_h = anchor["s"], anchor["z"]

                def round_forward(offset: Any, ref_p: Any) -> tuple[Any, ...]:
                    masked = _materialize_offset(offset, opt_pair_mask_h)
                    z_in = (z_a_h.astype(jnp.float32) + scale_h * masked).astype(z_a_h.dtype)
                    first = fold.trunk_step(s=s_a_h, z=z_in)
                    task_loss, satisfied = eval_task(first["distogram_logits"])
                    last = first
                    for _ in range(1, la):
                        last = fold.trunk_step(s=last["s"], z=last["z"])
                    if la > 1:
                        last_loss, last_sat = eval_task(last["distogram_logits"])
                        p1w = jnp.float32(config.pass1_weight)
                        task_loss = p1w * task_loss + (jnp.float32(1.0) - p1w) * last_loss
                        satisfied = satisfied & last_sat
                    total = task_loss
                    if use_jsd:
                        total = total + jnp.float32(config.jsd_weight) * _jsd_distogram(
                            ref_p, last["distogram_logits"], jsd_w_h
                        )
                    if use_reg:
                        total = total + jnp.float32(config.reg_weight) * (
                            jnp.float32(0.5) * jnp.square(masked).sum() / jnp.float32(opt_elem_count)
                        )
                    return first, last, masked, total, task_loss, satisfied

                with session.scope() as r_sc:
                    r_key = prng_key if n_rounds == 1 else jax.random.fold_in(prng_key, 1000 + rnd)
                    init_off = _init_params(z_zero_template, token_mask, config.rank, jax.random.fold_in(r_key, 0))
                    init_carry_h = session.put(
                        (
                            init_off,
                            jax.tree.map(jnp.zeros_like, init_off),
                            jax.tree.map(lambda _: jnp.zeros((), dtype=jnp.float32), init_off),
                            init_off,
                            jnp.float32(jnp.inf),
                            jnp.bool_(True),
                            jnp.float32(0.0),
                            jnp.float32(0.0),
                            jnp.bool_(False),
                            jnp.bool_(False),
                        )
                    )
                    step_t0 = [time.perf_counter()]

                    def on_loop_event(_evt: LoopEvent) -> None:
                        now = time.perf_counter()
                        timings.append(now - step_t0[0])
                        step_t0[0] = now

                    @session.fn(on_event=on_loop_event)
                    def run_round(init_carry: Any) -> Any:
                        ref_p = (
                            jax.nn.softmax(jnp.asarray(zero_disto_h, jnp.float32), axis=-1) if use_jsd else zero_disto_h
                        )

                        def loss_fn(offset: Any) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
                            _, _, _, total, task_loss, satisfied = round_forward(offset, ref_p)
                            return total, (task_loss, satisfied)

                        def step(carry: Any) -> tuple[Any, dict[str, jax.Array]]:
                            offset, m_buf, v_buf, best_off, best_tot, best_is_last, r_upd, step_idx, _, _ = carry
                            (total, (task_loss, satisfied)), grad_off = dag.value_and_grad(loss_fn, has_aux=True)(
                                offset
                            )
                            g_norm = jnp.sqrt(
                                sum((jnp.square(g).sum() for g in jax.tree.leaves(grad_off)), jnp.float32(0.0))
                            )
                            is_finite = jnp.isfinite(total) & jnp.isfinite(task_loss) & jnp.isfinite(g_norm)
                            better = total < best_tot
                            new_best_tot = jnp.where(better, total, best_tot)
                            new_best_off = jax.tree.map(lambda o, b: jnp.where(better, o, b), offset, best_off)
                            cur_best_is_last = jnp.where(better, jnp.bool_(True), best_is_last)

                            tol_val = jnp.float32(0.0 if config.tolerance is None else config.tolerance)
                            at_tol = tol_enabled_h & (task_loss <= tol_val)
                            hit_goal = satisfied | at_tol
                            should_stop = (~is_finite) | hit_goal | ((g_norm == jnp.float32(0.0)) & (~satisfied))

                            next_upd = r_upd + jnp.float32(1.0)
                            cosine = jnp.float32(0.5) * (
                                jnp.float32(1.0) + jnp.cos(jnp.float32(math.pi) * step_idx / jnp.float32(n_steps))
                            )
                            lr_t = jnp.float32(config.lr) * (
                                jnp.float32(config.lr_floor)
                                + (jnp.float32(1.0) - jnp.float32(config.lr_floor)) * cosine
                            )
                            s_off, s_m, s_v = _opt_step(
                                offset,
                                grad_off,
                                m_buf,
                                v_buf,
                                param_mask_h,
                                opt_pair_mask_h,
                                next_upd,
                                lr_t,
                                config.max_pair_norm,
                            )
                            pick = lambda cur, nxt: jax.tree.map(lambda a, b: jnp.where(should_stop, a, b), cur, nxt)  # noqa: E731
                            next_carry = (
                                pick(offset, s_off),
                                pick(m_buf, s_m),
                                pick(v_buf, s_v),
                                new_best_off,
                                new_best_tot,
                                jnp.where(
                                    hit_goal,
                                    jnp.bool_(True),
                                    jnp.where(should_stop, cur_best_is_last, jnp.bool_(False)),
                                ),
                                jnp.where(should_stop, r_upd, next_upd),
                                step_idx + jnp.float32(1.0),
                                jnp.where(hit_goal, at_tol, jnp.bool_(False)),
                                ~is_finite,
                            )
                            return next_carry, {"task": task_loss, "stop": should_stop}

                        return dag.loop(step, init_carry, max_iters=n_steps)

                    final_carry_h, hist_h = run_round(init_carry_h)
                    off_h, _, _, best_off_h, best_tot_h, best_last_h, r_upd_h, _, early_h, nonfin_h = final_carry_h
                    if bool(nonfin_h.item()):
                        raise FloatingPointError("nonfinite steering loss or gradient")

                    curve.extend(float(x) for x in np.asarray(hist_h["task"].fetch(), dtype=np.float32))
                    best_total_f, best_is_last_f = float(best_tot_h.item()), bool(best_last_h.item())
                    rnd_updates, rnd_early = round(float(r_upd_h.item())), bool(early_h.item())

                    @session.fn
                    def eval_round(offset: Any) -> tuple[Any, ...]:
                        ref_p = (
                            jax.nn.softmax(jnp.asarray(zero_disto_h, jnp.float32), axis=-1) if use_jsd else zero_disto_h
                        )
                        first, last, masked, total, _, _ = round_forward(offset, ref_p)
                        rms_sq = jnp.square(masked).sum() / jnp.float32(valid_elem_count)
                        pair_max = jnp.sqrt(jnp.max(jnp.mean(jnp.square(masked), axis=-1)))
                        return (
                            first["s"],
                            first["z"],
                            last["s"],
                            last["z"],
                            last["distogram_logits"],
                            total,
                            rms_sq,
                            pair_max,
                        )

                    f_s, f_z, l_s, l_z, l_disto, f_tot_h, f_rms_h, f_pmax_h = eval_round(off_h)
                    fixed_total_f = float(f_tot_h.item())
                    chosen_rms_sq_f, chosen_pmax_f = float(f_rms_h.item()), float(f_pmax_h.item())

                    if not best_is_last_f and best_total_f < fixed_total_f:
                        c_fs, c_fz, c_ls, c_lz, c_ld, c_tot_h, c_rms_h, c_pmax_h = eval_round(best_off_h)
                        if float(c_tot_h.item()) < fixed_total_f:
                            f_s, f_z, l_s, l_z, l_disto = c_fs, c_fz, c_ls, c_lz, c_ld
                            chosen_rms_sq_f, chosen_pmax_f = float(c_rms_h.item()), float(c_pmax_h.item())

                    return (
                        r_sc.keep({"s": l_s, "z": l_z, "distogram_logits": l_disto}),
                        r_sc.keep({"s": f_s, "z": f_z}),
                        chosen_rms_sq_f,
                        chosen_pmax_f,
                        rnd_updates,
                        rnd_early,
                    )

            for rnd, (n_steps, la) in enumerate(zip(round_steps, lookaheads, strict=True)):
                zero_state = zero_at(rnd + la)
                probed, cur_anchor, rms_sq_f, pmax_f, rnd_updates, stopped_early = execute_round(
                    rnd, n_steps, la, cur_anchor, zero_state["distogram_logits"]
                )
                off_rms_sq.append(rms_sq_f)
                max_pair_rms = max(max_pair_rms, pmax_f)
                updates += rnd_updates
                if stopped_early:
                    break

            loss_at_zero, _ = evaluate_host(zero_state)
            pre_release, metrics_pre = evaluate_host(probed)
            probe_state = released = probed
            for step_i in range(max((config.release, *config.probe_releases))):
                probe_state = advance(probe_state)
                if step_i < config.release:
                    zero_state = advance(zero_state)
                    released = probe_state
                if step_i + 1 in config.probe_releases:
                    release_metrics[step_i + 1] = evaluate_host(probe_state)[1]
            after, metrics_after = evaluate_host(released)

            @session.fn(fetch=True)
            def final_jsd(z_disto: jax.Array, r_disto: jax.Array) -> jax.Array:
                ref_p = jax.nn.softmax(jnp.asarray(z_disto, jnp.float32), axis=-1)
                w = valid_pair_mask_h[..., 0].astype(jnp.float32) / jnp.float32(valid_pair_count)
                return _jsd_distogram(ref_p, r_disto, w)

            distogram_jsd = float(np.asarray(final_jsd(zero_state["distogram_logits"], released["distogram_logits"])))
        else:
            loss_at_zero = pre_release = after = before
            released = initial
            metrics_pre = metrics_after = metrics_before

        if not math.isfinite(pre_release) or not math.isfinite(after):
            raise FloatingPointError("nonfinite released steering loss")

        report = SteeringReport(
            loss_before=before,
            loss_at_zero_offset=loss_at_zero,
            loss_before_release=pre_release,
            loss_after_release=after,
            loss_curve=np.asarray(curve),
            steps=updates,
            offset_rms=float(math.sqrt(sum(off_rms_sq) / len(off_rms_sq))) if off_rms_sq else 0.0,
            scale=scale_f,
            seconds_per_step=float(np.median(timings[1:])) if len(timings) > 1 else None,
            metrics_before=metrics_before,
            metrics_before_release=metrics_pre,
            metrics_after_release=metrics_after,
            max_pair_offset_rms=max_pair_rms,
            distogram_jsd=distogram_jsd,
            release_metrics=release_metrics,
        )
        return sc.keep(released), report


# ---------------------------------------------------------------------------
# Reference Boltz-2 SteeringAdapter harness & assertions
# ---------------------------------------------------------------------------


def _run_reference_steer(
    stages: Boltz2Stages,
    objective: OutputLoss,
    config: SteeringConfig,
    *,
    key: jax.Array,
) -> tuple[TrunkState, SteeringReport, TrunkState]:
    model, feats = stages.model, stages._feats
    precision: Precision = stages.precision
    kernel, templates, padded = stages.kernel, stages._ctx.templates, stages._ctx.padded

    with fast_inference(False), autocast(precision_dtype(precision)):
        emb = embed_inputs(model, feats, precision)
        trunk0 = model.trunk(
            feats,
            recycling_steps=0,
            templates=templates,
            kernel=kernel,
            remat=True,
            padded=padded,
            embedded=emb,
            compute_distogram=precision == "fp32",
        )
    if precision != "fp32":
        trunk0 = trunk0._replace(pdistogram=distogram_logits(model, trunk0.z))

    k = int(trunk0.pdistogram.shape[-1])
    dist = DistanceDistribution(
        trunk0.pdistogram,
        bins=np.linspace(2.0, 22.0, k, dtype=np.float32),
        boundaries=np.linspace(2.0, 22.0, k - 1, dtype=np.float32),
        token_mask=np.asarray(feats["token_pad_mask"], dtype=bool),
        asym_id=np.asarray(feats["asym_id"], dtype=np.int32),
    )
    adapter = SteeringAdapter(model, feats, dist, kernel, templates, precision, padded, embedded=emb)
    initial_state = adapter.state(trunk0)
    released, report = steer(adapter, initial_state, objective, key=key, config=config)
    return released, report, initial_state


def _assert_reports_close(got: SteeringReport, ref: SteeringReport, *, atol: float, rtol: float) -> None:
    assert got.steps == ref.steps
    for attr in (
        "loss_before",
        "loss_at_zero_offset",
        "loss_before_release",
        "loss_after_release",
        "loss_curve",
        "offset_rms",
        "scale",
        "max_pair_offset_rms",
        "distogram_jsd",
    ):
        np.testing.assert_allclose(getattr(got, attr), getattr(ref, attr), atol=atol, rtol=rtol)
    for field_name in ("metrics_before", "metrics_before_release", "metrics_after_release"):
        gm, rm = getattr(got, field_name), getattr(ref, field_name)
        assert set(gm) == set(rm)
        for k in gm:
            np.testing.assert_allclose(np.asarray(gm[k]), np.asarray(rm[k]), atol=atol, rtol=rtol)
    assert set(got.release_metrics) == set(ref.release_metrics)
    for depth in got.release_metrics:
        assert set(got.release_metrics[depth]) == set(ref.release_metrics[depth])
        for k in got.release_metrics[depth]:
            np.testing.assert_allclose(
                np.asarray(got.release_metrics[depth][k]),
                np.asarray(ref.release_metrics[depth][k]),
                atol=atol,
                rtol=rtol,
            )


@pytest.fixture(scope="module")
def model() -> Boltz2:
    return _synthetic_model()


@pytest.fixture(scope="module")
def job() -> JobFeatures:
    return _synthetic_job()


@pytest.fixture(scope="module")
def fp32_stages(model: Boltz2, job: JobFeatures) -> Boltz2Stages:
    return Boltz2Stages(model, job, precision="fp32", kernel="xla", binding="fold")


@pytest.fixture(scope="module")
def bf16_stages(model: Boltz2, job: JobFeatures) -> Boltz2Stages:
    return Boltz2Stages(model, job, precision="bf16", kernel="xla", binding="fold")


# ---------------------------------------------------------------------------
# Parity test suite
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rank", [None, 2])
@pytest.mark.parametrize(("rounds", "lookahead", "steps"), [(1, 1, 3), (2, 2, 6), (2, (1, 2), 5)])
def test_fp32_full_steer_parity_rounds_lookahead_and_rank(
    fp32_stages: Boltz2Stages,
    rank: int | None,
    rounds: int,
    lookahead: int | tuple[int, ...],
    steps: int,
) -> None:
    """Full multi-round dense & low-rank parity against ``mufold.steering.steer(SteeringAdapter(...))``."""
    objective = PairContacts([(0, 4), (1, 5)], cutoff=8.0, target_probability=0.95)
    config = SteeringConfig(
        steps=steps,
        lr=0.08,
        rounds=rounds,
        lookahead=lookahead,
        release=2,
        probe_releases=(1, 3),
        pass1_weight=0.25,
        jsd_weight=0.3,
        reg_weight=0.05,
        max_pair_norm=3.0,
        rank=rank,
    )
    key = jax.random.key(17)
    ref_state, ref_report, _ = _run_reference_steer(fp32_stages, objective, config, key=key)

    with Session.local(fp32_stages) as session:
        backend = session.backend
        assert isinstance(backend, LocalBackend)
        released_h, dag_report = steer_via_dag(session, objective, config, key=key)
        got_s = session.fetch(released_h["s"])
        got_z = session.fetch(released_h["z"])
        got_disto = session.fetch(released_h["distogram_logits"])
        assert len(backend.handle_ids) == 6  # initial_handles (3) + released carry (3)
        assert dag_report.seconds_per_step is not None

    np.testing.assert_allclose(got_s, np.asarray(ref_state.carry.s), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(got_z, np.asarray(ref_state.carry.z), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(got_disto, np.asarray(ref_state.distribution.logits), atol=1e-5, rtol=1e-5)
    _assert_reports_close(dag_report, ref_report, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("pair_scope", ["all", "interchain", "local"])
def test_fp32_pair_scope_distance_range_and_unregularized_parity(
    fp32_stages: Boltz2Stages,
    pair_scope: Any,
) -> None:
    """Verify ``pair_scope`` (all/interchain/local), ``PairDistanceRange``, and ``jsd=reg=0, max_pair_norm=None``."""
    objective = PairDistanceRange(
        [(0, 4), (2, 6)], min_distance=4.0, max_distance=10.0, target_probability=0.9, distance_weight=0.1
    )
    config = SteeringConfig(
        steps=4,
        lr=0.1,
        rounds=2,
        lookahead=1,
        release=1,
        jsd_weight=0.0,
        reg_weight=0.0,
        max_pair_norm=None,
        pair_scope=pair_scope,
    )
    key = jax.random.key(23)
    ref_state, ref_report, _ = _run_reference_steer(fp32_stages, objective, config, key=key)

    with Session.local(fp32_stages) as session:
        released_h, dag_report = steer_via_dag(session, objective, config, key=key)
        got_z = session.fetch(released_h["z"])
        got_disto = session.fetch(released_h["distogram_logits"])

    np.testing.assert_allclose(got_z, np.asarray(ref_state.carry.z), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(got_disto, np.asarray(ref_state.distribution.logits), atol=1e-5, rtol=1e-5)
    _assert_reports_close(dag_report, ref_report, atol=1e-5, rtol=1e-5)


class _ConstantZeroGradLoss(_DistogramLoss):
    value: float = eqx.field(static=True, default=1.25)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple[jax.Array, dict]:
        del sequence, key
        assert output.distogram_logits is not None
        val = jnp.float32(self.value) + jnp.float32(0.0) * jnp.sum(output.distogram_logits)
        return val, {"const_loss": val}


class _NonFiniteAfterInitLoss(_DistogramLoss):
    ref_logits: jax.Array
    initial_nan: bool = eqx.field(static=True, default=False)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple[jax.Array, dict]:
        del sequence, key
        assert output.distogram_logits is not None
        diff = jnp.max(jnp.abs(output.distogram_logits - self.ref_logits))
        base = jnp.mean(jnp.square(output.distogram_logits))
        val = jnp.where(jnp.bool_(self.initial_nan) | (diff > jnp.float32(1e-5)), jnp.float32(jnp.nan), base)
        return val, {"loss": val}


def test_edge_cases_steps_zero_tolerance_margin_zero_grad_best_selection_and_nonfinite(
    fp32_stages: Boltz2Stages,
) -> None:
    """Cover steps=0, tolerance stop, margin stop, g_norm==0 stop, best_offset rollback, and nonfinite checks."""
    key = jax.random.key(31)
    obj = PairContacts([(0, 4)], cutoff=8.0, target_probability=0.95)

    with Session.local(fp32_stages) as session:
        fold = session.stage_proxy
        emb = session.initial_handles()["embedded"]
        init_carry = session.run(lambda e: fold.trunk_step(embedded=e, fast_inference=False))(emb)

        # 1. steps=0 passthrough returns caller's initial carry untouched.
        cfg0 = SteeringConfig(steps=0)
        ref0, rep0, _ = _run_reference_steer(fp32_stages, obj, cfg0, key=key)
        rel0, dag0 = steer_via_dag(session, obj, cfg0, initial_carry=init_carry, key=key)
        assert rel0 == init_carry
        np.testing.assert_allclose(session.fetch(rel0["z"]), np.asarray(ref0.carry.z), atol=1e-5, rtol=1e-5)
        _assert_reports_close(dag0, rep0, atol=1e-5, rtol=1e-5)

        # 2. Early stop via tolerance (stops on step 0 of round 0, skips round 1, still releases).
        cfg_tol = SteeringConfig(steps=6, rounds=2, lookahead=2, release=1, tolerance=100.0)
        ref_t, rep_t, _ = _run_reference_steer(fp32_stages, obj, cfg_tol, key=key)
        rel_t, dag_t = steer_via_dag(session, obj, cfg_tol, initial_carry=init_carry, key=key)
        assert dag_t.steps == 0
        assert len(dag_t.loss_curve) == 1
        np.testing.assert_allclose(session.fetch(rel_t["z"]), np.asarray(ref_t.carry.z), atol=1e-5, rtol=1e-5)
        _assert_reports_close(dag_t, rep_t, atol=1e-5, rtol=1e-5)
        session.release(rel_t)

        # 3. Early stop via margin_satisfied (breaks round 0 without stopping round 1).
        easy_obj = PairContacts([(0, 4)], cutoff=21.0, target_probability=0.01)
        cfg_m = SteeringConfig(steps=6, rounds=2, lookahead=1, release=1)
        ref_m, rep_m, _ = _run_reference_steer(fp32_stages, easy_obj, cfg_m, key=key)
        rel_m, dag_m = steer_via_dag(session, easy_obj, cfg_m, initial_carry=init_carry, key=key)
        assert dag_m.steps == 0
        assert len(dag_m.loss_curve) == 2
        np.testing.assert_allclose(session.fetch(rel_m["z"]), np.asarray(ref_m.carry.z), atol=1e-5, rtol=1e-5)
        _assert_reports_close(dag_m, rep_m, atol=1e-5, rtol=1e-5)
        session.release(rel_m)

        # 4. Zero-gradient stop (g_norm == 0.0).
        zg_obj = _ConstantZeroGradLoss()
        cfg_zg = SteeringConfig(steps=4, rounds=1, lookahead=1, release=1, jsd_weight=0.0, reg_weight=0.0)
        ref_zg, rep_zg, _ = _run_reference_steer(fp32_stages, zg_obj, cfg_zg, key=key)
        rel_zg, dag_zg = steer_via_dag(session, zg_obj, cfg_zg, initial_carry=init_carry, key=key)
        assert dag_zg.steps == 0
        assert dag_zg.offset_rms == 0.0
        np.testing.assert_allclose(session.fetch(rel_zg["z"]), np.asarray(ref_zg.carry.z), atol=1e-5, rtol=1e-5)
        _assert_reports_close(dag_zg, rep_zg, atol=1e-5, rtol=1e-5)
        session.release(rel_zg)

        # 5. Overshooting high-LR step triggers post-loop best_offset candidate comparison & rollback.
        cfg_hi = SteeringConfig(
            steps=4, lr=2.5, rounds=1, lookahead=1, release=1, jsd_weight=0.0, reg_weight=0.0, max_pair_norm=None
        )
        ref_hi, rep_hi, _ = _run_reference_steer(fp32_stages, obj, cfg_hi, key=key)
        rel_hi, dag_hi = steer_via_dag(session, obj, cfg_hi, initial_carry=init_carry, key=key)
        np.testing.assert_allclose(session.fetch(rel_hi["z"]), np.asarray(ref_hi.carry.z), atol=1e-5, rtol=1e-5)
        _assert_reports_close(dag_hi, rep_hi, atol=1e-5, rtol=1e-5)
        session.release(rel_hi)

        # 6. Non-finite initial loss raises ValueError; non-finite loop loss raises FloatingPointError.
        init_logits = jnp.asarray(session.fetch(init_carry["distogram_logits"]), dtype=jnp.float32)
        with pytest.raises(ValueError, match="initial steering loss is not finite"):
            steer_via_dag(
                session,
                _NonFiniteAfterInitLoss(ref_logits=init_logits, initial_nan=True),
                SteeringConfig(steps=2, rounds=1, lookahead=1),
                initial_carry=init_carry,
                key=key,
            )

        nan_after_init = _NonFiniteAfterInitLoss(ref_logits=init_logits, initial_nan=False)
        nan_cfg = SteeringConfig(steps=3, lr=1.0, rounds=1, lookahead=1, jsd_weight=0.0, reg_weight=0.0)
        with pytest.raises(FloatingPointError, match="nonfinite"):
            _run_reference_steer(fp32_stages, nan_after_init, nan_cfg, key=key)
        with pytest.raises(FloatingPointError, match="nonfinite"):
            steer_via_dag(session, nan_after_init, nan_cfg, initial_carry=init_carry, key=key)


def test_padded_job_parity(model: Boltz2, job: JobFeatures) -> None:
    """Verify padded ``PadTo`` jobs produce exact steering parity on real and padded tokens."""
    padded_stages = Boltz2Stages(model, job, precision="fp32", kernel="xla", pad_to=PadTo(tokens=12, atoms=64))
    objective = PairContacts([(0, 4), (1, 5)], cutoff=8.0, target_probability=0.95)
    config = SteeringConfig(steps=4, rounds=2, lookahead=1, release=1, pair_scope="local")
    key = jax.random.key(41)
    ref_state, ref_report, _ = _run_reference_steer(padded_stages, objective, config, key=key)

    with Session.local(padded_stages) as session:
        released_h, dag_report = steer_via_dag(session, objective, config, key=key)
        got_z = session.fetch(released_h["z"])
        got_disto = session.fetch(released_h["distogram_logits"])

    np.testing.assert_allclose(got_z, np.asarray(ref_state.carry.z), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(got_disto, np.asarray(ref_state.distribution.logits), atol=1e-5, rtol=1e-5)
    _assert_reports_close(dag_report, ref_report, atol=1e-5, rtol=1e-5)


def test_bf16_parity_zero_stage_recompiles_and_warm_fn_reuse(bf16_stages: Boltz2Stages) -> None:
    """Verify ``bf16`` parity vs ``SteeringAdapter(..., precision='bf16')`` + 0 stage/FnId recompiles on retune."""
    objective = PairContacts([(0, 4), (1, 5)], cutoff=8.0, target_probability=0.95)
    cfg1 = SteeringConfig(
        steps=4,
        lr=0.08,
        rounds=2,
        lookahead=2,
        release=1,
        pass1_weight=0.25,
        jsd_weight=0.3,
        reg_weight=0.05,
        max_pair_norm=3.0,
    )
    key = jax.random.key(53)
    ref_state, ref_report, _ = _run_reference_steer(bf16_stages, objective, cfg1, key=key)

    with Session.local(bf16_stages) as session:
        backend = session.backend
        assert isinstance(backend, LocalBackend)
        released1, rep1 = steer_via_dag(session, objective, cfg1, key=key)
        got_s = session.fetch(released1["s"])
        got_z = session.fetch(released1["z"])
        got_disto = session.fetch(released1["distogram_logits"])
        assert released1["s"].dtype == "f32"
        assert released1["z"].dtype == "bf16"
        assert released1["distogram_logits"].dtype == "f32"

        # Boltz2Stages keeps 1D s/s_init in fp32 + quadratic z in bf16; z/distogram/report match to <=1e-4.
        np.testing.assert_allclose(got_s, np.asarray(ref_state.carry.s, np.float32), atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(
            got_z.astype(np.float32), np.asarray(ref_state.carry.z, np.float32), atol=1e-4, rtol=1e-4
        )
        np.testing.assert_allclose(
            got_disto, np.asarray(ref_state.distribution.logits, np.float32), atol=1e-4, rtol=1e-4
        )
        _assert_reports_close(rep1, ref_report, atol=1e-4, rtol=1e-4)
        session.release(released1)

        # Second steer_via_dag call with tweaked hyperparameters -> 0 stage recompiles AND 0 FunctionIR recompiles!
        stage_compiles = backend.stage_cache.compile_count
        fn_compiles = backend.fn_cache.compile_count
        cfg2 = SteeringConfig(
            steps=6,
            lr=0.04,
            lr_floor=0.2,
            rounds=2,
            lookahead=2,
            release=1,
            pass1_weight=0.4,
            jsd_weight=0.15,
            reg_weight=0.02,
            max_pair_norm=2.0,
            tolerance=0.001,
        )
        released2, rep2 = steer_via_dag(session, objective, cfg2, key=jax.random.key(59))
        assert backend.stage_cache.compile_count == stage_compiles
        assert backend.fn_cache.compile_count == fn_compiles
        assert rep2.steps > 0
        session.release(released2)


@pytest.mark.parametrize("confidence_trunk", ["unsteered", "steered"])
def test_steered_predict_pipeline_sample_and_confidence_parity(
    fp32_stages: Boltz2Stages,
    confidence_trunk: Any,
) -> None:
    """Full ``steer_via_dag -> sample -> confidence`` pipeline matches direct ``Boltz2`` steered prediction."""
    objective = PairContacts([(0, 4), (1, 5)], cutoff=8.0, target_probability=0.95)
    config = SteeringConfig(steps=4, rounds=2, lookahead=1, release=1, confidence_trunk=confidence_trunk)
    steer_key, sample_key = jax.random.key(67), jax.random.key(71)

    ref_released, ref_report, ref_initial = _run_reference_steer(fp32_stages, objective, config, key=steer_key)
    model, feats = fp32_stages.model, fp32_stages._feats
    ref_ctx = model.score_context(feats, ref_released.output, ad_compatible=False)
    ref_coords = boltz_sample(
        model.structure_module, ref_ctx, DiffusionConfig(), num_samples=2, num_steps=2, key=sample_key
    )
    ref_conf_trunk = ref_released.output if confidence_trunk == "steered" else ref_initial.output
    ref_conf = model.confidence(
        feats, ref_conf_trunk, ref_coords, kernel="xla", remat=True, padded=False, keep_pair_logits=False
    )

    with Session.local(fp32_stages) as session:
        fold = session.stage_proxy
        emb_h = session.initial_handles()["embedded"]
        init_carry = session.run(lambda e: fold.trunk_step(embedded=e, fast_inference=False))(emb_h)
        released_h, dag_report = steer_via_dag(session, objective, config, initial_carry=init_carry, key=steer_key)
        conf_carry = released_h if confidence_trunk == "steered" else init_carry

        def sample_and_score(s_samp: Any, z_samp: Any, s_conf: Any, z_conf: Any, disto_conf: Any, e: Any, k: Any):
            coords = fold.sample(s=s_samp, z=z_samp, embedded=e, key=k, num_samples=2, steps=2)["coords"]
            conf = fold.confidence(
                s=s_conf,
                z=z_conf,
                embedded=e,
                coords=coords,
                distogram_logits=disto_conf,
                keep_logits=False,
                remat=True,
                fast_inference=False,
            )
            return coords, conf["plddt_token"], conf["ptm"], conf["iptm"], conf["ranking_score"]

        dag_coords, dag_plddt, dag_ptm, dag_iptm, dag_rank = session.run(sample_and_score, fetch=True)(
            released_h["s"],
            released_h["z"],
            conf_carry["s"],
            conf_carry["z"],
            conf_carry["distogram_logits"],
            emb_h,
            sample_key,
        )

    _assert_reports_close(dag_report, ref_report, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(dag_coords, np.asarray(ref_coords), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(dag_plddt, np.asarray(ref_conf["plddt"]), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(dag_ptm, np.asarray(ref_conf["ptm"]), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(dag_iptm, np.asarray(ref_conf["iptm"]), atol=1e-4, rtol=1e-4)
    assert np.all(np.isfinite(dag_rank))
