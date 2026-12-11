"""Custom AD, PyTree workflows, real ``mufold`` steering/design objectives, and zero-recompilation caching tests."""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from pydantic import ValidationError

import mufold.ir as ir
from mufold.design.losses import rounded, straight_through
from mufold.design.optimizers import projection_simplex
from mufold.design.structure import BinderTargetContact, OutputLoss, PairContacts, PairDistanceRange, StructureOutput
from mufold.distributions import DistanceDistribution
from mufold.geometry import weighted_rigid_align
from mufold.ir import schema as ir_schema
from mufold.steering import _jsd_distogram, _jsd_weights, _materialize_offset, _opt_step


def _roundtrip_ir(fn_ir: ir.FunctionIR) -> ir.FunctionIR:
    raw_json = fn_ir.model_dump_json(exclude_none=True)
    parsed_json = ir.FunctionIR.model_validate_json(raw_json)
    parsed_doc = ir.FunctionIR.model_validate(parsed_json.document())
    assert parsed_json.skeleton.digest() == fn_ir.skeleton.digest()
    assert parsed_doc.skeleton.digest() == fn_ir.skeleton.digest()
    return parsed_doc


def _assert_allclose(actual: Any, expected: Any, *, atol: float = 1e-5, rtol: float = 1e-5) -> None:
    a_leaves, a_tree = jax.tree.flatten(actual)
    e_leaves, e_tree = jax.tree.flatten(expected)
    assert a_tree == e_tree
    for a, e in zip(a_leaves, e_leaves, strict=True):
        a_np = np.asarray(a)
        e_np = np.asarray(e)
        assert a_np.shape == e_np.shape
        assert a_np.dtype == e_np.dtype
        if np.issubdtype(e_np.dtype, np.floating) or e_np.dtype == ml_dtypes.bfloat16:
            np.testing.assert_allclose(
                a_np.astype(np.float32),
                e_np.astype(np.float32),
                atol=atol,
                rtol=rtol,
            )
        else:
            np.testing.assert_array_equal(a_np, e_np)


def test_custom_ad_straight_through_rigid_align_and_simplex() -> None:
    # 1. straight_through (@jax.custom_jvp)
    def st_loss(logits: jax.Array, target: jax.Array) -> jax.Array:
        probs = jax.nn.softmax(logits, axis=-1)
        hard = straight_through(probs)
        return jnp.sum(hard * target)

    logits0 = jnp.array([[0.1, 1.5, -0.3, 0.4], [2.0, -0.5, 0.2, 0.1]], dtype=jnp.float32)
    target0 = jnp.array([[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 2.0, 0.0]], dtype=jnp.float32)
    st_ir = _roundtrip_ir(ir.trace(st_loss)(logits0, target0))
    assert any(e.op == "custom_jvp" for e in st_ir.skeleton.ops)

    assert jnp.allclose(ir.evaluate(st_ir, logits0, target0), jnp.sum(rounded(jax.nn.softmax(logits0)) * target0))
    ref_st_v, ref_st_g = jax.value_and_grad(st_loss)(logits0, target0)
    got_st_v, got_st_g = jax.value_and_grad(lambda l: ir.evaluate(st_ir, l, target0))(logits0)
    assert float(jnp.linalg.norm(got_st_g)) > 0.1
    _assert_allclose(got_st_v, ref_st_v)
    _assert_allclose(got_st_g, ref_st_g)

    # 2. weighted_rigid_align (@jax.custom_vjp) across both proper rotation (det=+1) and reflection (det=-1)
    t_coords = jnp.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 2.0, 0.0], [0.2, 0.3, 1.8], [1.1, 1.2, -0.7]])
    rot_mat = jnp.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    refl_mat = jnp.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    p_rot = t_coords @ rot_mat + jnp.array([1.0, -2.0, 0.5])
    p_refl = t_coords @ refl_mat + jnp.array([-0.5, 1.2, 0.3]) + 0.05
    weights = jnp.array([1.0, 0.8, 1.2, 0.5, 1.0], dtype=jnp.float32)
    mask = jnp.array([1.0, 1.0, 1.0, 1.0, 0.0], dtype=jnp.float32)

    for p_coords in (p_rot, p_refl):
        for stop_grad in (True, False):

            def wra_fn(tc: jax.Array, pc: jax.Array, sg: bool = stop_grad) -> jax.Array:
                return weighted_rigid_align(tc, pc, weights, mask, stop_alignment_gradient=sg)

            wra_ir = _roundtrip_ir(ir.trace(wra_fn)(t_coords, p_coords))
            assert any(e.op == "custom_vjp" for e in wra_ir.skeleton.ops)
            rv, rg = jax.value_and_grad(lambda tc, pc, fn=wra_fn: jnp.sum(fn(tc, pc) ** 2), argnums=(0, 1))(
                t_coords, p_coords
            )
            gv, gg = jax.value_and_grad(
                lambda tc, pc, cur_ir=wra_ir: jnp.sum(ir.evaluate(cur_ir, tc, pc) ** 2),
                argnums=(0, 1),
            )(t_coords, p_coords)
            _assert_allclose(gv, rv, atol=1e-5, rtol=1e-5)
            _assert_allclose(gg, rg, atol=1e-5, rtol=1e-5)

    # 3. projection_simplex
    raw_p = jnp.array([[0.7, -0.2, 0.9, 0.1], [-0.5, 0.2, 0.3, 1.5]], dtype=jnp.float32)
    forbid = jnp.array([False, True, False, False])
    ps_ir = _roundtrip_ir(ir.trace(projection_simplex)(raw_p, forbid))
    rv, rg = jax.value_and_grad(lambda z: jnp.sum(projection_simplex(z, forbid) * jnp.arange(4, dtype=jnp.float32)))(
        raw_p
    )
    gv, gg = jax.value_and_grad(lambda z: jnp.sum(ir.evaluate(ps_ir, z, forbid) * jnp.arange(4, dtype=jnp.float32)))(
        raw_p
    )
    _assert_allclose(gv, rv)
    _assert_allclose(gg, rg)


def test_p1_custom_jvp_rejects_closed_over_dynamic_float_tracer() -> None:
    def outer_bad_primal(x: jax.Array, w_dyn: jax.Array) -> jax.Array:
        @jax.custom_jvp
        def inner(z: jax.Array) -> jax.Array:
            return z * w_dyn

        @inner.defjvp
        def inner_jvp(primals: tuple[jax.Array], tangents: tuple[jax.Array]) -> tuple[jax.Array, jax.Array]:
            (z,), (dz,) = primals, tangents
            return z * w_dyn, dz * w_dyn

        return inner(x)

    with pytest.raises(ValueError, match="custom_jvp cannot close over dynamic floating-point"):
        ir.trace(outer_bad_primal)(jnp.ones((3,)), jnp.ones((3,)))

    def outer_bad_jvp_only(x: jax.Array, w_dyn: jax.Array) -> jax.Array:
        @jax.custom_jvp
        def inner(z: jax.Array) -> jax.Array:
            return z * 2.0

        @inner.defjvp
        def inner_jvp(primals: tuple[jax.Array], tangents: tuple[jax.Array]) -> tuple[jax.Array, jax.Array]:
            (z,), (dz,) = primals, tangents
            return z * 2.0, dz * w_dyn

        return inner(x)

    with pytest.raises(ValueError, match="custom_jvp cannot close over dynamic floating-point"):
        ir.trace(outer_bad_jvp_only)(jnp.ones((3,)), jnp.ones((3,)))

    w_static = jnp.array([1.5, -0.5, 2.0], dtype=jnp.float32)

    @jax.custom_jvp
    def static_scale(z: jax.Array) -> jax.Array:
        return z * w_static

    @static_scale.defjvp
    def static_scale_jvp(primals: tuple[jax.Array], tangents: tuple[jax.Array]) -> tuple[jax.Array, jax.Array]:
        (z,), (dz,) = primals, tangents
        return z * w_static, dz * w_static

    def valid_fn(x: jax.Array, mask: jax.Array) -> jax.Array:
        return jnp.sum(jax.nn.softmax(static_scale(x), where=mask) * jnp.arange(1.0, 4.0))

    x0 = jnp.array([0.4, -0.2, 1.1], dtype=jnp.float32)
    m0 = jnp.array([True, False, True])
    ok_ir = _roundtrip_ir(ir.trace(valid_fn)(x0, m0))
    rv, rg = jax.value_and_grad(valid_fn)(x0, m0)
    gv, gg = jax.value_and_grad(lambda z: ir.evaluate(ok_ir, z, m0))(x0)
    _assert_allclose(gv, rv)
    _assert_allclose(gg, rg)


def test_pytree_containers_and_structural_invariant_rejections() -> None:
    def pytree_fn(
        bundle: dict[str, tuple[jax.Array, None] | list[jax.Array]],
        *,
        scale: jax.Array,
    ) -> dict[str, Any]:
        arr, nothing = bundle["pair"]  # type: ignore[misc]
        lst = bundle["items"]  # type: ignore[assignment]
        assert nothing is None
        return {"scaled": (arr * scale, None), "list_sum": [lst[0] + lst[1]]}

    in_bundle = {"pair": (jnp.array([1.0, 2.0]), None), "items": [jnp.array([3.0, 4.0]), jnp.array([5.0, 6.0])]}
    pt_ir = _roundtrip_ir(ir.trace(pytree_fn)(in_bundle, scale=jnp.float32(2.5)))
    got = ir.evaluate(pt_ir, in_bundle, scale=jnp.float32(2.5))
    assert got["scaled"][1] is None
    _assert_allclose(got["scaled"][0], jnp.array([2.5, 5.0]))
    _assert_allclose(got["list_sum"][0], jnp.array([8.0, 10.0]))

    with pytest.raises(ValidationError, match="undefined or post-defined SSA variable"):
        ir.FunctionSkeleton.model_validate(
            {
                "inputs": [{"name": "v0", "shape": [4], "dtype": "f32"}],
                "consts": [],
                "ops": [{"op": "neg", "args": ["v_missing"], "out": ["v1"]}],
                "outputs": ["v1"],
            }
        )

    with pytest.raises(ValidationError, match="reshape element count mismatch"):
        ir.FunctionSkeleton.model_validate(
            {
                "inputs": [{"name": "v0", "shape": [4], "dtype": "f32"}],
                "consts": [],
                "ops": [{"op": "reshape", "args": ["v0"], "params": {"new_sizes": [2, 3]}, "out": ["v1"]}],
                "outputs": ["v1"],
            }
        )

    oversized = b'{"ir_version": 1, "padding": "' + (b"x" * (ir_schema.MAX_WIRE_BYTES + 16)) + b'"}'
    with pytest.raises(ValueError, match="exceeds"):
        ir.FunctionIR.model_validate_json(oversized)


def test_p2_dict_key_ordering_and_in_tree_structure_validation() -> None:
    def dict_fn(payload: dict[str, jax.Array], *, scale: jax.Array) -> jax.Array:
        return (payload["z_first"] - 2.0 * payload["a_second"]) * scale

    traced_input = {"z_first": jnp.array([10.0, 20.0]), "a_second": jnp.array([1.0, 3.0])}
    d_ir = _roundtrip_ir(ir.trace(dict_fn)(traced_input, scale=jnp.float32(0.5)))

    for runtime_dict in (
        {"z_first": jnp.array([10.0, 20.0]), "a_second": jnp.array([1.0, 3.0])},
        {"a_second": jnp.array([1.0, 3.0]), "z_first": jnp.array([10.0, 20.0])},
    ):
        _assert_allclose(
            ir.evaluate(d_ir, runtime_dict, scale=jnp.float32(0.5)),
            dict_fn(runtime_dict, scale=jnp.float32(0.5)),
        )
        ref_g = jax.grad(lambda d: jnp.sum(dict_fn(d, scale=jnp.float32(0.5))))(runtime_dict)
        got_g = jax.grad(lambda d: jnp.sum(ir.evaluate(d_ir, d, scale=jnp.float32(0.5))))(runtime_dict)
        _assert_allclose(got_g, ref_g)

    with pytest.raises(ValueError, match="input PyTree mismatch"):
        ir.evaluate(d_ir, {"wrong_key": jnp.array([10.0, 20.0]), "a_second": jnp.array([1.0, 3.0])}, scale=0.5)
    with pytest.raises(ValueError, match="input PyTree mismatch"):
        ir.evaluate(d_ir, (jnp.array([10.0, 20.0]), jnp.array([1.0, 3.0])), scale=0.5)
    with pytest.raises(ValueError, match="input PyTree mismatch"):
        ir.evaluate(d_ir, traced_input, 0.5)


def _make_distogram_fixture() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    key = jax.random.key(2026)
    logits = jax.random.normal(key, (8, 8, 16), dtype=jnp.float32)
    bins = jnp.linspace(2.0, 22.0, 16, dtype=jnp.float32)
    boundaries = jnp.linspace(2.5, 21.5, 15, dtype=jnp.float32)
    token_mask = jnp.array([True, True, True, True, True, True, False, False])
    asym_id = jnp.array([0, 0, 0, 1, 1, 1, 0, 0], dtype=jnp.int32)
    return logits, bins, boundaries, token_mask, asym_id


def test_steering_helpers_roundtrip_and_vjp_parity() -> None:
    logits, bins, boundaries, token_mask, asym_id = _make_distogram_fixture()
    dist = DistanceDistribution(
        logits,
        bins=bins,
        boundaries=boundaries,
        token_mask=token_mask,
        asym_id=asym_id,
    )

    def jw_fn(l_arr: jax.Array) -> jax.Array:
        d = DistanceDistribution(
            l_arr,
            bins=bins,
            boundaries=boundaries,
            token_mask=token_mask,
            asym_id=asym_id,
        )
        return _jsd_weights(d, True, 0.25)

    jw_ir = _roundtrip_ir(ir.trace(jw_fn, name="jsd_weights")(logits))
    _assert_allclose(ir.evaluate(jw_ir, logits), jw_fn(logits))

    weights = jw_fn(logits)
    ref_probs = dist.probabilities
    perturbed_logits = logits + 0.3
    jd_ir = _roundtrip_ir(ir.trace(_jsd_distogram, name="jsd_distogram")(ref_probs, perturbed_logits, weights))
    rv, rg = jax.value_and_grad(lambda l: _jsd_distogram(ref_probs, l, weights))(perturbed_logits)
    gv, gg = jax.value_and_grad(lambda l: ir.evaluate(jd_ir, ref_probs, l, weights))(perturbed_logits)
    _assert_allclose(gv, rv)
    _assert_allclose(gg, rg)

    pair_mask = (token_mask[:, None] & token_mask[None, :])[..., None]
    full_p = jax.random.normal(jax.random.key(1), (8, 8, 12))
    mo_full_ir = _roundtrip_ir(ir.trace(_materialize_offset)(full_p, pair_mask))
    rv, rg = jax.value_and_grad(lambda p: jnp.sum(_materialize_offset(p, pair_mask) ** 2))(full_p)
    gv, gg = jax.value_and_grad(lambda p: jnp.sum(ir.evaluate(mo_full_ir, p, pair_mask) ** 2))(full_p)
    _assert_allclose(gv, rv)
    _assert_allclose(gg, rg)

    lr_p = (
        jax.random.normal(jax.random.key(2), (8, 3, 12)),
        jax.random.normal(jax.random.key(3), (8, 3, 12)),
    )
    mo_lr_ir = _roundtrip_ir(ir.trace(_materialize_offset)(lr_p, pair_mask))
    rv_lr, rg_lr = jax.value_and_grad(lambda p: jnp.sum(_materialize_offset(p, pair_mask) ** 2))(lr_p)
    gv_lr, gg_lr = jax.value_and_grad(lambda p: jnp.sum(ir.evaluate(mo_lr_ir, p, pair_mask) ** 2))(lr_p)
    _assert_allclose(gv_lr, rv_lr)
    _assert_allclose(gg_lr, rg_lr)

    param_mask = token_mask[:, None, None]
    for p_init, g_init in [
        (full_p, jax.random.normal(jax.random.key(4), (8, 8, 12))),
        (lr_p, (jax.random.normal(jax.random.key(5), (8, 3, 12)), jax.random.normal(jax.random.key(6), (8, 3, 12)))),
    ]:
        m_init = jax.tree.map(jnp.zeros_like, p_init)
        v_init = jax.tree.map(jnp.zeros_like, p_init)

        def opt_fn(p: Any, g: Any, m: Any, v: Any, sn: jax.Array, lr: jax.Array) -> Any:
            return _opt_step(p, g, m, v, param_mask, pair_mask, sn, lr, 3.0)

        opt_ir = _roundtrip_ir(ir.trace(opt_fn)(p_init, g_init, m_init, v_init, jnp.float32(2.0), jnp.float32(0.08)))
        got = ir.evaluate(opt_ir, p_init, g_init, m_init, v_init, jnp.float32(2.0), jnp.float32(0.08))
        ref = opt_fn(p_init, g_init, m_init, v_init, jnp.float32(2.0), jnp.float32(0.08))
        _assert_allclose(got, ref)


def test_design_structure_objectives_roundtrip_and_vjp_parity() -> None:
    logits, bins, boundaries, token_mask, asym_id = _make_distogram_fixture()
    rows = jnp.arange(6, dtype=jnp.int32)
    binder_rows = jnp.array([0, 1, 2], dtype=jnp.int32)
    target_rows = jnp.array([3, 4, 5], dtype=jnp.int32)

    objectives = [
        (
            "pair_contacts",
            PairContacts([[0, 3], [1, 4]], cutoff=8.0, contact=[True, False], distance_weight=0.2, max_loss=4.0),
            rows,
            rows,
            True,
        ),
        (
            "pair_distance_range",
            PairDistanceRange([[0, 4], [2, 5]], min_distance=4.0, max_distance=11.0, distance_weight=0.15),
            rows,
            rows,
            True,
        ),
        (
            "binder_target_shared",
            BinderTargetContact(contact_distance=12.0, paratope_size=2),
            rows,
            rows,
            True,
        ),
        (
            "binder_target_split",
            BinderTargetContact(contact_distance=10.0, paratope_size=2),
            binder_rows,
            target_rows,
            False,
        ),
    ]

    for obj_name, objective, b_rows, t_rows, shared in objectives:

        def eval_obj(
            dist_logits: jax.Array,
            obj: OutputLoss = objective,
            br: jax.Array = b_rows,
            tr: jax.Array = t_rows,
            sh: bool = shared,
        ) -> tuple[jax.Array, dict[str, jax.Array]]:
            out = StructureOutput(
                distogram_logits=dist_logits,
                distogram_bins=bins,
                distogram_boundaries=boundaries,
                full_sequence=jnp.zeros((8, 20), dtype=jnp.float32),
                residue_idx=jnp.arange(8, dtype=jnp.int32),
                asym_id=asym_id,
                token_mask=token_mask,
                binder_rows=br,
                target_rows=tr,
                shared_contact_rows=sh,
            )
            return obj(jnp.zeros((br.size, 20), dtype=jnp.float32), out, key=jax.random.key(0))

        obj_ir = _roundtrip_ir(ir.trace(eval_obj, name=obj_name)(logits))
        got_loss, got_metrics = ir.evaluate(obj_ir, logits)
        ref_loss, ref_metrics = eval_obj(logits)
        _assert_allclose(got_loss, ref_loss)
        _assert_allclose(got_metrics, ref_metrics)

        ref_grad = jax.grad(lambda l, fn=eval_obj: fn(l)[0])(logits)
        got_grad = jax.grad(lambda l, cur_ir=obj_ir: ir.evaluate(cur_ir, l)[0])(logits)
        _assert_allclose(got_grad, ref_grad)


def test_zero_recompilation_across_hyperparameters_and_names() -> None:
    logits, bins, boundaries, token_mask, asym_id = _make_distogram_fixture()
    rows = jnp.arange(6, dtype=jnp.int32)

    def make_weighted_pc_fn(
        pairs: Any,
        cutoff: float,
        weight: float,
        target_prob: float,
        dist_w: float,
        max_l: float,
    ) -> Callable[[jax.Array], jax.Array]:
        term = weight * PairContacts(
            pairs,
            cutoff=cutoff,
            target_probability=target_prob,
            distance_weight=dist_w,
            max_loss=max_l,
        )

        def loss_fn(dist_logits: jax.Array) -> jax.Array:
            out = StructureOutput(
                distogram_logits=dist_logits,
                distogram_bins=bins,
                distogram_boundaries=boundaries,
                full_sequence=jnp.zeros((8, 20), dtype=jnp.float32),
                residue_idx=jnp.arange(8, dtype=jnp.int32),
                asym_id=asym_id,
                token_mask=token_mask,
                binder_rows=rows,
                target_rows=rows,
                shared_contact_rows=True,
            )
            loss, _ = term(jnp.zeros((6, 20), dtype=jnp.float32), out, key=jax.random.key(0))
            return loss

        return loss_fn

    fn_a = make_weighted_pc_fn([[0, 3], [1, 4]], cutoff=5.0, weight=0.5, target_prob=0.95, dist_w=0.1, max_l=5.0)
    fn_b = make_weighted_pc_fn([[2, 5], [0, 4]], cutoff=13.0, weight=2.25, target_prob=0.75, dist_w=0.6, max_l=2.0)

    ir_a = _roundtrip_ir(ir.trace(fn_a, name="restraint_round_1")(logits))
    ir_b = _roundtrip_ir(ir.trace(fn_b, name="restraint_round_2")(logits))
    assert ir_a.name != ir_b.name
    assert ir_a.skeleton.digest() == ir_b.skeleton.digest()

    pc_cache = ir.FunctionCache()
    val_a = ir.evaluate(ir_a, logits, cache=pc_cache)
    val_b = ir.evaluate(ir_b, logits, cache=pc_cache)
    assert pc_cache.compile_count == 1
    assert pc_cache.hit_count == 1
    assert not jnp.allclose(val_a, val_b)
    _assert_allclose(val_a, fn_a(logits))
    _assert_allclose(val_b, fn_b(logits))

    pair_mask = (token_mask[:, None] & token_mask[None, :])[..., None]
    param_mask = token_mask[:, None, None]
    p0 = jax.random.normal(jax.random.key(10), (8, 8, 8))
    g0 = jax.random.normal(jax.random.key(11), (8, 8, 8))
    m0 = jnp.zeros_like(p0)
    v0 = jnp.zeros_like(p0)

    def opt_a(p: jax.Array, g: jax.Array, m: jax.Array, v: jax.Array) -> Any:
        return _opt_step(p, g, m, v, param_mask, pair_mask, jnp.float32(1.0), jnp.float32(0.08), 3.0)

    def opt_b(p: jax.Array, g: jax.Array, m: jax.Array, v: jax.Array) -> Any:
        return _opt_step(p, g, m, v, param_mask, pair_mask, jnp.float32(9.0), jnp.float32(0.02), 1.2)

    opt_ir_a = _roundtrip_ir(ir.trace(opt_a, name="opt_step_a")(p0, g0, m0, v0))
    opt_ir_b = _roundtrip_ir(ir.trace(opt_b, name="opt_step_b")(p0, g0, m0, v0))
    assert opt_ir_a.skeleton.digest() == opt_ir_b.skeleton.digest()

    opt_cache = ir.FunctionCache()
    res_a = ir.evaluate(opt_ir_a, p0, g0, m0, v0, cache=opt_cache)
    res_b = ir.evaluate(opt_ir_b, p0, g0, m0, v0, cache=opt_cache)
    assert opt_cache.compile_count == 1
    assert opt_cache.hit_count == 1
    _assert_allclose(res_a, opt_a(p0, g0, m0, v0))
    _assert_allclose(res_b, opt_b(p0, g0, m0, v0))
