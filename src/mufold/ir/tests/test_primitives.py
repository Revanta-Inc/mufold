"""Value + VJP parity across ~75 JAX primitives, structured control flow, PRNG, OOB safety, and constants."""

import json
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.lax as lax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from pydantic import ValidationError

import mufold.ir as ir
from mufold.ir import _ops as ir_ops
from mufold.ir import decode as ir_decode
from mufold.ir import encode as ir_encode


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


def test_jax_version_guard_and_compiler_options(monkeypatch: pytest.MonkeyPatch) -> None:
    ir_encode._require_supported_jax()
    monkeypatch.setattr(jax, "__version__", "0.10.0")
    with pytest.raises(RuntimeError, match=r"jax>=0\.12\.0"):
        ir_encode._require_supported_jax()
    monkeypatch.undo()

    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    assert ir_decode.ir_compiler_options() is None
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert ir_decode.ir_compiler_options() == {
        "xla_gpu_enable_triton_gemm": False,
        "xla_disable_hlo_passes": "cublas-pad-for-gemms,dot-merger",
        "xla_gpu_autotune_level": 0,
    }


def test_elementwise_float_primitives_value_and_grad() -> None:
    def float_zoo(x: jax.Array, y: jax.Array) -> jax.Array:
        pos = jnp.abs(x) + 0.25
        unit = jnp.clip(x, -0.5, 0.5)
        u = (
            -x
            + jnp.abs(x - 0.1)
            + jnp.square(x)
            + jnp.exp(unit)
            + jnp.log(pos)
            + jnp.log1p(pos)
            + jnp.expm1(unit)
            + jnp.sqrt(pos)
            + lax.rsqrt(pos)
            + lax.cbrt(pos)
            + jnp.sin(x)
            + jnp.cos(x)
            + jnp.tan(unit)
            + jnp.asin(unit)
            + jnp.acos(unit)
            + jnp.atan(x)
            + jnp.sinh(unit)
            + jnp.cosh(unit)
            + jnp.tanh(x)
            + jnp.asinh(x)
            + jnp.acosh(pos + 1.1)
            + jnp.atanh(unit)
            + lax.logistic(x)
            + lax.erf(x)
            + lax.erfc(x)
            + lax.erf_inv(unit)
            + lax.integer_pow(x, 3)
        )
        non_diff = (
            jnp.floor(x)
            + jnp.ceil(x)
            + lax.round(x, lax.RoundingMethod.TO_NEAREST_EVEN)
            + lax.round(x, lax.RoundingMethod.AWAY_FROM_ZERO)
            + jnp.sign(x)
            + lax.stop_gradient(x * 2.0)
            + jnp.where(lax.is_finite(x), 1.0, 0.0)
        )
        b = (
            (u + y)
            + (x - y)
            + (x * y)
            + (x / (jnp.abs(y) + 0.5))
            + jnp.remainder(pos, jnp.abs(y) + 0.5)
            + jnp.power(pos, jnp.clip(y, 0.5, 2.0))
            + jnp.atan2(x, pos)
            + jnp.maximum(x, y)
            + jnp.minimum(x, y)
            + lax.clamp(-1.0, x + y, 1.0)
        )
        return jnp.sum(b + non_diff)

    x0 = jnp.array([-0.4, -0.15, 0.2, 0.35], dtype=jnp.float32)
    y0 = jnp.array([0.3, -0.25, 0.6, 0.8], dtype=jnp.float32)

    fn_ir = _roundtrip_ir(ir.trace(float_zoo)(x0, y0))
    ref_val, ref_grads = jax.value_and_grad(float_zoo, argnums=(0, 1))(x0, y0)
    got_val, got_grads = jax.value_and_grad(lambda a, b: ir.evaluate(fn_ir, a, b), argnums=(0, 1))(x0, y0)
    _assert_allclose(got_val, ref_val, atol=1e-5, rtol=1e-5)
    _assert_allclose(got_grads, ref_grads, atol=1e-5, rtol=1e-5)

    compiled = ir.compile(fn_ir.skeleton)
    (vjp_out,), vjp_tree = compiled.fwd_with_vjp(fn_ir.const_values, x0, y0)
    bwd_grads = compiled.bwd(vjp_tree, jnp.float32(1.0))
    _assert_allclose(vjp_out, ref_val, atol=1e-5, rtol=1e-5)
    _assert_allclose(bwd_grads, ref_grads, atol=1e-5, rtol=1e-5)


def test_bitwise_comparisons_and_type_conversions() -> None:
    def int_bool_ops(a: jax.Array, b: jax.Array, which: jax.Array) -> tuple[jax.Array, jax.Array]:
        c_and = a & b
        c_or = a | b
        c_xor = a ^ b
        c_not = ~a
        shl = lax.shift_left(a, jnp.int32(2))
        shr_l = lax.shift_right_logical(a, jnp.int32(1))
        shr_a = lax.shift_right_arithmetic(a, jnp.int32(1))
        cmp_mask = ((a == b) | (a != b)) & ((a < b) | (a <= b) | (a > b) | (a >= b))
        chosen = lax.select_n(which, a, b, c_and)
        as_u32 = lax.bitcast_convert_type(chosen.astype(jnp.float32), jnp.uint32)
        back_f32 = lax.bitcast_convert_type(as_u32, jnp.float32)
        total_int = c_or + c_xor + c_not + shl + shr_l + shr_a + cmp_mask.astype(jnp.int32)
        return total_int, back_f32

    a0 = jnp.array([5, -3, 12, 7], dtype=jnp.int32)
    b0 = jnp.array([3, 6, 12, -1], dtype=jnp.int32)
    w0 = jnp.array([0, 1, 2, 0], dtype=jnp.int32)

    fn_ir = _roundtrip_ir(ir.trace(int_bool_ops)(a0, b0, w0))
    _assert_allclose(ir.evaluate(fn_ir, a0, b0, w0), int_bool_ops(a0, b0, w0))


def test_reductions_sorting_and_small_linalg_value_and_vjp() -> None:
    def red_linalg(a: jax.Array, b: jax.Array, sym: jax.Array, rect: jax.Array, mask: jax.Array) -> jax.Array:
        dg = lax.dot_general(
            a,
            b,
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
            precision=lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        r_sum = jnp.sum(dg, axis=-1)
        r_max = jnp.max(dg, axis=-1)
        r_min = jnp.min(dg, axis=-1)
        r_prod = jnp.prod(dg * 0.1 + 1.0, axis=-1)
        b_all = jnp.all(mask)
        b_any = jnp.any(mask)
        b_xor = lax.reduce(mask, jnp.bool_(False), lax.bitwise_xor, (0,))
        idx_max = jnp.argmax(a, axis=-1)
        idx_min = jnp.argmin(a, axis=-1)
        cs = jnp.cumsum(r_sum, axis=-1)
        cp = lax.cumprod(r_prod, axis=1, reverse=True)
        sorted_1 = jnp.sort(r_max, axis=-1)
        sk_k, sk_v = lax.sort((r_min, cs), dimension=-1, is_stable=True, num_keys=1)
        tk_vals, tk_idx = lax.top_k(dg, 2, axis=-1)

        s_mat = 0.5 * (sym + sym.T)
        eigvals, eigvecs = jnp.linalg.eigh(s_mat)
        u, s_vals, vh = jnp.linalg.svd(rect, full_matrices=False)
        s_only = jnp.linalg.svd(rect, compute_uv=False)

        flag_f = b_all.astype(jnp.float32) + b_any.astype(jnp.float32) + b_xor.astype(jnp.float32)
        idx_f = (idx_max.sum() + idx_min.sum() + tk_idx.sum()).astype(jnp.float32) * 0.0
        return (
            r_sum.sum()
            + r_max.sum()
            + r_min.sum()
            + cp.sum()
            + sorted_1.sum()
            + sk_k.sum()
            + sk_v.sum()
            + tk_vals.sum()
            + (eigvals * (eigvecs**2).sum(axis=0)).sum()
            + s_vals.sum()
            + s_only.sum()
            + (u @ vh).sum()
            + flag_f
            + idx_f
        )

    key = jax.random.key(11)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    a0 = jax.random.normal(k1, (2, 3, 4))
    b0 = jax.random.normal(k2, (2, 4, 3))
    sym0 = jnp.diag(jnp.array([1.0, 2.5, 4.5, 7.0])) + 0.05 * jax.random.normal(k3, (4, 4))
    rect0 = jnp.array([[3.0, 0.2, 0.1], [0.1, 1.7, 0.3], [0.2, 0.1, 0.8], [0.05, 0.2, 0.1]], dtype=jnp.float32) + (
        0.02 * jax.random.normal(k4, (4, 3))
    )
    mask0 = jnp.array([True, False, True, True])

    fn_ir = _roundtrip_ir(ir.trace(red_linalg)(a0, b0, sym0, rect0, mask0))
    ref_val, ref_grads = jax.value_and_grad(red_linalg, argnums=(0, 1, 2, 3))(a0, b0, sym0, rect0, mask0)
    got_val, got_grads = jax.value_and_grad(
        lambda a, b, s, r: ir.evaluate(fn_ir, a, b, s, r, mask0),
        argnums=(0, 1, 2, 3),
    )(a0, b0, sym0, rect0)
    _assert_allclose(got_val, ref_val, atol=1e-4, rtol=1e-4)
    _assert_allclose(got_grads, ref_grads, atol=1e-4, rtol=1e-4)


def test_shape_and_indexing_primitives_value_and_vjp() -> None:
    def shape_zoo(x: jax.Array, idx: jax.Array, start: jax.Array) -> jax.Array:
        r = jnp.reshape(x, (2, 3, 4))
        t = jnp.transpose(r, (2, 0, 1))
        sq = jnp.squeeze(jnp.expand_dims(t, axis=1), axis=1)
        c = jnp.concatenate([sq, sq * 2.0], axis=1)
        p1, p2 = jnp.split(c, [1], axis=1)
        st = jnp.stack([t[:, 0, :], t[:, 1, :]], axis=1)
        u0, u1 = jnp.unstack(st, axis=1)
        tl = jnp.tile(u0, (1, 2))[:, :3] + u1
        sl = tl[::2, 1:]
        ds = lax.dynamic_slice(tl, (start, jnp.int32(0)), (2, 2))
        dus = lax.dynamic_update_slice(tl, sl + ds, (start, jnp.int32(1)))
        gathered = dus[idx]
        s_set = dus.at[idx].set(gathered * 1.5)
        s_add = s_set.at[idx].add(gathered * 0.5)
        s_max = s_add.at[idx].max(gathered)
        s_min = s_max.at[idx].min(gathered)
        s_mul = s_min.at[idx].multiply(1.2)
        padded = lax.pad(s_mul, jnp.float32(0.25), ((1, 0, 1), (-1, 1, 0)))
        rev = jnp.flip(padded, axis=0)
        ar = jnp.arange(rev.shape[0], dtype=jnp.float32)[:, None]
        return jnp.sum(rev + ar + p1.sum() + p2.sum())

    x0 = jnp.linspace(-1.0, 1.0, 24, dtype=jnp.float32).reshape(6, 4)
    idx0 = jnp.array([0, 2], dtype=jnp.int32)
    st0 = jnp.int32(1)

    fn_ir = _roundtrip_ir(ir.trace(shape_zoo)(x0, idx0, st0))
    ref_v, ref_g = jax.value_and_grad(shape_zoo)(x0, idx0, st0)
    got_v, got_g = jax.value_and_grad(lambda x: ir.evaluate(fn_ir, x, idx0, st0))(x0)
    _assert_allclose(got_v, ref_v, atol=1e-5, rtol=1e-5)
    _assert_allclose(got_g, ref_g, atol=1e-5, rtol=1e-5)


def test_structured_control_flow_and_prng() -> None:
    def structured_fn(x: jax.Array, xs: jax.Array, flag: jax.Array) -> jax.Array:
        bias = jnp.sin(x)

        def step(carry: tuple[jax.Array, jax.Array], elem: jax.Array) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
            c0, c1 = carry
            nxt0 = jax.checkpoint(lambda z: jnp.tanh(z + elem + bias))(c0)
            nxt1 = c1 + nxt0 * 0.5
            return (nxt0, nxt1), nxt0 * elem

        (fc0, fc1), ys = lax.scan(step, (x, jnp.zeros_like(x)), xs, reverse=True, unroll=2)
        branched = lax.cond(flag, lambda z: z * 2.0 + 1.0, lambda z: z * 0.5 - 1.0, fc0 + fc1)
        return branched.sum() + ys.sum()

    x0 = jnp.array([0.2, -0.3, 0.7], dtype=jnp.float32)
    xs0 = jnp.ones((5, 3), dtype=jnp.float32) * jnp.arange(1, 6, dtype=jnp.float32)[:, None] * 0.1

    s_ir = _roundtrip_ir(ir.trace(structured_fn)(x0, xs0, jnp.bool_(True)))
    assert any(e.op == "scan" for e in s_ir.skeleton.ops)
    assert any(e.op == "cond" for e in s_ir.skeleton.ops)

    for flag_val in (jnp.bool_(True), jnp.bool_(False)):
        rv, rg = jax.value_and_grad(structured_fn, argnums=(0, 1))(x0, xs0, flag_val)
        gv, gg = jax.value_and_grad(lambda a, b, f=flag_val: ir.evaluate(s_ir, a, b, f), argnums=(0, 1))(x0, xs0)
        _assert_allclose(gv, rv, atol=1e-5, rtol=1e-5)
        _assert_allclose(gg, rg, atol=1e-5, rtol=1e-5)

    closed_key = jax.random.key(123)

    def rng_fn(seed: jax.Array, key_in: jax.Array, cat_logits: jax.Array) -> dict[str, jax.Array]:
        k0 = jax.random.key(seed)
        k1, k2 = jax.random.split(k0, 2)
        k3 = jax.random.fold_in(key_in, seed)
        batch_keys = jax.vmap(lambda s: jax.random.fold_in(k1, s))(jnp.array([1, 2, 3], dtype=jnp.int32))
        raw = jax.random.key_data(k3)
        rewrapped = jax.random.wrap_key_data(raw)
        return {
            "norm_f32": jax.random.normal(k2, (4,), dtype=jnp.float32),
            "norm_bf16": jax.random.normal(closed_key, (4,), dtype=jnp.bfloat16),
            "norm_f16": jax.random.normal(rewrapped, (4,), dtype=jnp.float16),
            "unif": jax.random.uniform(k1, (3,), minval=-2.0, maxval=3.0),
            "cat": jax.random.categorical(k3, cat_logits),
            "batch_raw": jax.random.key_data(batch_keys),
        }

    seed0 = jnp.int32(42)
    kin0 = jax.random.key(77)
    clog0 = jnp.array([-0.5, 1.2, 0.3, 2.1], dtype=jnp.float32)
    rng_ir = _roundtrip_ir(ir.trace(rng_fn)(seed0, kin0, clog0))
    got_rng = ir.evaluate(rng_ir, seed0, kin0, clog0)
    # Integer PRNG bits & categorical draws are bit-exact; float normal uses backend erfinv (1-ULP tolerance on Metal).
    _assert_allclose(got_rng, rng_fn(seed0, kin0, clog0), atol=1e-6, rtol=1e-6)


def test_fill_or_drop_segment_sum_bincount_and_gather_fill() -> None:
    def seg_loss(data: jax.Array, seg_ids: jax.Array) -> jax.Array:
        summed = jax.ops.segment_sum(data, seg_ids, num_segments=4)
        return jnp.sum(summed * jnp.arange(1, 5, dtype=jnp.float32)[:, None])

    data0 = jnp.arange(15, dtype=jnp.float32).reshape(5, 3) * 0.25
    seg_ids0 = jnp.array([0, -1, 2, 99, 2], dtype=jnp.int32)

    seg_ir = _roundtrip_ir(ir.trace(seg_loss, name="seg_sum")(data0, seg_ids0))
    assert any(isinstance(e, ir_ops.ScatterOp) and e.params.oob_mode == "fill_or_drop" for e in seg_ir.skeleton.ops)
    rv, rg = jax.value_and_grad(seg_loss)(data0, seg_ids0)
    gv, gg = jax.value_and_grad(lambda d: ir.evaluate(seg_ir, d, seg_ids0))(data0)
    _assert_allclose(gv, rv)
    _assert_allclose(gg, rg)

    def bincount_fn(vals: jax.Array, w: jax.Array) -> jax.Array:
        return jnp.bincount(vals, weights=w, length=5)

    vals0 = jnp.array([0, 3, 1, 3, 8], dtype=jnp.int32)
    w0 = jnp.array([1.5, 2.0, -0.5, 4.0, 9.0], dtype=jnp.float32)
    bc_ir = _roundtrip_ir(ir.trace(bincount_fn, name="bincount")(vals0, w0))
    _assert_allclose(ir.evaluate(bc_ir, vals0, w0), bincount_fn(vals0, w0))
    _assert_allclose(
        jax.grad(lambda w: jnp.sum(ir.evaluate(bc_ir, vals0, w) * jnp.arange(5, dtype=jnp.float32)))(w0),
        jax.grad(lambda w: jnp.sum(bincount_fn(vals0, w) * jnp.arange(5, dtype=jnp.float32)))(w0),
    )

    def make_fill_gather(fv: float) -> Callable[[jax.Array, jax.Array], jax.Array]:
        return jax.vmap(lambda x, idx: x.at[idx].get(mode="fill", fill_value=fv))

    x0 = jnp.arange(24, dtype=jnp.float32).reshape(2, 4, 3)
    idx0 = jnp.array([[0, -5, 3, 99], [2, 1, -1, 10]], dtype=jnp.int32)

    fn_f1 = make_fill_gather(-9.0)
    fn_f2 = make_fill_gather(42.5)
    ir_f1 = _roundtrip_ir(ir.trace(fn_f1)(x0, idx0))
    ir_f2 = _roundtrip_ir(ir.trace(fn_f2)(x0, idx0))
    assert ir_f1.skeleton.digest() == ir_f2.skeleton.digest()

    fill_cache = ir.FunctionCache()
    out_f1 = ir.evaluate(ir_f1, x0, idx0, cache=fill_cache)
    out_f2 = ir.evaluate(ir_f2, x0, idx0, cache=fill_cache)
    assert fill_cache.compile_count == 1
    _assert_allclose(out_f1, fn_f1(x0, idx0))
    _assert_allclose(out_f2, fn_f2(x0, idx0))

    ref_gf = jax.grad(lambda x: jnp.sum(fn_f1(x, idx0) * 2.0))(x0)
    got_gf = jax.grad(lambda x: jnp.sum(ir.evaluate(ir_f1, x, idx0, cache=fill_cache) * 2.0))(x0)
    _assert_allclose(got_gf, ref_gf)

    seg_doc = seg_ir.document()
    scatter_op = next(e for e in seg_doc["skeleton"]["ops"] if e["op"] == "scatter_add")
    scatter_op["params"]["mode"] = "PROMISE_IN_BOUNDS"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ir.FunctionIR.model_validate_json(json.dumps(seg_doc))


def test_copy_primitive_and_slogdet() -> None:
    def copy_and_slogdet(m: jax.Array, rhs: jax.Array, k: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        m_cp = jnp.copy(m)
        k_cp = jnp.copy(k)
        sign, logabsdet = jnp.linalg.slogdet(m_cp)
        solved = jnp.linalg.solve(m_cp, rhs)
        return sign * logabsdet + jnp.sum(solved), m_cp.copy(), jax.random.key_data(k_cp)

    m0 = jnp.array(
        [
            [3.0, 0.5, -0.2, 0.1],
            [0.2, 2.5, 0.3, -0.1],
            [-0.1, 0.4, 4.0, 0.2],
            [0.0, -0.2, 0.1, 1.8],
        ],
        dtype=jnp.float32,
    )
    rhs0 = jnp.array([1.0, -0.5, 2.0, 0.25], dtype=jnp.float32)
    k0 = jax.random.key(99)
    cp_ir = _roundtrip_ir(ir.trace(copy_and_slogdet)(m0, rhs0, k0))
    assert any(isinstance(e, ir_ops.UnaryOp) and e.op == "copy" for e in cp_ir.skeleton.ops)
    _assert_allclose(ir.evaluate(cp_ir, m0, rhs0, k0), copy_and_slogdet(m0, rhs0, k0), atol=1e-5, rtol=1e-5)

    ref_gm, ref_gr = jax.grad(lambda mat, b: copy_and_slogdet(mat, b, k0)[0], argnums=(0, 1))(m0, rhs0)
    got_gm, got_gr = jax.grad(lambda mat, b: ir.evaluate(cp_ir, mat, b, k0)[0], argnums=(0, 1))(m0, rhs0)
    _assert_allclose(got_gm, ref_gm, atol=1e-5, rtol=1e-5)
    _assert_allclose(got_gr, ref_gr, atol=1e-5, rtol=1e-5)


def test_adversarial_gather_scatter_mode_rejection_and_oob_clip_safety() -> None:
    def gather_fn(table: jax.Array, indices: jax.Array) -> jax.Array:
        return table[indices]

    table0 = jnp.arange(12, dtype=jnp.float32).reshape(4, 3)
    good_idx = jnp.array([0, 2], dtype=jnp.int32)
    g_ir = ir.trace(gather_fn)(table0, good_idx)

    doc_params_inject = g_ir.document()
    gather_op_doc = next(e for e in doc_params_inject["skeleton"]["ops"] if e["op"] == "gather")
    gather_op_doc["params"]["mode"] = "PROMISE_IN_BOUNDS"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ir.FunctionIR.model_validate_json(json.dumps(doc_params_inject))

    doc_top_inject = g_ir.document()
    gather_op_top = next(e for e in doc_top_inject["skeleton"]["ops"] if e["op"] == "gather")
    gather_op_top["mode"] = "PROMISE_IN_BOUNDS"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ir.FunctionIR.model_validate_json(json.dumps(doc_top_inject))

    oob_idx = jnp.array([-999999, 999999], dtype=jnp.int32)
    rt_ir = _roundtrip_ir(g_ir)
    out_oob = ir.evaluate(rt_ir, table0, oob_idx)
    _assert_allclose(out_oob, jnp.stack([table0[0], table0[3]], axis=0))

    grad_oob = jax.grad(lambda t: jnp.sum(ir.evaluate(rt_ir, t, oob_idx) * jnp.array([[2.0], [5.0]])))(table0)
    expected_grad = jnp.zeros_like(table0).at[0].add(2.0).at[3].add(5.0)
    _assert_allclose(grad_oob, expected_grad)

    def scatter_drop_fn(t: jax.Array, idx: jax.Array, upd: jax.Array) -> jax.Array:
        return t.at[idx].add(upd)

    def scatter_promise_downgraded_fn(t: jax.Array, idx: jax.Array, upd: jax.Array) -> jax.Array:
        return t.at[idx].add(upd, mode="promise_in_bounds")

    upd0 = jnp.ones((2, 3), dtype=jnp.float32) * 7.0
    s_drop_ir = _roundtrip_ir(ir.trace(scatter_drop_fn)(table0, good_idx, upd0))
    _assert_allclose(ir.evaluate(s_drop_ir, table0, oob_idx, upd0), table0)

    s_clip_ir = _roundtrip_ir(ir.trace(scatter_promise_downgraded_fn)(table0, good_idx, upd0))
    _assert_allclose(ir.evaluate(s_clip_ir, table0, oob_idx, upd0), table0.at[0].add(7.0).at[3].add(7.0))


def test_banned_dtypes_int64_overflow_callbacks_and_linalg_cap() -> None:
    with pytest.raises(ValueError, match="float64"):
        ir.trace(lambda x: x + 1.0)(np.ones((3,), dtype=np.float64))
    with pytest.raises(ValueError, match="complex64"):
        ir.trace(lambda x: x)(np.ones((3,), dtype=np.complex64))

    valid_doc = ir.trace(lambda x: x)(jnp.ones((2,), dtype=jnp.float32)).document()
    valid_doc["skeleton"]["inputs"][0]["dtype"] = "f64"
    with pytest.raises(ValidationError):
        ir.FunctionIR.model_validate_json(json.dumps(valid_doc))

    i64_ir = _roundtrip_ir(ir.trace(lambda x: x + 1)(np.array([10, 20], dtype=np.int64)))
    assert i64_ir.skeleton.inputs[0].dtype == "i32"
    _assert_allclose(ir.evaluate(i64_ir, jnp.array([10, 20], dtype=jnp.int32)), jnp.array([11, 21], dtype=jnp.int32))

    with pytest.raises(ValueError, match="overflows int32"):
        ir.trace(lambda x: x)(np.array([2**40], dtype=np.int64))

    def hostile_cb(x: jax.Array) -> jax.Array:
        return jax.pure_callback(lambda a: a, jax.ShapeDtypeStruct(x.shape, x.dtype), x)

    with pytest.raises(ValueError, match="pure_callback"):
        ir.trace(hostile_cb)(jnp.ones((3,)))

    def safe_checked(x: jax.Array, thresh: jax.Array) -> jax.Array:
        checked = eqx.error_if(x, jnp.any(x < thresh), "input below threshold")
        return checked * 3.0

    err_ir = _roundtrip_ir(ir.trace(safe_checked)(jnp.array([1.0, 2.0]), jnp.float32(0.0)))
    err_ops = [e for e in err_ir.skeleton.ops if isinstance(e, ir_ops.ErrorIfOp)]
    assert len(err_ops) == 1
    assert len(err_ops[0].args) == len(err_ops[0].out) + 1
    assert err_ops[0].params.message == "input below threshold"
    v_ok, g_ok = jax.value_and_grad(lambda z: ir.evaluate(err_ir, z, jnp.float32(0.0)).sum())(jnp.array([1.0, 2.0]))
    _assert_allclose(v_ok, jnp.float32(9.0))
    _assert_allclose(g_ok, jnp.array([3.0, 3.0]))

    with pytest.raises(Exception, match="input below threshold"):
        jax.block_until_ready(ir.evaluate(err_ir, jnp.array([-1.0, 2.0]), jnp.float32(0.0)))

    _ = ir.trace(lambda m: jnp.linalg.eigh(m)[0])(jnp.eye(64, dtype=jnp.float32))
    with pytest.raises(ValueError, match="exceeds 64 limit"):
        ir.trace(lambda m: jnp.linalg.eigh(m)[0])(jnp.eye(65, dtype=jnp.float32))
    with pytest.raises(ValueError, match="exceed"):
        ir.trace(lambda m: jnp.linalg.svd(m, compute_uv=False))(jnp.eye(65, dtype=jnp.float32))


def test_nonfinite_and_bfloat16_bit_exact_json_roundtrip() -> None:
    bf_arr = jnp.array([1.5, -3.25, -0.0, jnp.inf, -jnp.inf, jnp.nan, 1e-4], dtype=jnp.bfloat16)
    bf_scalar = jnp.bfloat16(-2.75)

    def const_fn(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        return (
            x + jnp.float32(jnp.inf),
            x + jnp.float32(-jnp.inf),
            x + jnp.float32(jnp.nan),
            bf_arr,
            x.astype(jnp.bfloat16) + bf_scalar,
        )

    c_ir = ir.trace(const_fn)(jnp.array([0.0], dtype=jnp.float32))
    raw_json = c_ir.model_dump_json(exclude_none=True)
    assert '"non_finite"' in raw_json
    assert '"base64_le"' in raw_json
    assert '"data"' not in raw_json
    json.loads(raw_json, parse_constant=lambda tok: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 token {tok}")))

    rt_ir = ir.FunctionIR.model_validate_json(raw_json)
    p_inf, n_inf, nan_v, bf_out, bf_sc_out = ir.evaluate(rt_ir, jnp.array([0.0], dtype=jnp.float32))
    assert bool(jnp.isposinf(p_inf[0]))
    assert bool(jnp.isneginf(n_inf[0]))
    assert bool(jnp.isnan(nan_v[0]))

    np.testing.assert_array_equal(np.asarray(bf_out).view(np.uint16), np.asarray(bf_arr).view(np.uint16))
    expected_sc_bits = np.asarray(jnp.array([0.0], dtype=jnp.bfloat16) + bf_scalar).view(np.uint16)
    np.testing.assert_array_equal(np.asarray(bf_sc_out).view(np.uint16), expected_sc_bits)
