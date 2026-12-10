"""Shape-only MLX Jaxpr dispatch & compilation audits across flagship model trunks.

Every flagship trunk in ``mufold`` must emit fused ``highpairformer`` MLX custom
kernels (``trimul``, ``triattn``, ``swiglu``, ``ln``) inside ``mx.compile``-able
scans with dead-variable liveness freeing active.  Tracing with
``ShapeDtypeStruct`` + zero-filled weights catches silent kernel bypasses and
scan de-optimizations in well under a second without loading checkpoints.
"""

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax
from highpairformer.jax import _mlx as hpf_mlx

from mufold.nn.kernels import mlx_available
from mufold.nn.precision import autocast

requires_mlx = pytest.mark.skipif(not mlx_available(), reason="requires MLX on Apple Silicon GPU")


def _collect_scans(jaxpr: Any, cache: Any) -> list[tuple[int, Any, list[str], Any]]:
    found: list[tuple[int, Any, list[str], Any]] = []
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        if name == "scan":
            sub = eqn.params["jaxpr"].jaxpr
            plan = hpf_mlx._get_jaxpr_plan(sub, cache)
            handlers = [n for n, _, _ in plan.overrides.values()]
            for idx, e in enumerate(sub.eqns):
                if idx not in plan.skip and idx not in plan.overrides:
                    m = hpf_mlx._matches_custom(e)
                    if m is not None:
                        handlers.append(m)
            found.append((int(eqn.params["length"]), hpf_mlx._compilable_scan_cost(sub), handlers, plan))
            found.extend(_collect_scans(sub, cache))
        elif name in ("jit", "custom_jvp_call", "custom_vjp_call", "remat2", "eval_jaxpr", "closed_call"):
            if name == "jit" and hpf_mlx._matches_custom(eqn) is not None:
                continue
            sub = eqn.params.get("call_jaxpr") or eqn.params.get("jaxpr")
            inner = sub.jaxpr if hasattr(sub, "jaxpr") else sub
            if inner is not None:
                found.extend(_collect_scans(inner, cache))
    return found


def _audit_bf16_scans(
    shape_tree: Any,
    specs: tuple[jax.ShapeDtypeStruct, ...],
    call: Callable[..., Any],
) -> list[tuple[int, Any, list[str], Any]]:
    module = jax.tree.map(
        lambda x: jnp.zeros(x.shape, x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x,
        shape_tree,
    )
    params, static = eqx.partition(module, eqx.is_array)

    def stage(p: Any, *args: Any) -> Any:
        with autocast(jnp.bfloat16):
            return call(eqx.combine(p, static), *args)

    exe = hpf_mlx.compile_stage(stage, (params, *specs))
    return _collect_scans(exe._closed.jaxpr, exe._cache)


@requires_mlx
def test_boltz2_pairformer_mlx_jaxpr_audit():
    from mufold.models.boltz2.model.pairformer import PairformerModule

    n = 128
    scans = _audit_bf16_scans(
        eqx.filter_eval_shape(
            PairformerModule,
            token_s=384,
            token_z=128,
            num_blocks=2,
            num_heads=16,
            pairwise_head_width=32,
            pairwise_num_heads=4,
            key=jax.random.key(0),
        ),
        (
            jax.ShapeDtypeStruct((n, 384), jnp.bfloat16),
            jax.ShapeDtypeStruct((n, n, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((n,), jnp.float32),
            jax.ShapeDtypeStruct((n, n), jnp.float32),
        ),
        lambda mod, s, z, m, pm: mod(s, z, m, pm, kernel="auto"),
    )
    pf = [entry for entry in scans if entry[0] == 2]
    assert len(pf) == 1
    _, cost, handlers, plan = pf[0]
    assert cost is not None
    assert sum(h.startswith("hpf_mlx_trimul_") for h in handlers) == 2
    # 2x TriangleAttention + 1x fp32_core AttentionPairBias (routed via unified _fused_core).
    assert sum(h.startswith("hpf_mlx_triattn_") for h in handlers) == 3
    assert sum(h.startswith("hpf_mlx_swiglu_") for h in handlers) == 1
    assert sum(h.startswith("hpf_mlx_ln_") for h in handlers) >= 4
    assert plan.release_after


@requires_mlx
def test_protenix2_pairformer_mlx_jaxpr_audit():
    from mufold.models.protenix2.config import protenix_v2
    from mufold.nn.alphafold3.pairformer import PairformerStack

    cfg, n = protenix_v2(), 128
    scans = _audit_bf16_scans(
        eqx.filter_eval_shape(
            PairformerStack,
            key=jax.random.key(0),
            n_blocks=2,
            n_heads=cfg.n_heads,
            c_z=cfg.c_z,
            c_s=cfg.c_s,
            hidden_scale_up=cfg.hidden_scale_up,
        ),
        (
            jax.ShapeDtypeStruct((n, cfg.c_s), jnp.bfloat16),
            jax.ShapeDtypeStruct((n, n, cfg.c_z), jnp.bfloat16),
            jax.ShapeDtypeStruct((n, n), jnp.float32),
        ),
        lambda mod, s, z, pm: mod(s, z, pm, trimul_kernel="auto", triattn_kernel="auto"),
    )
    pf = [entry for entry in scans if entry[0] == 2]
    assert len(pf) == 1
    _, cost, handlers, plan = pf[0]
    assert cost is not None
    assert sum(h.startswith("hpf_mlx_trimul_") and h.endswith("_res") for h in handlers) == 2
    assert sum(h.startswith("hpf_mlx_triattn_") for h in handlers) == 2
    assert sum(h.startswith("hpf_mlx_swiglu_") for h in handlers) == 1
    assert sum(h.startswith("hpf_mlx_biased_attn_") for h in handlers) == 1
    assert sum(h.startswith("hpf_mlx_ln_") for h in handlers) >= 3
    assert plan.release_after


@requires_mlx
@pytest.mark.parametrize("d_pair", [128, 256])
def test_esmfold2_folding_trunk_mlx_jaxpr_audit(d_pair: int):
    from mufold.models.esmfold2.model.pair import FoldingTrunk

    n = 128
    scans = _audit_bf16_scans(
        eqx.filter_eval_shape(FoldingTrunk, n_layers=2, d_pair=d_pair, key=jax.random.key(0)),
        (
            jax.ShapeDtypeStruct((n, n, d_pair), jnp.bfloat16),
            jax.ShapeDtypeStruct((n, n), jnp.float32),
        ),
        lambda mod, z, pm: mod(z, pm, kernel="auto"),
    )
    pf = [entry for entry in scans if entry[0] == 2]
    assert len(pf) == 1
    _, cost, handlers, plan = pf[0]
    assert cost is not None
    assert sum(h.startswith("hpf_mlx_trimul_") for h in handlers) == 2
    assert sum(h.startswith("hpf_mlx_swiglu_") for h in handlers) == 1
    assert plan.release_after


@requires_mlx
def test_bioemu2_pair_mixer_mlx_jaxpr_audit():
    from mufold.models.bioemu2.model.trunk import PairMixerModule

    n = 128
    scans = _audit_bf16_scans(
        eqx.filter_eval_shape(PairMixerModule, token_z=128, num_blocks=2, key=jax.random.key(0)),
        (
            jax.ShapeDtypeStruct((n, n, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((n, n), jnp.float32),
        ),
        lambda mod, z, pm: mod(z, pm, kernel="auto"),
    )
    pf = [entry for entry in scans if entry[0] == 2]
    assert len(pf) == 1
    _, cost, handlers, plan = pf[0]
    assert cost is not None
    assert sum(h.startswith("hpf_mlx_trimul_") and h.endswith("_res") for h in handlers) == 2
    assert sum(h.startswith("hpf_mlx_swiglu_") for h in handlers) == 1
    assert plan.release_after


@requires_mlx
def test_alphafold2_evoformer_mlx_jaxpr_audit():
    from mufold.models.alphafold2.config import model_config
    from mufold.models.alphafold2.model.evoformer import evoformer_stack, run_evoformer_stack

    cfg = model_config("model_1_ptm").model.embeddings_and_evoformer.evoformer
    n_seq, n_res = 32, 128
    scans = _audit_bf16_scans(
        eqx.filter_eval_shape(
            evoformer_stack,
            cfg,
            msa_channel=256,
            pair_channel=128,
            num_block=2,
            is_extra_msa=False,
            key=jax.random.key(0),
        ),
        (
            jax.ShapeDtypeStruct((n_seq, n_res, 256), jnp.float32),
            jax.ShapeDtypeStruct((n_res, n_res, 128), jnp.float32),
            jax.ShapeDtypeStruct((n_seq, n_res), jnp.float32),
            jax.ShapeDtypeStruct((n_res, n_res), jnp.float32),
        ),
        lambda st, m, z, mm, pm: run_evoformer_stack(st, m, z, mm, pm, kernel="auto"),
    )
    evo = [entry for entry in scans if entry[0] == 2 and any(h.startswith("hpf_mlx_triattn_") for h in entry[2])]
    assert len(evo) == 1
    _, _cost, handlers, plan = evo[0]
    assert sum(h.startswith("hpf_mlx_triattn_") for h in handlers) == 2
    assert sum(h.startswith("hpf_mlx_biased_attn_") for h in handlers) == 1
    assert plan.release_after


@requires_mlx
@pytest.mark.parametrize("orientation", ["per_row", "per_column"])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_alphafold2_triangle_attention_mlx_matches_xla(orientation: str, dtype: jnp.dtype):
    from mufold.models.alphafold2.config import Config
    from mufold.models.alphafold2.model.attention import TriangleAttention

    cfg = Config({"orientation": orientation, "num_head": 4, "key_dim": 128, "value_dim": 128, "gating": True})
    k1, k2, k3, k4 = jax.random.split(jax.random.key(99), 4)
    layer = TriangleAttention(cfg, 128, key=k1)
    assert layer.attention.gating_w is not None
    layer = eqx.tree_at(
        lambda m: (m.attention.output_w, m.attention.gating_w),
        layer,
        (
            jax.random.normal(k2, layer.attention.output_w.shape) * 0.1,
            jax.random.normal(k3, layer.attention.gating_w.shape) * 0.1,
        ),
    )
    n = 19
    pair_act = jax.random.normal(k4, (n, n, 128), dtype=jnp.float32).astype(dtype)
    pair_mask = ((jnp.arange(n)[:, None] + jnp.arange(n) % 4) % 5 != 0).astype(jnp.float32)

    def stage(mod, z, mask):
        with autocast(dtype if dtype != jnp.float32 else None):
            return mod(z, mask, kernel="auto")

    got = hpf_jax.filter_jit(stage)(layer, pair_act, pair_mask)
    with autocast(dtype if dtype != jnp.float32 else None):
        want = layer(pair_act, pair_mask, kernel="xla")

    tol = 2e-2 if dtype == jnp.bfloat16 else 2e-4
    np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(want, np.float32), atol=tol, rtol=tol)
