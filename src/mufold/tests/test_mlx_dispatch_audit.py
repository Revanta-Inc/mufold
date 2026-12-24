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

from mufold.nn.precision import autocast

requires_mlx = pytest.mark.skipif(hpf_jax.active_backend() != "mlx", reason="requires MLX on Apple Silicon GPU")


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


def _assert_trunk_scan(
    scans: list,
    *,
    exact: dict[str, int],
    at_least: dict[str, int] | None = None,
    predicate=None,
) -> None:
    matched = [e for e in scans if e[0] == 2 and (predicate is None or predicate(e[2]))]
    assert len(matched) == 1
    _, cost, handlers, plan = matched[0]
    # Heavy pair-trunk scans (containing trimul / 3D swiglu) intentionally stay uncompiled so
    # dead-variable liveness freeing flushes O(N^2) intermediates mid-scan without mx.compile bloat.
    if any(h.startswith("hpf_mlx_trimul_") for h in handlers):
        assert cost is None
    for prefix, count in exact.items():
        if prefix.endswith("*_res"):
            stem = prefix[:-5]
            assert sum(h.startswith(stem) and h.endswith("_res") for h in handlers) == count
        else:
            assert sum(h.startswith(prefix) for h in handlers) == count
    for prefix, minimum in (at_least or {}).items():
        assert sum(h.startswith(prefix) for h in handlers) >= minimum
    assert plan.release_after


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
    # 2x TriangleAttention + 1x fp32_core AttentionPairBias (routed via unified hpf_jax.biased_attention).
    _assert_trunk_scan(
        scans,
        exact={"hpf_mlx_trimul_": 2, "hpf_mlx_triattn_": 2, "hpf_mlx_swiglu_": 1, "hpf_mlx_biased_attn_": 1},
        at_least={"hpf_mlx_ln_": 4},
    )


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
    _assert_trunk_scan(
        scans,
        exact={"hpf_mlx_trimul_*_res": 2, "hpf_mlx_triattn_": 2, "hpf_mlx_swiglu_": 1, "hpf_mlx_biased_attn_": 1},
        at_least={"hpf_mlx_ln_": 3},
    )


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
    _assert_trunk_scan(scans, exact={"hpf_mlx_trimul_": 2, "hpf_mlx_swiglu_": 1})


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
    _assert_trunk_scan(scans, exact={"hpf_mlx_trimul_*_res": 2, "hpf_mlx_swiglu_": 1})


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
    _assert_trunk_scan(
        scans,
        exact={"hpf_mlx_triattn_": 2, "hpf_mlx_biased_attn_": 1},
        predicate=lambda hs: any(h.startswith("hpf_mlx_triattn_") for h in hs),
    )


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


@requires_mlx
@pytest.mark.parametrize("variant", ["v1", "v2"])
def test_opendde_trunk_mlx_jaxpr_dispatch_and_compile_audit(variant: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mufold.models.opendde.config import opendde_v1, opendde_v2
    from mufold.models.opendde.inference import _bind_stages, prepare
    from mufold.models.opendde.model.opendde import OpenDDE
    from mufold.nn.stages import partition_params

    factory = opendde_v1 if variant == "v1" else opendde_v2
    cfg = factory().evolve(n_blocks=2, n_cycle=2, msa_n_blocks=2, template_n_blocks=1)
    shape = eqx.filter_eval_shape(OpenDDE, cfg, key=jax.random.key(0))
    model = prepare(
        jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype) if isinstance(s, jax.ShapeDtypeStruct) else s, shape)
    )
    params, static = partition_params(model)
    n_tok, n_atom, n_msa, n_templ = 500, 1024, 64, 2
    n_win = (n_atom + cfg.n_queries - 1) // cfg.n_queries
    f32, i32 = jnp.float32, jnp.int32
    residue_batch = {
        "ref_pos": jax.ShapeDtypeStruct((n_atom, 3), f32),
        "ref_charge": jax.ShapeDtypeStruct((n_atom,), i32),
        "ref_mask": jax.ShapeDtypeStruct((n_atom,), i32),
        "ref_element": jax.ShapeDtypeStruct((n_atom, 128), i32),
        "ref_atom_name_chars": jax.ShapeDtypeStruct((n_atom, 4, 64), i32),
        "d_lm": jax.ShapeDtypeStruct((n_win, cfg.n_queries, cfg.n_keys, 3), f32),
        "v_lm": jax.ShapeDtypeStruct((n_win, cfg.n_queries, cfg.n_keys, 1), f32),
        "atom_to_token_idx": jax.ShapeDtypeStruct((n_atom,), i32),
        "restype": jax.ShapeDtypeStruct((n_tok, 32), f32),
        "profile": jax.ShapeDtypeStruct((n_tok, 32), f32),
        "deletion_mean": jax.ShapeDtypeStruct((n_tok, 1), f32),
        "token_bonds": jax.ShapeDtypeStruct((n_tok, n_tok), f32),
        "asym_id": jax.ShapeDtypeStruct((n_tok,), i32),
        "residue_index": jax.ShapeDtypeStruct((n_tok,), i32),
        "entity_id": jax.ShapeDtypeStruct((n_tok,), i32),
        "token_index": jax.ShapeDtypeStruct((n_tok,), i32),
        "sym_id": jax.ShapeDtypeStruct((n_tok,), i32),
    }
    msa = {
        "msa": jax.ShapeDtypeStruct((n_msa, n_tok), jnp.int8),
        "has_deletion": jax.ShapeDtypeStruct((n_msa, n_tok, 1), f32),
        "deletion_value": jax.ShapeDtypeStruct((n_msa, n_tok, 1), f32),
    }
    raw_templ = {
        "template_distogram": jax.ShapeDtypeStruct((n_templ, n_tok, n_tok, 39), jnp.uint8),
        "template_pseudo_beta_mask": jax.ShapeDtypeStruct((n_templ, n_tok, n_tok), f32),
        "template_aatype": jax.ShapeDtypeStruct((n_templ, n_tok), i32),
        "template_unit_vector": jax.ShapeDtypeStruct((n_templ, n_tok, n_tok, 3), f32),
        "template_backbone_frame_mask": jax.ShapeDtypeStruct((n_templ, n_tok, n_tok), f32),
    }
    templates = ((raw_templ, jax.ShapeDtypeStruct((n_templ, n_tok, n_tok), f32)), jax.ShapeDtypeStruct((n_templ,), f32))
    key = jax.ShapeDtypeStruct((), jax.random.key(0).dtype)
    statics = {
        "n_token": n_tok,
        "n_cycle": cfg.n_cycle,
        "sampler": None,
        "role_pairs": (),
        "trimul_kernel": "auto",
        "triattn_kernel": "auto",
        "precision": "bf16",
        "msa_sampling": False,
        "msa_depth": None,
    }
    trunk_fn, *_ = _bind_stages(static, statics)
    exe = hpf_mlx.compile_stage(trunk_fn, (params, residue_batch, msa, templates, key))
    scans = _collect_scans(exe._closed.jaxpr, exe._cache)
    _assert_trunk_scan(
        scans,
        exact={"hpf_mlx_trimul_": 2, "hpf_mlx_triattn_": 2, "hpf_mlx_swiglu_": 1, "hpf_mlx_biased_attn_": 1},
        at_least={"hpf_mlx_ln_": 3},
        predicate=lambda hs: any(h.startswith("hpf_mlx_biased_attn_") for h in hs),
    )
    assert sum(h.startswith("hpf_mlx_opm_") for _, _, handlers, _ in scans for h in handlers) == cfg.msa_n_blocks

    # Large-N bf16 pair carry fuses residual additions directly into trimul (*_res).
    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "256")
    exe_bf16 = hpf_mlx.compile_stage(trunk_fn, (params, residue_batch, msa, templates, key))
    scans_bf16 = _collect_scans(exe_bf16._closed.jaxpr, exe_bf16._cache)
    _assert_trunk_scan(
        scans_bf16,
        exact={"hpf_mlx_trimul_*_res": 2, "hpf_mlx_triattn_": 2, "hpf_mlx_swiglu_": 1, "hpf_mlx_biased_attn_": 1},
        at_least={"hpf_mlx_ln_": 3},
        predicate=lambda hs: any(h.startswith("hpf_mlx_biased_attn_") for h in hs),
    )


@requires_mlx
def test_esmfold2_diffusion_transformer_mlx_jaxpr_audit() -> None:
    from mufold.models.esmfold2.model.diffusion import DiffusionTransformer

    n = 64
    scans = _audit_bf16_scans(
        eqx.filter_eval_shape(
            DiffusionTransformer, d_model=768, d_pair=128, num_heads=16, num_blocks=2, d_cond=384, key=jax.random.key(0)
        ),
        (
            jax.ShapeDtypeStruct((n, 768), jnp.bfloat16),
            jax.ShapeDtypeStruct((n, 384), jnp.float32),
            jax.ShapeDtypeStruct((2, 16, n, n), jnp.bfloat16),
        ),
        lambda mod, a, s, biases: mod(a, s, None, pair_biases=biases),
    )
    matched = [e for e in scans if e[0] == 2]
    assert len(matched) == 1
    _, cost, handlers, plan = matched[0]
    assert cost is not None
    assert sum(h.startswith("hpf_mlx_biased_attn_") for h in handlers) == 1
    assert plan.release_after


@requires_mlx
def test_bioemu2_diffusion_token_transformer_mlx_jaxpr_audit() -> None:
    from mufold.models.bioemu2.model.layers import ConditionedTransformerLayer
    from mufold.nn.scan import scan_blocks

    n = 64
    layers = [
        eqx.filter_eval_shape(
            ConditionedTransformerLayer,
            dim=768,
            dim_pairwise=128,
            dim_cond=384,
            heads=16,
            transition_hidden=3072,
            key=jax.random.key(i),
        )
        for i in range(2)
    ]
    scans = _audit_bf16_scans(
        layers,
        (
            jax.ShapeDtypeStruct((n, 768), jnp.float32),
            jax.ShapeDtypeStruct((n, 384), jnp.float32),
            jax.ShapeDtypeStruct((16, n, n), jnp.bfloat16),
            jax.ShapeDtypeStruct((n,), jnp.float32),
        ),
        lambda blocks, x, c, bias, mask: scan_blocks(
            blocks, x, lambda blk, h: blk(h, None, c, mask, pair_bias=bias, bias_includes_mask=True)
        ),
    )
    matched = [e for e in scans if e[0] == 2]
    assert len(matched) == 1
    _, cost, handlers, plan = matched[0]
    assert cost is not None
    assert sum(h.startswith("hpf_mlx_biased_attn_") for h in handlers) == 1
    assert plan.release_after


@requires_mlx
def test_promera2_pairformer_mlx_jaxpr_audit() -> None:
    from mufold.models.promera2.model.trunk import PairformerModule

    n = 128
    scans = _audit_bf16_scans(
        eqx.filter_eval_shape(PairformerModule, token_z=128, cfg=2, key=jax.random.key(0)),
        (
            jax.ShapeDtypeStruct((n, n, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((n, n), jnp.float32),
        ),
        lambda mod, z, pm: mod(z, pm, kernel="auto"),
    )
    _assert_trunk_scan(scans, exact={"hpf_mlx_trimul_": 2, "hpf_mlx_swiglu_": 1})


@requires_mlx
def test_promera2_diffusion_transformer_mlx_jaxpr_audit() -> None:
    from mufold.models.promera2.model.transformers import DiffusionTransformer, RoPEPair

    n = 64
    scans = _audit_bf16_scans(
        eqx.filter_eval_shape(
            DiffusionTransformer,
            depth=2,
            heads=16,
            dim=768,
            dim_single_cond=768,
            dim_pairwise=128,
            packed_projection=True,
            key=jax.random.key(0),
        ),
        (
            jax.ShapeDtypeStruct((1, n, 768), jnp.float32),
            jax.ShapeDtypeStruct((1, n, 768), jnp.float32),
            jax.ShapeDtypeStruct((2, 16, n, n), jnp.bfloat16),
            jax.ShapeDtypeStruct((n,), jnp.float32),
            jax.ShapeDtypeStruct((1, n, 24), jnp.float32),
            jax.ShapeDtypeStruct((1, n, 24), jnp.float32),
        ),
        lambda mod, a, s, biases, mask, cos, sin: mod(
            a, s, biases, mask, RoPEPair(cos, sin, cos, sin), bias_includes_mask=True
        ),
    )
    matched = [e for e in scans if e[0] == 2]
    assert len(matched) == 1
    _, cost, handlers, plan = matched[0]
    assert cost is not None
    assert sum(h.startswith("hpf_mlx_biased_attn_") for h in handlers) == 1
    assert plan.release_after
