"""Fast, weight-free CPU regression tests for the 3-tier gradient verification suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src import core as jax_core
from jax._src.interpreters import ad as jax_ad

from benchmarks.gradients._adapters import (
    AdapterConfig,
    DesignTask,
    ModelBundle,
    make_smooth_simplex_sequence,
)
from benchmarks.gradients.checks import (
    check_descent_smoke,
    check_path_fd,
    evaluate_parity_pair,
    gradient_metrics,
    run_tier1_fd,
    run_tier2_parity,
    run_tier3_descent,
)
from benchmarks.gradients.report import load_records, render_report
from benchmarks.gradients.report import main as report_main
from benchmarks.gradients.run import load_completed_keys, parse_tiers, run_suite
from mufold.design.evaluation import EvaluationOptions, GradientPolicy, StructureDesignLoss
from mufold.design.losses import BatchLoss
from mufold.design.outputs import OutputCapabilities, OutputRequirements
from mufold.design.structure import (
    ActualRadiusOfGyration,
    BinderTargetContact,
    BinderTargetPAE,
    OutputLoss,
    PLDDTLoss,
    StructureOutput,
)
from mufold.job import Job, Protein


def _make_synthetic_weights(n_tokens: int = 8, n_binder: int = 4, seed: int = 0) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    return {
        "w_seq": jnp.asarray(rng.normal(0.0, 0.5, (20, 6)), dtype=jnp.float32),
        "w_rec": jnp.asarray(rng.normal(0.0, 0.3, (6, 6)), dtype=jnp.float32),
        "w_dist": jnp.asarray(rng.normal(0.0, 0.4, (6, 16)), dtype=jnp.float32),
        "w_coord": jnp.asarray(rng.normal(0.0, 0.6, (6, 4, 3)), dtype=jnp.float32),
        "w_plddt": jnp.asarray(rng.normal(0.0, 0.5, (6,)), dtype=jnp.float32),
        "w_pae": jnp.asarray(rng.normal(0.0, 0.4, (6,)), dtype=jnp.float32),
        "target_emb": jnp.asarray(rng.normal(0.0, 0.5, (n_tokens - n_binder, 6)), dtype=jnp.float32),
    }


def _make_grad_fault(mode: str):
    @jax.custom_vjp
    def fn(v: jax.Array) -> jax.Array:
        return v

    def fwd(v: jax.Array) -> tuple[jax.Array, None]:
        return v, None

    def bwd(_: None, g: jax.Array) -> tuple[jax.Array]:
        if mode == "negate":
            return (-g,)
        if mode == "zero_ch0":
            return (g.at[..., 0].set(0.0),)
        if mode == "drift":
            bias = jnp.linspace(-0.5, 0.5, g.size, dtype=g.dtype).reshape(g.shape)
            return (1.15 * g + bias,)
        if mode == "nan":
            return (jnp.full_like(g, jnp.nan),)
        return (g,)

    fn.defvjp(fwd, bwd)
    return fn


class SyntheticDesignLoss(StructureDesignLoss):
    """Minimal differentiable StructureDesignLoss exercising trunk, confidence, diffusion & faults."""

    weights: dict[str, jax.Array]
    output_loss: OutputLoss
    binder_rows: jax.Array
    target_rows: jax.Array
    distogram_bins: jax.Array
    distogram_boundaries: jax.Array
    n_tokens: int = eqx.field(static=True)
    has_confidence: bool = eqx.field(static=True)
    fault: str | None = eqx.field(static=True)

    def __init__(
        self,
        weights: dict[str, jax.Array],
        output_loss: OutputLoss,
        *,
        n_tokens: int = 8,
        n_binder: int = 4,
        evaluation: EvaluationOptions | None = None,
        gradients: GradientPolicy | None = None,
        has_confidence: bool = True,
        fault: str | None = None,
    ) -> None:
        self.weights = weights
        self.output_loss = output_loss
        self.n_tokens = n_tokens
        self.binder_rows = jnp.arange(n_tokens - n_binder, n_tokens, dtype=jnp.int32)
        self.target_rows = jnp.arange(0, n_tokens - n_binder, dtype=jnp.int32)
        self.distogram_bins = jnp.linspace(2.0, 22.0, 16, dtype=jnp.float32)
        self.distogram_boundaries = jnp.linspace(2.0, 22.0, 15, dtype=jnp.float32)
        self.has_confidence = has_confidence
        self.fault = fault
        self.evaluation = EvaluationOptions(sampling_steps=2, num_samples=1) if evaluation is None else evaluation
        self.gradients = GradientPolicy() if gradients is None else gradients
        self.validate_requirements()

    @property
    def terms(self) -> OutputLoss:
        return self.output_loss

    @property
    def design_length(self) -> int:
        return int(self.binder_rows.shape[0])

    @property
    def capabilities(self) -> OutputCapabilities:
        return OutputCapabilities(
            OutputRequirements(
                distogram=True,
                backbone=True,
                coordinates=True,
                plddt_token=self.has_confidence,
                pae=self.has_confidence,
                pae_logits=self.has_confidence,
            )
        )

    def trunk(self, sequence: jax.Array, /, *, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        del key
        seq = sequence
        if self.fault in ("negate", "zero_ch0", "drift", "nan"):
            seq = _make_grad_fault(self.fault)(seq)
        elif self.fault == "grad_jit_diverge":
            # Checking only the innermost trace (without walking parent_trace) diverges under grad(jit).
            top_trace = jax_core.trace_ctx.trace
            if not isinstance(top_trace, (jax_ad.JVPTrace, jax_ad.LinearizeTrace)):
                seq = _make_grad_fault("negate")(seq)

        binder_emb = jnp.tanh(seq @ self.weights["w_seq"])
        s = jnp.concatenate([self.weights["target_emb"], binder_emb], axis=0)
        # Recycled carry starts at zeros, matching real folding trunks (no detached self-loop on pass 0).
        h = jnp.zeros_like(s)
        for _ in range(self.evaluation.recycling_steps + 1):
            if self.gradients.stop_recycling_gradient or self.fault == "detached_recycling":
                h = jax.lax.stop_gradient(h)
            h = jnp.tanh(s + h @ self.weights["w_rec"])
        return seq, h

    def sample(self, state: Any, *, key: jax.Array) -> jax.Array:
        _, h = self.gradients.sampling_inputs(state)
        base = jnp.einsum("nc,cad->nad", h, self.weights["w_coord"])
        offsets = (jnp.arange(self.n_tokens, dtype=jnp.float32) * 3.5)[:, None, None]
        coords = (base + offsets + 0.05 * jax.random.normal(key, base.shape)).reshape(1, self.n_tokens * 4, 3)
        return self.gradients.coordinates(coords)

    def output(self, state: Any, coordinates: jax.Array | None, *, requirements: OutputRequirements) -> StructureOutput:
        seq, h = state
        pair = h[:, None, :] + h[None, :, :]
        distogram_logits = jnp.einsum("ijc,ck->ijk", jnp.tanh(pair), self.weights["w_dist"])
        full_seq = jnp.zeros((self.n_tokens, 20), dtype=jnp.float32).at[self.binder_rows].set(seq)
        asym = jnp.zeros((self.n_tokens,), dtype=jnp.int32).at[self.binder_rows].set(1)
        mask = jnp.ones((self.n_tokens,), dtype=jnp.bool_)

        bb = bb_mask = struct_coords = struct_mask = plddt = pae = pae_logits = pae_bins = None
        if requirements.structure:
            assert coordinates is not None
            coords = self.gradients.coordinates(coordinates)
            struct_coords = coords
            struct_mask = jnp.ones((coords.shape[0],), dtype=jnp.bool_)
            bb = coords.reshape(self.n_tokens, 4, 3)
            bb_mask = jnp.ones((self.n_tokens, 4), dtype=jnp.bool_)
            if requirements.confidence:
                ca_norm = jnp.linalg.norm(bb[:, 1], axis=-1)
                plddt = jax.nn.sigmoid(h @ self.weights["w_plddt"] + 0.05 * ca_norm)
                pae_raw = jnp.einsum("ijc,c->ij", pair, self.weights["w_pae"])
                pae_bins = jnp.linspace(0.5, 31.5, 16, dtype=jnp.float32)
                pae_logits = -jnp.square(pae_bins[None, None, :] - (10.0 + 4.0 * jnp.tanh(pae_raw))[..., None]) / 16.0
                pae = jax.nn.softmax(pae_logits, axis=-1) @ pae_bins

        return StructureOutput(
            distogram_logits=distogram_logits if requirements.distogram else None,
            distogram_bins=self.distogram_bins if requirements.distogram else None,
            distogram_boundaries=self.distogram_boundaries if requirements.distogram else None,
            full_sequence=full_seq,
            residue_idx=jnp.arange(self.n_tokens, dtype=jnp.int32),
            asym_id=asym,
            token_mask=mask,
            binder_rows=self.binder_rows,
            target_rows=self.target_rows,
            backbone_coordinates=bb,
            backbone_mask=bb_mask,
            structure_coordinates=struct_coords,
            structure_mask=struct_mask,
            plddt_token=plddt,
            pae=pae,
            pae_logits=pae_logits,
            pae_bins=pae_bins,
        )


class QuadraticSimplexLoss(BatchLoss):
    """Smooth convex quadratic on the simplex for Tier 3 descent smoke tests."""

    target: jax.Array
    mode: str = eqx.field(static=True, default="ok")

    def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple[jax.Array, dict[str, Any]]:
        del key
        inp = x
        if self.mode == "rising":
            inp = _make_grad_fault("negate")(inp)
        elif self.mode == "nan":
            inp = _make_grad_fault("nan")(inp)
        return 0.5 * jnp.sum(jnp.square(inp - self.target[None]), axis=(-2, -1)), {}


def _make_factory(weights: dict[str, jax.Array], *, has_confidence: bool = True, fault_for_config: Any = None):
    def build(path: str, cfg: AdapterConfig) -> StructureDesignLoss | None:
        fault = None if fault_for_config is None else fault_for_config(path, cfg)
        if path == "trunk":
            return SyntheticDesignLoss(
                weights,
                BinderTargetContact(contact_distance=20.0),
                evaluation=cfg.evaluation_options(),
                gradients=cfg.gradient_policy(),
                has_confidence=has_confidence,
                fault=fault,
            )
        if path == "confidence":
            if not has_confidence:
                return None
            return SyntheticDesignLoss(
                weights,
                PLDDTLoss() + 0.05 * BinderTargetPAE(),
                evaluation=cfg.evaluation_options(),
                gradients=cfg.gradient_policy(),
                has_confidence=has_confidence,
                fault=fault,
            )
        if path == "diffusion":
            return SyntheticDesignLoss(
                weights,
                ActualRadiusOfGyration(target_radius=2.0),
                evaluation=cfg.evaluation_options(),
                gradients=GradientPolicy(
                    stop_recycling_gradient=cfg.stop_recycling_gradient, coordinate_gradients=True
                ),
                has_confidence=has_confidence,
                fault=fault,
            )
        raise ValueError(path)

    return build


def test_tier1_fd_passes_and_verifies_trunk_recycling():
    weights = _make_synthetic_weights()
    seq = make_smooth_simplex_sequence("ACDE", seed=42)
    seen_cfgs: dict[str, AdapterConfig] = {}
    base_factory = _make_factory(weights)

    def recording_factory(path: str, cfg: AdapterConfig) -> StructureDesignLoss | None:
        seen_cfgs[path] = cfg
        return base_factory(path, cfg)

    res = run_tier1_fd(recording_factory, seq, key=jax.random.key(42))
    assert res["passed"] is True
    assert seen_cfgs["trunk"].recycling_steps == 1
    assert seen_cfgs["trunk"].stop_recycling_gradient is False
    assert seen_cfgs["confidence"].recycling_steps == 0
    assert seen_cfgs["diffusion"].recycling_steps == 0
    for path in ("trunk", "confidence", "diffusion"):
        p = res["paths"][path]
        assert p["passed"] is True
        assert len(p["directions"]) == 2
        assert p["max_dir_rel_err"] <= 0.02
        assert p["grad_jit_cosine"] >= 0.9999

    # Detached recycling on trunk must fail Tier 1 FD because forward recycles while backward stops the carry.
    detached = run_tier1_fd(
        _make_factory(weights, fault_for_config=lambda p, _c: "detached_recycling" if p == "trunk" else None),
        seq,
        key=jax.random.key(42),
        paths=("trunk",),
    )
    assert detached["passed"] is False
    assert detached["paths"]["trunk"]["status"] == "fail"


@pytest.mark.parametrize("fault", ["negate", "zero_ch0", "grad_jit_diverge"])
def test_tier1_fd_catches_broken_gradients(fault: str):
    weights = _make_synthetic_weights()
    seq = make_smooth_simplex_sequence("ACDE", seed=42)
    loss = SyntheticDesignLoss(weights, BinderTargetContact(contact_distance=20.0), fault=fault)
    res = check_path_fd(loss, seq, key=jax.random.key(42))
    assert res["passed"] is False
    assert res["status"] == "fail"
    if fault == "grad_jit_diverge":
        assert res["grad_jit_cosine"] is not None
        assert res["grad_jit_cosine"] < 0.0


def test_tier1_skips_unsupported_confidence_path():
    weights = _make_synthetic_weights()
    seq = make_smooth_simplex_sequence("ACDE", seed=42)
    res = run_tier1_fd(_make_factory(weights, has_confidence=False), seq, key=jax.random.key(42))
    assert res["passed"] is True
    assert res["paths"]["confidence"]["status"] == "skipped"
    assert res["paths"]["trunk"]["status"] == "pass"


def test_tier2_gradient_metrics_and_parity_gates():
    ref = np.array([3.0, 4.0], dtype=np.float64)
    cand = np.array([6.0, 8.0], dtype=np.float64)
    m = gradient_metrics(cand, ref)
    assert m["finite"] is True
    assert m["cosine"] == pytest.approx(1.0, abs=1e-12)
    assert m["norm_ratio"] == pytest.approx(2.0, abs=1e-12)
    assert m["rel_l2"] == pytest.approx(1.0, abs=1e-12)
    assert m["max_abs"] == pytest.approx(4.0, abs=1e-12)
    assert (
        evaluate_parity_pair(cand, ref, cand_wall_s=0.1, ref_wall_s=0.1, cos_min=0.995, norm_range=(0.95, 1.05))[
            "passed"
        ]
        is False
    )

    weights = _make_synthetic_weights()
    seq = make_smooth_simplex_sequence("ACDE", seed=42)
    ok = run_tier2_parity(_make_factory(weights), seq, key=jax.random.key(42), paths=("trunk",), hpf_available=True)
    assert ok["passed"] is True

    drifted = run_tier2_parity(
        _make_factory(weights, fault_for_config=lambda _p, c: "drift" if c.kernel == "highpairformer" else None),
        seq,
        key=jax.random.key(42),
        paths=("trunk",),
        hpf_available=True,
    )
    assert drifted["passed"] is False
    assert drifted["paths"]["trunk"]["comparisons"]["bf16_hpf_vs_bf16_xla"]["passed"] is False

    nanned = run_tier2_parity(
        _make_factory(weights, fault_for_config=lambda _p, c: "nan" if c.kernel == "highpairformer" else None),
        seq,
        key=jax.random.key(42),
        paths=("trunk",),
        hpf_available=True,
    )
    assert nanned["passed"] is False
    assert nanned["paths"]["trunk"]["comparisons"]["bf16_hpf_vs_bf16_xla"]["finite"] is False

    skipped = run_tier2_parity(
        _make_factory(weights), seq, key=jax.random.key(42), paths=("trunk",), hpf_available=False
    )
    assert skipped["passed"] is True
    assert skipped["paths"]["trunk"]["comparisons"]["bf16_hpf_vs_bf16_xla"]["status"] == "skipped"


def test_tier3_descent_smoke_gates():
    seq = make_smooth_simplex_sequence("ACDE", seed=42)
    target = make_smooth_simplex_sequence("WXYZ", seed=99)

    ok = check_descent_smoke(QuadraticSimplexLoss(target=target, mode="ok"), seq, key=jax.random.key(42))
    assert ok["passed"] is True
    assert ok["n_steps"] == 5
    assert ok["simplex_valid"] is True
    assert ok["loss_final"] < ok["loss_init"]

    rising = check_descent_smoke(QuadraticSimplexLoss(target=target, mode="rising"), seq, key=jax.random.key(42))
    assert rising["passed"] is False

    nanned = check_descent_smoke(QuadraticSimplexLoss(target=target, mode="nan"), seq, key=jax.random.key(42))
    assert nanned["passed"] is False
    assert nanned["all_finite"] is False

    weights = _make_synthetic_weights()
    t3 = run_tier3_descent(
        _make_factory(weights), seq, key=jax.random.key(42), n_steps=5, stepsize=0.2, hpf_available=False
    )
    assert t3["tier"] == 3
    assert t3["tier_name"] == "descent"
    assert t3["passed"] is True
    assert t3["modes"]["bf16_highpairformer"]["status"] == "skipped"


def test_run_resume_and_report_exit_codes(tmp_path: Path):
    out = tmp_path / "records.jsonl"
    seq = make_smooth_simplex_sequence("ACDE", seed=42)
    task = DesignTask(
        target_id="1brs",
        job=Job("synthetic", (Protein("ACDE", ids=("B",)),)),
        binder_chain_id="B",
        binder_sequence="ACDE",
        binder_length=4,
        is_complex=True,
        init_sequence=seq,
    )
    first = {
        "schema_version": 1,
        "model": "boltz2",
        "tier": 1,
        "tier_name": "fd",
        "target_id": "1brs",
        "binder_length": 4,
        "seed": 42,
        "status": "pass",
        "passed": True,
        "wall_s": 1.0,
        "device": "cpu",
        "jax_backend": "cpu",
        "hpf_backend": "none",
        "git_sha": "abc1234",
        "paths": {
            "trunk": {
                "status": "pass",
                "passed": True,
                "max_dir_rel_err": 1e-4,
                "dir_cosine": 1.0,
                "grad_jit_cosine": 1.0,
                "wall_s": 1.0,
            },
            "confidence": {"status": "skipped", "passed": True, "skip_reason": "no head"},
        },
    }
    out.write_text(json.dumps(first) + '\n{"model": "boltz2", "tier": 2, "trun', encoding="utf-8")
    assert ("boltz2", 1, "1brs", 42) in load_completed_keys(out)
    assert len(load_records(out)) == 1

    assert parse_tiers("1,2,3") == (1, 2, 3)
    assert parse_tiers("fd,parity,descent") == (1, 2, 3)
    with pytest.raises(ValueError, match="unknown tier"):
        parse_tiers("4")
    with pytest.raises(ValueError, match="unknown tier"):
        parse_tiers("invariants")

    calls: list[tuple[str, int]] = []
    run_suite(
        models=("boltz2",),
        tiers=parse_tiers("1,2"),
        task=task,
        out_path=out,
        seed=42,
        resume=True,
        bundle_loader=lambda n, t: ModelBundle(n, t, None, None, np.arange(4, dtype=np.int32)),
        tier_runner=lambda b, tier: (
            calls.append((b.model_name, tier))
            or {"tier": tier, "tier_name": "parity", "status": "pass", "passed": True, "wall_s": 0.2, "paths": {}}
        ),
        env_info={"git_sha": "abc1234", "jax_backend": "cpu", "hpf_backend": "none", "device": "cpu"},
    )
    assert calls == [("boltz2", 2)]

    md_out = tmp_path / "report.md"
    assert report_main(["--records", str(out), "--out", str(md_out)]) == 0
    md_text = md_out.read_text(encoding="utf-8")
    assert "**PASS**" in md_text
    assert "SKIP" in md_text

    fail_jsonl = tmp_path / "fail.jsonl"
    fail_rec = {
        **first,
        "tier": 2,
        "tier_name": "parity",
        "status": "fail",
        "passed": False,
        "paths": {
            "trunk": {
                "status": "fail",
                "passed": False,
                "comparisons": {
                    "bf16_hpf_vs_bf16_xla": {
                        "status": "fail",
                        "passed": False,
                        "cosine": 0.91,
                        "norm_ratio": 1.2,
                        "rel_l2": 0.4,
                        "max_abs": 0.1,
                        "finite": True,
                        "wall_s": 1.0,
                    }
                },
            }
        },
    }
    fail_jsonl.write_text(json.dumps(first) + "\n" + json.dumps(fail_rec) + "\n", encoding="utf-8")
    report = render_report(load_records(fail_jsonl))
    assert report.passed is False
    assert "## Gate Failures" in report.markdown
    assert report_main(["--records", str(fail_jsonl)]) == 1
