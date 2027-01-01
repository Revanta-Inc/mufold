"""Fast, weight-free CPU regression tests for the 3-tier gradient verification suite."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src import core as jax_core
from jax._src.interpreters import ad as jax_ad

from mufold.design import structure as st_loss
from mufold.design.evaluation import EvaluationOptions, GradientPolicy, StructureDesignLoss
from mufold.design.losses import BatchLoss
from mufold.design.outputs import OutputCapabilities, OutputRequirements
from mufold.design.structure import OutputLoss, StructureOutput
from mufold.job import Assembly, Protein
from mufold_bench._store import upsert_parquet
from mufold_bench.gradients import checks
from mufold_bench.gradients._adapters import AdapterConfig, DesignTask, ModelBundle, make_smooth_simplex_sequence
from mufold_bench.gradients.report import main as report_main
from mufold_bench.gradients.run import gradient_record_to_rows, parse_tiers, run_suite


def _weights(seed: int = 0) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    shapes = {
        "seq": (20, 6), "rec": (6, 6), "dist": (6, 16), "coord": (6, 4, 3), "plddt": (6,), "pae": (6,), "t": (4, 6),
    }
    return {k: jnp.asarray(rng.normal(0.0, 0.4, sh), dtype=jnp.float32) for k, sh in shapes.items()}


def _grad_fault(mode: str):
    @jax.custom_vjp
    def fn(v: jax.Array) -> jax.Array:
        return v

    def bwd(_: None, g: jax.Array) -> tuple[jax.Array]:
        return {
            "negate": (-g,),
            "zero_ch0": (g.at[..., 0].set(0.0),),
            "drift": (1.15 * g + jnp.linspace(-0.5, 0.5, g.size, dtype=g.dtype).reshape(g.shape),),
            "nan": (jnp.full_like(g, jnp.nan),),
        }.get(mode, (g,))

    fn.defvjp(lambda v: (v, None), bwd)
    return fn


class SyntheticDesignLoss(StructureDesignLoss):
    weights: dict[str, jax.Array]
    output_loss: OutputLoss
    has_confidence: bool = eqx.field(static=True)
    fault: str | None = eqx.field(static=True)

    def __init__(
        self, weights: dict[str, jax.Array], output_loss: OutputLoss, *, evaluation: EvaluationOptions | None = None,
        gradients: GradientPolicy | None = None, has_confidence: bool = True, fault: str | None = None,
    ) -> None:
        self.weights, self.output_loss, self.has_confidence, self.fault = weights, output_loss, has_confidence, fault
        self.evaluation = EvaluationOptions(sampling_steps=2, num_samples=1) if evaluation is None else evaluation
        self.gradients = GradientPolicy() if gradients is None else gradients
        self.validate_requirements()

    @property
    def design_length(self) -> int:
        return 4

    @property
    def capabilities(self) -> OutputCapabilities:
        c = self.has_confidence
        return OutputCapabilities(
            OutputRequirements(distogram=True, backbone=True, coordinates=True, plddt_token=c, pae=c, pae_logits=c)
        )

    def trunk(self, sequence: jax.Array, /, *, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        del key
        seq = sequence
        if self.fault in ("negate", "zero_ch0", "drift", "nan"):
            seq = _grad_fault(self.fault)(seq)
        elif self.fault == "grad_jit_diverge" and not isinstance(
            jax_core.trace_ctx.trace, (jax_ad.JVPTrace, jax_ad.LinearizeTrace)
        ):
            seq = _grad_fault("negate")(seq)
        s = jnp.concatenate([self.weights["t"], jnp.tanh(seq @ self.weights["seq"])], axis=0)
        h = jnp.zeros_like(s)
        for _ in range(self.evaluation.recycling_steps + 1):
            if self.gradients.stop_recycling_gradient or self.fault == "detached_recycling":
                h = jax.lax.stop_gradient(h)
            h = jnp.tanh(s + h @ self.weights["rec"])
        return seq, h

    def sample(self, state: Any, *, key: jax.Array) -> jax.Array:
        _, h = self.gradients.sampling_inputs(state)
        offsets = (jnp.arange(8, dtype=jnp.float32) * 3.5)[:, None, None]
        base = jnp.einsum("nc,cad->nad", h, self.weights["coord"]) + offsets
        return self.gradients.coordinates((base + 0.05 * jax.random.normal(key, base.shape)).reshape(1, 32, 3))

    def output(self, state: Any, coordinates: jax.Array | None, *, requirements: OutputRequirements) -> StructureOutput:
        seq, h = state
        pair, b_rows = h[:, None, :] + h[None, :, :], jnp.arange(4, 8, dtype=jnp.int32)
        bb = bb_mask = sc = sm = plddt = pae = pae_logits = pae_bins = None
        if requirements.structure:
            assert coordinates is not None
            sc = self.gradients.coordinates(coordinates)
            sm, bb, bb_mask = jnp.ones((sc.shape[0],), jnp.bool_), sc.reshape(8, 4, 3), jnp.ones((8, 4), jnp.bool_)
            if requirements.confidence:
                plddt = jax.nn.sigmoid(h @ self.weights["plddt"] + 0.05 * jnp.linalg.norm(bb[:, 1], axis=-1))
                pae_bins = jnp.linspace(0.5, 31.5, 16, dtype=jnp.float32)
                pae_raw = jnp.einsum("ijc,c->ij", pair, self.weights["pae"])
                pae_logits = -jnp.square(pae_bins[None, None, :] - (10.0 + 4.0 * jnp.tanh(pae_raw))[..., None]) / 16.0
                pae = jax.nn.softmax(pae_logits, axis=-1) @ pae_bins
        d_on = requirements.distogram
        return StructureOutput(
            distogram_logits=jnp.einsum("ijc,ck->ijk", jnp.tanh(pair), self.weights["dist"]) if d_on else None,
            distogram_bins=jnp.linspace(2.0, 22.0, 16, dtype=jnp.float32) if d_on else None,
            distogram_boundaries=jnp.linspace(2.0, 22.0, 15, dtype=jnp.float32) if d_on else None,
            full_sequence=jnp.zeros((8, 20), dtype=jnp.float32).at[b_rows].set(seq),
            residue_idx=jnp.arange(8, dtype=jnp.int32), asym_id=jnp.zeros((8,), dtype=jnp.int32).at[b_rows].set(1),
            token_mask=jnp.ones((8,), dtype=jnp.bool_), binder_rows=b_rows, target_rows=jnp.arange(4, dtype=jnp.int32),
            backbone_coordinates=bb, backbone_mask=bb_mask, structure_coordinates=sc, structure_mask=sm,
            plddt_token=plddt, pae=pae, pae_logits=pae_logits, pae_bins=pae_bins,
        )


class QuadraticSimplexLoss(BatchLoss):
    target: jax.Array
    mode: str = eqx.field(static=True, default="ok")

    def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple[jax.Array, dict[str, Any]]:
        del key
        inp = _grad_fault("negate" if self.mode == "rising" else "nan")(x) if self.mode != "ok" else x
        return 0.5 * jnp.sum(jnp.square(inp - self.target[None]), axis=(-2, -1)), {}


def _factory(w: dict[str, jax.Array], *, has_confidence: bool = True, fault_fn: Any = None):
    losses: dict[str, OutputLoss] = {
        "trunk": st_loss.BinderTargetContact(contact_distance=20.0),
        "confidence": st_loss.PLDDTLoss() + 0.05 * st_loss.BinderTargetPAE(),
        "diffusion": st_loss.ActualRadiusOfGyration(target_radius=2.0),
    }

    def build(path: str, cfg: AdapterConfig) -> StructureDesignLoss | None:
        if path == "confidence" and not has_confidence:
            return None
        grads = (
            GradientPolicy(stop_recycling_gradient=cfg.stop_recycling_gradient, coordinate_gradients=True)
            if path == "diffusion" else cfg.gradient_policy()
        )
        return SyntheticDesignLoss(
            w, losses[path], evaluation=cfg.evaluation_options(), gradients=grads,
            has_confidence=has_confidence, fault=None if fault_fn is None else fault_fn(path, cfg),
        )

    return build


def test_tier1_fd_passes_and_verifies_recycling_and_skips():
    w, seq, seen = _weights(), make_smooth_simplex_sequence("ACDE", seed=42), {}
    base = _factory(w)
    res = checks.run_tier1_fd(lambda p, c: seen.setdefault(p, c) and base(p, c), seq, key=jax.random.key(42))
    assert res["passed"] is True
    assert (seen["trunk"].recycling_steps, seen["trunk"].stop_recycling_gradient) == (1, False)
    assert (seen["confidence"].recycling_steps, seen["diffusion"].recycling_steps) == (0, 0)
    assert all(p["passed"] and p["max_dir_rel_err"] <= 0.02 for p in res["paths"].values())

    det = checks.run_tier1_fd(
        _factory(w, fault_fn=lambda p, _c: "detached_recycling" if p == "trunk" else None),
        seq, key=jax.random.key(42), paths=("trunk",),
    )
    assert (det["passed"], det["paths"]["trunk"]["status"]) == (False, "fail")
    sk = checks.run_tier1_fd(_factory(w, has_confidence=False), seq, key=jax.random.key(42))
    assert (sk["passed"], sk["paths"]["confidence"]["status"]) == (True, "skipped")


@pytest.mark.parametrize("fault", ["negate", "zero_ch0", "grad_jit_diverge"])
def test_tier1_fd_catches_broken_gradients(fault: str):
    res = checks.check_path_fd(
        SyntheticDesignLoss(_weights(), st_loss.BinderTargetContact(contact_distance=20.0), fault=fault),
        make_smooth_simplex_sequence("ACDE", seed=42), key=jax.random.key(42),
    )
    assert (res["passed"], res["status"]) == (False, "fail")
    if fault == "grad_jit_diverge":
        assert res["grad_jit_cosine"] is not None
        assert res["grad_jit_cosine"] < 0.0


def test_tier2_parity_gates():
    ref, cand = np.array([3.0, 4.0]), np.array([6.0, 8.0])
    m = checks.gradient_metrics(cand, ref)
    assert (m["finite"], m["cosine"], m["norm_ratio"]) == (True, pytest.approx(1.0), pytest.approx(2.0))
    bad_norm = checks.evaluate_parity_pair(
        cand, ref, cand_wall_s=0.1, ref_wall_s=0.1, cos_min=0.995, norm_range=(0.95, 1.05)
    )
    assert bad_norm["passed"] is False

    w, seq, key = _weights(), make_smooth_simplex_sequence("ACDE", seed=42), jax.random.key(42)
    assert checks.run_tier2_parity(_factory(w), seq, key=key, paths=("trunk",), hpf_available=True)["passed"] is True
    for fault in ("drift", "nan"):
        bad = checks.run_tier2_parity(
            _factory(w, fault_fn=lambda _p, c, f=fault: f if c.kernel == "highpairformer" else None),
            seq, key=key, paths=("trunk",), hpf_available=True,
        )
        assert bad["passed"] is False
    skipped = checks.run_tier2_parity(_factory(w), seq, key=key, paths=("trunk",), hpf_available=False)
    cmp = skipped["paths"]["trunk"]["comparisons"]["bf16_hpf_vs_bf16_xla"]
    assert (skipped["passed"], cmp["status"]) == (True, "skipped")


def test_tier3_descent_smoke_gates():
    seq, target = make_smooth_simplex_sequence("ACDE", seed=42), make_smooth_simplex_sequence("WXYZ", seed=99)
    key = jax.random.key(42)
    ok = checks.check_descent_smoke(QuadraticSimplexLoss(target=target), seq, key=key)
    assert (ok["passed"], ok["simplex_valid"]) == (True, True)
    assert ok["loss_final"] < ok["loss_init"]
    rising = checks.check_descent_smoke(QuadraticSimplexLoss(target=target, mode="rising"), seq, key=key)
    assert rising["passed"] is False
    nan_res = checks.check_descent_smoke(QuadraticSimplexLoss(target=target, mode="nan"), seq, key=key)
    assert (nan_res["passed"], nan_res["all_finite"]) == (False, False)
    t3 = checks.run_tier3_descent(_factory(_weights()), seq, key=key, n_steps=5, stepsize=0.2, hpf_available=False)
    assert (t3["passed"], t3["modes"]["bf16_highpairformer"]["status"]) == (True, "skipped")


_FD_PATHS = {
    "trunk": {"status": "pass", "passed": True, "max_dir_rel_err": 1e-4, "dir_cosine": 1.0, "wall_s": 1.0},
    "confidence": {"status": "skipped", "passed": True, "skip_reason": "no head"},
}


def _parity_paths(passed: bool) -> dict[str, Any]:
    cmp = {"status": "pass" if passed else "fail", "passed": passed, "cosine": 0.91, "norm_ratio": 1.2, "finite": True}
    return {"trunk": {**cmp, "comparisons": {"bf16_hpf_vs_bf16_xla": cmp}}}


def _write_record(out_dir: Path, tier: int, *, passed: bool = True, device: str = "cpu") -> None:
    table, rows = gradient_record_to_rows({
        "git_sha": "abc1234", "jax_backend": "cpu", "hpf_backend": "none", "device": device, "schema_version": 1,
        "model": "boltz2", "tier": tier, "target_id": "1brs", "binder_length": 4, "seed": 0,
        "status": "pass" if passed else "fail", "paths": _FD_PATHS if tier == 1 else _parity_paths(passed),
    })
    upsert_parquet(out_dir / table.filename, rows, table)


def test_run_resumes_unfinished_tiers(tmp_path: Path):
    _write_record(tmp_path, 1)
    seq = make_smooth_simplex_sequence("ACDE", seed=42)
    calls: list[int] = []

    def run(**env: str) -> list[int]:
        calls.clear()
        run_suite(
            models=("boltz2",), tiers=parse_tiers("fd,2"), out_dir=tmp_path, seed=0, resume=True,
            task=DesignTask("1brs", Assembly(components=(Protein("ACDE", ids=("B",)),)), "B", "ACDE", 4, True, seq),
            env_info={"git_sha": "abc1234", "jax_backend": "cpu", "hpf_backend": "none", "device": "cpu"} | env,
            bundle_loader=lambda n, t: ModelBundle(n, t, None, None, np.arange(4, dtype=np.int32)),
            tier_runner=lambda _b, tier: calls.append(tier)
            or {"status": "pass", "passed": True, "paths": _FD_PATHS if tier == 1 else _parity_paths(True)},
        )
        return list(calls)

    assert run() == [2]
    assert run() == []
    assert run(device="gpu") == [1, 2]
    with pytest.raises(ValueError, match="unknown tier"):
        parse_tiers("4")


@pytest.mark.parametrize(
    ("written", "tiers", "rc", "text"),
    [
        ([(1, True, "a"), (2, True, "a")], "1,2", 0, "SKIP (no head)"),
        ([(1, True, "a"), (2, True, "a")], "1,2,3", 1, "missing boltz2/3"),
        ([(1, True, "a"), (2, False, "a")], "1,2", 1, "## Gate Failures"),
        ([(2, False, "a"), (2, True, "b")], "2", 1, "`boltz2 device=a` Tier 2"),
        ([(1, True, "a"), (2, True, "a"), (2, True, "b")], "1,2", 1, "missing boltz2 device=b/1"),
    ],
)
def test_report_exit_codes(tmp_path: Path, capsys, written, tiers: str, rc: int, text: str):
    for tier, passed, device in written:
        _write_record(tmp_path, tier, passed=passed, device=device)
    assert report_main(["--source", str(tmp_path), "--models", "boltz2", "--tiers", tiers]) == rc
    assert text in capsys.readouterr().out


def test_gradient_checks_route_through_stage_backend(monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace

    from highpairformer.jax import _runtime as hpf_runtime

    from mufold_bench.gradients import _adapters as ad

    class LocalSynthetic(SyntheticDesignLoss):
        pass

    compiles = [0]
    tracing = [False]

    def _compile_stage(fn: Any, args: tuple[Any, ...]) -> Any:
        compiles[0] += 1
        tracing[0] = True
        try:
            closed, out_struct = jax.make_jaxpr(fn, return_shape=True)(*args)
        finally:
            tracing[0] = False
        return lambda *a: jax.tree.unflatten(
            jax.tree.structure(out_struct),
            jax.core.eval_jaxpr(closed.jaxpr, closed.consts, *jax.tree.leaves(a)),
        )

    mock_stage = SimpleNamespace(is_tracing=lambda: tracing[0], compile_stage=_compile_stage)
    monkeypatch.setattr(hpf_runtime, "_stage_backend", lambda: mock_stage)

    w, seq, key = _weights(), make_smooth_simplex_sequence("ACDE", seed=42), jax.random.key(42)
    adapter = LocalSynthetic(w, st_loss.PLDDTLoss())
    coords = ad.frozen_coordinates(adapter, seq, key=key)
    _, g_vag, _ = checks._eval_vag(adapter, seq, key=key, coordinates=coords)
    assert np.isfinite(g_vag).all()
    res = checks.check_path_fd(adapter, seq, key=key, coordinates=coords, num_directions=1)
    assert res["passed"] is True
    # frozen_coordinates, eval_scalar_value_and_grad, eval_scalar_grad_of_jit, eval_scalar_forward
    assert compiles[0] == 4

    bad = checks.check_path_fd(
        LocalSynthetic(w, st_loss.BinderTargetContact(contact_distance=20.0), fault="grad_jit_diverge"),
        seq,
        key=key,
        num_directions=1,
    )
    assert (bad["passed"], bad["status"]) == (False, "fail")
    assert bad["grad_jit_cosine"] is not None
    assert bad["grad_jit_cosine"] < 0.0
