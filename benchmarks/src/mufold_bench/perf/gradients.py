"""Warm binder-design gradient performance benchmarks for ``mufold``."""

from __future__ import annotations

import argparse
import importlib
import math
import statistics
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.design.evaluation import StructureDesignLoss
from mufold.design.optimizers import COMPILER_OPTIONS
from mufold.job import Assembly, Protein
from mufold.nn.kernels import TriangleKernel, fast_inference
from mufold.nn.precision import Precision
from mufold.nn.stages import to_jax_arrays
from mufold_bench._store import PERF_GRADIENTS_TABLE, read_table, upsert_parquet
from mufold_bench.gradients import _adapters
from mufold_bench.perf import _accel, targets
from mufold_bench.perf.report import write_report
from mufold_bench.perf.run import _record_key

type GradientCase = Literal["design_trunk", "design_confidence", "design_diffusion"]
ALL_GRADIENT_CASES: tuple[GradientCase, ...] = ("design_trunk", "design_confidence", "design_diffusion")
_CASE_MAP: dict[str, tuple[GradientCase, ...]] = {"design": ALL_GRADIENT_CASES, **{c: (c,) for c in ALL_GRADIENT_CASES}}


def resolve_gradient_cases(spec: str | Sequence[str]) -> tuple[GradientCase, ...]:
    items = [spec] if isinstance(spec, str) else list(spec)
    tokens = [part.strip().lower() for item in items for part in item.split(",") if part.strip()]
    if not tokens or "all" in tokens:
        return ALL_GRADIENT_CASES
    out: list[GradientCase] = []
    for tok in tokens:
        if tok not in _CASE_MAP:
            raise ValueError(f"unknown gradient case {tok!r}; expected all, design, or {', '.join(ALL_GRADIENT_CASES)}")
        for case in _CASE_MAP[tok]:
            if case not in out:
                out.append(case)
    return tuple(out)


def _default_msa_mode(model_name: str, option: targets.MsaModeOption) -> targets.MsaMode:
    if option in ("msa", "seq"):
        return option
    if model_name in ("esmfold2:fast", "bioemu2"):
        return "seq"
    spec = targets.MODEL_SPECS.get(model_name)
    return spec.default_msa_mode if spec is not None else "msa"


@contextmanager
def _load_gradient_model(model_name: str, *, precision: Precision) -> Generator[Any]:
    pendings: tuple[Any, ...] = ()
    try:
        if model_name in ("esmfold2", "esmfold2:fast"):
            from mufold.models import esmfold2
            from mufold.models.esmc.loading import load_model as load_esmc
            from mufold.models.esmfold2.catalog import CATALOG, DEFAULT_ESMC
            from mufold.weights import path as weights_path

            tok = "esmfold2_fast" if model_name == "esmfold2:fast" else "esmfold2"
            esmc_name = CATALOG[tok].esmc if tok in CATALOG else DEFAULT_ESMC
            dt = jnp.float32 if precision == "fp32" else jnp.bfloat16
            esmc_p = load_esmc(weights_path("esmc", esmc_name), dtype=dt, stacked=True)
            p = esmfold2.load_model(tok, esmc=esmc_p, precision=precision)
            pendings = (p, esmc_p)
            yield p.result()
        else:
            if model_name not in targets.ALL_GRADIENT_MODELS:
                raise ValueError(f"unsupported gradient perf model {model_name!r}")
            mod = importlib.import_module(f"mufold.models.{'opendde' if model_name == 'opendde2' else model_name}")
            w_tok = {"opendde2": "opendde-v2", "protenix2": "protenix-v2", "mol1": "mol-1-base"}.get(model_name)
            extra = {"sampler_precision": precision} if model_name == "bioemu2" else {}
            p = mod.load_model(w_tok, precision=precision, **extra)
            pendings = (p,)
            yield p.result()
    finally:
        for h in pendings:
            if h is not None and hasattr(h, "close"):
                h.close()
        _accel.clear_device_cache()


def _prepare_design_bundle(
    model_name: str, model: Any, job: Assembly, target_name: str, *, seed: int
) -> _adapters.ModelBundle:
    chain, binder = "B", targets.DEFAULT_BINDER_SEQ_12
    task = _adapters.DesignTask(
        target_id=target_name, job=job, binder_chain_id=chain, binder_sequence=binder, binder_length=len(binder),
        is_complex=True, init_sequence=_adapters.make_smooth_simplex_sequence(binder, seed=seed),
    )
    templates: Any = None
    rows: np.ndarray | None = None
    if model_name == "boltz2":
        from mufold.models import boltz2

        jf: Any = boltz2.features_for_job(job, seed=seed)
    elif model_name in ("esmfold2", "esmfold2:fast"):
        from mufold.models import esmfold2
        from mufold.models.esmfold2.design_features import binder_rows_of_chain, build_atom_templates

        comps = tuple(
            replace(e, unpaired_msa=None, paired_msa=None) if isinstance(e, Protein) else e for e in job.components
        )
        jf = esmfold2.features_for_job(Assembly(components=comps, bonds=job.bonds))
        rows, templates = binder_rows_of_chain(jf, chain).astype(np.int32), build_atom_templates()
    elif model_name == "opendde2":
        from mufold.models import opendde
        from mufold.models.opendde.design_features import build_atom_templates

        jf, templates = opendde.features_for_job(job, rng=np.random.default_rng(seed)), build_atom_templates()
    elif model_name == "promera":
        from mufold.models import promera
        from mufold.models.promera.design_features import build_atom_templates

        jf, templates = promera.features_for_job(job, rng=np.random.RandomState(seed)), build_atom_templates()
    elif model_name in ("protenix2", "mol1"):
        from mufold.models import mol1, protenix2
        from mufold.models.protenix2.design_features import build_atom_templates

        mod = protenix2 if model_name == "protenix2" else mol1
        jf = mod.features_for_job(job, rng=np.random.default_rng(seed), ref_pos_augment=False)
        templates = build_atom_templates(conformer_namespace=jf.conformer_namespace)
    elif model_name == "bioemu2":
        from mufold.models import bioemu2
        from mufold.models.bioemu2.design_features import binder_rows_of_chain

        jf = bioemu2.features_for_job(job)
        rows = binder_rows_of_chain(jf, chain).astype(np.int32)
    else:
        raise ValueError(f"unsupported design perf model {model_name!r}")

    if rows is None:
        rows = np.flatnonzero(np.asarray(jf.token_chain_id) == chain).astype(np.int32)
        if rows.size == 0:
            raise ValueError(f"binder chain {chain!r} not found in job features")
    return _adapters.ModelBundle(model_name, task, model, jf, rows, atom_templates=templates)


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _design_value_and_grad(
    adapter: StructureDesignLoss, seq: jax.Array, key: jax.Array, coords: jax.Array | None
) -> tuple[jax.Array, jax.Array]:
    def scalar_loss(s: jax.Array) -> jax.Array:
        with fast_inference(False):
            return adapter.evaluate_one(s, key=key, coordinates=coords)[0]

    return jax.value_and_grad(scalar_loss)(seq)


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _sample_frozen_coords(adapter: StructureDesignLoss, seq: jax.Array, key: jax.Array) -> jax.Array:
    fkey, skey, _ = adapter.evaluation.keys(key)
    with fast_inference(False):
        return jax.lax.stop_gradient(adapter.sample(adapter.trunk(seq, key=fkey), key=skey))


def _grad_l2_norm(grad: Any) -> tuple[float | None, bool]:
    leaves = [np.asarray(x, dtype=np.float64) for x in jax.tree.leaves(to_jax_arrays(grad))]
    if not leaves:
        return None, False
    finite = all(bool(np.all(np.isfinite(a))) for a in leaves)
    norm_sq = sum(float(np.sum(a * a)) for a in leaves)
    norm = math.sqrt(norm_sq) if math.isfinite(norm_sq) else float("nan")
    return (round(norm, 6) if math.isfinite(norm) else None), (finite and math.isfinite(norm))


def _make_record(base: dict[str, Any], *, warm_runs: Sequence[float] = (), **extra: Any) -> dict[str, Any]:
    runs = [round(float(x), 4) for x in warm_runs]
    cs = extra.pop("compile_s", None)
    return {
        **base, "tokens": 0, "compile_s": None if cs is None else round(float(cs), 4), "warm_wall_runs_s": runs,
        "warm_wall_med_s": round(statistics.median(runs), 4) if runs else None,
        "warm_wall_min_s": min(runs) if runs else None,
        "peak_mem_mb": None, "grad_norm": None, "finite": None, "status": "ok", "error": None,
        **extra, "timestamp": datetime.now(UTC).isoformat(),
    }


def _run_design_case(bundle: _adapters.ModelBundle, base: dict[str, Any], *, runs: int, tokens: int) -> dict[str, Any]:
    probe = _adapters.AdapterConfig(
        precision=base["precision"], kernel=base["kernel"], remat=True, recycling_steps=0, matmul_precision=None
    )
    t_loss = _adapters.trunk_output_loss(bundle.task, n_distogram_bins=bundle.distogram_bins)
    caps = _adapters.build_design_loss(bundle, t_loss, probe).capabilities.outputs
    case, loss_obj, skip_reason = base["case"], None, None
    if case == "design_trunk":
        loss_obj, skip_reason = (t_loss, None) if caps.distogram else (None, "model does not expose distogram output")
    elif case == "design_confidence":
        if caps.confidence and caps.plddt_token:
            loss_obj = _adapters.confidence_output_loss(
                bundle.task, supports_pae=bool(caps.pae), supports_iptm=bool(caps.pae_logits)
            )
        else:
            skip_reason = "model does not expose confidence/pLDDT head"
    elif case == "design_diffusion":
        loss_obj, skip_reason = (
            (_adapters.diffusion_output_loss(), None)
            if (caps.backbone or caps.coordinates)
            else (None, "model does not expose coordinate gradients")
        )
    else:
        raise ValueError(f"unexpected design case {case!r}")
    if loss_obj is None:
        return _make_record(base, tokens=tokens, status="skipped", error=skip_reason)

    cfg = _adapters.AdapterConfig(
        precision=base["precision"], kernel=base["kernel"], remat=True, recycling_steps=1,
        stop_recycling_gradient=True, coordinate_gradients=(case == "design_diffusion"),
        sampling_steps=2, num_samples=1, batch_size=1, matmul_precision=None,
    )
    adapter = _adapters.build_design_loss(bundle, loss_obj, cfg)
    seq, key = bundle.task.init_sequence, jax.random.key(base["seed"])
    coords = to_jax_arrays(_sample_frozen_coords(adapter, seq, key)) if case == "design_confidence" else None
    if coords is not None:
        _accel.sync_device(coords)

    _accel.reset_peak_memory()
    _accel.sync_device()
    t0 = time.perf_counter()
    val, grad = _design_value_and_grad(adapter, seq, key, coords)
    _accel.sync_device((val, grad))
    compile_s, warm_runs = time.perf_counter() - t0, []
    for i in range(runs):
        _accel.sync_device()
        t1 = time.perf_counter()
        val, grad = _design_value_and_grad(adapter, seq, jax.random.fold_in(key, i + 1), coords)
        _accel.sync_device((val, grad))
        warm_runs.append(time.perf_counter() - t1)

    grad_norm, grad_finite = _grad_l2_norm(grad)
    finite = math.isfinite(float(np.asarray(to_jax_arrays(val)))) and grad_finite
    return _make_record(
        base, tokens=tokens, compile_s=compile_s, warm_runs=warm_runs, peak_mem_mb=_accel.peak_memory_mb(),
        grad_norm=grad_norm, finite=finite, status="ok" if finite else "error",
        error=None if finite else "non-finite loss or gradient",
    )


def run_gradient_benchmarks(
    *, models: str | Sequence[str] = targets.GRADIENT_MODELS, cases: str | Sequence[str] = ALL_GRADIENT_CASES,
    profile: _accel.ProfileOption = "auto", design_targets: str | Sequence[str] | None = None,
    precision: Precision = "bf16", kernel: TriangleKernel = "highpairformer", runs: int | None = None,
    msa_mode: targets.MsaModeOption = "default", seed: int = 42, cache_dir: Path | str | None = None,
    local_only: bool = False, existing_records: list[dict[str, Any]] | None = None, on_record: Any = None,
) -> list[dict[str, Any]]:
    resolved_profile = _accel.resolve_profile(profile)
    prof = targets.PROFILES[resolved_profile]
    res_cases = resolve_gradient_cases(cases)
    d_targets = (
        prof.design_targets
        if design_targets is None
        else targets.resolve_csv(design_targets, targets.ALL_DESIGN_TARGETS, targets.ALL_DESIGN_TARGETS, "design")
    )
    n_runs = prof.default_runs if runs is None else runs
    if n_runs < 1:
        raise ValueError(f"runs must be >= 1, got {n_runs}")

    env_info = _accel.runtime_info(profile=resolved_profile)
    records = list(existing_records) if existing_records is not None else []
    completed = {_record_key(r) for r in records if r.get("kind") == "design"}
    res_models = targets.resolve_csv(models, targets.ALL_GRADIENT_MODELS, targets.GRADIENT_MODELS, "gradient model")

    for model_name in res_models:
        mode = _default_msa_mode(model_name, msa_mode)
        pending = [(t, c) for t in d_targets for c in res_cases if ("design", model_name, t, c, mode) not in completed]
        if not pending:
            print(f"=== Skipping {model_name} gradients: all cases done ===", flush=True)
            continue
        print(
            f"=== Loading {model_name} for gradients (profile={resolved_profile}, precision={precision}, "
            f"kernel={kernel}, hpf={env_info['hpf_backend']}, device={env_info['device']}) ===", flush=True,
        )
        with _load_gradient_model(model_name, precision=precision) as model:
            bcache: dict[str, tuple[_adapters.ModelBundle, int]] = {}
            for tname, case in pending:
                base = {
                    "runner": "mufold", "kind": "design", "model": model_name, "target": tname, "case": case,
                    "config": case, "msa_mode": mode, "profile": resolved_profile, "precision": precision,
                    "kernel": kernel, "seed": seed, **env_info,
                }
                try:
                    if tname not in bcache:
                        djob = targets.build_design_job(
                            tname, msa_mode=mode, cache_dir=cache_dir, local_only=local_only
                        )
                        bundle = _prepare_design_bundle(model_name, model, djob, tname, seed=seed)
                        toks = sum(len(c.sequence) for c in djob.components if isinstance(c, Protein))
                        bcache[tname] = (bundle, int(getattr(bundle.job_features, "n_token", toks)))
                    rec = _run_design_case(bcache[tname][0], base, runs=n_runs, tokens=bcache[tname][1])
                except Exception as exc:
                    rec = _make_record(base, status="error", error=f"{type(exc).__name__}: {exc}")
                records.append(rec)
                completed.add(_record_key(rec))
                if on_record is not None:
                    on_record(records)
                if str(rec["status"]).upper() != "OK":
                    print(
                        f"  {rec['model']:14s} {rec['case']:18s} {rec['target']:12s}: "
                        f"{rec['status'].upper()} ({rec.get('error', '')})", flush=True,
                    )
                else:
                    mem = f"{rec['peak_mem_mb']:.1f}MiB" if rec.get("peak_mem_mb") is not None else "-"
                    print(
                        f"  {rec['model']:14s} {rec['case']:18s} {rec['target']:12s} ({rec['tokens']:3d}t): "
                        f"compile={rec['compile_s']:.3f}s warm_med={rec['warm_wall_med_s']:.3f}s "
                        f"min={rec['warm_wall_min_s']:.3f}s mem={mem} gnorm={rec['grad_norm']}", flush=True,
                    )
                _accel.clear_device_cache()
    return records


def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(description="Run warm binder-design gradient performance benchmarks.")
    p.add_argument("--models", type=str, default=",".join(targets.GRADIENT_MODELS))
    p.add_argument("--cases", type=str, default="all")
    p.add_argument("--profile", choices=("auto", "apple", "gpu"), default="auto")
    p.add_argument("--design-targets", type=str, default=None)
    p.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    p.add_argument("--kernel", choices=("auto", "xla", "highpairformer"), default="highpairformer")
    p.add_argument("--runs", type=int, default=None)
    p.add_argument("--msa-mode", choices=("default", "msa", "seq"), default="default")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--local-only", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report-out", type=Path, default=None)
    p.add_argument("--baseline", type=str, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    resolved_profile = _accel.resolve_profile(args.profile)
    env_info = _accel.runtime_info(profile=resolved_profile)
    existing: list[dict[str, Any]] = []
    if args.resume and args.out.is_file():
        existing = [{**r, "kind": "design"} for r in read_table(args.out, table=PERF_GRADIENTS_TABLE).to_dicts()]
    elif not args.resume and args.out.is_file():
        args.out.unlink()

    def _persist(recs: list[dict[str, Any]]) -> None:
        rows = [targets.perf_record_to_row({**r, "kind": "design"}, envelope=env_info)[1] for r in recs]
        upsert_parquet(args.out, rows, PERF_GRADIENTS_TABLE)

    kw = {k: v for k, v in vars(args).items() if k not in {"out", "resume", "report_out", "baseline"}}
    records = run_gradient_benchmarks(**kw, existing_records=existing, on_record=_persist)
    _persist(records)
    print(f"Wrote {args.out} ({len(records)} records)", flush=True)
    if args.report_out is not None:
        write_report(args.out, args.baseline, args.report_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
