"""TESK2 WT BioEmu2 equilibrium ensemble benchmark: scoring, gates, runners, and CLI."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import biotite.structure as struc
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx
import numpy as np

from mufold.cif import write_bcif
from mufold.job import Assembly, Protein
from mufold_bench._r2 import DEFAULT_BUCKET, DEFAULT_PREFIX, DEFAULT_PUBLIC_URL
from mufold_bench._report import emit_markdown, md_gate_table, md_table, read_filtered_table
from mufold_bench.accuracy._parsing import _AA3_TO_1, apply_rt, count_clashes, kabsch_align, rmsd
from mufold_bench.accuracy.manifest import SCHEMA_VERSION, ensure_bundle_files
from mufold_bench.accuracy.report import CATASTROPHIC_CLASH_THRESHOLD, GateResult

DEFAULT_ENSEMBLE_MANIFEST_PATH = Path(__file__).resolve().parent / "ensemble_manifest.json"
DEFAULT_SEED, DEFAULT_NUM_SAMPLES, DEFAULT_SAMPLING_STEPS, DEFAULT_BATCH_SIZE = 20261210, 200, 200, 16
CORE_RMSD_MAX_A = 2.5
UNPAIRED_CLOSED_MAX_DIFF_PP, UNPAIRED_MEAN_PLUG_MAX_DIFF_A = 10.0, 1.0
PAIRED_CLOSED_MAX_DIFF_PP, PAIRED_CROSSINGS_MAX_PCT, PAIRED_MEDIAN_ABS_DELTA_MAX_A = 5.0, 5.0, 0.25

TESK2_WT_SEQUENCE = (
    "AFSRLTRLDDFTCEKIGSGFFSEVFKVRHRASGQVMALKMNTLSSNRANMLKEVQLMNRLSHPNILRFMGVCVHQ"
    "GQLHALTEYINSGNLEQLLDSNLHLPWTVRVKLAYDIAVGLSYLHFKGIFHRDLTSKNCLIKRDENGYSAVVADF"
    "GLAEKIPDVSMGSEKLAVVGSPFWMAPEVLRDEPYNEKADVFSYGIILCEIIARIQADPDYLPRTENFGLDYDAF"
    "QHMVGDCPPDFLQLTFNCCNMDPKLRPSFVEIGKTLEEILSRLQEEEQERDRKLQPTARGLLEKAPGVKRLSSLD"
    "DKIPHKSPCPRRTIWLSRSQSDIFSRKPPRTVSVLDPYYRPRDGAARTPKVNPFSARQDLMGGKIKFFDLPS"
)
_FRAME_ONLY = frozenset(("sample_idx", "plug_rmsd", "core_rmsd", "clash_count", "finite", "closed"))


@dataclass(frozen=True, slots=True)
class EnsembleConstruct:
    target_id: str
    sequence: str
    first_resid: int
    kinase_domain: tuple[int, int]
    activation_loop: tuple[int, int]
    plug: tuple[int, int]
    closed_cutoff_a: float = 4.0

    @property
    def last_resid(self) -> int:
        return self.first_resid + len(self.sequence) - 1

    @property
    def core_indices(self) -> np.ndarray:
        (k0, k1), (a0, a1) = self.kinase_domain, self.activation_loop
        return np.array([r - self.first_resid for r in range(k0, k1 + 1) if not (a0 <= r <= a1)], dtype=np.int64)

    @property
    def plug_indices(self) -> np.ndarray:
        return np.arange(self.plug[0] - self.first_resid, self.plug[1] - self.first_resid + 1, dtype=np.int64)


TESK2_WT = EnsembleConstruct("tesk2_wt", TESK2_WT_SEQUENCE, 49, (58, 313), (188, 218), (399, 417), 4.0)


@dataclass(frozen=True, slots=True)
class EnsembleManifest:
    schema_version: int
    bundle_url: str
    r2_bucket: str
    r2_prefix: str
    truth_path: str
    msa_unpaired: str
    msa_depth_unpaired: int

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EnsembleManifest:
        return cls(
            int(raw.get("schema_version", SCHEMA_VERSION)),
            str(raw.get("bundle_url", DEFAULT_PUBLIC_URL)),
            str(raw.get("r2_bucket", DEFAULT_BUCKET)),
            str(raw.get("r2_prefix", DEFAULT_PREFIX)),
            str(raw["truth_path"]),
            str(raw.get("msa_unpaired", "")),
            int(raw.get("msa_depth_unpaired", 0)),
        )


def load_ensemble_manifest(path: Path | str | None = None) -> EnsembleManifest:
    p = DEFAULT_ENSEMBLE_MANIFEST_PATH if path is None else Path(path)
    return EnsembleManifest.from_dict(json.loads(p.read_text("utf-8")))


def _fetch_files(
    m: EnsembleManifest, cache_dir: Path | None, *, include_msa: bool, local_only: bool
) -> dict[str, Path]:
    rels = [m.truth_path] + ([m.msa_unpaired] if include_msa and m.msa_unpaired else [])
    return ensure_bundle_files(
        rels,
        bundle_url=m.bundle_url,
        r2_bucket=m.r2_bucket,
        r2_prefix=m.r2_prefix,
        cache_dir=cache_dir,
        local_only=local_only,
    )


def read_structure_models(path: Path) -> list[struc.AtomArray]:
    suf = path.suffix.lower()
    if suf == ".bcif":
        raw = pdbx.get_structure(pdbx.BinaryCIFFile.read(path), model=None)
    elif suf == ".cif":
        raw = pdbx.get_structure(pdbx.CIFFile.read(path), model=None)
    elif suf == ".pdb":
        raw = pdb.get_structure(pdb.PDBFile.read(path), model=None)
    else:
        raise ValueError(f"unsupported structure format: {path}")
    if isinstance(raw, struc.AtomArrayStack):
        return [raw[i] for i in range(raw.stack_depth())]
    assert isinstance(raw, struc.AtomArray)
    return [raw]


def extract_construct_ca(source: Path | struc.AtomArray, construct: EnsembleConstruct = TESK2_WT) -> np.ndarray:
    """Extract construct-ordered ``(372, 3)`` float64 CA coordinates from a file or ``AtomArray``."""
    atoms = read_structure_models(source)[0] if isinstance(source, Path) else source
    ca = atoms[
        (atoms.element != "H")
        & (atoms.element != "D")
        & (~np.isin(atoms.res_name, ("HOH", "DOD")))
        & (atoms.atom_name == "CA")
    ]
    if len(ca) == 0:
        raise ValueError("structure contains no CA atoms")
    cids = ca.chain_id.astype(str)
    ca = ca[cids == ("A" if "A" in set(cids.tolist()) else str(cids[0]))]
    by_rid: dict[int, tuple[str, np.ndarray]] = {}
    for rid, rn, xyz in zip(
        np.asarray(ca.res_id, np.int64).tolist(),
        ca.res_name.astype(str).tolist(),
        np.asarray(ca.coord, np.float64),
        strict=True,
    ):
        by_rid.setdefault(int(rid), (rn.upper(), xyz))
    uniprot = range(construct.first_resid, construct.last_resid + 1)
    rids = list(uniprot) if all(r in by_rid for r in uniprot) else sorted(by_rid)
    if len(rids) != len(construct.sequence):
        raise ValueError(f"expected {len(construct.sequence)} construct CA residues, got {len(rids)}")
    if "".join(_AA3_TO_1.get(by_rid[r][0], "X") for r in rids) != construct.sequence:
        raise ValueError("construct CA sequence does not match TESK2 WT")
    return np.stack([by_rid[r][1] for r in rids], axis=0)


def score_ca_sample(
    ref_ca: np.ndarray, sample_ca: np.ndarray, construct: EnsembleConstruct = TESK2_WT
) -> tuple[float, float, bool]:
    """Kabsch-align on core CA atoms; return ``(plug_rmsd, core_rmsd, finite)`` in Angstroms."""
    ref, mob = np.asarray(ref_ca, dtype=np.float64), np.asarray(sample_ca, dtype=np.float64)
    if ref.shape != (len(construct.sequence), 3) or mob.shape != (len(construct.sequence), 3):
        raise ValueError(f"expected shape ({len(construct.sequence)}, 3), got ref={ref.shape}, sample={mob.shape}")
    if not (np.isfinite(ref).all() and np.isfinite(mob).all()):
        return float("nan"), float("nan"), False
    core, plug = construct.core_indices, construct.plug_indices
    aligned = apply_rt(mob, *kabsch_align(mob[core], ref[core]))
    return rmsd(aligned[plug], ref[plug]), rmsd(aligned[core], ref[core]), True


def bootstrap_closed_ci95(
    plug_rmsd_all: Sequence[float | None] | np.ndarray,
    *,
    cutoff: float = TESK2_WT.closed_cutoff_a,
    n_boot: int = 10_000,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap 95% CI (percentage points) for ``plug_rmsd < cutoff``."""
    arr = np.array([float("nan") if v is None else float(v) for v in plug_rmsd_all], dtype=np.float64)
    if len(arr) == 0:
        return (0.0, 0.0)
    closed = (np.isfinite(arr) & (arr < cutoff)).astype(np.float64)
    idx = np.random.default_rng(seed).integers(0, len(arr), size=(n_boot, len(arr)))
    lo, hi = np.percentile(closed[idx].mean(axis=1) * 100.0, [2.5, 97.5])
    return (round(float(lo), 2), round(float(hi), 2))


def summarize_ensemble(
    plug_rmsd_all: Sequence[float],
    core_rmsd_all: Sequence[float],
    clashes_all: Sequence[int],
    finite_all: Sequence[bool],
    *,
    cutoff: float = TESK2_WT.closed_cutoff_a,
) -> dict[str, Any]:
    pa, ca = np.asarray(plug_rmsd_all, dtype=np.float64), np.asarray(core_rmsd_all, dtype=np.float64)
    fmask = np.asarray(finite_all, dtype=bool) & np.isfinite(pa) & np.isfinite(ca)
    vp, vc = pa[fmask], ca[fmask]
    return {
        "closed_pct": round(float(np.mean(fmask & (pa < cutoff)) * 100.0), 2) if len(pa) else 0.0,
        "closed_ci95": list(bootstrap_closed_ci95(pa, cutoff=cutoff)),
        "mean_plug_rmsd": round(float(np.mean(vp)), 4) if len(vp) else None,
        "median_plug_rmsd": round(float(np.median(vp)), 4) if len(vp) else None,
        "core_rmsd_mean": round(float(np.mean(vc)), 4) if len(vc) else None,
        "max_clashes": max((int(c) for c in clashes_all), default=0),
        "all_finite": bool(len(pa) > 0 and fmask.all()),
        "plug_rmsd_all": [round(float(v), 4) if np.isfinite(v) else None for v in pa],
        "core_rmsd_all": [round(float(v), 4) if np.isfinite(v) else None for v in ca],
        "clashes_all": [int(c) for c in clashes_all],
    }


def _is_paired(base: Mapping[str, Any], cand: Mapping[str, Any], paired: bool | None) -> bool:
    if paired is not None:
        return paired
    if cand.get("paired") is True or base.get("paired") is True:
        return True
    bp, cp = base.get("plug_rmsd_all") or [], cand.get("plug_rmsd_all") or []
    return (
        base.get("engine") == "mufold"
        and cand.get("engine") == "mufold"
        and base.get("seed") is not None
        and base.get("seed") == cand.get("seed")
        and base.get("batch_size") == cand.get("batch_size")
        and len(bp) == len(cp) > 0
    )


def evaluate_ensemble_gates(
    base: Mapping[str, Any],
    cand: Mapping[str, Any],
    *,
    paired: bool | None = None,
    cutoff: float = TESK2_WT.closed_cutoff_a,
) -> tuple[bool, tuple[GateResult, ...], dict[str, float | int | None]]:
    """Evaluate TESK2 WT ensemble checks in paired or unpaired mode."""
    use_paired = _is_paired(base, cand, paired)
    mode = "Paired" if use_paired else "Unpaired"
    gates: list[GateResult] = []
    all_fin, max_cl = bool(cand.get("all_finite", False)), int(cand.get("max_clashes", 0))
    cm = cand.get("core_rmsd_mean")
    bc, cc = float(base["closed_pct"]), float(cand["closed_pct"])
    cdiff = cc - bc
    bm, pm = base.get("mean_plug_rmsd"), cand.get("mean_plug_rmsd")
    mdiff = None if bm is None or pm is None else round(float(pm) - float(bm), 4)
    extras: dict[str, float | int | None] = {
        "closed_diff_pp": round(cdiff, 2),
        "mean_plug_diff_a": mdiff,
        "paired_crossings": None,
        "paired_crossings_pct": None,
        "median_abs_delta_plug_a": None,
    }

    gates.append(
        GateResult(
            mode,
            "Finite & clashes",
            all_fin and max_cl < CATASTROPHIC_CLASH_THRESHOLD,
            f"all_finite={all_fin}, max_clashes={max_cl} (threshold < {CATASTROPHIC_CLASH_THRESHOLD})",
        )
    )
    gates.append(
        GateResult(
            mode,
            "Core fold guard",
            cm is not None and np.isfinite(float(cm)) and float(cm) <= CORE_RMSD_MAX_A,
            f"core_rmsd_mean={float(cm):.3f} A (threshold <= {CORE_RMSD_MAX_A:.1f} A)" if cm is not None else "None",
        )
    )
    if use_paired:
        gates.append(
            GateResult(
                mode,
                "Closed fraction shift",
                abs(cdiff) <= PAIRED_CLOSED_MAX_DIFF_PP,
                f"cand={cc:.2f}%, base={bc:.2f}%, d={cdiff:+.2f} pp (threshold <= {PAIRED_CLOSED_MAX_DIFF_PP:.1f} pp)",
            )
        )
        ba = np.array([float("nan") if v is None else float(v) for v in (base.get("plug_rmsd_all") or [])])
        ca = np.array([float("nan") if v is None else float(v) for v in (cand.get("plug_rmsd_all") or [])])
        if len(ba) == 0 or len(ba) != len(ca):
            gates.append(GateResult(mode, "Paired cut crossings", False, f"len mismatch {len(ba)} vs {len(ca)}"))
            gates.append(GateResult(mode, "Median paired |d plug RMSD|", False, "unavailable"))
        else:
            bok, cok = np.isfinite(ba), np.isfinite(ca)
            cross = int(np.sum(((bok & (ba < cutoff)) != (cok & (ca < cutoff))) | (~bok) | (~cok)))
            cpct, valid = 100.0 * cross / len(ba), bok & cok
            med = float(np.median(np.abs(ca[valid] - ba[valid]))) if valid.any() else float("inf")
            extras.update(
                paired_crossings=cross,
                paired_crossings_pct=round(cpct, 2),
                median_abs_delta_plug_a=round(med, 4) if np.isfinite(med) else None,
            )
            gates.append(
                GateResult(
                    mode,
                    "Paired cut crossings",
                    cpct <= PAIRED_CROSSINGS_MAX_PCT,
                    f"{cross}/{len(ba)} ({cpct:.2f}%) crossed {cutoff:.1f} A (max {PAIRED_CROSSINGS_MAX_PCT:.1f}%)",
                )
            )
            gates.append(
                GateResult(
                    mode,
                    "Median paired |d plug RMSD|",
                    np.isfinite(med) and med <= PAIRED_MEDIAN_ABS_DELTA_MAX_A,
                    f"median |d|={med:.3f} A (threshold <= {PAIRED_MEDIAN_ABS_DELTA_MAX_A:.2f} A)",
                )
            )
    else:
        gates.append(
            GateResult(
                mode,
                "Closed fraction parity",
                abs(cdiff) <= UNPAIRED_CLOSED_MAX_DIFF_PP,
                f"cand={cc:.2f}%, base={bc:.2f}%, d={cdiff:+.2f} pp "
                f"(threshold <= {UNPAIRED_CLOSED_MAX_DIFF_PP:.1f} pp)",
            )
        )
        det = (
            f"cand={float(pm):.3f} A, base={float(bm):.3f} A, d={float(mdiff):+.3f} A "
            f"(threshold <= {UNPAIRED_MEAN_PLUG_MAX_DIFF_A:.1f} A)"
            if bm is not None and pm is not None and mdiff is not None
            else "mean_plug_rmsd unavailable"
        )
        gates.append(
            GateResult(
                mode,
                "Mean plug RMSD parity",
                mdiff is not None and abs(float(mdiff)) <= UNPAIRED_MEAN_PLUG_MAX_DIFF_A,
                det,
            )
        )
    return use_paired, tuple(gates), extras


def render_ensemble_report(
    base: Mapping[str, Any],
    cand: Mapping[str, Any],
    *,
    baseline_label: str = "baseline",
    candidate_label: str = "candidate",
    paired: bool | None = None,
) -> tuple[str, bool]:
    use_paired, gates, extras = evaluate_ensemble_gates(base, cand, paired=paired)
    passed = all(g.passed for g in gates)

    def _row(title: str, rec: Mapping[str, Any]) -> list[str]:
        ci = rec.get("closed_ci95")
        ci_s = f"[{ci[0]:.1f}%, {ci[1]:.1f}%]" if isinstance(ci, Sequence) and len(ci) == 2 else "-"
        wall = "-" if rec.get("wall_s") is None else f"{float(rec['wall_s']):.1f}"
        rkeys = ("mean_plug_rmsd", "median_plug_rmsd", "core_rmsd_mean")
        rmsd_c = ["-" if (v := rec.get(k)) is None else f"{float(v):.3f} A" for k in rkeys]
        return [title, f"{float(rec['closed_pct']):.2f}%", ci_s, *rmsd_c, str(rec.get("max_clashes", "-")), wall]

    lines = [
        "# TESK2 WT Equilibrium Ensemble Report",
        "",
        *(
            f"- **{role}**: `{lbl}` (`{r.get('engine', '?')}`, prec=`{r.get('precision', '?')}`, "
            f"sampler_prec=`{r.get('sampler_precision', '?')}`, n=`{r.get('num_samples', '?')}`)"
            for role, lbl, r in (("Baseline", baseline_label, base), ("Candidate", candidate_label, cand))
        ),
        f"- **Comparison mode**: `{'paired' if use_paired else 'unpaired'}`",
        f"- **Status**: **{'PASS' if passed else 'FAIL'}**",
        "",
        "## Ensemble Summary",
        "",
        *md_table(
            (
                "Run",
                "Closed (<4.0 A):",
                "95% CI",
                "Mean Plug RMSD:",
                "Median Plug RMSD:",
                "Core RMSD:",
                "Max Clashes:",
                "Wall (s):",
            ),
            [_row(f"Baseline (`{baseline_label}`)", base), _row(f"Candidate (`{candidate_label}`)", cand)],
        ),
        "",
        "## Checks",
        "",
        *md_gate_table("Mode", gates),
    ]
    if use_paired and extras["paired_crossings"] is not None:
        med = "-" if extras["median_abs_delta_plug_a"] is None else f"{float(extras['median_abs_delta_plug_a']):.3f}"
        lines.extend(
            [
                "",
                f"Paired diagnostics: crossings={extras['paired_crossings']} "
                f"({extras['paired_crossings_pct']:.2f}%), median |d plug RMSD|={med} A.",
            ]
        )
    return "\n".join(lines) + "\n", passed


def _build_record(
    manifest: EnsembleManifest,
    construct: EnsembleConstruct,
    meta: Mapping[str, Any],
    scored: Sequence[tuple[float, float, int, bool]],
) -> dict[str, Any]:
    plug, core, clashes, fin = (list(xs) for xs in zip(*scored, strict=True)) if scored else ([], [], [], [])
    return {
        "schema_version": manifest.schema_version,
        "timestamp": datetime.now(UTC).isoformat(),
        "target": construct.target_id,
        "mode": "equilibrium",
        "sampler": "edm",
        **meta,
        **summarize_ensemble(plug, core, clashes, fin, cutoff=construct.closed_cutoff_a),
    }


def run_ensemble(
    manifest: EnsembleManifest,
    *,
    cache_dir: Path | None = None,
    precision: str = "bf16",
    sampler_precision: str | None = None,
    kernel: str = "auto",
    num_samples: int = DEFAULT_NUM_SAMPLES,
    sampling_steps: int = DEFAULT_SAMPLING_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    weights: str | None = None,
    save_dir: Path | None = None,
    local_only: bool = False,
    construct: EnsembleConstruct = TESK2_WT,
) -> dict[str, Any]:
    """Run BioEmu2 equilibrium trunk once + chunked deterministic diffusion sampling."""
    import jax
    from highpairformer import jax as hpf_jax

    from mufold.models.bioemu2.predict import _inputs, _model_bundle, _sample_executable, embed, load_model
    from mufold.models.bioemu2.sampler import SamplerConfig
    from mufold.nn.stages import partition_params
    from mufold_bench._store import collect_runtime_info

    if num_samples < 1 or batch_size < 1:
        raise ValueError("num_samples and batch_size must be positive")
    files = _fetch_files(manifest, cache_dir, include_msa=True, local_only=local_only)
    ref_ca = extract_construct_ca(files[manifest.truth_path], construct)
    msa_text = files[manifest.msa_unpaired].read_text("utf-8")
    job = Assembly(components=(Protein(construct.sequence, ids=("A",), unpaired_msa=msa_text),))

    prec: Any = precision
    samp_prec: Any = sampler_precision or precision
    kern: Any = kernel
    env_info = collect_runtime_info()
    pending = load_model(weights=weights, precision=prec, sampler_precision=samp_prec)
    t0 = time.perf_counter()
    embedded = embed(pending, job, kernel=kern, precision=prec, mode="equilibrium")
    trunk_s = time.perf_counter() - t0
    _, _, _, rng, options, _, _, _ = _inputs(
        pending.shape,
        embedded.padded_prepared,
        key=seed,
        mode="equilibrium",
        sampling_steps=sampling_steps,
        sampler=SamplerConfig(algorithm="edm", step_scale=1.0, sample_batch_size=batch_size),
        precision=prec,
        sampler_precision=samp_prec,
        kernel=kern,
    )
    params, _ = partition_params(_model_bundle(pending.result(), options))
    template_atoms, atom_mask = embedded.prepared.atom_array, embedded.padded_prepared.atom_mask
    ca_idx = np.flatnonzero(template_atoms.atom_name == "CA")
    if "".join(_AA3_TO_1.get(str(r).upper(), "X") for r in template_atoms.res_name[ca_idx]) != construct.sequence:
        raise RuntimeError(f"template CA sequence mismatch (len={len(ca_idx)})")

    scored: list[tuple[float, float, int, bool]] = []
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
    t_s0 = time.perf_counter()
    for c_idx, start in enumerate(range(0, num_samples, batch_size)):
        ckey = jax.random.fold_in(rng, c_idx)
        exe = _sample_executable(
            pending.shape,
            embedded.features,
            embedded.trunk,
            ckey,
            options | {"num_samples": min(batch_size, num_samples - start)},
        )
        for xyz in np.asarray(hpf_jax.to_numpy(exe(params, embedded.features, embedded.trunk, ckey)))[:, atom_mask]:
            fin = bool(np.isfinite(xyz).all())
            pr, cr, ca_fin = score_ca_sample(ref_ca, xyz[ca_idx], construct)
            atoms = template_atoms.copy()
            atoms.coord = xyz.astype(np.float32)
            scored.append((pr, cr, count_clashes(atoms) if fin else 0, fin and ca_fin))
            if save_dir is not None:
                i = len(scored) - 1
                write_bcif(atoms, save_dir / f"sample_{i:04d}.bcif", name=f"{construct.target_id}_{i}")
        print(f"[chunk {c_idx + 1}] {len(scored)}/{num_samples} ({time.perf_counter() - t_s0:.1f}s)", flush=True)
    sample_s = time.perf_counter() - t_s0
    meta = {
        "engine": "mufold",
        "model": "bioemu2",
        "precision": str(prec),
        "sampler_precision": str(samp_prec),
        "kernel": str(kern),
        "seed": seed,
        "batch_size": batch_size,
        "num_samples": num_samples,
        "sampling_steps": sampling_steps,
        "msa_depth": sum(ln.startswith(">") for ln in msa_text.splitlines()),
        "wall_s": round(trunk_s + sample_s, 3),
        "trunk_s": round(trunk_s, 3),
        "sample_s": round(sample_s, 3),
        **env_info,
    }
    return _build_record(manifest, construct, meta, scored)


def score_upstream_ensemble(
    preds_path: Path,
    manifest: EnsembleManifest,
    *,
    cache_dir: Path | None = None,
    local_only: bool = False,
    model: str = "bioemu2",
    precision: str = "bf16",
    sampler_precision: str | None = None,
    seed: int | None = None,
    sampling_steps: int = DEFAULT_SAMPLING_STEPS,
    construct: EnsembleConstruct = TESK2_WT,
) -> dict[str, Any]:
    """Score upstream PyTorch BioEmu2 frames (dir of .cif/.bcif/.pdb, multi-model file, or CA .npz)."""
    ref_ca = extract_construct_ca(
        _fetch_files(manifest, cache_dir, include_msa=False, local_only=local_only)[manifest.truth_path], construct
    )
    scored: list[tuple[float, float, int, bool]] = []
    if preds_path.is_file() and preds_path.suffix.lower() == ".npz":
        data = np.load(preds_path)
        key = next((k for k in ("ca_coords", "coords", "ca") if k in data), data.files[0])
        ca_stack = np.asarray(data[key], dtype=np.float64)
        if ca_stack.ndim != 3 or ca_stack.shape[1:] != (len(construct.sequence), 3):
            raise ValueError(f"expected .npz CA shape (N, {len(construct.sequence)}, 3), got {ca_stack.shape}")
        ii, jj = np.triu_indices(len(construct.sequence), k=2)
        for ca in ca_stack:
            pr, cr, fin = score_ca_sample(ref_ca, ca, construct)
            scored.append((pr, cr, int(np.sum(np.linalg.norm(ca[ii] - ca[jj], axis=-1) < 1.1)) if fin else 0, fin))
    else:
        frame_files = (
            sorted(p for p in preds_path.iterdir() if p.is_file() and p.suffix.lower() in (".bcif", ".cif", ".pdb"))
            if preds_path.is_dir()
            else [preds_path]
        )
        if not frame_files:
            raise FileNotFoundError(f"no .bcif/.cif/.pdb files found in {preds_path}")
        for fpath in frame_files:
            for atoms in read_structure_models(fpath):
                fin = bool(np.isfinite(atoms.coord).all())
                pr, cr, ca_fin = score_ca_sample(ref_ca, extract_construct_ca(atoms, construct), construct)
                scored.append((pr, cr, count_clashes(atoms) if fin else 0, fin and ca_fin))
    meta = {
        "engine": "upstream",
        "model": model,
        "precision": precision,
        "sampler_precision": sampler_precision or precision,
        "kernel": "upstream",
        "seed": seed,
        "num_samples": len(scored),
        "sampling_steps": sampling_steps,
        "msa_depth": manifest.msa_depth_unpaired,
        "wall_s": None,
        "trunk_s": None,
        "sample_s": None,
    }
    return _build_record(manifest, construct, meta, scored)


def ensemble_record_to_rows(rec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Flatten one ensemble summary record into frame-level rows for ``ENSEMBLE_TABLE``."""
    from mufold_bench._store import meta_defaults

    cutoff = float(rec.get("closed_cutoff_a", 4.0))
    plugs = list(rec.get("plug_rmsd_all") or rec.get("plug_rmsd") or [])
    cores = list(rec.get("core_rmsd_all") or rec.get("core_rmsd") or [])
    clashes = list(rec.get("clashes_all") or rec.get("clash_count") or [])
    finites_raw = rec.get("finite_all") or rec.get("finite")
    finites = list(finites_raw) if isinstance(finites_raw, list) else None
    base = {
        **rec,
        **meta_defaults(rec),
        "engine": rec.get("engine") or "mufold",
        "model": rec.get("model") or "bioemu2",
        "target": rec.get("target") or "tesk2_wt",
        "mode": rec.get("mode") or "equilibrium",
        "sampler": rec.get("sampler") or "edm",
        "precision": rec.get("precision") or "",
        "sampler_precision": rec.get("sampler_precision") or rec.get("precision") or "",
        "kernel": rec.get("kernel") or "",
        "num_samples": rec.get("num_samples") or len(plugs),
        "closed_cutoff_a": cutoff,
    }
    rows: list[dict[str, Any]] = []
    for idx, pv in enumerate(plugs):
        pf = None if pv is None or np.isnan(float(pv)) else float(pv)
        cv = cores[idx] if idx < len(cores) else None
        cf = None if cv is None or np.isnan(float(cv)) else float(cv)
        fin = bool(finites[idx]) if finites is not None and idx < len(finites) else (pf is not None and cf is not None)
        rows.append(
            {
                **base,
                "sample_idx": idx,
                "plug_rmsd": pf,
                "core_rmsd": cf,
                "clash_count": clashes[idx] if idx < len(clashes) else None,
                "finite": fin,
                "closed": bool(fin and pf is not None and pf < cutoff),
            }
        )
    return rows


def df_to_ensemble_records(df: Any) -> list[dict[str, Any]]:
    """Reconstruct run-level ensemble summary dicts from a frame-level ``ENSEMBLE_TABLE`` DataFrame."""
    from mufold_bench._store import ENSEMBLE_TABLE, normalize_df

    norm = normalize_df(df, ENSEMBLE_TABLE)
    if norm.is_empty():
        return []
    gcols = ["engine", "device", "hpf_backend", "model", "target", "precision", "sampler_precision", "kernel", "seed"]
    records: list[dict[str, Any]] = []
    for _, grp in norm.group_by(gcols, maintain_order=True):
        rows = grp.sort("sample_idx").to_dicts()
        cutoff = float(rows[0]["closed_cutoff_a"] or 4.0)
        plugs = [float("nan") if r["plug_rmsd"] is None else float(r["plug_rmsd"]) for r in rows]
        cores = [float("nan") if r["core_rmsd"] is None else float(r["core_rmsd"]) for r in rows]
        rec = {k: v for k, v in rows[0].items() if k not in _FRAME_ONLY} | {"closed_cutoff_a": cutoff}
        rec.update(
            summarize_ensemble(
                plugs,
                cores,
                [int(r["clash_count"] or 0) for r in rows],
                [bool(r["finite"]) for r in rows],
                cutoff=cutoff,
            )
        )
        records.append(rec)
    return records


def _load_ensemble_record(
    source: str, *, precision: str | None = None, sampler_precision: str | None = None
) -> dict[str, Any]:
    from mufold_bench._store import ENSEMBLE_TABLE

    df = read_filtered_table(
        source, table=ENSEMBLE_TABLE, filters={"precision": precision, "sampler_precision": sampler_precision}
    )
    if len(recs := df_to_ensemble_records(df)) != 1:
        arms = [(r.get("precision"), r.get("sampler_precision"), r.get("kernel")) for r in recs]
        raise ValueError(f"expected 1 ensemble arm in {source!r}, found {len(recs)}: {arms}")
    return recs[0]


def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(description="TESK2 WT BioEmu2 equilibrium ensemble accuracy benchmark.")
    sub = p.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--manifest", type=Path, default=DEFAULT_ENSEMBLE_MANIFEST_PATH)
    common.add_argument("--cache-dir", type=Path, default=None)

    p_run = sub.add_parser("run", parents=[common], help="Run mufold BioEmu2 equilibrium ensemble -> Parquet.")
    p_run.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    p_run.add_argument("--sampler-precision", choices=("fp32", "bf16"), default=None)
    p_run.add_argument("--kernel", choices=("auto", "highpairformer", "xla"), default="auto")
    p_run.add_argument("--num-samples", type=int, default=DEFAULT_NUM_SAMPLES)
    p_run.add_argument("--sampling-steps", type=int, default=DEFAULT_SAMPLING_STEPS)
    p_run.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p_run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_run.add_argument("--weights", type=str, default=None)
    p_run.add_argument("--save-dir", type=Path, default=None)
    p_run.add_argument("--local-only", action="store_true")
    p_run.add_argument("--out", type=Path, required=True)

    p_up = sub.add_parser("score-upstream", parents=[common], help="Score upstream frames or CA .npz -> Parquet.")
    p_up.add_argument("--preds", type=Path, required=True)
    p_up.add_argument("--model", type=str, default="bioemu2")
    p_up.add_argument("--precision", type=str, default="bf16")
    p_up.add_argument("--sampler-precision", type=str, default=None)
    p_up.add_argument("--seed", type=int, default=None)
    p_up.add_argument("--sampling-steps", type=int, default=DEFAULT_SAMPLING_STEPS)
    p_up.add_argument("--local-only", action="store_true")
    p_up.add_argument("--out", type=Path, required=True)

    p_rep = sub.add_parser("report", help="Compare baseline vs candidate ensemble Parquet and enforce gates.")
    for name in ("--baseline", "--candidate"):
        p_rep.add_argument(name, type=str, required=True)
    for name in ("--baseline-precision", "--baseline-sampler-precision", "--precision", "--sampler-precision"):
        p_rep.add_argument(name, type=str, default=None)
    grp = p_rep.add_mutually_exclusive_group()
    grp.add_argument("--paired", action="store_true")
    grp.add_argument("--unpaired", action="store_true")
    p_rep.add_argument("--out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    from mufold_bench._store import ENSEMBLE_TABLE, upsert_parquet

    args = build_parser().parse_args(argv)
    if args.command in ("run", "score-upstream"):
        manifest = load_ensemble_manifest(args.manifest)
        kw = {k: v for k, v in vars(args).items() if k not in ("command", "manifest", "out", "preds")}
        rec = (
            run_ensemble(manifest, **kw)
            if args.command == "run"
            else score_upstream_ensemble(args.preds, manifest, **kw)
        )
        upsert_parquet(args.out, ensemble_record_to_rows(rec), ENSEMBLE_TABLE)
        print(
            f"Wrote {args.out}: closed={rec['closed_pct']:.2f}% {rec['closed_ci95']}, "
            f"mean_plug={rec['mean_plug_rmsd']} A, core={rec['core_rmsd_mean']} A",
            flush=True,
        )
        return 0
    base = _load_ensemble_record(
        args.baseline, precision=args.baseline_precision, sampler_precision=args.baseline_sampler_precision
    )
    cand = _load_ensemble_record(args.candidate, precision=args.precision, sampler_precision=args.sampler_precision)
    paired = True if args.paired else (False if args.unpaired else None)
    md, passed = render_ensemble_report(
        base,
        cand,
        baseline_label=f"{Path(args.baseline).stem} ({base.get('precision')}/{base.get('sampler_precision')})",
        candidate_label=f"{Path(args.candidate).stem} ({cand.get('precision')}/{cand.get('sampler_precision')})",
        paired=paired,
    )
    emit_markdown(md, args.out)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
