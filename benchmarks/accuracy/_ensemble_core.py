"""Core TESK2 WT construct definition, frozen manifest I/O, pure NumPy/SciPy scoring, and checks."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import biotite.structure as struc
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx
import httpx
import numpy as np

from benchmarks.accuracy._parsing import _AA3_TO_1, apply_rt, kabsch_align, rmsd
from benchmarks.accuracy._r2 import (
    DEFAULT_BUCKET,
    DEFAULT_PREFIX,
    DEFAULT_PUBLIC_URL,
    R2Config,
    download_bundle_file,
    sha256_file,
    try_load_r2_config,
)
from benchmarks.accuracy.manifest import BUNDLE_URL_ENV, SCHEMA_VERSION, default_cache_dir
from benchmarks.accuracy.report import CATASTROPHIC_CLASH_THRESHOLD, GateResult

DEFAULT_ENSEMBLE_MANIFEST_PATH = Path(__file__).resolve().parent / "ensemble_manifest.json"
CORE_RMSD_MAX_A = 2.5
UNPAIRED_CLOSED_MAX_DIFF_PP = 10.0
UNPAIRED_MEAN_PLUG_MAX_DIFF_A = 1.0
PAIRED_CLOSED_MAX_DIFF_PP = 5.0
PAIRED_CROSSINGS_MAX_PCT = 5.0
PAIRED_MEDIAN_ABS_DELTA_MAX_A = 0.25

TESK2_WT_SEQUENCE = (
    "AFSRLTRLDDFTCEKIGSGFFSEVFKVRHRASGQVMALKMNTLSSNRANMLKEVQLMNRLSHPNILRFMGVCVHQ"
    "GQLHALTEYINSGNLEQLLDSNLHLPWTVRVKLAYDIAVGLSYLHFKGIFHRDLTSKNCLIKRDENGYSAVVADF"
    "GLAEKIPDVSMGSEKLAVVGSPFWMAPEVLRDEPYNEKADVFSYGIILCEIIARIQADPDYLPRTENFGLDYDAF"
    "QHMVGDCPPDFLQLTFNCCNMDPKLRPSFVEIGKTLEEILSRLQEEEQERDRKLQPTARGLLEKAPGVKRLSSLD"
    "DKIPHKSPCPRRTIWLSRSQSDIFSRKPPRTVSVLDPYYRPRDGAARTPKVNPFSARQDLMGGKIKFFDLPS"
)


@dataclass(frozen=True, slots=True)
class EnsembleConstruct:
    """Pinned TESK2 construct geometry and conformational-state cutoff."""

    target_id: str
    uniprot_id: str
    afdb_api: str
    sequence: str
    first_resid: int
    kinase_domain: tuple[int, int]
    activation_loop: tuple[int, int]
    plug: tuple[int, int]
    plug_motif: str
    closed_cutoff_a: float = 4.0

    @property
    def last_resid(self) -> int:
        return self.first_resid + len(self.sequence) - 1

    @property
    def core_indices(self) -> np.ndarray:
        k0, k1 = self.kinase_domain
        a0, a1 = self.activation_loop
        return np.array([r - self.first_resid for r in range(k0, k1 + 1) if not (a0 <= r <= a1)], dtype=np.int64)

    @property
    def plug_indices(self) -> np.ndarray:
        return np.arange(self.plug[0] - self.first_resid, self.plug[1] - self.first_resid + 1, dtype=np.int64)


TESK2_WT = EnsembleConstruct(
    target_id="tesk2_wt",
    uniprot_id="Q96S53",
    afdb_api="https://alphafold.ebi.ac.uk/api/prediction/Q96S53",
    sequence=TESK2_WT_SEQUENCE,
    first_resid=49,
    kinase_domain=(58, 313),
    activation_loop=(188, 218),
    plug=(399, 417),
    plug_motif="VNPFSARQDLMGGKIKFFD",
    closed_cutoff_a=4.0,
)


def verify_construct(construct: EnsembleConstruct = TESK2_WT) -> None:
    """Offline check of TESK2 WT sequence length, core/plug indices, and plug motif."""
    n, core, plug = len(construct.sequence), construct.core_indices, construct.plug_indices
    checks = (
        (n == 372, f"expected 372 aa, got {n}"),
        (construct.first_resid == 49 and construct.last_resid == 420, "bad UniProt bounds"),
        (len(core) == 225, f"expected 225 core residues, got {len(core)}"),
        (len(plug) == 19 and int(plug[0]) == 350 and int(plug[-1]) == 368, "bad plug slice"),
        (bool(np.all((core >= 0) & (core < n)) and np.all((plug >= 0) & (plug < n))), "index out of bounds"),
        (set(core.tolist()).isdisjoint(plug.tolist()), "core and plug overlap"),
        ("".join(construct.sequence[int(i)] for i in plug) == construct.plug_motif, "plug motif mismatch"),
    )
    for ok, msg in checks:
        if not ok:
            raise AssertionError(msg)


@dataclass(frozen=True, slots=True)
class EnsembleManifest:
    """Frozen AFDB reference + ColabFold MSA manifest for an ensemble benchmark target."""

    schema_version: int
    target_id: str
    uniprot_id: str
    afdb_entry_id: str
    afdb_latest_version: int
    afdb_cif_url: str
    first_resid: int
    last_resid: int
    sequence: str
    bundle_url: str
    r2_bucket: str
    r2_prefix: str
    truth_path: str
    msa_unpaired: str
    msa_depth_unpaired: int
    files_sha256: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "files_sha256": dict(sorted(self.files_sha256.items()))}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EnsembleManifest:
        defaults = {
            "schema_version": SCHEMA_VERSION,
            "bundle_url": DEFAULT_PUBLIC_URL,
            "r2_bucket": DEFAULT_BUCKET,
            "r2_prefix": DEFAULT_PREFIX,
        }
        data = {**defaults, **raw}
        int_keys = {"schema_version", "afdb_latest_version", "first_resid", "last_resid", "msa_depth_unpaired"}
        kwargs: dict[str, Any] = {
            k: int(data[k]) if k in int_keys else str(data[k]) for k in cls.__slots__ if k != "files_sha256"
        }
        raw_sha = raw.get("files_sha256")
        kwargs["files_sha256"] = {str(k): str(v) for k, v in raw_sha.items()} if isinstance(raw_sha, Mapping) else {}
        return cls(**kwargs)


def load_ensemble_manifest(path: Path | str | None = None) -> EnsembleManifest:
    p = DEFAULT_ENSEMBLE_MANIFEST_PATH if path is None else Path(path)
    return EnsembleManifest.from_dict(json.loads(p.read_text(encoding="utf-8")))


def save_ensemble_manifest(manifest: EnsembleManifest, path: Path | str | None = None) -> Path:
    p = DEFAULT_ENSEMBLE_MANIFEST_PATH if path is None else Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")
    return p


def ensure_ensemble_files(
    manifest: EnsembleManifest,
    cache_dir: Path | None = None,
    *,
    include_msa: bool = True,
    local_only: bool = False,
    base_url: str | None = None,
    r2_cfg: R2Config | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Path]:
    """Ensure frozen ensemble truth .bcif and MSA .a3m exist in ``cache_dir`` with verified SHA-256."""
    root = default_cache_dir() if cache_dir is None else Path(cache_dir).expanduser()
    url = base_url if base_url is not None else os.environ.get(BUNDLE_URL_ENV, manifest.bundle_url)
    r2 = r2_cfg if r2_cfg is not None else try_load_r2_config(bucket=manifest.r2_bucket, prefix=manifest.r2_prefix)
    rels = [manifest.truth_path] + ([manifest.msa_unpaired] if include_msa and manifest.msa_unpaired else [])
    out: dict[str, Path] = {}
    for rel in rels:
        local, expected = root / rel, manifest.files_sha256.get(rel)
        if local.is_file():
            if expected is None or sha256_file(local) == expected:
                out[rel] = local
                continue
            if local_only:
                raise ValueError(f"SHA-256 mismatch for cached {local}: expected {expected}")
        elif local_only:
            raise FileNotFoundError(f"missing frozen ensemble file {local} (local_only=True)")
        download_bundle_file(rel, local, base_url=url, r2_cfg=r2, expected_sha256=expected, client=client)
        out[rel] = local
    return out


def read_structure_models(path: Path) -> list[struc.AtomArray]:
    """Read one or more models from a ``.bcif``, ``.cif``, or ``.pdb`` file."""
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
    ref_ca: np.ndarray,
    sample_ca: np.ndarray,
    construct: EnsembleConstruct = TESK2_WT,
) -> tuple[float, float, bool]:
    """Kabsch-align on core CA atoms; return ``(plug_rmsd, core_rmsd, finite)`` in Angstroms."""
    ref, mob = np.asarray(ref_ca, dtype=np.float64), np.asarray(sample_ca, dtype=np.float64)
    if ref.shape != (len(construct.sequence), 3) or mob.shape != (len(construct.sequence), 3):
        raise ValueError(f"expected shape ({len(construct.sequence)}, 3), got ref={ref.shape}, sample={mob.shape}")
    if not (np.isfinite(ref).all() and np.isfinite(mob).all()):
        return float("nan"), float("nan"), False
    core, plug = construct.core_indices, construct.plug_indices
    R, t = kabsch_align(mob[core], ref[core])
    aligned = apply_rt(mob, R, t)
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
    """Compute aggregate ensemble metrics and JSON-safe per-sample arrays."""
    plug_arr = np.asarray(plug_rmsd_all, dtype=np.float64)
    core_arr = np.asarray(core_rmsd_all, dtype=np.float64)
    fmask = np.asarray(finite_all, dtype=bool) & np.isfinite(plug_arr) & np.isfinite(core_arr)
    vp, vc = plug_arr[fmask], core_arr[fmask]
    return {
        "closed_pct": round(float(np.mean(fmask & (plug_arr < cutoff)) * 100.0), 2) if len(plug_arr) else 0.0,
        "closed_ci95": list(bootstrap_closed_ci95(plug_arr, cutoff=cutoff)),
        "mean_plug_rmsd": round(float(np.mean(vp)), 4) if len(vp) else None,
        "median_plug_rmsd": round(float(np.median(vp)), 4) if len(vp) else None,
        "core_rmsd_mean": round(float(np.mean(vc)), 4) if len(vc) else None,
        "max_clashes": max((int(c) for c in clashes_all), default=0),
        "all_finite": bool(len(plug_arr) > 0 and fmask.all()),
        "plug_rmsd_all": [round(float(v), 4) if np.isfinite(v) else None for v in plug_arr],
        "core_rmsd_all": [round(float(v), 4) if np.isfinite(v) else None for v in core_arr],
        "clashes_all": [int(c) for c in clashes_all],
    }


def _is_paired_comparison(base: Mapping[str, Any], cand: Mapping[str, Any], paired: bool | None) -> bool:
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
    use_paired = _is_paired_comparison(base, cand, paired)
    mode = "Paired" if use_paired else "Unpaired"
    gates: list[GateResult] = []

    def add(name: str, ok: bool, detail: str) -> None:
        gates.append(GateResult(mode, name, ok, detail))

    all_fin = bool(cand.get("all_finite", False))
    max_clashes = int(cand.get("max_clashes", 0))
    add(
        "Finite & clashes",
        all_fin and max_clashes < CATASTROPHIC_CLASH_THRESHOLD,
        f"all_finite={all_fin}, max_clashes={max_clashes} (threshold < {CATASTROPHIC_CLASH_THRESHOLD})",
    )
    cm = cand.get("core_rmsd_mean")
    core_ok = cm is not None and np.isfinite(float(cm)) and float(cm) <= CORE_RMSD_MAX_A
    core_detail = (
        f"core_rmsd_mean={float(cm):.3f} A (threshold <= {CORE_RMSD_MAX_A:.1f} A)" if cm is not None else "None"
    )
    add("Core fold guard", core_ok, core_detail)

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
    if use_paired:
        add(
            "Closed fraction shift",
            abs(cdiff) <= PAIRED_CLOSED_MAX_DIFF_PP,
            f"cand={cc:.2f}%, base={bc:.2f}%, d={cdiff:+.2f} pp (threshold <= {PAIRED_CLOSED_MAX_DIFF_PP:.1f} pp)",
        )
        ba = np.array([float("nan") if v is None else float(v) for v in (base.get("plug_rmsd_all") or [])])
        ca = np.array([float("nan") if v is None else float(v) for v in (cand.get("plug_rmsd_all") or [])])
        if len(ba) == 0 or len(ba) != len(ca):
            add("Paired cut crossings", False, f"len mismatch {len(ba)} vs {len(ca)}")
            add("Median paired |d plug RMSD|", False, "unavailable")
        else:
            bok, cok = np.isfinite(ba), np.isfinite(ca)
            cross = int(np.sum(((bok & (ba < cutoff)) != (cok & (ca < cutoff))) | (~bok) | (~cok)))
            cpct = 100.0 * cross / len(ba)
            valid = bok & cok
            med = float(np.median(np.abs(ca[valid] - ba[valid]))) if valid.any() else float("inf")
            extras.update(
                paired_crossings=cross,
                paired_crossings_pct=round(cpct, 2),
                median_abs_delta_plug_a=round(med, 4) if np.isfinite(med) else None,
            )
            add(
                "Paired cut crossings",
                cpct <= PAIRED_CROSSINGS_MAX_PCT,
                (
                    f"{cross}/{len(ba)} ({cpct:.2f}%) crossed {cutoff:.1f} A "
                    f"(threshold <= {PAIRED_CROSSINGS_MAX_PCT:.1f}%)"
                ),
            )
            add(
                "Median paired |d plug RMSD|",
                np.isfinite(med) and med <= PAIRED_MEDIAN_ABS_DELTA_MAX_A,
                f"median |d|={med:.3f} A (threshold <= {PAIRED_MEDIAN_ABS_DELTA_MAX_A:.2f} A)",
            )
    else:
        add(
            "Closed fraction parity",
            abs(cdiff) <= UNPAIRED_CLOSED_MAX_DIFF_PP,
            f"cand={cc:.2f}%, base={bc:.2f}%, d={cdiff:+.2f} pp (threshold <= {UNPAIRED_CLOSED_MAX_DIFF_PP:.1f} pp)",
        )
        if bm is not None and pm is not None and mdiff is not None:
            det = (
                f"cand={float(pm):.3f} A, base={float(bm):.3f} A, "
                f"d={float(mdiff):+.3f} A (threshold <= {UNPAIRED_MEAN_PLUG_MAX_DIFF_A:.1f} A)"
            )
        else:
            det = "mean_plug_rmsd unavailable"
        add("Mean plug RMSD parity", mdiff is not None and abs(float(mdiff)) <= UNPAIRED_MEAN_PLUG_MAX_DIFF_A, det)
    return use_paired, tuple(gates), extras


def render_ensemble_report(
    base: Mapping[str, Any],
    cand: Mapping[str, Any],
    *,
    baseline_label: str = "baseline",
    candidate_label: str = "candidate",
    paired: bool | None = None,
) -> tuple[str, bool]:
    """Render Markdown summary and threshold checks matching ``benchmarks/accuracy/report.py``."""
    use_paired, gates, extras = evaluate_ensemble_gates(base, cand, paired=paired)
    passed = all(g.passed for g in gates)

    def _fmt_a(val: Any) -> str:
        return "-" if val is None else f"{float(val):.3f} A"

    def _meta_line(role: str, label: str, rec: Mapping[str, Any]) -> str:
        return (
            f"- **{role}**: `{label}` (`{rec.get('engine', '?')}`, prec=`{rec.get('precision', '?')}`, "
            f"sampler_prec=`{rec.get('sampler_precision', '?')}`, n=`{rec.get('num_samples', '?')}`)"
        )

    def _row(title: str, rec: Mapping[str, Any]) -> str:
        ci = rec.get("closed_ci95")
        ci_s = f"[{ci[0]:.1f}%, {ci[1]:.1f}%]" if isinstance(ci, Sequence) and len(ci) == 2 else "-"
        wall = "-" if rec.get("wall_s") is None else f"{float(rec['wall_s']):.1f}"
        cells = (
            title,
            f"{float(rec['closed_pct']):.2f}%",
            ci_s,
            _fmt_a(rec.get("mean_plug_rmsd")),
            _fmt_a(rec.get("median_plug_rmsd")),
            _fmt_a(rec.get("core_rmsd_mean")),
            str(rec.get("max_clashes", "-")),
            wall,
        )
        return "| " + " | ".join(cells) + " |"

    lines = [
        "# TESK2 WT Equilibrium Ensemble Report",
        "",
        _meta_line("Baseline", baseline_label, base),
        _meta_line("Candidate", candidate_label, cand),
        f"- **Comparison mode**: `{'paired' if use_paired else 'unpaired'}`",
        f"- **Status**: **{'PASS' if passed else 'FAIL'}**",
        "",
        "## Ensemble Summary",
        "",
        "| Run | Closed (<4.0 A) | 95% CI | Mean Plug RMSD | Median Plug RMSD | Core RMSD | Max Clashes | Wall (s) |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
        _row(f"Baseline (`{baseline_label}`)", base),
        _row(f"Candidate (`{candidate_label}`)", cand),
        "",
        "## Checks",
        "",
        "| Mode | Check | Status | Detail |",
        "|---|---|---|---|",
        *(
            f"| {g.tier} | {g.name.replace('|', r'\|')} | {'PASS' if g.passed else '**FAIL**'} | {g.detail} |"
            for g in gates
        ),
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
