"""CLI & runners for the TESK2 WT n=200 BioEmu2 equilibrium ensemble accuracy benchmark."""

from __future__ import annotations

import argparse
import io
import json
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import biotite.structure as struc
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx
import httpx
import numpy as np

from benchmarks.accuracy._ensemble_core import (
    DEFAULT_ENSEMBLE_MANIFEST_PATH,
    TESK2_WT,
    TESK2_WT_SEQUENCE,
    EnsembleConstruct,
    EnsembleManifest,
    bootstrap_closed_ci95,
    ensure_ensemble_files,
    evaluate_ensemble_gates,
    extract_construct_ca,
    load_ensemble_manifest,
    read_structure_models,
    render_ensemble_report,
    save_ensemble_manifest,
    score_ca_sample,
    summarize_ensemble,
    verify_construct,
)
from benchmarks.accuracy._parsing import _AA3_TO_1, count_clashes
from benchmarks.accuracy._r2 import (
    DEFAULT_BUCKET,
    DEFAULT_PREFIX,
    DEFAULT_PUBLIC_URL,
    load_r2_config,
    r2_put_file,
    sha256_file,
)
from benchmarks.accuracy.manifest import SCHEMA_VERSION, default_cache_dir
from benchmarks.accuracy.prepare import _clean_atom_array
from mufold.cif import write_bcif
from mufold.job import Job, Protein
from mufold.msa_server import fetch_alignments, resolve_msa_cache

DEFAULT_SEED = 20261210
DEFAULT_NUM_SAMPLES = 200
DEFAULT_SAMPLING_STEPS = 200
DEFAULT_BATCH_SIZE = 16

__all__ = [
    "DEFAULT_ENSEMBLE_MANIFEST_PATH",
    "TESK2_WT",
    "TESK2_WT_SEQUENCE",
    "EnsembleConstruct",
    "EnsembleManifest",
    "bootstrap_closed_ci95",
    "ensure_ensemble_files",
    "evaluate_ensemble_gates",
    "extract_construct_ca",
    "load_ensemble_manifest",
    "main",
    "prepare_ensemble",
    "render_ensemble_report",
    "run_ensemble",
    "save_ensemble_manifest",
    "score_ca_sample",
    "score_upstream_ensemble",
    "summarize_ensemble",
    "verify_construct",
]


def _make_record(
    manifest: EnsembleManifest,
    construct: EnsembleConstruct,
    meta: Mapping[str, Any],
    plug: Sequence[float],
    core: Sequence[float],
    clashes: Sequence[int],
    finite: Sequence[bool],
) -> dict[str, Any]:
    return {
        "schema_version": manifest.schema_version,
        "timestamp": datetime.now(UTC).isoformat(),
        "target": construct.target_id,
        "mode": "equilibrium",
        "sampler": "edm",
        **meta,
        **summarize_ensemble(plug, core, clashes, finite, cutoff=construct.closed_cutoff_a),
    }


def prepare_ensemble(
    cache_dir: Path,
    *,
    manifest_path: Path = DEFAULT_ENSEMBLE_MANIFEST_PATH,
    bucket: str = DEFAULT_BUCKET,
    prefix: str = DEFAULT_PREFIX,
    upload: bool = False,
    env_file: Path | None = None,
    construct: EnsembleConstruct = TESK2_WT,
) -> EnsembleManifest:
    """Fetch AFDB Q96S53 + ColabFold MSA, freeze checksums into manifest, and optionally upload to R2."""
    verify_construct(construct)
    rel_base = f"ensemble/{construct.target_id}"
    truth_rel = f"{rel_base}/truth/{construct.target_id}_afdb.bcif"
    msa_rel = f"{rel_base}/msas/{construct.target_id}/A_unpaired.a3m"
    with httpx.Client(timeout=120.0, follow_redirects=True, headers={"User-Agent": "mufold-accuracy/0.1"}) as client:
        entry = client.get(construct.afdb_api).raise_for_status().json()[0]
        afdb_url = str(entry.get("cifUrl") or entry.get("pdbUrl") or "")
        if not afdb_url:
            raise RuntimeError(f"AFDB entry {entry.get('entryId')!r} missing cifUrl/pdbUrl")
        text = client.get(afdb_url).raise_for_status().text
        raw = (
            pdb.get_structure(pdb.PDBFile.read(io.StringIO(text)), model=1)
            if afdb_url.lower().endswith(".pdb")
            else pdbx.get_structure(pdbx.CIFFile.read(io.StringIO(text)), model=1, extra_fields=["b_factor"])
        )
        assert isinstance(raw, struc.AtomArray)
        heavy = raw[(raw.element != "H") & (raw.element != "D") & (~np.isin(raw.res_name, ("HOH", "DOD")))]
        cids = heavy.chain_id.astype(str)
        target_chain = "A" if "A" in set(cids.tolist()) else str(cids[0])
        sub = heavy[
            (cids == target_chain) & (heavy.res_id >= construct.first_resid) & (heavy.res_id <= construct.last_resid)
        ]
        cleaned = _clean_atom_array(
            [sub],
            chain_ids=["A"],
            entity_ids=["1"],
            mol_types=["protein"],
            label_seq_ids=[np.asarray(sub.res_id, dtype=np.int64)],
        )
        extract_construct_ca(cleaned, construct)
        truth_file = cache_dir / truth_rel
        truth_file.parent.mkdir(parents=True, exist_ok=True)
        write_bcif(cleaned, truth_file, name=f"{construct.target_id}_afdb")

        aln = fetch_alignments(
            [construct.sequence], pairing=False, client=client, cache=resolve_msa_cache(None, default=True)
        )[construct.sequence]
        if aln.unpaired is None:
            raise RuntimeError(f"ColabFold MSA server returned no unpaired MSA for {construct.target_id}")
        msa_file = cache_dir / msa_rel
        msa_file.parent.mkdir(parents=True, exist_ok=True)
        msa_file.write_text(aln.unpaired, encoding="utf-8")
        msa_depth = sum(1 for line in aln.unpaired.splitlines() if line.startswith(">"))
        files_sha = {truth_rel: sha256_file(truth_file), msa_rel: sha256_file(msa_file)}
        manifest = EnsembleManifest(
            schema_version=SCHEMA_VERSION,
            target_id=construct.target_id,
            uniprot_id=construct.uniprot_id,
            afdb_entry_id=str(entry.get("entryId", f"AF-{construct.uniprot_id}-F1")),
            afdb_latest_version=int(entry.get("latestVersion", 0)),
            afdb_cif_url=afdb_url,
            first_resid=construct.first_resid,
            last_resid=construct.last_resid,
            sequence=construct.sequence,
            bundle_url=DEFAULT_PUBLIC_URL,
            r2_bucket=bucket,
            r2_prefix=prefix,
            truth_path=truth_rel,
            msa_unpaired=msa_rel,
            msa_depth_unpaired=msa_depth,
            files_sha256=files_sha,
        )
        saved = save_ensemble_manifest(manifest, manifest_path)
        print(
            f"Prepared {construct.target_id}: AFDB={manifest.afdb_entry_id} "
            f"(v{manifest.afdb_latest_version}), MSA depth={msa_depth}, manifest={saved}",
            flush=True,
        )
        if upload:
            cfg = load_r2_config(env_file=env_file, bucket=bucket, prefix=prefix)
            r2_put_file(cfg, f"{rel_base}/ensemble_manifest.json", saved, client=client)
            for rel, expected_sha in sorted(files_sha.items()):
                if r2_put_file(cfg, rel, cache_dir / rel, client=client) != expected_sha:
                    raise ValueError(f"checksum mismatch while uploading {rel}")
            print(f"Uploaded {len(files_sha) + 1} files to r2://{cfg.bucket}/{cfg.prefix}/{rel_base}/", flush=True)
    return manifest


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

    from benchmarks.accuracy.run import _runtime_info
    from mufold.models.bioemu2.predict import _inputs, _model_bundle, _sample_executable, embed, load_model
    from mufold.models.bioemu2.sampler import SamplerConfig
    from mufold.nn.stages import partition_params, to_host_numpy

    verify_construct(construct)
    if num_samples < 1 or batch_size < 1:
        raise ValueError("num_samples and batch_size must be positive")
    files = ensure_ensemble_files(manifest, cache_dir=cache_dir, include_msa=True, local_only=local_only)
    ref_ca = extract_construct_ca(files[manifest.truth_path], construct)
    msa_text = files[manifest.msa_unpaired].read_text(encoding="utf-8")
    msa_depth = sum(1 for line in msa_text.splitlines() if line.startswith(">"))
    job = Job(name=construct.target_id, sequences=(Protein(construct.sequence, ids=("A",), unpaired_msa=msa_text),))

    prec: Any = precision
    samp_prec: Any = sampler_precision or precision
    kern: Any = kernel
    env_info = _runtime_info()
    pending = load_model(weights=weights, precision=prec, sampler_precision=samp_prec)
    shape = pending.shape

    t0 = time.perf_counter()
    embedded = embed(pending, job, kernel=kern, precision=prec, mode="equilibrium")
    trunk_s = time.perf_counter() - t0
    _, _, _, rng, options, _, _, _ = _inputs(
        shape,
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

    plug_all, core_all, clash_all, fin_all = [], [], [], []
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
    t_s0 = time.perf_counter()
    for c_idx, start in enumerate(range(0, num_samples, batch_size)):
        ckey = jax.random.fold_in(rng, c_idx)
        c_opts = options | {"num_samples": min(batch_size, num_samples - start)}
        exe = _sample_executable(shape, embedded.features, embedded.trunk, ckey, c_opts)
        for xyz in np.asarray(to_host_numpy(exe(params, embedded.features, embedded.trunk, ckey)))[:, atom_mask]:
            fin = bool(np.isfinite(xyz).all())
            pr, cr, ca_fin = score_ca_sample(ref_ca, xyz[ca_idx], construct)
            atoms = template_atoms.copy()
            atoms.coord = xyz.astype(np.float32)
            plug_all.append(pr)
            core_all.append(cr)
            clash_all.append(count_clashes(atoms) if fin else 0)
            fin_all.append(fin and ca_fin)
            if save_dir is not None:
                i = len(plug_all) - 1
                write_bcif(atoms, save_dir / f"sample_{i:04d}.bcif", name=f"{construct.target_id}_{i}")
        print(f"[chunk {c_idx + 1}] {len(plug_all)}/{num_samples} ({time.perf_counter() - t_s0:.1f}s)", flush=True)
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
        "msa_depth": msa_depth,
        "wall_s": round(trunk_s + sample_s, 3),
        "trunk_s": round(trunk_s, 3),
        "sample_s": round(sample_s, 3),
        **env_info,
    }
    return _make_record(manifest, construct, meta, plug_all, core_all, clash_all, fin_all)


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
    verify_construct(construct)
    files = ensure_ensemble_files(manifest, cache_dir=cache_dir, include_msa=False, local_only=local_only)
    ref_ca = extract_construct_ca(files[manifest.truth_path], construct)
    plug_all, core_all, clash_all, fin_all = [], [], [], []
    if preds_path.is_file() and preds_path.suffix.lower() == ".npz":
        data = np.load(preds_path)
        key = next((k for k in ("ca_coords", "coords", "ca") if k in data), data.files[0])
        ca_stack = np.asarray(data[key], dtype=np.float64)
        if ca_stack.ndim != 3 or ca_stack.shape[1:] != (len(construct.sequence), 3):
            raise ValueError(f"expected .npz CA shape (N, {len(construct.sequence)}, 3), got {ca_stack.shape}")
        ii, jj = np.triu_indices(len(construct.sequence), k=2)
        for ca in ca_stack:
            pr, cr, fin = score_ca_sample(ref_ca, ca, construct)
            plug_all.append(pr)
            core_all.append(cr)
            clash_all.append(int(np.sum(np.linalg.norm(ca[ii] - ca[jj], axis=-1) < 1.1)) if fin else 0)
            fin_all.append(fin)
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
                plug_all.append(pr)
                core_all.append(cr)
                clash_all.append(count_clashes(atoms) if fin else 0)
                fin_all.append(fin and ca_fin)
    meta = {
        "engine": "upstream",
        "model": model,
        "precision": precision,
        "sampler_precision": sampler_precision or precision,
        "kernel": "upstream",
        "seed": seed,
        "num_samples": len(plug_all),
        "sampling_steps": sampling_steps,
        "msa_depth": manifest.msa_depth_unpaired,
        "wall_s": None,
        "trunk_s": None,
        "sample_s": None,
    }
    return _make_record(manifest, construct, meta, plug_all, core_all, clash_all, fin_all)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TESK2 WT n=200 BioEmu2 equilibrium ensemble accuracy benchmark.")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--manifest", type=Path, default=DEFAULT_ENSEMBLE_MANIFEST_PATH)
    common.add_argument("--cache-dir", type=Path, default=None)

    p_prep = sub.add_parser(
        "prepare", parents=[common], help="Fetch AFDB Q96S53 + ColabFold MSA and optionally upload."
    )
    p_prep.add_argument("--upload", action="store_true")
    p_prep.add_argument("--bucket", type=str, default=DEFAULT_BUCKET)
    p_prep.add_argument("--prefix", type=str, default=DEFAULT_PREFIX)
    p_prep.add_argument("--env-file", type=Path, default=None)

    p_run = sub.add_parser("run", parents=[common], help="Run mufold BioEmu2 equilibrium ensemble -> JSON.")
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

    p_up = sub.add_parser("score-upstream", parents=[common], help="Score upstream BioEmu2 frames or CA .npz.")
    p_up.add_argument("--preds", type=Path, required=True)
    p_up.add_argument("--model", type=str, default="bioemu2")
    p_up.add_argument("--precision", type=str, default="bf16")
    p_up.add_argument("--sampler-precision", type=str, default=None)
    p_up.add_argument("--seed", type=int, default=None)
    p_up.add_argument("--sampling-steps", type=int, default=DEFAULT_SAMPLING_STEPS)
    p_up.add_argument("--local-only", action="store_true")
    p_up.add_argument("--out", type=Path, required=True)

    p_rep = sub.add_parser("report", help="Compare baseline vs candidate ensemble JSON and enforce regression gates.")
    p_rep.add_argument("--baseline", type=Path, required=True)
    p_rep.add_argument("--candidate", type=Path, required=True)
    grp = p_rep.add_mutually_exclusive_group()
    grp.add_argument("--paired", action="store_true")
    grp.add_argument("--unpaired", action="store_true")
    p_rep.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.command == "prepare":
        cdir = default_cache_dir() if args.cache_dir is None else args.cache_dir.expanduser()
        prepare_ensemble(
            cdir,
            manifest_path=args.manifest,
            bucket=args.bucket,
            prefix=args.prefix,
            upload=args.upload,
            env_file=args.env_file,
        )
        return 0
    if args.command in ("run", "score-upstream"):
        manifest = load_ensemble_manifest(args.manifest)
        kw = {k: v for k, v in vars(args).items() if k not in ("command", "manifest", "out", "preds")}
        rec = (
            run_ensemble(manifest, **kw)
            if args.command == "run"
            else score_upstream_ensemble(args.preds, manifest, **kw)
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(
            f"Wrote {args.out}: closed={rec['closed_pct']:.2f}% {rec['closed_ci95']}, "
            f"mean_plug={rec['mean_plug_rmsd']} A, core={rec['core_rmsd_mean']} A",
            flush=True,
        )
        return 0
    base, cand = (json.loads(p.read_text(encoding="utf-8")) for p in (args.baseline, args.candidate))
    paired: bool | None = True if args.paired else (False if args.unpaired else None)
    md, passed = render_ensemble_report(
        base, cand, baseline_label=args.baseline.stem, candidate_label=args.candidate.stem, paired=paired
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    print(md, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
