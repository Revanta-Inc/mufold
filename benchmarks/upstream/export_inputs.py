"""Export frozen accuracy benchmark targets into native upstream PyTorch input layouts."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mufold.msa import has_pairing_keys, pairing_key, read_a3m
from mufold_bench._common import parse_csv, resolve_csv
from mufold_bench.accuracy.manifest import (
    DEFAULT_MANIFEST_PATH,
    EntitySpec,
    Manifest,
    SuiteName,
    TargetSpec,
    default_cache_dir,
    ensure_target_files,
    load_manifest,
)

_BENCH_ROOT = str(Path(__file__).resolve().parents[1])
if _BENCH_ROOT not in sys.path:
    sys.path.insert(0, _BENCH_ROOT)

from upstream._common import DEFAULT_SEEDS, UPSTREAM_SPECS, model_slug, parse_seeds  # noqa: E402

ALL_MODELS: tuple[str, ...] = tuple(UPSTREAM_SPECS)
_BOLTZ_MAX_PAIRED, _BOLTZ_MAX_TOTAL = 8192, 16384
_SPECIES_KEY_BASE, _ESMFOLD2_SPECIES_BASE = 1_000_000_000, 10**12
_COLABFOLD_PAIR_SUFFIX_RE = re.compile(r"_\d+/$")


def target_unsupported_reason(model: str, target: TargetSpec) -> str | None:
    if model == "bioemu2" and (target.has_ligands or target.has_nucleic_acid):
        return "bioemu2 supports protein-only complexes"
    return None


def tinyprot_msa_cache_stem(sequence: str) -> str:
    return hashlib.sha256((sequence + "\n").encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path.resolve()


def _target_meta(t: TargetSpec, **extra: Any) -> dict[str, Any]:
    return {
        "target_id": t.target_id,
        "pdb_id": t.pdb_id,
        "category": t.category,
        "tier": t.tier,
        "smoke": t.smoke,
        "num_tokens": t.num_tokens,
        **extra,
    }


@dataclass(frozen=True, slots=True)
class _ExportCtx:
    manifest: Manifest
    targets: tuple[TargetSpec, ...]
    cache_dir: Path
    seeds: tuple[int, ...]
    local_only: bool

    def msas(self, target: TargetSpec) -> dict[str, Path]:
        if not any(e.msa_unpaired or e.msa_paired for e in target.entities):
            return {}
        return ensure_target_files(
            self.manifest, target, cache_dir=self.cache_dir, include_msa=True, local_only=self.local_only
        )


def _write_manifest(
    model_dir: Path,
    model: str,
    seeds: tuple[int, ...],
    targets: list[dict[str, Any]],
    skipped: list[dict[str, Any]] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "model": model,
        **extra,
        "seeds": list(seeds),
        "targets": targets,
        "skipped_targets": skipped or [],
    }
    _write_json(model_dir / "targets.json", payload)
    return payload


def _read_a3m(path: Path | None) -> tuple[list[str], list[str]]:
    return read_a3m(path) if path is not None else ([], [])


def _clean_msa_seq(seq: str, seen: set[str] | None = None) -> str | None:
    cleaned = seq.strip()
    if not cleaned or set(cleaned) <= {"-"}:
        return None
    if seen is not None:
        if (dedup := cleaned.replace("-", "").upper()) in seen:
            return None
        seen.add(dedup)
    return cleaned


def _entity_payload(e: EntitySpec, target_id: str, *, prefer_ccd: bool = False) -> tuple[str, str]:
    if e.kind in ("protein", "dna", "rna"):
        assert e.sequence is not None
        return e.kind, e.sequence
    if e.kind == "ligand":
        if prefer_ccd:
            if e.ccd:
                return "ccd", e.ccd
            if e.smiles:
                return "smiles", e.smiles
            raise ValueError(f"{target_id}: ligand missing CCD code and SMILES")
        if e.use_smiles:
            if not e.smiles:
                raise ValueError(f"{target_id}: ligand marked use_smiles=True missing SMILES")
            return "smiles", e.smiles
        if not e.ccd:
            raise ValueError(f"{target_id}: ligand missing CCD code")
        return "ccd", e.ccd
    raise ValueError(f"unsupported entity kind {e.kind!r}")


def _protein_msas(e: EntitySpec, files: dict[str, Path]) -> tuple[Path | None, Path | None]:
    return (files.get(e.msa_unpaired) if e.msa_unpaired else None, files.get(e.msa_paired) if e.msa_paired else None)


def _paired_int_keys(headers: Sequence[str], species_map: dict[str, int], *, base: int) -> list[int | None]:
    if not has_pairing_keys(["query", *headers]):
        return list(range(1, len(headers) + 1))
    out: list[int | None] = []
    for hdr in headers:
        tok = pairing_key(hdr)
        if tok is None:
            out.append(None)
        elif tok.isdigit() and int(tok) < base:
            out.append(int(tok))
        else:
            out.append(species_map.setdefault(tok, base + len(species_map)))
    return out


def write_boltz_msa_csv(
    out_csv: Path, *, query_seq: str, unpaired_path: Path | None, paired_path: Path | None, species_map: dict[str, int]
) -> int:
    p_seqs, p_hdrs = _read_a3m(paired_path)
    u_seqs, _ = _read_a3m(unpaired_path)
    rows: list[tuple[int, str]] = []
    seen: set[str] = set()

    def _add(key: int, seq: str) -> None:
        if (cleaned := _clean_msa_seq(seq, seen)) is not None:
            rows.append((key, cleaned))

    _add(0, p_seqs[0] if p_seqs else (u_seqs[0] if u_seqs else query_seq))
    if len(p_seqs) > 1:
        keys = _paired_int_keys(p_hdrs[1:_BOLTZ_MAX_PAIRED], species_map, base=_SPECIES_KEY_BASE)
        for pk, seq in zip(keys, p_seqs[1:_BOLTZ_MAX_PAIRED], strict=True):
            _add(-1 if pk is None else pk, seq)
    for seq in u_seqs[1:]:
        if len(rows) >= _BOLTZ_MAX_TOTAL:
            break
        _add(-1, seq)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "sequence"])
        w.writerows(rows)
    return len(rows)


def _format_boltz_yaml(target: TargetSpec, msa_csvs: dict[str, Path]) -> str:
    lines = ["version: 1", "sequences:"]
    for e in target.entities:
        id_val = e.chain_ids[0] if len(e.chain_ids) == 1 else "[" + ", ".join(e.chain_ids) + "]"
        kind, val = _entity_payload(e, target.target_id)
        if kind == "protein":
            p = msa_csvs.get(e.chain_ids[0])
            msa = json.dumps(str(p.resolve())) if p is not None else "empty"
            lines.extend(
                [
                    "  - protein:",
                    f"      id: {id_val}",
                    f"      sequence: {json.dumps(val)}",
                    f"      msa: {msa}",
                ]
            )
        elif kind in ("dna", "rna"):
            lines.extend([f"  - {kind}:", f"      id: {id_val}", f"      sequence: {json.dumps(val)}"])
        else:
            lines.extend(["  - ligand:", f"      id: {id_val}", f"      {kind}: {json.dumps(val)}"])
    return "\n".join(lines) + "\n"


def _export_boltz2(ctx: _ExportCtx, model_dir: Path) -> dict[str, Any]:
    exported: list[dict[str, Any]] = []
    for t in ctx.targets:
        files, smap, csvs, rows = ctx.msas(t), {}, {}, {}
        for e in t.entities:
            if e.kind == "protein" and any(msas := _protein_msas(e, files)):
                assert e.sequence is not None
                cid = e.chain_ids[0]
                csv_p = (model_dir / "msas" / t.target_id / f"{cid}.csv").resolve()
                rows[cid] = write_boltz_msa_csv(
                    csv_p,
                    query_seq=e.sequence,
                    unpaired_path=msas[0],
                    paired_path=msas[1],
                    species_map=smap,
                )
                csvs[cid] = csv_p
        yml = (model_dir / "yaml" / f"{t.target_id}.yaml").resolve()
        yml.parent.mkdir(parents=True, exist_ok=True)
        yml.write_text(_format_boltz_yaml(t, csvs), encoding="utf-8")
        exported.append(
            _target_meta(t, yaml_path=str(yml), msa_csvs={k: str(v) for k, v in csvs.items()}, msa_rows=rows)
        )
    return _write_manifest(model_dir, "boltz2", ctx.seeds, exported)


def _af3_entry(e: EntitySpec, files: dict[str, Path], tid: str) -> dict[str, Any]:
    kind, val = _entity_payload(e, tid)
    n = len(e.chain_ids)
    if kind == "protein":
        up, pp = _protein_msas(e, files)
        blk: dict[str, Any] = {"sequence": val, "count": n}
        if up is not None:
            blk["unpairedMsaPath"] = str(up.resolve())
        if pp is not None:
            blk["pairedMsaPath"] = str(pp.resolve())
        return {"proteinChain": blk}
    if kind in ("dna", "rna"):
        return {f"{kind}Sequence": {"sequence": val, "count": n}}
    if kind == "ccd" and e.n_heavy_atoms == 1:
        return {"ion": {"ion": val, "count": n}}
    return {"ligand": {"ligand": f"CCD_{val}" if kind == "ccd" else val, "count": n}}


def _export_af3(model: str, ctx: _ExportCtx, model_dir: Path) -> dict[str, Any]:
    all_jobs, exported = [], []
    for t in ctx.targets:
        seqs = [_af3_entry(e, ctx.msas(t), t.target_id) for e in t.entities]
        all_jobs.append({"name": t.target_id, "modelSeeds": list(ctx.seeds), "sequences": seqs})
        seed_jsons = {
            str(s): str(
                _write_json(
                    model_dir / "jobs" / t.target_id / f"seed_{s}.json",
                    [{"name": t.target_id, "modelSeeds": [s], "sequences": seqs}],
                )
            )
            for s in ctx.seeds
        }
        exported.append(_target_meta(t, seed_jsons=seed_jsons))
    all_p = _write_json(model_dir / "all_targets.json", all_jobs)
    return _write_manifest(model_dir, model, ctx.seeds, exported, all_targets_json=str(all_p))


def write_esmfold2_keyed_a3m(
    out_a3m: Path, *, query_seq: str, unpaired_path: Path | None, paired_path: Path | None, species_map: dict[str, int]
) -> int:
    p_seqs, p_hdrs = _read_a3m(paired_path)
    u_seqs, u_hdrs = _read_a3m(unpaired_path)
    q_hdr = u_hdrs[0] if u_hdrs else (p_hdrs[0] if p_hdrs else "query")
    q_seq = u_seqs[0] if u_seqs else (p_seqs[0] if p_seqs else query_seq)
    lines, count = [f">{q_hdr}", q_seq], 1
    if len(p_seqs) > 1:
        pkeys = _paired_int_keys(p_hdrs[1:], species_map, base=_ESMFOLD2_SPECIES_BASE)
        for hdr, seq, pk in zip(p_hdrs[1:], p_seqs[1:], pkeys, strict=True):
            if (cleaned := _clean_msa_seq(seq)) is not None:
                lines.extend([f">{hdr} key={pk}" if pk is not None and "key=" not in hdr else f">{hdr}", cleaned])
                count += 1
    for hdr, seq in zip(u_hdrs[1:], u_seqs[1:], strict=True):
        if (cleaned := _clean_msa_seq(seq)) is not None:
            lines.extend([f">{hdr}", cleaned])
            count += 1
    out_a3m.parent.mkdir(parents=True, exist_ok=True)
    out_a3m.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return count


def _norm_entities(
    target: TargetSpec, files: dict[str, Path], *, include_msa: bool, merged: dict[str, Path] | None = None
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for e in target.entities:
        entry: dict[str, Any] = {"kind": e.kind, "chain_ids": list(e.chain_ids)}
        for attr in ("sequence", "ccd", "smiles", "n_heavy_atoms"):
            if (val := getattr(e, attr)) is not None:
                entry[attr] = val
        if e.use_smiles:
            entry["use_smiles"] = True
        if include_msa and e.kind == "protein":
            up, pp = _protein_msas(e, files)
            if up is not None:
                entry["msa_unpaired"] = str(up.resolve())
            if pp is not None:
                entry["msa_paired"] = str(pp.resolve())
            if merged and e.chain_ids[0] in merged:
                entry["msa_merged"] = str(merged[e.chain_ids[0]].resolve())
        out.append(entry)
    return out


def _export_esmfold2(model: str, ctx: _ExportCtx, model_dir: Path) -> dict[str, Any]:
    use_msa = model == "esmfold2"
    exported: list[dict[str, Any]] = []
    for t in ctx.targets:
        files = ctx.msas(t) if use_msa else {}
        smap, merged = {}, {}
        if use_msa:
            for e in t.entities:
                if e.kind == "protein" and any(msas := _protein_msas(e, files)):
                    assert e.sequence is not None
                    out_a3m = (model_dir / "msas" / t.target_id / f"{e.chain_ids[0]}.a3m").resolve()
                    write_esmfold2_keyed_a3m(
                        out_a3m,
                        query_seq=e.sequence,
                        unpaired_path=msas[0],
                        paired_path=msas[1],
                        species_map=smap,
                    )
                    merged[e.chain_ids[0]] = out_a3m
        exported.append(_target_meta(t, entities=_norm_entities(t, files, include_msa=use_msa, merged=merged)))
    ckpt = "biohub/ESMFold2.1" if use_msa else "biohub/ESMFold2.1-Fast"
    return _write_manifest(model_dir, model, ctx.seeds, exported, use_msa=use_msa, checkpoint=ckpt)


def _tinyprot_header(hdr: str) -> str:
    tok = hdr.split()[0] if hdr.strip() else "hit"
    if tok.startswith("UniRef100_"):
        return _COLABFOLD_PAIR_SUFFIX_RE.sub("", tok)
    return tok


def write_promera_a3m_gz(
    out_gz: Path, *, query_seq: str, unpaired_paths: Sequence[Path], paired_paths: Sequence[Path]
) -> int:
    """Merge paired and unpaired A3Ms into a single tinyprot cache entry with UniRef100 headers."""
    lines: list[str] = []
    seen: set[str] = set()

    def _add(hdr: str, seq: str) -> None:
        if (cleaned := _clean_msa_seq(seq, seen)) is not None:
            lines.extend([f">{hdr}", cleaned])

    _add("query", query_seq)
    for p in paired_paths:
        seqs, hdrs = _read_a3m(p)
        for hdr, seq in zip(hdrs[1:], seqs[1:], strict=True):
            _add(_tinyprot_header(hdr), seq)
    for p in unpaired_paths:
        seqs, hdrs = _read_a3m(p)
        for hdr, seq in zip(hdrs[1:], seqs[1:], strict=True):
            _add(hdr, seq)

    out_gz.parent.mkdir(parents=True, exist_ok=True)
    out_gz.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode("utf-8"), mtime=0))
    return len(seen)


def _export_promera(ctx: _ExportCtx, model_dir: Path) -> dict[str, Any]:
    cache_dir = (model_dir / "tinyprot_cache").resolve()
    msa_dir = cache_dir / "msa"
    msa_dir.mkdir(parents=True, exist_ok=True)
    exported: list[dict[str, Any]] = []
    # tinyprot caches MSAs by sequence hash, so merge all paired/unpaired files per unique sequence.
    seq_msas: dict[str, tuple[list[Path], list[Path]]] = {}
    for t in ctx.targets:
        files, schema = ctx.msas(t), {}
        for idx, e in enumerate(t.entities, start=1):
            kind, val = _entity_payload(e, t.target_id, prefer_ccd=True)
            if kind == "protein":
                up, pp = _protein_msas(e, files)
                if up is not None or pp is not None:
                    ups, pps = seq_msas.setdefault(val, ([], []))
                    if up is not None and (rup := up.resolve()) not in ups:
                        ups.append(rup)
                    if pp is not None and (rpp := pp.resolve()) not in pps:
                        pps.append(rpp)
                blk: dict[str, Any] = {
                    "type": "protein",
                    "sequence": val,
                    "entity_id": idx,
                    "use_msa": up is not None or pp is not None,
                }
            elif kind in ("dna", "rna"):
                blk = {"type": kind, "sequence": val, "entity_id": idx}
            else:
                blk = {"type": "ligand", ("sequence" if kind == "ccd" else "smiles"): val, "entity_id": idx}
            for cid in e.chain_ids:
                schema[cid] = dict(blk)
        spath = _write_json(model_dir / "schemas" / f"{t.target_id}.json", schema)
        exported.append(_target_meta(t, schema_path=str(spath), entities=_norm_entities(t, files, include_msa=True)))
    for seq, (ups, pps) in seq_msas.items():
        gz = msa_dir / f"{tinyprot_msa_cache_stem(seq)}.a3m.gz"
        write_promera_a3m_gz(gz, query_seq=seq, unpaired_paths=ups, paired_paths=pps)
    return _write_manifest(model_dir, "promera", ctx.seeds, exported, tinyprot_cache_dir=str(cache_dir))


def _export_simplefold2(ctx: _ExportCtx, model_dir: Path) -> dict[str, Any]:
    exported: list[dict[str, Any]] = []
    for t in ctx.targets:
        files = ctx.msas(t)
        chains: list[dict[str, Any]] = []
        for e in t.entities:
            kind, val = _entity_payload(e, t.target_id)
            chain: dict[str, Any] = {"molecule_type": e.kind, "chain_ids": list(e.chain_ids)}
            if kind == "protein":
                chain["sequence"] = val
                if (up := _protein_msas(e, files)[0]) is not None:
                    chain["main_msa_file_paths"] = [str(up.resolve())]
            elif kind in ("dna", "rna"):
                chain["sequence"] = val
            else:
                chain["smiles" if kind == "smiles" else "ccd_codes"] = val if kind == "smiles" else [val]
            chains.append(chain)
        qpath = _write_json(
            model_dir / "queries" / f"{t.target_id}.json",
            {"queries": {t.target_id: {"chains": chains}}},
        )
        exported.append(_target_meta(t, query_path=str(qpath), entities=_norm_entities(t, files, include_msa=True)))
    return _write_manifest(model_dir, "simplefold2", ctx.seeds, exported, checkpoint="simplefold2_3b")


def _export_bioemu2(ctx: _ExportCtx, model_dir: Path) -> dict[str, Any]:
    exported, skipped = [], []
    for t in ctx.targets:
        if reason := target_unsupported_reason("bioemu2", t):
            skipped.append(
                {
                    "target_id": t.target_id,
                    "pdb_id": t.pdb_id,
                    "category": t.category,
                    "tier": t.tier,
                    "reason": reason,
                }
            )
        else:
            exported.append(_target_meta(t, entities=_norm_entities(t, ctx.msas(t), include_msa=True)))
    return _write_manifest(model_dir, "bioemu2", ctx.seeds, exported, skipped, checkpoint="bioemu2-preview")


def export_models(
    manifest: Manifest,
    *,
    cache_dir: Path,
    out_dir: Path,
    models: Sequence[str] = ALL_MODELS,
    suite: SuiteName = "full",
    targets: Sequence[str] | None = None,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    local_only: bool = False,
) -> dict[str, Any]:
    if not (tokens := parse_csv(models, lower=True)):
        raise ValueError("no models selected for export")
    unique = resolve_csv(tokens, ALL_MODELS, ALL_MODELS, "model")

    selected = manifest.select(suite=suite, targets=targets)
    out_root, resolved_cache = out_dir.expanduser().resolve(), cache_dir.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    ctx = _ExportCtx(manifest, selected, resolved_cache, seeds, local_only)
    summary: dict[str, Any] = {
        "schema_version": 1,
        "cache_dir": str(resolved_cache),
        "suite": suite,
        "num_manifest_targets": len(selected),
        "seeds": list(seeds),
        "models": {},
    }
    exporters: dict[str, Callable[[_ExportCtx, Path], dict[str, Any]]] = {
        "boltz2": _export_boltz2,
        "promera": _export_promera,
        "simplefold2": _export_simplefold2,
        "bioemu2": _export_bioemu2,
        **{m: (lambda c, d, m=m: _export_af3(m, c, d)) for m in ("opendde2", "protenix2", "mol1")},
        **{m: (lambda c, d, m=m: _export_esmfold2(m, c, d)) for m in ("esmfold2", "esmfold2:fast")},
    }
    for model in unique:
        mdir = out_root / model_slug(model)
        mdir.mkdir(parents=True, exist_ok=True)
        res = exporters[model](ctx, mdir)
        summary["models"][model] = {
            "dir": str(mdir),
            "targets_json": str(mdir / "targets.json"),
            "exported": len(res["targets"]),
            "skipped": len(res["skipped_targets"]),
        }
    _write_json(out_root / "export_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export frozen accuracy targets into native upstream model inputs.")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--models", type=str, default="all")
    p.add_argument("--suite", choices=("smoke", "full"), default="full")
    p.add_argument("--targets", type=str, default=None)
    p.add_argument("--seeds", type=str, default=",".join(map(str, DEFAULT_SEEDS)))
    p.add_argument("--local-only", action="store_true")
    args = p.parse_args(argv)
    summary = export_models(
        load_manifest(args.manifest),
        cache_dir=default_cache_dir(args.cache_dir),
        out_dir=args.out_dir,
        models=parse_csv(args.models),
        suite=args.suite,
        targets=parse_csv(args.targets) or None,
        seeds=parse_seeds(args.seeds),
        local_only=args.local_only,
    )
    for model, info in summary["models"].items():
        print(f"{model:14s} | exported={info['exported']:2d} | skipped={info['skipped']:2d} -> {info['dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
