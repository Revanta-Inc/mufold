"""Export frozen accuracy benchmark targets into native upstream PyTorch input layouts.

Generates offline input directories (zero live MSA servers) from ``manifest.json`` + frozen cache:
- ``boltz2``: Boltz-2 v1 YAML + ``key,sequence`` CSV MSAs (paired + unpaired).
- ``opendde2`` / ``protenix2`` / ``mol1``: AF3/Protenix job JSONs referencing frozen ``.a3m`` files.
- ``esmfold2`` / ``esmfold2:fast``: Merged ``key=<N>`` ``.a3m`` MSAs (or none) + ``targets.json``.
- ``promera``: ``tinyprot`` schema JSONs + pre-populated ``TINYPROT_CACHE`` (``<sha256>.a3m.gz``).
- ``bioemu2``: Protein-only filtered ``targets.json`` with resolved frozen ``.a3m`` paths.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.accuracy.manifest import (
    DEFAULT_MANIFEST_PATH,
    EntitySpec,
    Manifest,
    SuiteName,
    TargetSpec,
    default_cache_dir,
    ensure_target_files,
    load_manifest,
)
from mufold.msa import has_pairing_keys, pairing_key, parse_fasta

ALL_MODELS: tuple[str, ...] = (
    "boltz2",
    "opendde2",
    "protenix2",
    "mol1",
    "esmfold2",
    "esmfold2:fast",
    "promera",
    "bioemu2",
)
DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)

_BOLTZ_MAX_PAIRED = 8192
_BOLTZ_MAX_TOTAL = 16384
_SPECIES_KEY_BASE = 1_000_000_000
_ESMFOLD2_SPECIES_BASE = 10**12


def model_slug(model: str) -> str:
    """Filesystem-safe slug for a model identifier (``esmfold2:fast`` -> ``esmfold2_fast``)."""
    return model.strip().lower().replace(":", "_")


def parse_seeds(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated seed list into a non-empty tuple of integers."""
    seeds = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not seeds:
        raise ValueError("at least one seed is required")
    return seeds


def target_unsupported_reason(model: str, target: TargetSpec) -> str | None:
    """Return a skip reason if ``model`` does not support ``target``, else ``None``."""
    if model == "bioemu2" and (target.has_ligands or target.has_nucleic_acid):
        return "bioemu2 supports protein-only complexes"
    return None


def tinyprot_msa_cache_stem(sequence: str) -> str:
    """Return ``tinyprot``'s SHA-256 MSA cache key (``sha256(sequence + '\\n')``)."""
    return hashlib.sha256((sequence + "\n").encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path.resolve()


def _target_meta(target: TargetSpec, **extra: Any) -> dict[str, Any]:
    return {
        "target_id": target.target_id,
        "pdb_id": target.pdb_id,
        "category": target.category,
        "tier": target.tier,
        "smoke": target.smoke,
        "num_tokens": target.num_tokens,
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


def _write_model_manifest(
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
    return parse_fasta(path.read_text(encoding="utf-8")) if path is not None else ([], [])


def _paired_int_keys(headers: Sequence[str], species_map: dict[str, int], *, base: int) -> list[int | None]:
    keyed = has_pairing_keys(["query", *headers])
    out: list[int | None] = []
    for idx, header in enumerate(headers, start=1):
        if not keyed:
            out.append(idx)
            continue
        token = pairing_key(header)
        if token is None:
            out.append(None)
        elif token.isdigit() and int(token) < base:
            out.append(int(token))
        else:
            out.append(species_map.setdefault(token, base + len(species_map)))
    return out


def write_boltz_msa_csv(
    out_csv: Path,
    *,
    query_seq: str,
    unpaired_path: Path | None,
    paired_path: Path | None,
    species_map: dict[str, int],
) -> int:
    """Write a Boltz-2 ``key,sequence`` CSV (``0`` query, positive paired keys, ``-1`` unpaired)."""
    paired_seqs, paired_headers = _read_a3m(paired_path)
    unpaired_seqs, _ = _read_a3m(unpaired_path)

    rows: list[tuple[int, str]] = []
    seen: set[str] = set()

    def _add(key: int, seq: str) -> None:
        cleaned = seq.strip()
        if not cleaned or set(cleaned) <= {"-"}:
            return
        dedup = cleaned.replace("-", "").upper()
        if dedup not in seen:
            seen.add(dedup)
            rows.append((key, cleaned))

    query = paired_seqs[0] if paired_seqs else (unpaired_seqs[0] if unpaired_seqs else query_seq)
    _add(0, query)

    if len(paired_seqs) > 1:
        p_seqs, p_hdrs = paired_seqs[1:_BOLTZ_MAX_PAIRED], paired_headers[1:_BOLTZ_MAX_PAIRED]
        for p_key, seq in zip(_paired_int_keys(p_hdrs, species_map, base=_SPECIES_KEY_BASE), p_seqs, strict=True):
            _add(-1 if p_key is None else p_key, seq)

    for seq in unpaired_seqs[1:]:
        if len(rows) >= _BOLTZ_MAX_TOTAL:
            break
        _add(-1, seq)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["key", "sequence"])
        writer.writerows(rows)
    return len(rows)


def _format_boltz_yaml(target: TargetSpec, msa_csvs: dict[str, Path]) -> str:
    lines = ["version: 1", "sequences:"]
    for entity in target.entities:
        id_val = entity.chain_ids[0] if len(entity.chain_ids) == 1 else "[" + ", ".join(entity.chain_ids) + "]"
        if entity.kind == "protein":
            assert entity.sequence is not None
            msa_path = msa_csvs.get(entity.chain_ids[0])
            msa_val = json.dumps(str(msa_path.resolve())) if msa_path is not None else "empty"
            lines.extend(
                [
                    "  - protein:",
                    f"      id: {id_val}",
                    f"      sequence: {json.dumps(entity.sequence)}",
                    f"      msa: {msa_val}",
                ]
            )
        elif entity.kind in ("dna", "rna"):
            assert entity.sequence is not None
            lines.extend(
                [f"  - {entity.kind}:", f"      id: {id_val}", f"      sequence: {json.dumps(entity.sequence)}"]
            )
        elif entity.kind == "ligand":
            if entity.use_smiles:
                if not entity.smiles:
                    raise ValueError(f"{target.target_id}: ligand marked use_smiles=True missing SMILES")
                spec_line = f"      smiles: {json.dumps(entity.smiles)}"
            else:
                if not entity.ccd:
                    raise ValueError(f"{target.target_id}: ligand missing CCD code")
                spec_line = f"      ccd: {json.dumps(entity.ccd)}"
            lines.extend(["  - ligand:", f"      id: {id_val}", spec_line])
        else:
            raise ValueError(f"unsupported entity kind {entity.kind!r}")
    return "\n".join(lines) + "\n"


def _export_boltz2(ctx: _ExportCtx, model_dir: Path) -> dict[str, Any]:
    exported: list[dict[str, Any]] = []
    for target in ctx.targets:
        files = ctx.msas(target)
        species_map: dict[str, int] = {}
        msa_csvs: dict[str, Path] = {}
        msa_rows: dict[str, int] = {}
        for entity in target.entities:
            if entity.kind != "protein":
                continue
            assert entity.sequence is not None
            up = files.get(entity.msa_unpaired) if entity.msa_unpaired else None
            pp = files.get(entity.msa_paired) if entity.msa_paired else None
            if up is None and pp is None:
                continue
            cid = entity.chain_ids[0]
            csv_path = (model_dir / "msas" / target.target_id / f"{cid}.csv").resolve()
            msa_rows[cid] = write_boltz_msa_csv(
                csv_path, query_seq=entity.sequence, unpaired_path=up, paired_path=pp, species_map=species_map
            )
            msa_csvs[cid] = csv_path

        yaml_path = (model_dir / "yaml" / f"{target.target_id}.yaml").resolve()
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        yaml_path.write_text(_format_boltz_yaml(target, msa_csvs), encoding="utf-8")
        exported.append(
            _target_meta(
                target,
                yaml_path=str(yaml_path),
                msa_csvs={k: str(v) for k, v in msa_csvs.items()},
                msa_rows=msa_rows,
            )
        )
    return _write_model_manifest(model_dir, "boltz2", ctx.seeds, exported)


def _af3_sequence_entry(entity: EntitySpec, files: dict[str, Path], target_id: str) -> dict[str, Any]:
    count = len(entity.chain_ids)
    if entity.kind == "protein":
        assert entity.sequence is not None
        block: dict[str, Any] = {"sequence": entity.sequence, "count": count}
        if entity.msa_unpaired and entity.msa_unpaired in files:
            block["unpairedMsaPath"] = str(files[entity.msa_unpaired].resolve())
        if entity.msa_paired and entity.msa_paired in files:
            block["pairedMsaPath"] = str(files[entity.msa_paired].resolve())
        return {"proteinChain": block}
    if entity.kind == "dna":
        assert entity.sequence is not None
        return {"dnaSequence": {"sequence": entity.sequence, "count": count}}
    if entity.kind == "rna":
        assert entity.sequence is not None
        return {"rnaSequence": {"sequence": entity.sequence, "count": count}}
    if entity.kind == "ligand":
        if entity.use_smiles:
            if not entity.smiles:
                raise ValueError(f"{target_id}: ligand marked use_smiles=True missing SMILES")
            return {"ligand": {"ligand": entity.smiles, "count": count}}
        if not entity.ccd:
            raise ValueError(f"{target_id}: ligand missing CCD code")
        if entity.n_heavy_atoms == 1:
            return {"ion": {"ion": entity.ccd, "count": count}}
        return {"ligand": {"ligand": f"CCD_{entity.ccd}", "count": count}}
    raise ValueError(f"unsupported entity kind {entity.kind!r}")


def _export_af3_json_family(model: str, ctx: _ExportCtx, model_dir: Path) -> dict[str, Any]:
    all_jobs: list[dict[str, Any]] = []
    exported: list[dict[str, Any]] = []
    for target in ctx.targets:
        files = ctx.msas(target)
        sequences = [_af3_sequence_entry(e, files, target.target_id) for e in target.entities]
        all_jobs.append({"name": target.target_id, "modelSeeds": list(ctx.seeds), "sequences": sequences})
        seed_jsons = {
            str(seed): str(
                _write_json(
                    model_dir / "jobs" / target.target_id / f"seed_{seed}.json",
                    [{"name": target.target_id, "modelSeeds": [seed], "sequences": sequences}],
                )
            )
            for seed in ctx.seeds
        }
        exported.append(_target_meta(target, seed_jsons=seed_jsons))
    all_path = _write_json(model_dir / "all_targets.json", all_jobs)
    return _write_model_manifest(model_dir, model, ctx.seeds, exported, all_targets_json=str(all_path))


def write_esmfold2_keyed_a3m(
    out_a3m: Path,
    *,
    query_seq: str,
    unpaired_path: Path | None,
    paired_path: Path | None,
    species_map: dict[str, int],
) -> int:
    """Write a merged A3M with explicit ``key=<N>`` headers on paired rows for Biohub ESMFold2."""
    paired_seqs, paired_hdrs = _read_a3m(paired_path)
    unpaired_seqs, unpaired_hdrs = _read_a3m(unpaired_path)
    q_hdr = unpaired_hdrs[0] if unpaired_hdrs else (paired_hdrs[0] if paired_hdrs else "query")
    q_seq = unpaired_seqs[0] if unpaired_seqs else (paired_seqs[0] if paired_seqs else query_seq)

    lines = [f">{q_hdr}", q_seq]
    count = 1
    if len(paired_seqs) > 1:
        p_keys = _paired_int_keys(paired_hdrs[1:], species_map, base=_ESMFOLD2_SPECIES_BASE)
        for hdr, seq, p_key in zip(paired_hdrs[1:], paired_seqs[1:], p_keys, strict=True):
            if seq and not (set(seq) <= {"-"}):
                ann = f"{hdr} key={p_key}" if p_key is not None and "key=" not in hdr else hdr
                lines.extend([f">{ann}", seq])
                count += 1
    for hdr, seq in zip(unpaired_hdrs[1:], unpaired_seqs[1:], strict=True):
        if seq and not (set(seq) <= {"-"}):
            lines.extend([f">{hdr}", seq])
            count += 1

    out_a3m.parent.mkdir(parents=True, exist_ok=True)
    out_a3m.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return count


def _normalized_entities(
    target: TargetSpec,
    files: dict[str, Path],
    *,
    include_msa: bool,
    merged_msas: dict[str, Path] | None = None,
) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    for entity in target.entities:
        entry: dict[str, Any] = {"kind": entity.kind, "chain_ids": list(entity.chain_ids)}
        for attr in ("sequence", "ccd", "smiles", "n_heavy_atoms"):
            val = getattr(entity, attr)
            if val is not None:
                entry[attr] = val
        if entity.use_smiles:
            entry["use_smiles"] = True
        if include_msa and entity.kind == "protein":
            if entity.msa_unpaired and entity.msa_unpaired in files:
                entry["msa_unpaired"] = str(files[entity.msa_unpaired].resolve())
            if entity.msa_paired and entity.msa_paired in files:
                entry["msa_paired"] = str(files[entity.msa_paired].resolve())
            if merged_msas and entity.chain_ids[0] in merged_msas:
                entry["msa_merged"] = str(merged_msas[entity.chain_ids[0]].resolve())
        entities.append(entry)
    return entities


def _export_esmfold2(model: str, ctx: _ExportCtx, model_dir: Path) -> dict[str, Any]:
    use_msa = model == "esmfold2"
    exported: list[dict[str, Any]] = []
    for target in ctx.targets:
        files = ctx.msas(target) if use_msa else {}
        species_map: dict[str, int] = {}
        merged: dict[str, Path] = {}
        if use_msa:
            for entity in target.entities:
                if entity.kind != "protein":
                    continue
                assert entity.sequence is not None
                up = files.get(entity.msa_unpaired) if entity.msa_unpaired else None
                pp = files.get(entity.msa_paired) if entity.msa_paired else None
                if up is None and pp is None:
                    continue
                cid = entity.chain_ids[0]
                out_a3m = (model_dir / "msas" / target.target_id / f"{cid}.a3m").resolve()
                write_esmfold2_keyed_a3m(
                    out_a3m, query_seq=entity.sequence, unpaired_path=up, paired_path=pp, species_map=species_map
                )
                merged[cid] = out_a3m
        exported.append(
            _target_meta(target, entities=_normalized_entities(target, files, include_msa=use_msa, merged_msas=merged))
        )
    ckpt = "biohub/ESMFold2.1" if use_msa else "biohub/ESMFold2.1-Fast"
    return _write_model_manifest(model_dir, model, ctx.seeds, exported, use_msa=use_msa, checkpoint=ckpt)


def _export_promera(ctx: _ExportCtx, model_dir: Path) -> dict[str, Any]:
    tinyprot_cache_dir = (model_dir / "tinyprot_cache").resolve()
    tinyprot_msa_dir = tinyprot_cache_dir / "msa"
    tinyprot_msa_dir.mkdir(parents=True, exist_ok=True)

    exported: list[dict[str, Any]] = []
    cached_seqs: set[str] = set()
    for target in ctx.targets:
        files = ctx.msas(target)
        schema: dict[str, Any] = {}
        for entity_idx, entity in enumerate(target.entities, start=1):
            if entity.kind == "protein":
                assert entity.sequence is not None
                up = files.get(entity.msa_unpaired) if entity.msa_unpaired else None
                if up is not None and entity.sequence not in cached_seqs:
                    gz_path = tinyprot_msa_dir / f"{tinyprot_msa_cache_stem(entity.sequence)}.a3m.gz"
                    gz_path.write_bytes(gzip.compress(up.read_bytes(), mtime=0))
                    cached_seqs.add(entity.sequence)
                for cid in entity.chain_ids:
                    schema[cid] = {
                        "type": "protein",
                        "sequence": entity.sequence,
                        "entity_id": entity_idx,
                        "use_msa": up is not None,
                    }
            elif entity.kind in ("dna", "rna"):
                assert entity.sequence is not None
                for cid in entity.chain_ids:
                    schema[cid] = {"type": entity.kind, "sequence": entity.sequence, "entity_id": entity_idx}
            elif entity.kind == "ligand":
                for cid in entity.chain_ids:
                    # tinyprot.Structure.from_schema() only resolves CCD codes via schema[cid]["sequence"].
                    if entity.ccd:
                        schema[cid] = {"type": "ligand", "sequence": entity.ccd, "entity_id": entity_idx}
                    elif entity.smiles:
                        schema[cid] = {"type": "ligand", "smiles": entity.smiles, "entity_id": entity_idx}
                    else:
                        raise ValueError(f"{target.target_id}: ligand missing CCD code and SMILES")
            else:
                raise ValueError(f"unsupported entity kind {entity.kind!r}")

        schema_path = _write_json(model_dir / "schemas" / f"{target.target_id}.json", schema)
        exported.append(
            _target_meta(
                target, schema_path=str(schema_path), entities=_normalized_entities(target, files, include_msa=True)
            )
        )
    return _write_model_manifest(model_dir, "promera", ctx.seeds, exported, tinyprot_cache_dir=str(tinyprot_cache_dir))


def _export_bioemu2(ctx: _ExportCtx, model_dir: Path) -> dict[str, Any]:
    exported: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for target in ctx.targets:
        reason = target_unsupported_reason("bioemu2", target)
        if reason is not None:
            skipped.append(
                {
                    "target_id": target.target_id,
                    "pdb_id": target.pdb_id,
                    "category": target.category,
                    "tier": target.tier,
                    "reason": reason,
                }
            )
            continue
        files = ctx.msas(target)
        exported.append(_target_meta(target, entities=_normalized_entities(target, files, include_msa=True)))
    return _write_model_manifest(model_dir, "bioemu2", ctx.seeds, exported, skipped, checkpoint="bioemu2-preview")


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
    """Export native upstream input directories for every requested model."""
    resolved_models: list[str] = []
    for raw in models:
        name = raw.strip().lower()
        if not name:
            continue
        if name == "all":
            resolved_models.extend(ALL_MODELS)
        elif name in ALL_MODELS:
            resolved_models.append(name)
        else:
            raise ValueError(f"unknown model {raw!r}; expected 'all' or subset of {', '.join(ALL_MODELS)}")
    unique_models = list(dict.fromkeys(resolved_models))
    if not unique_models:
        raise ValueError("no models selected for export")

    selected_targets = manifest.select(suite=suite, targets=targets)
    out_root = out_dir.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    resolved_cache = cache_dir.expanduser().resolve()

    summary: dict[str, Any] = {
        "schema_version": 1,
        "cache_dir": str(resolved_cache),
        "suite": suite,
        "num_manifest_targets": len(selected_targets),
        "seeds": list(seeds),
        "models": {},
    }
    ctx = _ExportCtx(manifest, selected_targets, resolved_cache, seeds, local_only)
    for model in unique_models:
        mdir = out_root / model_slug(model)
        mdir.mkdir(parents=True, exist_ok=True)
        if model == "boltz2":
            res = _export_boltz2(ctx, mdir)
        elif model in ("opendde2", "protenix2", "mol1"):
            res = _export_af3_json_family(model, ctx, mdir)
        elif model in ("esmfold2", "esmfold2:fast"):
            res = _export_esmfold2(model, ctx, mdir)
        elif model == "promera":
            res = _export_promera(ctx, mdir)
        elif model == "bioemu2":
            res = _export_bioemu2(ctx, mdir)
        else:
            raise ValueError(f"unhandled model {model!r}")
        summary["models"][model] = {
            "dir": str(mdir),
            "targets_json": str(mdir / "targets.json"),
            "exported": len(res["targets"]),
            "skipped": len(res["skipped_targets"]),
        }

    _write_json(out_root / "export_summary.json", summary)
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export frozen accuracy targets into native upstream model inputs.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Path to manifest.json.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Frozen bundle cache directory.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for exported upstream inputs.")
    parser.add_argument(
        "--models", type=str, default="all", help=f"Comma-separated model list or 'all' ({', '.join(ALL_MODELS)})."
    )
    parser.add_argument("--suite", choices=("smoke", "full"), default="full", help="Target suite to export.")
    parser.add_argument("--targets", type=str, default=None, help="Optional comma-separated target IDs.")
    parser.add_argument(
        "--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS), help="Comma-separated seeds."
    )
    parser.add_argument("--local-only", action="store_true", help="Fail instead of downloading missing cache files.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest = load_manifest(args.manifest)
    cache_dir = default_cache_dir() if args.cache_dir is None else args.cache_dir
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    wanted = [t.strip() for t in args.targets.split(",") if t.strip()] if args.targets else None
    summary = export_models(
        manifest,
        cache_dir=cache_dir,
        out_dir=args.out_dir,
        models=models,
        suite=args.suite,
        targets=wanted,
        seeds=parse_seeds(args.seeds),
        local_only=args.local_only,
    )
    for model, info in summary["models"].items():
        print(f"{model:14s} | exported={info['exported']:2d} | skipped={info['skipped']:2d} -> {info['dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
