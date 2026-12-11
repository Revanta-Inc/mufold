"""Manifest schema, frozen bundle cache resolution, and ``mufold.job.Job`` builder."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

from benchmarks.accuracy._r2 import (
    DEFAULT_BUCKET,
    DEFAULT_PREFIX,
    DEFAULT_PUBLIC_URL,
    R2Config,
    download_bundle_file,
    sha256_file,
    try_load_r2_config,
)
from mufold.job import DNA, RNA, Entry, Job, Ligand, Protein

SCHEMA_VERSION = 1
DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"
CACHE_ENV = "MUFOLD_ACCURACY_CACHE"
BUNDLE_URL_ENV = "MUFOLD_ACCURACY_URL"

type EntityKind = Literal["protein", "dna", "rna", "ligand"]
type Category = Literal["monomer", "multimer", "antibody_antigen", "protein_ligand", "protein_nucleic"]
type Tier = Literal["anchor", "challenging"]
type SuiteName = Literal["smoke", "full"]


@dataclass(frozen=True, slots=True)
class EntitySpec:
    """One polymer or ligand entity inside a benchmark target."""

    kind: EntityKind
    chain_ids: tuple[str, ...]
    source_asym_ids: tuple[str, ...]
    sequence: str | None = None
    ccd: str | None = None
    smiles: str | None = None
    use_smiles: bool = False
    n_heavy_atoms: int | None = None
    msa_unpaired: str | None = None
    msa_paired: str | None = None
    msa_depth_unpaired: int | None = None
    msa_depth_paired: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "chain_ids": list(self.chain_ids),
            "source_asym_ids": list(self.source_asym_ids),
        }
        if self.sequence is not None:
            out["sequence"] = self.sequence
        if self.ccd is not None:
            out["ccd"] = self.ccd
        if self.smiles is not None:
            out["smiles"] = self.smiles
        if self.use_smiles:
            out["use_smiles"] = True
        if self.n_heavy_atoms is not None:
            out["n_heavy_atoms"] = self.n_heavy_atoms
        if self.msa_unpaired is not None:
            out["msa_unpaired"] = self.msa_unpaired
        if self.msa_paired is not None:
            out["msa_paired"] = self.msa_paired
        if self.msa_depth_unpaired is not None:
            out["msa_depth_unpaired"] = self.msa_depth_unpaired
        if self.msa_depth_paired is not None:
            out["msa_depth_paired"] = self.msa_depth_paired
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EntitySpec:
        return cls(
            kind=raw["kind"],
            chain_ids=tuple(str(c) for c in raw["chain_ids"]),
            source_asym_ids=tuple(str(c) for c in raw["source_asym_ids"]),
            sequence=raw.get("sequence"),
            ccd=raw.get("ccd"),
            smiles=raw.get("smiles"),
            use_smiles=bool(raw.get("use_smiles", False)),
            n_heavy_atoms=raw.get("n_heavy_atoms"),
            msa_unpaired=raw.get("msa_unpaired"),
            msa_paired=raw.get("msa_paired"),
            msa_depth_unpaired=raw.get("msa_depth_unpaired"),
            msa_depth_paired=raw.get("msa_depth_paired"),
        )


@dataclass(frozen=True, slots=True)
class TargetSpec:
    """One pinned experimental benchmark target."""

    target_id: str
    pdb_id: str
    assembly_id: str
    release_date: str
    resolution: float
    category: Category
    tier: Tier
    smoke: bool
    description: str
    num_tokens: int
    entities: tuple[EntitySpec, ...]
    truth_path: str
    files_sha256: dict[str, str] = field(default_factory=dict)

    @property
    def has_ligands(self) -> bool:
        return any(e.kind == "ligand" for e in self.entities)

    @property
    def has_nucleic_acid(self) -> bool:
        return any(e.kind in ("dna", "rna") for e in self.entities)

    @property
    def num_polymer_chains(self) -> int:
        return sum(len(e.chain_ids) for e in self.entities if e.kind != "ligand")

    @property
    def ligand_codes(self) -> tuple[str, ...]:
        return tuple(e.ccd or "LIG" for e in self.entities if e.kind == "ligand")

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "pdb_id": self.pdb_id,
            "assembly_id": self.assembly_id,
            "release_date": self.release_date,
            "resolution": self.resolution,
            "category": self.category,
            "tier": self.tier,
            "smoke": self.smoke,
            "description": self.description,
            "num_tokens": self.num_tokens,
            "entities": [e.to_dict() for e in self.entities],
            "truth_path": self.truth_path,
            "files_sha256": dict(sorted(self.files_sha256.items())),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TargetSpec:
        return cls(
            target_id=str(raw["target_id"]),
            pdb_id=str(raw["pdb_id"]),
            assembly_id=str(raw.get("assembly_id", "1")),
            release_date=str(raw["release_date"]),
            resolution=float(raw["resolution"]),
            category=raw["category"],
            tier=raw["tier"],
            smoke=bool(raw["smoke"]),
            description=str(raw.get("description", "")),
            num_tokens=int(raw["num_tokens"]),
            entities=tuple(EntitySpec.from_dict(e) for e in raw["entities"]),
            truth_path=str(raw["truth_path"]),
            files_sha256={str(k): str(v) for k, v in (raw.get("files_sha256") or {}).items()},
        )


@dataclass(frozen=True, slots=True)
class Manifest:
    """Frozen structural accuracy benchmark manifest."""

    schema_version: int
    bundle_url: str
    r2_bucket: str
    r2_prefix: str
    targets: tuple[TargetSpec, ...]

    def by_id(self, target_id: str) -> TargetSpec:
        key = target_id.strip().lower()
        for target in self.targets:
            if target.target_id.lower() == key:
                return target
        raise KeyError(f"unknown benchmark target {target_id!r}")

    def select(
        self,
        *,
        suite: SuiteName = "full",
        targets: Sequence[str] | None = None,
        categories: Sequence[str] | None = None,
    ) -> tuple[TargetSpec, ...]:
        selected = list(self.targets)
        if targets:
            wanted = {t.strip().lower() for t in targets}
            selected = [t for t in selected if t.target_id.lower() in wanted or t.pdb_id.lower() in wanted]
            found = {t.target_id.lower() for t in selected} | {t.pdb_id.lower() for t in selected}
            missing = sorted(wanted - found)
            if missing:
                raise ValueError(f"unknown target(s): {', '.join(missing)}")
        elif suite == "smoke":
            selected = [t for t in selected if t.smoke]
        if categories:
            allowed = {c.strip().lower() for c in categories}
            selected = [t for t in selected if t.category.lower() in allowed]
        return tuple(selected)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bundle_url": self.bundle_url,
            "r2_bucket": self.r2_bucket,
            "r2_prefix": self.r2_prefix,
            "targets": [t.to_dict() for t in self.targets],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Manifest:
        return cls(
            schema_version=int(raw.get("schema_version", SCHEMA_VERSION)),
            bundle_url=str(raw.get("bundle_url", DEFAULT_PUBLIC_URL)),
            r2_bucket=str(raw.get("r2_bucket", DEFAULT_BUCKET)),
            r2_prefix=str(raw.get("r2_prefix", DEFAULT_PREFIX)),
            targets=tuple(TargetSpec.from_dict(t) for t in raw["targets"]),
        )


def default_cache_dir() -> Path:
    """Resolve ``MUFOLD_ACCURACY_CACHE`` or default to ``~/.cache/mufold/accuracy/v1``."""
    override = os.environ.get(CACHE_ENV)
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_CACHE_HOME", "")
    root = Path(base) if base and Path(base).is_absolute() else Path.home() / ".cache"
    return root / "mufold" / "accuracy" / "v1"


def load_manifest(path: Path | str | None = None) -> Manifest:
    manifest_path = DEFAULT_MANIFEST_PATH if path is None else Path(path)
    return Manifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))


def _format_manifest_json(payload: Mapping[str, Any]) -> str:
    """Pretty-print manifest JSON while keeping short string lists compact on one line."""
    import re

    text = json.dumps(payload, indent=2)
    text = re.sub(
        r'\[\n(\s+)"([^"]+)"(?:,\n\s+"([^"]+)")*\n\s+\]',
        lambda m: json.dumps(json.loads(m.group(0))),
        text,
    )
    return text + "\n"


def save_manifest(manifest: Manifest, path: Path | str | None = None) -> Path:
    manifest_path = DEFAULT_MANIFEST_PATH if path is None else Path(path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(_format_manifest_json(manifest.to_dict()), encoding="utf-8")
    return manifest_path


def _expected_rel_paths(target: TargetSpec, *, include_msa: bool = True) -> list[str]:
    paths = [target.truth_path]
    if include_msa:
        for entity in target.entities:
            if entity.msa_unpaired:
                paths.append(entity.msa_unpaired)
            if entity.msa_paired:
                paths.append(entity.msa_paired)
    return list(dict.fromkeys(paths))


def ensure_target_files(
    manifest: Manifest,
    target: TargetSpec,
    cache_dir: Path | None = None,
    *,
    include_msa: bool = True,
    local_only: bool = False,
    base_url: str | None = None,
    r2_cfg: R2Config | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Path]:
    """Ensure all frozen files for ``target`` exist in ``cache_dir`` and match their SHA-256 digests."""
    root = default_cache_dir() if cache_dir is None else Path(cache_dir).expanduser()
    resolved_url = base_url if base_url is not None else os.environ.get(BUNDLE_URL_ENV, manifest.bundle_url)
    resolved_r2 = (
        r2_cfg if r2_cfg is not None else try_load_r2_config(bucket=manifest.r2_bucket, prefix=manifest.r2_prefix)
    )
    rel_paths = _expected_rel_paths(target, include_msa=include_msa)
    out: dict[str, Path] = {}
    for rel in rel_paths:
        local = root / rel
        expected = target.files_sha256.get(rel)
        if local.is_file():
            if expected is not None:
                actual = sha256_file(local)
                if actual == expected:
                    out[rel] = local
                    continue
                if local_only:
                    raise ValueError(f"SHA-256 mismatch for cached {local}: expected {expected}, got {actual}")
            else:
                out[rel] = local
                continue
        elif local_only:
            raise FileNotFoundError(f"missing frozen benchmark file {local} (local_only=True)")
        download_bundle_file(
            rel,
            local,
            base_url=resolved_url,
            r2_cfg=resolved_r2,
            expected_sha256=expected,
            client=client,
        )
        out[rel] = local
    return out


def build_job(
    manifest: Manifest,
    target: TargetSpec,
    cache_dir: Path | None = None,
    *,
    use_msa: bool = True,
    local_only: bool = False,
    base_url: str | None = None,
    r2_cfg: R2Config | None = None,
) -> Job:
    """Build a ``mufold.job.Job`` for ``target`` with frozen MSAs attached when ``use_msa`` is True."""
    files: dict[str, Path] = {}
    if use_msa and any(e.msa_unpaired or e.msa_paired for e in target.entities):
        files = ensure_target_files(
            manifest,
            target,
            cache_dir=cache_dir,
            include_msa=True,
            local_only=local_only,
            base_url=base_url,
            r2_cfg=r2_cfg,
        )

    entries: list[Entry] = []
    for entity in target.entities:
        if entity.kind == "protein":
            assert entity.sequence is not None
            unpaired = (
                files[entity.msa_unpaired].read_text(encoding="utf-8")
                if use_msa and entity.msa_unpaired and entity.msa_unpaired in files
                else None
            )
            paired = (
                files[entity.msa_paired].read_text(encoding="utf-8")
                if use_msa and entity.msa_paired and entity.msa_paired in files
                else None
            )
            entries.append(
                Protein(
                    entity.sequence,
                    ids=entity.chain_ids,
                    unpaired_msa=unpaired,
                    paired_msa=paired,
                )
            )
        elif entity.kind == "dna":
            assert entity.sequence is not None
            entries.append(DNA(entity.sequence, ids=entity.chain_ids))
        elif entity.kind == "rna":
            assert entity.sequence is not None
            entries.append(RNA(entity.sequence, ids=entity.chain_ids))
        elif entity.kind == "ligand":
            if entity.use_smiles:
                if not entity.smiles:
                    raise ValueError(f"{target.target_id}: ligand entity marked use_smiles=True has no SMILES")
                entries.append(Ligand(smiles=entity.smiles, ids=entity.chain_ids))
            else:
                if not entity.ccd:
                    raise ValueError(f"{target.target_id}: ligand entity missing CCD code")
                entries.append(Ligand(ccd=entity.ccd, ids=entity.chain_ids))
        else:
            raise ValueError(f"unsupported entity kind {entity.kind!r}")

    return Job(name=target.target_id, sequences=tuple(entries))
