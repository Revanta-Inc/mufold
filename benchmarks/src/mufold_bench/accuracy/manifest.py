"""Manifest schema, frozen bundle cache resolution, and ``mufold.job.Assembly`` builder."""

from __future__ import annotations

import functools
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from mufold.job import DNA, RNA, Assembly, Entry, Ligand, Protein
from mufold_bench import _r2
from mufold_bench._r2 import DEFAULT_BUCKET, DEFAULT_PREFIX, DEFAULT_PUBLIC_URL, R2Config, resolve_cache_dir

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
    sites: int = 1

    @property
    def has_ligands(self) -> bool:
        return any(e.kind == "ligand" for e in self.entities)

    @property
    def has_nucleic_acid(self) -> bool:
        return any(e.kind in ("dna", "rna") for e in self.entities)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TargetSpec:
        return cls(
            str(raw["target_id"]),
            str(raw["pdb_id"]),
            str(raw.get("assembly_id", "1")),
            str(raw["release_date"]),
            float(raw["resolution"]),
            raw["category"],
            raw["tier"],
            bool(raw["smoke"]),
            str(raw.get("description", "")),
            int(raw["num_tokens"]),
            tuple(EntitySpec.from_dict(e) for e in raw["entities"]),
            str(raw["truth_path"]),
            max(1, int(raw.get("sites", 1))),
        )


@dataclass(frozen=True, slots=True)
class Manifest:
    schema_version: int
    bundle_url: str
    r2_bucket: str
    r2_prefix: str
    targets: tuple[TargetSpec, ...]

    def by_id(self, target_id: str) -> TargetSpec:
        key = target_id.strip().lower()
        for t in self.targets:
            if t.target_id.lower() == key:
                return t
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
            if missing := sorted(wanted - found):
                raise ValueError(f"unknown target(s): {', '.join(missing)}")
        elif suite == "smoke":
            selected = [t for t in selected if t.smoke]
        if categories:
            allowed = {c.strip().lower() for c in categories}
            selected = [t for t in selected if t.category.lower() in allowed]
        return tuple(selected)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Manifest:
        return cls(
            int(raw.get("schema_version", SCHEMA_VERSION)),
            str(raw.get("bundle_url", DEFAULT_PUBLIC_URL)),
            str(raw.get("r2_bucket", DEFAULT_BUCKET)),
            str(raw.get("r2_prefix", DEFAULT_PREFIX)),
            tuple(TargetSpec.from_dict(t) for t in raw["targets"]),
        )


def supported_targets(model: str, targets: Iterable[TargetSpec]) -> tuple[TargetSpec, ...]:
    protein_only = model.partition(":")[0].lower() == "bioemu2"
    return tuple(t for t in targets if not (protein_only and (t.has_ligands or t.has_nucleic_acid)))


def default_cache_dir(cache_dir: Path | str | None = None) -> Path:
    return resolve_cache_dir(CACHE_ENV, "accuracy", "v1", cache_dir=cache_dir)


def load_manifest(path: Path | str | None = None) -> Manifest:
    return Manifest.from_dict(json.loads((DEFAULT_MANIFEST_PATH if path is None else Path(path)).read_text("utf-8")))


@functools.cache
def manifest_sites(path: Path | None = None) -> dict[str, int]:
    """Map ``target_id`` -> expected number of binding/conformational sites (``>= 1``)."""
    try:
        return {t.target_id: t.sites for t in load_manifest(path).targets}
    except OSError:
        return {}


def ensure_bundle_files(
    rel_paths: Sequence[str],
    *,
    bundle_url: str,
    r2_bucket: str,
    r2_prefix: str,
    cache_dir: Path | None = None,
    local_only: bool = False,
    base_url: str | None = None,
    r2_cfg: R2Config | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Path]:
    url = base_url if base_url is not None else os.environ.get(BUNDLE_URL_ENV, bundle_url)
    return _r2.ensure_bundle_files(
        rel_paths,
        root=default_cache_dir(cache_dir),
        base_url=url,
        r2_bucket=r2_bucket,
        r2_prefix=r2_prefix,
        local_only=local_only,
        r2_cfg=r2_cfg,
        client=client,
    )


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
    rels = [target.truth_path] + (
        [p for e in target.entities for p in (e.msa_unpaired, e.msa_paired) if p] if include_msa else []
    )
    return ensure_bundle_files(
        rels,
        bundle_url=manifest.bundle_url,
        r2_bucket=manifest.r2_bucket,
        r2_prefix=manifest.r2_prefix,
        cache_dir=cache_dir,
        local_only=local_only,
        base_url=base_url,
        r2_cfg=r2_cfg,
        client=client,
    )


def build_job(
    manifest: Manifest,
    target: TargetSpec,
    cache_dir: Path | None = None,
    *,
    use_msa: bool = True,
    local_only: bool = False,
    base_url: str | None = None,
    r2_cfg: R2Config | None = None,
) -> Assembly:
    """Build a ``mufold.job.Assembly`` for ``target`` with frozen MSAs attached when ``use_msa`` is True."""
    files = (
        ensure_target_files(
            manifest,
            target,
            cache_dir=cache_dir,
            include_msa=True,
            local_only=local_only,
            base_url=base_url,
            r2_cfg=r2_cfg,
        )
        if use_msa and any(e.msa_unpaired or e.msa_paired for e in target.entities)
        else {}
    )
    entries: list[Entry] = []
    for e in target.entities:
        if e.kind == "protein":
            assert e.sequence is not None
            unp = files[e.msa_unpaired].read_text("utf-8") if use_msa and e.msa_unpaired in files else None
            prd = files[e.msa_paired].read_text("utf-8") if use_msa and e.msa_paired in files else None
            entries.append(Protein(e.sequence, ids=e.chain_ids, unpaired_msa=unp, paired_msa=prd))
        elif e.kind in ("dna", "rna"):
            assert e.sequence is not None
            entries.append((DNA if e.kind == "dna" else RNA)(e.sequence, ids=e.chain_ids))
        elif e.kind == "ligand":
            if e.use_smiles:
                if not e.smiles:
                    raise ValueError(f"{target.target_id}: ligand marked use_smiles=True has no SMILES")
                entries.append(Ligand(smiles=e.smiles, ids=e.chain_ids))
            elif e.ccd:
                entries.append(Ligand(ccd=e.ccd, ids=e.chain_ids))
            else:
                raise ValueError(f"{target.target_id}: ligand entity missing CCD code")
        else:
            raise ValueError(f"unsupported entity kind {e.kind!r}")
    return Assembly(components=tuple(entries))
