"""Benchmark targets, frozen R2/cache MSA loader, and canonical model/config registry."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from benchmarks.accuracy._r2 import (
    DEFAULT_BUCKET,
    R2Config,
    download_bundle_file,
    sha256_file,
    try_load_r2_config,
)
from benchmarks.perf._accel import HardwareProfile, ProfileOption, resolve_profile
from mufold.job import Entry, Job, Ligand, Protein

SCHEMA_VERSION = 1
CACHE_ENV = "MUFOLD_PERF_CACHE"
BUNDLE_URL_ENV = "MUFOLD_PERF_URL"
DEFAULT_PREFIX = "v1/perf"
DEFAULT_PUBLIC_URL = "https://mufold.revanta.bio/v1/perf"
DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"
DEFAULT_BASELINE_PATH = Path(__file__).resolve().parent / "colabfold_cuda_rtx6000.json"

type MsaMode = Literal["msa", "seq"]
type MsaModeOption = Literal["default", "msa", "seq", "both"]

# Exact sequences used to generate benchmarks/perf/colabfold_cuda_rtx6000.json.
UBQ_SEQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
TRYP_SEQ = (
    "DKIVGGYNCEENSVPYQVSLNSGYHFCGGSLINEQWVVSAGHCYKSRIQVRLGEHNIEVLEGNEQFINAAKIIRHPQYDRKTLNNDIMLIKLSSRAVINARVSTISL"
    "PTAPPATGTKCLISGWGNTASSGADYPDELQCLDAPVLSQAKCEASYPGKITSNMFCVGFLEGGKDSCQGDSGGPVVCNGQLQGVVSWGDGCAQKNKPGVYTKVYNY"
    "VKWIKNTIAANS"
)
HBA_SEQ = (
    "VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLV"
    "TLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
)
HBB_SEQ = (
    "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLG"
    "NVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH"
)
DEFAULT_BINDER_SEQ_12 = "EAEKAAKYAKEA"


@dataclass(frozen=True, slots=True)
class PerfManifest:
    """Frozen SHA-256 manifest for performance benchmark MSAs."""

    schema_version: int
    bundle_url: str
    r2_bucket: str
    r2_prefix: str
    files_sha256: Mapping[str, str]

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PerfManifest:
        return cls(
            schema_version=int(raw.get("schema_version", SCHEMA_VERSION)),
            bundle_url=str(raw.get("bundle_url", DEFAULT_PUBLIC_URL)),
            r2_bucket=str(raw.get("r2_bucket", DEFAULT_BUCKET)),
            r2_prefix=str(raw.get("r2_prefix", DEFAULT_PREFIX)),
            files_sha256={str(k): str(v) for k, v in raw.get("files_sha256", {}).items()},
        )


@dataclass(frozen=True, slots=True)
class ProteinChainSpec:
    """One protein entity inside a performance benchmark target."""

    sequence: str
    ids: tuple[str, ...]
    unpaired_relpath: str
    paired_relpath: str | None = None


@dataclass(frozen=True, slots=True)
class LigandSpec:
    """One CCD ligand/ion entity inside a performance benchmark target."""

    ccd: str
    ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PerfTarget:
    """Pinned benchmark target matching ``colabfold_cuda_rtx6000.json`` byte-for-byte."""

    name: str
    pdb_id: str
    description: str
    expected_tokens: int
    expected_atoms: int
    proteins: tuple[ProteinChainSpec, ...]
    ligands: tuple[LigandSpec, ...] = ()


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Inference hyperparameters for one benchmark configuration."""

    name: str
    recycles: int
    steps: int
    samples: int
    colabfold_est_5n_from: str | None = None

    @property
    def is_5n_variant(self) -> bool:
        return self.colabfold_est_5n_from is not None


@dataclass(frozen=True, slots=True)
class ModelBenchSpec:
    """Canonical ``mufold`` <-> ``colabfold-cuda`` model and default config mapping."""

    canonical: str
    colabfold_name: str
    family: str
    supports_msa: bool
    uses_paired_msa: bool
    default_msa_mode: MsaMode
    configs: tuple[RunConfig, ...]


@dataclass(frozen=True, slots=True)
class DesignPerfTarget:
    """Compact target + binder complex built from frozen ``v1/perf`` MSAs for design gradient perf."""

    name: str
    base_target: str
    description: str
    target_sequence: str
    target_unpaired_relpath: str
    binder_sequence: str
    binder_chain_id: str
    expected_tokens: int


@dataclass(frozen=True, slots=True)
class ProfileDefaults:
    """Hardware-aware default benchmark sizes and run counts for ``apple`` vs ``gpu``."""

    name: HardwareProfile
    inference_targets: tuple[str, ...]
    inference_include_5n: bool
    design_targets: tuple[str, ...]
    steering_targets: tuple[str, ...]
    default_runs: int


TARGETS: dict[str, PerfTarget] = {
    "ubq76": PerfTarget(
        name="ubq76",
        pdb_id="1ubq",
        description="Ubiquitin monomer (76 aa)",
        expected_tokens=76,
        expected_atoms=608,
        proteins=(
            ProteinChainSpec(
                sequence=UBQ_SEQ,
                ids=("A",),
                unpaired_relpath="msas/ubq.a3m",
            ),
        ),
    ),
    "tryp227": PerfTarget(
        name="tryp227",
        pdb_id="tryp227",
        description="Trypsin + Zn2+ ion (226 aa + ZN, 227 tokens)",
        expected_tokens=227,
        expected_atoms=1728,
        proteins=(
            ProteinChainSpec(
                sequence=TRYP_SEQ,
                ids=("A",),
                unpaired_relpath="msas/tryp.a3m",
            ),
        ),
        ligands=(LigandSpec(ccd="ZN", ids=("B",)),),
    ),
    "hb746": PerfTarget(
        name="hb746",
        pdb_id="4hhb",
        description="Hemoglobin alpha2-beta2 + 4 HEM ligands (746 tokens)",
        expected_tokens=746,
        expected_atoms=4576,
        proteins=(
            ProteinChainSpec(
                sequence=HBA_SEQ,
                ids=("A", "C"),
                unpaired_relpath="msas/hba.a3m",
                paired_relpath="msas/hba_paired.a3m",
            ),
            ProteinChainSpec(
                sequence=HBB_SEQ,
                ids=("B", "D"),
                unpaired_relpath="msas/hbb.a3m",
                paired_relpath="msas/hbb_paired.a3m",
            ),
        ),
        ligands=(LigandSpec(ccd="HEM", ids=("E", "F", "G", "H")),),
    ),
}
ALL_TARGETS: tuple[str, ...] = tuple(TARGETS)

DESIGN_TARGETS: dict[str, DesignPerfTarget] = {
    "ubq76_b12": DesignPerfTarget(
        name="ubq76_b12",
        base_target="ubq76",
        description="Ubiquitin target (76 aa) + 12-aa binder (88 tokens)",
        target_sequence=UBQ_SEQ,
        target_unpaired_relpath="msas/ubq.a3m",
        binder_sequence=DEFAULT_BINDER_SEQ_12,
        binder_chain_id="B",
        expected_tokens=len(UBQ_SEQ) + len(DEFAULT_BINDER_SEQ_12),
    ),
    "tryp227_b12": DesignPerfTarget(
        name="tryp227_b12",
        base_target="tryp227",
        description="Trypsin target (226 aa) + 12-aa binder (238 tokens)",
        target_sequence=TRYP_SEQ,
        target_unpaired_relpath="msas/tryp.a3m",
        binder_sequence=DEFAULT_BINDER_SEQ_12,
        binder_chain_id="B",
        expected_tokens=len(TRYP_SEQ) + len(DEFAULT_BINDER_SEQ_12),
    ),
}
ALL_DESIGN_TARGETS: tuple[str, ...] = tuple(DESIGN_TARGETS)

# Representative non-local residue pair contact restraints (0-indexed token rows, 8.0 A cutoff) per steering target.
STEERING_PAIR_RESTRAINTS: dict[str, tuple[tuple[int, int], ...]] = {
    "ubq76": ((5, 45), (10, 60)),
    "tryp227": ((15, 120), (40, 180), (65, 205)),
    "hb746": ((10, 160), (50, 210), (150, 320), (300, 460)),
}

PROFILES: dict[HardwareProfile, ProfileDefaults] = {
    "apple": ProfileDefaults(
        name="apple",
        inference_targets=("ubq76", "tryp227"),
        inference_include_5n=False,
        design_targets=("ubq76_b12",),
        steering_targets=("ubq76",),
        default_runs=2,
    ),
    "gpu": ProfileDefaults(
        name="gpu",
        inference_targets=("ubq76", "tryp227", "hb746"),
        inference_include_5n=True,
        design_targets=("tryp227_b12",),
        steering_targets=("tryp227", "hb746"),
        default_runs=3,
    ),
}

GRADIENT_MODELS: tuple[str, ...] = (
    "boltz2",
    "opendde2",
    "esmfold2:fast",
    "esmfold2",
    "promera",
    "bioemu2",
)
EXTRA_GRADIENT_MODELS: tuple[str, ...] = ("protenix2", "mol1")
ALL_GRADIENT_MODELS: tuple[str, ...] = (*GRADIENT_MODELS, *EXTRA_GRADIENT_MODELS)
STEERING_MODELS: frozenset[str] = frozenset(
    {"boltz2", "opendde2", "esmfold2:fast", "esmfold2", "promera", "protenix2", "mol1"}
)

MODEL_SPECS: dict[str, ModelBenchSpec] = {
    "boltz2": ModelBenchSpec(
        canonical="boltz2",
        colabfold_name="boltz2",
        family="boltz2",
        supports_msa=True,
        uses_paired_msa=True,
        default_msa_mode="msa",
        configs=(RunConfig("matched_3r_200s_5n", recycles=3, steps=200, samples=5),),
    ),
    "opendde2": ModelBenchSpec(
        canonical="opendde2",
        colabfold_name="opendde_v2",
        family="opendde",
        supports_msa=True,
        uses_paired_msa=True,
        default_msa_mode="msa",
        configs=(RunConfig("matched_9r_200s_5n", recycles=9, steps=200, samples=5),),
    ),
    "esmfold2": ModelBenchSpec(
        canonical="esmfold2",
        colabfold_name="ef2.1",
        family="esmfold2",
        supports_msa=True,
        uses_paired_msa=False,
        default_msa_mode="msa",
        configs=(
            RunConfig("matched_20r_200s_1n", recycles=20, steps=200, samples=1),
            RunConfig(
                "matched_20r_200s_5n",
                recycles=20,
                steps=200,
                samples=5,
                colabfold_est_5n_from="matched_20r_200s_1n",
            ),
        ),
    ),
    "esmfold2:fast": ModelBenchSpec(
        canonical="esmfold2:fast",
        colabfold_name="ef2.1-fast",
        family="esmfold2",
        supports_msa=False,
        uses_paired_msa=False,
        default_msa_mode="seq",
        configs=(
            RunConfig("default_3r_200s_1n", recycles=3, steps=200, samples=1),
            RunConfig(
                "default_3r_200s_5n",
                recycles=3,
                steps=200,
                samples=5,
                colabfold_est_5n_from="default_3r_200s_1n",
            ),
        ),
    ),
}
ALL_MODELS: tuple[str, ...] = tuple(MODEL_SPECS)

COLABFOLD_TO_CANONICAL: dict[str, str] = {spec.colabfold_name: spec.canonical for spec in MODEL_SPECS.values()}
_MODEL_ALIASES: dict[str, str] = {
    **{name: name for name in MODEL_SPECS},
    **COLABFOLD_TO_CANONICAL,
}


def canonical_model_name(name: str) -> str:
    """Normalize either a ``mufold`` or ``colabfold-cuda`` model identifier to canonical ``mufold`` form."""
    key = name.strip().lower()
    if key in _MODEL_ALIASES:
        return _MODEL_ALIASES[key]
    return key


def resolve_model_names(spec: str | Sequence[str]) -> tuple[str, ...]:
    """Parse ``all`` or a comma-separated list of model names into canonical ordered benchmark models."""
    raw_items = [spec] if isinstance(spec, str) else list(spec)
    tokens: list[str] = []
    for item in raw_items:
        for part in item.split(","):
            tok = part.strip().lower()
            if tok:
                tokens.append(tok)
    if not tokens or "all" in tokens:
        return ALL_MODELS
    out: list[str] = []
    for tok in tokens:
        canon = canonical_model_name(tok)
        if canon not in MODEL_SPECS:
            raise ValueError(f"unknown perf benchmark model {tok!r}; expected one of: {', '.join(ALL_MODELS)}")
        if canon not in out:
            out.append(canon)
    return tuple(out)


def resolve_target_names(spec: str | Sequence[str]) -> tuple[str, ...]:
    """Parse ``all`` or a comma-separated list of target names into ordered benchmark targets."""
    raw_items = [spec] if isinstance(spec, str) else list(spec)
    tokens: list[str] = []
    for item in raw_items:
        for part in item.split(","):
            tok = part.strip().lower()
            if tok:
                tokens.append(tok)
    if not tokens or "all" in tokens:
        return ALL_TARGETS
    out: list[str] = []
    for tok in tokens:
        if tok not in TARGETS:
            raise ValueError(f"unknown perf benchmark target {tok!r}; expected one of: {', '.join(ALL_TARGETS)}")
        if tok not in out:
            out.append(tok)
    return tuple(out)


def resolve_profile_defaults(profile: ProfileOption = "auto") -> ProfileDefaults:
    """Resolve ``auto|apple|gpu`` to its :class:`ProfileDefaults`."""
    return PROFILES[resolve_profile(profile)]


def resolve_gradient_model_names(spec: str | Sequence[str]) -> tuple[str, ...]:
    """Parse ``all`` or a comma-separated list of model names for gradient/steering perf benchmarks."""
    raw_items = [spec] if isinstance(spec, str) else list(spec)
    tokens: list[str] = []
    for item in raw_items:
        for part in item.split(","):
            tok = part.strip().lower()
            if tok:
                tokens.append(tok)
    if not tokens or "all" in tokens:
        return GRADIENT_MODELS
    out: list[str] = []
    for tok in tokens:
        canon = canonical_model_name(tok)
        if canon not in ALL_GRADIENT_MODELS:
            raise ValueError(f"unknown gradient perf model {tok!r}; expected one of: {', '.join(ALL_GRADIENT_MODELS)}")
        if canon not in out:
            out.append(canon)
    return tuple(out)


def resolve_design_target_names(spec: str | Sequence[str]) -> tuple[str, ...]:
    """Parse ``all`` or a comma-separated list of design perf target names."""
    raw_items = [spec] if isinstance(spec, str) else list(spec)
    tokens: list[str] = []
    for item in raw_items:
        for part in item.split(","):
            tok = part.strip().lower()
            if tok:
                tokens.append(tok)
    if not tokens or "all" in tokens:
        return ALL_DESIGN_TARGETS
    out: list[str] = []
    for tok in tokens:
        if tok not in DESIGN_TARGETS:
            raise ValueError(f"unknown design perf target {tok!r}; expected one of: {', '.join(ALL_DESIGN_TARGETS)}")
        if tok not in out:
            out.append(tok)
    return tuple(out)


def select_configs(model_spec: ModelBenchSpec, *, include_5n: bool = True) -> tuple[RunConfig, ...]:
    """Return the benchmark configs for ``model_spec``, optionally excluding ``5n`` variants."""
    if include_5n:
        return model_spec.configs
    return tuple(cfg for cfg in model_spec.configs if not cfg.is_5n_variant)


def resolve_msa_modes(model_spec: ModelBenchSpec, option: MsaModeOption) -> tuple[MsaMode, ...]:
    """Resolve ``--msa-mode`` (``default|msa|seq|both``) for a specific model."""
    if option == "default":
        return (model_spec.default_msa_mode,)
    if option == "msa":
        return ("msa",)
    if option == "seq":
        return ("seq",)
    if option == "both":
        return ("msa", "seq")
    raise ValueError(f"unknown msa_mode {option!r}; expected default, msa, seq, or both")


def default_perf_cache_dir(cache_dir: Path | str | None = None) -> Path:
    """Resolve ``MUFOLD_PERF_CACHE`` or default to ``~/.cache/mufold/perf/v1``."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    override = os.environ.get(CACHE_ENV)
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_CACHE_HOME", "")
    root = Path(base) if base and Path(base).is_absolute() else Path.home() / ".cache"
    return root / "mufold" / "perf" / "v1"


def load_perf_manifest(path: Path | str | None = None) -> PerfManifest:
    """Load the frozen perf MSA manifest from ``benchmarks/perf/manifest.json``."""
    manifest_path = DEFAULT_MANIFEST_PATH if path is None else Path(path)
    return PerfManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))


def _target_msa_relpaths(target: PerfTarget, *, include_paired: bool) -> list[str]:
    rels: list[str] = []
    for chain in target.proteins:
        rels.append(chain.unpaired_relpath)
        if include_paired and chain.paired_relpath is not None:
            rels.append(chain.paired_relpath)
    return list(dict.fromkeys(rels))


def ensure_target_msas(
    target_name: str,
    *,
    include_paired: bool = True,
    cache_dir: Path | str | None = None,
    local_only: bool = False,
    manifest: PerfManifest | None = None,
    base_url: str | None = None,
    r2_cfg: R2Config | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Path]:
    """Ensure all frozen ``.a3m`` files for ``target_name`` exist in cache and match their SHA-256 digests."""
    key = target_name.strip().lower()
    if key not in TARGETS:
        raise KeyError(f"unknown perf benchmark target {target_name!r}")
    target = TARGETS[key]
    mf = load_perf_manifest() if manifest is None else manifest
    root = default_perf_cache_dir(cache_dir)
    resolved_url = base_url if base_url is not None else os.environ.get(BUNDLE_URL_ENV, mf.bundle_url)
    resolved_r2 = r2_cfg if r2_cfg is not None else try_load_r2_config(bucket=mf.r2_bucket, prefix=mf.r2_prefix)

    out: dict[str, Path] = {}
    for rel in _target_msa_relpaths(target, include_paired=include_paired):
        local = root / rel
        expected = mf.files_sha256.get(rel)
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
            raise FileNotFoundError(f"missing frozen perf MSA {local} (local_only=True)")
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
    target_name: str,
    *,
    msa_mode: MsaMode = "msa",
    include_paired: bool = True,
    cache_dir: Path | str | None = None,
    local_only: bool = False,
    manifest: PerfManifest | None = None,
    base_url: str | None = None,
    r2_cfg: R2Config | None = None,
) -> Job:
    """Build a ``mufold.job.Job`` matching ``colabfold_cuda_rtx6000.json`` inputs byte-for-byte.

    In ``msa`` mode, fetches and SHA-256 verifies frozen ``.a3m`` files from ``MUFOLD_PERF_CACHE``
    (default ``~/.cache/mufold/perf/v1``) with HTTP / R2 SigV4 download fallback and zero ColabFold
    API dependency. Set ``include_paired=False`` for ESMFold2 models (matching ``ef2_a3m`` in
    ``run_bench.py``, which supplies unpaired MSAs only) and ``include_paired=True`` for AF3-style
    models (``boltz2``, ``opendde2``).
    """
    key = target_name.strip().lower()
    if key not in TARGETS:
        raise KeyError(f"unknown perf benchmark target {target_name!r}")
    target = TARGETS[key]

    if msa_mode == "seq":
        entries: list[Entry] = [Protein(p.sequence, ids=p.ids) for p in target.proteins]
        entries.extend(Ligand(lig.ccd, ids=lig.ids) for lig in target.ligands)
        return Job(name=target.name, sequences=tuple(entries))

    msa_files = ensure_target_msas(
        key,
        include_paired=include_paired,
        cache_dir=cache_dir,
        local_only=local_only,
        manifest=manifest,
        base_url=base_url,
        r2_cfg=r2_cfg,
    )
    entries = []
    for chain in target.proteins:
        unpaired = msa_files[chain.unpaired_relpath].read_text(encoding="utf-8")
        paired = (
            msa_files[chain.paired_relpath].read_text(encoding="utf-8")
            if include_paired and chain.paired_relpath is not None
            else None
        )
        entries.append(
            Protein(
                chain.sequence,
                ids=chain.ids,
                unpaired_msa=unpaired,
                paired_msa=paired,
            )
        )
    entries.extend(Ligand(lig.ccd, ids=lig.ids) for lig in target.ligands)
    return Job(name=target.name, sequences=tuple(entries))


def _trim_a3m(text: str, max_rows: int) -> str:
    if max_rows < 1:
        raise ValueError("max_rows must be >= 1")
    out: list[str] = []
    seen = 0
    for line in text.splitlines():
        if line.startswith(">"):
            if seen >= max_rows:
                break
            seen += 1
        out.append(line)
    return "\n".join(out) + ("\n" if out else "")


def build_design_job(
    target_name: str,
    *,
    msa_mode: MsaMode = "msa",
    max_msa_rows: int = 64,
    cache_dir: Path | str | None = None,
    local_only: bool = False,
    manifest: PerfManifest | None = None,
    base_url: str | None = None,
    r2_cfg: R2Config | None = None,
) -> tuple[Job, DesignPerfTarget]:
    """Build a compact target + binder ``Job`` from frozen ``v1/perf`` MSAs (zero network calls when cached)."""
    key = target_name.strip().lower()
    if key not in DESIGN_TARGETS:
        raise KeyError(f"unknown design perf target {target_name!r}")
    spec = DESIGN_TARGETS[key]
    target_msa: str | None = None
    if msa_mode == "msa":
        msa_files = ensure_target_msas(
            spec.base_target,
            include_paired=False,
            cache_dir=cache_dir,
            local_only=local_only,
            manifest=manifest,
            base_url=base_url,
            r2_cfg=r2_cfg,
        )
        raw = msa_files[spec.target_unpaired_relpath].read_text(encoding="utf-8")
        target_msa = _trim_a3m(raw, max_msa_rows)
    job = Job(
        name=spec.name,
        sequences=(
            Protein(spec.target_sequence, ids=("A",), unpaired_msa=target_msa, paired_msa=None),
            Protein(spec.binder_sequence, ids=(spec.binder_chain_id,), unpaired_msa=None, paired_msa=None),
        ),
    )
    return job, spec
