"""Benchmark targets, frozen R2/cache MSA loader, and canonical model/config registry."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple

from mufold.job import Assembly, Entry, Ligand, Protein
from mufold_bench._r2 import DEFAULT_BUCKET, download_bundle_file, try_load_r2_config
from mufold_bench.perf._accel import HardwareProfile

CACHE_ENV, BUNDLE_URL_ENV = "MUFOLD_PERF_CACHE", "MUFOLD_PERF_URL"
DEFAULT_PREFIX, DEFAULT_PUBLIC_URL = "v1/perf", "https://mufold.revanta.bio/v1/perf"

type MsaMode = Literal["msa", "seq"]
type MsaModeOption = Literal["default", "msa", "seq", "both"]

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


class RunConfig(NamedTuple):
    name: str
    recycles: int
    steps: int
    samples: int
    is_multi_sample: bool = False


class ModelBenchSpec(NamedTuple):
    uses_paired_msa: bool
    default_msa_mode: MsaMode
    configs: tuple[RunConfig, ...]


class ProfileDefaults(NamedTuple):
    inference_targets: tuple[str, ...]
    inference_include_5n: bool
    design_targets: tuple[str, ...]
    default_runs: int


type _ProteinSpec = tuple[str, tuple[str, ...], str, str | None]
type _LigandSpec = tuple[str, tuple[str, ...]]

TARGETS: dict[str, tuple[tuple[_ProteinSpec, ...], tuple[_LigandSpec, ...]]] = {
    "ubq76": (((UBQ_SEQ, ("A",), "msas/ubq.a3m", None),), ()),
    "tryp227": (((TRYP_SEQ, ("A",), "msas/tryp.a3m", None),), (("ZN", ("B",)),)),
    "hb746": (
        (
            (HBA_SEQ, ("A", "C"), "msas/hba.a3m", "msas/hba_paired.a3m"),
            (HBB_SEQ, ("B", "D"), "msas/hbb.a3m", "msas/hbb_paired.a3m"),
        ),
        (("HEM", ("E", "F", "G", "H")),),
    ),
}
ALL_TARGETS: tuple[str, ...] = tuple(TARGETS)
DESIGN_TARGETS: dict[str, str] = {"ubq76_b12": "ubq76", "tryp227_b12": "tryp227"}
ALL_DESIGN_TARGETS: tuple[str, ...] = tuple(DESIGN_TARGETS)

PROFILES: dict[HardwareProfile, ProfileDefaults] = {
    "apple": ProfileDefaults(("ubq76", "tryp227"), False, ("ubq76_b12",), 2),
    "gpu": ProfileDefaults(("ubq76", "tryp227", "hb746"), True, ("tryp227_b12",), 3),
}

GRADIENT_MODELS: tuple[str, ...] = ("boltz2", "opendde2", "esmfold2:fast", "esmfold2", "promera", "bioemu2")
ALL_GRADIENT_MODELS: tuple[str, ...] = (*GRADIENT_MODELS, "protenix2", "mol1")

MODEL_SPECS: dict[str, ModelBenchSpec] = {
    "boltz2": ModelBenchSpec(True, "msa", (RunConfig("matched_3r_200s_5n", 3, 200, 5),)),
    "opendde2": ModelBenchSpec(True, "msa", (RunConfig("matched_9r_200s_5n", 9, 200, 5),)),
    "esmfold2": ModelBenchSpec(
        False, "msa", (RunConfig("matched_20r_200s_1n", 20, 200, 1), RunConfig("matched_20r_200s_5n", 20, 200, 5, True))
    ),
    "esmfold2:fast": ModelBenchSpec(
        False, "seq", (RunConfig("default_3r_200s_1n", 3, 200, 1), RunConfig("default_3r_200s_5n", 3, 200, 5, True))
    ),
}
ALL_MODELS: tuple[str, ...] = tuple(MODEL_SPECS)


def resolve_csv(
    spec: str | Sequence[str], allowed: Sequence[str], default: tuple[str, ...], label: str
) -> tuple[str, ...]:
    items = [spec] if isinstance(spec, str) else list(spec)
    tokens = [part.strip().lower() for item in items for part in item.split(",") if part.strip()]
    if not tokens or "all" in tokens:
        return default
    out: list[str] = []
    for tok in tokens:
        if tok not in allowed:
            raise ValueError(f"unknown {label} {tok!r}; expected one of: {', '.join(allowed)}")
        if tok not in out:
            out.append(tok)
    return tuple(out)


def resolve_model_names(spec: str | Sequence[str]) -> tuple[str, ...]:
    return resolve_csv(spec, ALL_MODELS, ALL_MODELS, "perf benchmark model")


def resolve_msa_modes(spec: ModelBenchSpec, option: MsaModeOption) -> tuple[MsaMode, ...]:
    modes: dict[str, tuple[MsaMode, ...]] = {
        "default": (spec.default_msa_mode,), "msa": ("msa",), "seq": ("seq",), "both": ("msa", "seq"),
    }
    if option not in modes:
        raise ValueError(f"unknown msa_mode {option!r}; expected default, msa, seq, or both")
    return modes[option]


def _cache_dir(cache_dir: Path | str | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    if override := os.environ.get(CACHE_ENV):
        return Path(override).expanduser()
    base = os.environ.get("XDG_CACHE_HOME", "")
    root = Path(base) if base and Path(base).is_absolute() else Path.home() / ".cache"
    return root / "mufold" / "perf" / "v1"


def _load_msa(rel: str, root: Path, *, local_only: bool) -> str:
    local = root / rel
    if not local.is_file():
        if local_only:
            raise FileNotFoundError(f"missing frozen perf MSA {local} (local_only=True)")
        url = os.environ.get(BUNDLE_URL_ENV, DEFAULT_PUBLIC_URL)
        r2_cfg = try_load_r2_config(bucket=DEFAULT_BUCKET, prefix=DEFAULT_PREFIX)
        download_bundle_file(rel, local, base_url=url, r2_cfg=r2_cfg)
    return local.read_text(encoding="utf-8")


def build_job(
    target_name: str, *, msa_mode: MsaMode = "msa", include_paired: bool = True,
    cache_dir: Path | str | None = None, local_only: bool = False,
) -> Assembly:
    """Build an ``Assembly`` for a pinned target, loading frozen ``.a3m`` MSAs in ``msa`` mode."""
    key = target_name.strip().lower()
    if key not in TARGETS:
        raise KeyError(f"unknown perf benchmark target {target_name!r}")
    proteins, ligands = TARGETS[key]
    root = _cache_dir(cache_dir)
    entries: list[Entry] = []
    for seq, ids, unp, pair in proteins:
        u_txt = _load_msa(unp, root, local_only=local_only) if msa_mode == "msa" else None
        use_pair = msa_mode == "msa" and include_paired and pair is not None
        p_txt = _load_msa(pair, root, local_only=local_only) if use_pair and pair is not None else None
        entries.append(Protein(seq, ids=ids, unpaired_msa=u_txt, paired_msa=p_txt))
    entries.extend(Ligand(ccd, ids=ids) for ccd, ids in ligands)
    return Assembly(components=tuple(entries))


def build_design_job(
    target_name: str, *, msa_mode: MsaMode = "msa", max_msa_rows: int = 64,
    cache_dir: Path | str | None = None, local_only: bool = False,
) -> Assembly:
    """Build a compact target + 12-aa binder ``Assembly`` derived from ``TARGETS``."""
    key = target_name.strip().lower()
    if key not in DESIGN_TARGETS:
        raise KeyError(f"unknown design perf target {target_name!r}")
    target_seq, _, unp_rel, _ = TARGETS[DESIGN_TARGETS[key]][0][0]
    target_msa: str | None = None
    if msa_mode == "msa":
        if max_msa_rows < 1:
            raise ValueError("max_msa_rows must be >= 1")
        lines, seen = [], 0
        for line in _load_msa(unp_rel, _cache_dir(cache_dir), local_only=local_only).splitlines():
            if line.startswith(">"):
                if seen >= max_msa_rows:
                    break
                seen += 1
            lines.append(line)
        target_msa = "\n".join(lines) + ("\n" if lines else "")
    return Assembly(
        components=(
            Protein(target_seq, ids=("A",), unpaired_msa=target_msa, paired_msa=None),
            Protein(DEFAULT_BINDER_SEQ_12, ids=("B",), unpaired_msa=None, paired_msa=None),
        )
    )


def perf_record_to_row(
    rec: Mapping[str, Any], *, envelope: Mapping[str, Any] | None = None
) -> tuple[Any, dict[str, Any]]:
    """Normalize one perf record into its canonical table spec and flat row dict."""
    from mufold_bench._store import PERF_GRADIENTS_TABLE, PERF_INFERENCE_TABLE, PERF_LARGE_N_TABLE, meta_defaults

    env = envelope or {}
    kind = str(rec.get("kind", "inference")).strip().lower()
    table = {"large_n": PERF_LARGE_N_TABLE, "design": PERF_GRADIENTS_TABLE}.get(kind, PERF_INFERENCE_TABLE)
    seed = rec.get("seed") if rec.get("seed") is not None else env.get("seed")
    row: dict[str, Any] = {
        **env, **rec, **meta_defaults(rec, env=env),
        "runner": rec.get("runner") or env.get("runner") or "mufold",
        "model": str(rec["model"]).strip().lower(),
        "precision": rec.get("precision") or env.get("precision") or "bf16",
        "kernel": rec.get("kernel") or env.get("kernel") or "highpairformer",
        "seed": 42 if seed is None else seed,
    }
    if kind == "large_n":
        row.setdefault("status", "pass")
        row.setdefault("config", "")
    else:
        row["target"] = str(rec["target"]).strip().lower()
        row["msa_mode"] = rec.get("msa_mode") or "msa"
        row["profile"] = rec.get("profile") or env.get("profile") or "gpu"
        if kind == "design":
            row["case"], row["status"] = rec.get("case") or rec.get("config") or "", rec.get("status") or "ok"
        else:
            row["config"] = rec.get("config") or ""
    return table, row
