import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import numpy as np

from mufold.cif import write_bcif, write_cif
from mufold.distributions import DistanceDistribution
from mufold.prediction import Sample, StructurePrediction

__all__ = [
    "ExportManifest",
    "SampleArtifacts",
    "prediction_artifacts",
    "sample_mean_plddt",
    "sample_scores",
    "sample_summary",
    "write_confidence",
    "write_distogram",
    "write_prediction",
]


@dataclass(frozen=True, slots=True)
class SampleArtifacts:
    index: int
    rank: int
    structure: Path
    confidence: Path | None
    summary: Path


@dataclass(frozen=True, slots=True)
class ExportManifest:
    """The persisted manifest and artifacts in ranking order."""

    path: Path
    samples: tuple[SampleArtifacts, ...]

    def as_dict(self, name: str, metadata: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "version": 2,
            "name": name,
            "metadata": metadata,
            "samples": [
                {
                    "sample_index": item.index,
                    "rank": item.rank,
                    "structure": item.structure.name,
                    "confidence": item.confidence.name if item.confidence is not None else None,
                    "summary": item.summary.name,
                }
                for item in self.samples
            ],
        }


def write_prediction(
    prediction: StructurePrediction,
    out_dir: str | Path,
    *,
    name: str = "prediction",
    save_arrays: bool = True,
    binary: bool = False,
) -> ExportManifest:
    """Output filenames use rank order. Paths in manifest.json are relative to the manifest."""
    out = Path(out_dir)
    manifest, samples = prediction_artifacts(prediction, out, binary=binary, save_arrays=save_arrays)
    out.mkdir(parents=True, exist_ok=True)
    writer = write_bcif if binary else write_cif
    for files, sample in zip(manifest.samples, samples, strict=True):
        writer(sample.atoms, files.structure, name=f"{name}_sample_{files.rank}", components=sample.components or None)
        if files.confidence is not None:
            write_confidence(sample, files.confidence)
        files.summary.write_text(json.dumps(sample_summary(sample, files.rank), indent=2, default=lambda v: v.tolist()))
    manifest.path.write_text(
        json.dumps(manifest.as_dict(name, prediction.metadata), indent=2, default=lambda v: v.tolist())
    )
    return manifest


def prediction_artifacts(
    prediction: StructurePrediction, out: Path, *, binary: bool, save_arrays: bool
) -> tuple[ExportManifest, list[Sample]]:
    """Lay out ranked artifacts and samples without opening a destination."""
    samples = prediction.samples()
    order = np.asarray(prediction.ranking)
    if (
        not samples
        or order.shape != (len(samples),)
        or not np.issubdtype(order.dtype, np.integer)
        or not np.array_equal(np.sort(order), np.arange(len(samples)))
    ):
        raise ValueError("ranking must be a permutation of a nonempty prediction's sample positions")
    if len({sample.index for sample in samples}) != len(samples):
        raise ValueError("sample indices must be unique")
    ranked = [samples[int(pos)] for pos in order]
    files = []
    for rank, sample in enumerate(ranked):
        stem = out / f"sample_{rank}"
        files.append(
            SampleArtifacts(
                sample.index,
                rank,
                stem.with_suffix(".bcif" if binary else ".cif"),
                stem.with_suffix(".npz") if save_arrays else None,
                stem.with_suffix(".json"),
            )
        )
    return ExportManifest(out / "manifest.json", tuple(files)), ranked


def write_confidence(sample: Sample, dest: Path | IO[bytes]) -> None:
    arrays = {
        "atom_token": sample.atom_token,
        "token_chain_id": sample.token_chain_id.astype(str),
        "token_res_id": sample.token_res_id,
        "token_mol_type": sample.token_mol_type.astype(str),
    }
    arrays.update(
        {
            key: value
            for key, value in (
                ("plddt_atom", sample.plddt_atom),
                ("plddt_token", sample.plddt_token),
                ("pae", sample.pae),
                ("pde", sample.pde),
            )
            if value is not None
        }
    )
    np.savez_compressed(dest, allow_pickle=False, **arrays)


def _as_numpy(value: Any) -> np.ndarray:
    arr = np.asarray(value)
    return arr.astype(np.float32) if arr.dtype.kind == "V" else arr


def write_distogram(
    distogram: DistanceDistribution, dest: str | Path | IO[bytes], *, probabilities: bool = False
) -> None:
    """Write a compressed NPZ with distance-bin logits by default or probabilities when requested."""
    arrays: dict[str, np.ndarray] = {
        "token_mask": np.asarray(distogram.token_mask, dtype=bool),
        "token_index": np.asarray(distogram.token_index),
    }
    if probabilities:
        arrays["probabilities"] = np.asarray(distogram.probabilities)
    else:
        arrays["logits"] = _as_numpy(distogram.logits)
    arrays.update(
        {
            key: _as_numpy(value)
            for key, value in (
                ("bins", distogram.bins),
                ("boundaries", distogram.boundaries),
                ("atom_token", distogram.atom_token),
                ("asym_id", distogram.asym_id),
            )
            if value is not None
        }
    )
    np.savez_compressed(dest, allow_pickle=False, **arrays)


def sample_mean_plddt(sample: Sample) -> float | None:
    """Canonical 0–100 mean pLDDT for one sample (atom-level when available, else token-level)."""
    source = sample.plddt_atom if sample.plddt_atom is not None else sample.plddt_token
    return None if source is None else float(100.0 * source.mean())


def _bounded(value: Any, upper: float) -> float | None:
    if value is None or not math.isfinite(f := float(value)):
        return None
    return max(0.0, min(upper, f))


def sample_scores(sample: Sample) -> dict[str, Any]:
    """Available sample, chain and directed chain-pair scores in the Jobs API format."""
    scores: dict[str, Any] = {}
    for name, value, upper in (
        ("plddt", sample_mean_plddt(sample), 100.0),
        ("ptm", sample.ptm, 1.0),
        ("iptm", sample.iptm, 1.0),
        ("min_ipsae", sample.min_ipsae, 1.0),
    ):
        if (bounded := _bounded(value, upper)) is not None:
            scores[name] = bounded

    chains: dict[str, dict[str, float]] = {}
    chain_plddt = {chain: 100.0 * value for chain, value in (sample.chain_plddt or {}).items()}
    for name, table, upper in (("plddt", chain_plddt, 100.0), ("ptm", sample.chain_ptm, 1.0)):
        for chain, value in (table or {}).items():
            if (bounded := _bounded(value, upper)) is not None:
                chains.setdefault(str(chain), {})[name] = bounded
    pairs: dict[tuple[str, str], dict[str, float]] = {}
    for name, table, upper in (
        ("ipsae", sample.chain_pair_ipsae, 1.0),
        ("iptm", sample.chain_pair_iptm, 1.0),
        ("min_pae", sample.chain_pair_min_pae, math.inf),
    ):
        for aligned, row in (table or {}).items():
            for scored, value in row.items():
                if aligned != scored and (bounded := _bounded(value, upper)) is not None:
                    pairs.setdefault((str(aligned), str(scored)), {})[name] = bounded
    if chains:
        scores["chains"] = chains
    if pairs:
        scores["chain_pairs"] = [
            {"aligned": aligned, "scored": scored, **metrics} for (aligned, scored), metrics in pairs.items()
        ]
    return scores


def sample_summary(sample: Sample, rank: int) -> dict[str, Any]:
    """Return shared and native confidence values for one ranked sample."""
    return {"sample_index": sample.index, "rank": rank, **sample_scores(sample), "native": sample.summary or {}}
