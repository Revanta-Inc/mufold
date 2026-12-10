import json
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


def write_distogram(distogram: DistanceDistribution, dest: str | Path | IO[bytes]) -> None:
    """Write a ``DistanceDistribution`` as a compressed ``.npz`` archive."""
    arrays: dict[str, np.ndarray] = {
        "logits": _as_numpy(distogram.logits),
        "token_mask": np.asarray(distogram.token_mask, dtype=bool),
        "token_index": np.asarray(distogram.token_index),
    }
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


def sample_summary(sample: Sample, rank: int) -> dict[str, Any]:
    """Return shared and native confidence values for one ranked sample."""
    chain_plddt = sample.chain_plddt
    return {
        "sample_index": sample.index,
        "rank": rank,
        "ranking_score": sample.ranking_score,
        "mean_plddt": sample_mean_plddt(sample),
        "ptm": sample.ptm,
        "iptm": sample.iptm,
        "chain_plddt": None if chain_plddt is None else {chain: 100.0 * value for chain, value in chain_plddt.items()},
        "chain_pair_min_pae": sample.chain_pair_min_pae,
        "native": sample.summary or {},
    }
