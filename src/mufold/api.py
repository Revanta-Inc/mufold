"""Mu jobs API documents: build a mufold job from a ``PredictionJobInput`` and write its ``PredictionResult``.

The fold worker and ``mufold predict`` both go through this module, so a job is read and its files are written the
same way wherever it runs. File references in documents are artifact file IDs, which the caller resolves to local
paths, or ``file://`` URIs.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import url2pathname

import numpy as np

from mufold.ccd import Component
from mufold.cif import write_bcif, write_cif
from mufold.job import DNA, RNA, Bond, Job, Ligand, Modification, Protein, resolved_chain_ids
from mufold.output import write_confidence, write_distogram
from mufold.prediction import StructurePrediction
from mufold.soft import SoftInputs, SoftSequence
from mufold.templates import Template

__all__ = [
    "FileResolver",
    "PreparedPrediction",
    "file_path",
    "file_uri",
    "prepare_prediction",
    "sample_prefix",
    "write_result",
]

type FileResolver = Callable[[str], Path]

# Model-specific metrics larger than this are left out of the result document.
_STRUCTURE_SUFFIXES = frozenset({".cif", ".mmcif", ".bcif", ".pdb"})


def file_uri(path: Path) -> str:
    return path.resolve().as_uri()


def file_path(ref: str) -> Path:
    """Resolve a ``file://`` URI to a path; the file resolver for documents written by ``mufold predict``."""
    parts = urlsplit(ref)
    if parts.scheme != "file" or parts.netloc not in ("", "localhost") or not parts.path.startswith("/"):
        raise ValueError(f"expected a file:// URI with an absolute path, got {ref!r}")
    return Path(url2pathname(parts.path))


def sample_prefix(rank: int) -> str:
    """File name prefix of the sample at ``rank`` (0 is the best): ``a0001``, ``a0002``, …"""
    return f"a{rank + 1:04d}"


@dataclass(frozen=True, slots=True)
class PreparedPrediction:
    """A ``PredictionJobInput`` resolved into the arguments of a prediction."""

    model: str
    job: Job
    seed: int
    recycling_steps: int | None
    sampling_steps: int | None
    num_samples: int | None
    soft_inputs: SoftInputs | None


def prepare_prediction(
    job_input: Mapping[str, Any],
    *,
    name: str,
    resolve_file: FileResolver = file_path,
    resolved_chains: Sequence[Mapping[str, Any]] | None = None,
    resolved_options: Mapping[str, Any] | None = None,
    resolved_soft_inputs: Mapping[str, Any] | None = None,
) -> PreparedPrediction:
    """Build the mufold job for a ``PredictionJobInput``.

    The fold service resolves chain IDs, options, and soft inputs when it accepts a job and passes them as
    ``resolved_*``. Without them, chain IDs come from the input or mufold's defaults, and options from the input.
    """
    job_input = _without_nulls(job_input)
    assembly = job_input["assembly"]
    components = assembly["components"]
    options = _without_nulls(resolved_options) if resolved_options is not None else job_input.get("options", {})
    resolved_ids: dict[int, Any] | None = None
    if resolved_chains is not None:
        resolved_ids = {int(group["component_index"]): group["chain_ids"] for group in resolved_chains}
        if len(resolved_chains) != len(components) or set(resolved_ids) != set(range(len(components))):
            raise ValueError("resolved_chains must list each assembly component exactly once")

    custom_by_code: dict[str, Component] = {}
    for custom in assembly.get("custom_components", []):
        code = custom["ccd_code"]
        if custom.get("smiles") is not None:
            custom_by_code[code] = Component.from_smiles(custom["smiles"], code=code)
        else:
            custom_by_code[code] = Component.from_cif(resolve_file(custom["file"]), code=code)

    def read_text(ref: str | None) -> str | None:
        return None if ref is None else resolve_file(ref).read_text(encoding="utf-8")

    entries: list[Protein | DNA | RNA | Ligand] = []
    soft_specs: list[tuple[int, Any, Any]] = []
    for index, comp in enumerate(components):
        if resolved_ids is not None:
            chains: dict[str, Any] = {"ids": resolved_ids[index]}
        else:
            chains = {"ids": comp.get("chain_ids"), "copies": comp.get("copies")}
        kind = comp["kind"]
        mods = [
            Modification(m["position"], custom_by_code.get(m["ccd_code"], m["ccd_code"]))
            for m in comp.get("modifications", [])
        ]
        msa = comp.get("msa") or {}
        if kind == "protein":
            entries.append(
                Protein(
                    comp["sequence"],
                    **chains,
                    modifications=mods,
                    cyclic=comp.get("cyclic", False),
                    unpaired_msa=read_text(msa.get("unpaired")),
                    paired_msa=read_text(msa.get("paired")),
                    templates=[_template(tpl, resolve_file) for tpl in comp.get("templates", [])],
                )
            )
            if soft := comp.get("soft_sequence"):
                probabilities = (
                    _soft_probabilities(resolve_file(soft["probabilities_file"]))
                    if soft.get("probabilities_file")
                    else soft["probabilities"]
                )
                soft_specs.append((index, probabilities, soft.get("positions")))
        elif kind == "dna":
            entries.append(DNA(comp["sequence"], **chains, modifications=mods, cyclic=comp.get("cyclic", False)))
        elif kind == "rna":
            entries.append(
                RNA(
                    comp["sequence"],
                    **chains,
                    modifications=mods,
                    cyclic=comp.get("cyclic", False),
                    unpaired_msa=read_text(msa.get("unpaired")),
                )
            )
        elif kind == "ligand":
            if comp.get("smiles") is not None:
                entries.append(Ligand(smiles=comp["smiles"], **chains))
            else:
                ccd = [custom_by_code.get(code, code) for code in comp["ccd_codes"]]
                entries.append(Ligand(ccd, **chains, branched=comp.get("branched", False)))
        else:
            raise ValueError(f"unsupported component kind: {kind}")

    bonds = [
        Bond(
            (b["atom1"]["chain_id"], int(b["atom1"]["residue"]), b["atom1"]["atom_name"]),
            (b["atom2"]["chain_id"], int(b["atom2"]["residue"]), b["atom2"]["atom_name"]),
        )
        for b in assembly.get("bonds", [])
    ]
    job = Job(name=name, sequences=entries, bonds=bonds)
    # Soft sequences apply to every chain of their component, including chain IDs mufold assigns.
    chain_ids = resolved_chain_ids(job) if soft_specs else []
    soft_sequences = [
        SoftSequence(chain_id, probabilities, positions=positions)
        for index, probabilities, positions in soft_specs
        for chain_id in chain_ids[index]
    ]
    atom_topology = _without_nulls(resolved_soft_inputs or {}).get("atom_topology") or options.get("atom_topology")
    return PreparedPrediction(
        model=str(job_input["model"]),
        job=job,
        seed=int(options.get("seed", 0)),
        recycling_steps=_optional_int(options.get("recycling_steps")),
        sampling_steps=_optional_int(options.get("sampling_steps")),
        num_samples=_optional_int(options.get("num_samples")),
        soft_inputs=SoftInputs(soft_sequences, atom_topology=atom_topology or "argmax") if soft_sequences else None,
    )


def write_result(
    prediction: StructurePrediction,
    directory: Path,
    *,
    name: str,
    output: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ranked samples to ``directory`` and return the ``PredictionResult`` with ``file://`` URLs.

    Files are named by rank: ``a0001.cif`` (or ``.bcif``), ``a0001_pae.npz``, …, and ``distogram.npz``. ``output``
    is the job input's ``output`` options.
    """
    output = _without_nulls(output or {})
    binary = output.get("structure_format", "mmcif") == "bcif"
    write_structure = write_bcif if binary else write_cif
    include_confidence = output.get("include_confidence_arrays", True)

    all_samples = prediction.samples()
    samples: list[dict[str, Any]] = []
    for rank, position in enumerate(np.asarray(prediction.ranking)):
        sample = all_samples[int(position)]
        prefix = sample_prefix(rank)
        structure = directory / f"{prefix}{'.bcif' if binary else '.cif'}"
        write_structure(sample.atoms, structure, name=f"{name}_{prefix}", components=sample.components or None)
        entry: dict[str, Any] = {"rank": rank}
        if sample.atom_plddt is not None and (mean_plddt := _bounded(sample.atom_plddt.mean(), 100.0)) is not None:
            entry["mean_plddt"] = mean_plddt
        if sample.chain_plddt is not None:
            chain_plddt = {
                str(chain): value
                for chain, raw in sample.chain_plddt.items()
                if (value := _bounded(raw, 100.0)) is not None
            }
            if chain_plddt:
                entry["chain_plddt"] = chain_plddt
        if (ptm := _bounded(sample.ptm, 1.0)) is not None:
            entry["ptm"] = ptm
        if (iptm := _bounded(sample.iptm, 1.0)) is not None:
            entry["iptm"] = iptm
        if sample.chain_pair_min_pae is not None:
            pair_pae = {
                str(c1): {str(c2): max(0.0, float(v)) for c2, v in row.items() if math.isfinite(float(v))}
                for c1, row in sample.chain_pair_min_pae.items()
            }
            if pair_pae := {c1: row for c1, row in pair_pae.items() if row}:
                entry["chain_pair_min_pae"] = pair_pae
        entry["structure"] = {"url": file_uri(structure)}
        if include_confidence and any(a is not None for a in (sample.pae, sample.token_plddt, sample.atom_plddt)):
            confidence = directory / f"{prefix}_pae.npz"
            write_confidence(sample, confidence)
            entry["confidence"] = {"url": file_uri(confidence)}
        samples.append(entry)

    result: dict[str, Any] = {"samples": samples}
    if output.get("include_distogram", False) and (dist := prediction.distogram_distribution) is not None:
        path = directory / "distogram.npz"
        write_distogram(dist, path)
        result["distogram"] = {"url": file_uri(path)}
    return result


def _template(spec: Mapping[str, Any], resolve_file: FileResolver) -> Template:
    # The worker saves inputs under their uploaded names, so the extension gives the format.
    path = resolve_file(spec["file"])
    # Same rule as Template.from_file: the last extension, after an optional .gz.
    suffixes = [suffix.lower() for suffix in path.suffixes]
    if suffixes[-1:] == [".gz"]:
        suffixes.pop()
    if not suffixes or suffixes[-1] not in _STRUCTURE_SUFFIXES:
        raise ValueError(f"template file {path.name!r} must be named .cif, .mmcif, .bcif, or .pdb (optionally .gz)")
    residue_map = (
        # API positions are 1-based like every other query position; Template wants 0-based indices.
        {int(r["template_residue"]): int(r["position"]) - 1 for r in spec["residue_map"]}
        if spec.get("residue_map")
        else None
    )
    return Template.from_file(
        path,
        spec["template_chain_id"],
        residue_map=residue_map,
        use_author_fields=spec.get("numbering", "author") == "author",
    )


def _soft_probabilities(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        if "probabilities" in data.files:
            return np.asarray(data["probabilities"])
        if len(data.files) == 1:
            return np.asarray(data[data.files[0]])
    raise ValueError("NPZ archive must contain a 'probabilities' array or a single array")


def _without_nulls(value: Any) -> Any:
    """Treat null members as absent, so their defaults apply instead of a crash or a different setting."""
    if isinstance(value, Mapping):
        return {key: _without_nulls(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_without_nulls(item) for item in value]
    return value


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _bounded(value: Any, upper: float) -> float | None:
    if value is None or not math.isfinite(f := float(value)):
        return None
    return max(0.0, min(upper, f))
