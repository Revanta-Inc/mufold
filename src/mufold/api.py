"""Mu jobs API documents: build a mufold job from a ``PredictionJobInput`` and write its ``PredictionResult``.

The fold worker and ``mufold predict`` both go through this module, so a job is read and its files are written the
same way wherever it runs. File references in documents are artifact file IDs, which the caller resolves to local
paths, or ``file://`` URIs.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, unquote, urlsplit
from urllib.request import url2pathname

import numpy as np

from mufold.ccd import Component
from mufold.cif import write_bcif, write_cif
from mufold.job import DNA, RNA, Assembly, AtomRef, Bond, Ligand, Modification, Protein, resolved_chain_ids
from mufold.output import sample_mean_plddt, write_confidence, write_distogram
from mufold.prediction import Sample, StructurePrediction
from mufold.soft import SoftInputs, SoftSequence
from mufold.templates import Template

if TYPE_CHECKING:
    from mufold.nn.kernels import TriangleKernel
    from mufold.nn.precision import Precision
    from mufold.schema import Assembly as AssemblyDocument
    from mufold.schema import PredictionJobInput

__all__ = [
    "FileResolver",
    "PreparedPrediction",
    "file_path",
    "file_uri",
    "predict",
    "prepare_assembly",
    "prepare_prediction",
    "sample_prefix",
    "sample_scores",
    "write_result",
]

type FileResolver = Callable[[str], Path]

_STRUCTURE_SUFFIXES = frozenset({".cif", ".mmcif", ".bcif", ".pdb"})


def file_uri(path: Path, base: Path | None = None) -> str:
    """``path`` as a ``file://`` URI, or as a URL relative to the folder ``base``. ``mufold predict`` writes URLs
    relative to the run folder, which holds its documents, such as ``a0001.cif``, so the folder can move."""
    if base is None:
        return path.resolve().as_uri()
    return quote(path.resolve().relative_to(base.resolve()).as_posix())


def file_path(ref: str, base: Path | None = None) -> Path:
    """Resolve a ``file://`` URI, or a URL relative to the folder ``base``; the file resolver for documents written
    by ``mufold predict``."""
    parts = urlsplit(ref)
    if parts.scheme == "file" and parts.netloc in ("", "localhost") and parts.path.startswith("/"):
        return Path(url2pathname(parts.path))
    relative = parts.path and not (parts.scheme or parts.netloc or parts.query or parts.fragment)
    if base is None or not relative or parts.path.startswith("/"):
        raise ValueError(f"expected a file:// URI{' or a relative URL' if base else ''}, got {ref!r}")
    return base.joinpath(*PurePosixPath(unquote(parts.path)).parts)


def sample_prefix(rank: int) -> str:
    """File name prefix of the sample at ``rank`` (0 is the best): ``a0001``, ``a0002``, …"""
    return f"a{rank + 1:04d}"


@dataclass(frozen=True, slots=True)
class PreparedPrediction:
    """A ``PredictionJobInput`` resolved into the arguments of a prediction."""

    model: str
    assembly: Assembly
    seed: int
    recycling_steps: int | None
    sampling_steps: int | None
    num_samples: int | None
    soft_inputs: SoftInputs | None

    @property
    def job(self) -> Assembly:
        return self.assembly


def prepare_prediction(
    job_input: "Mapping[str, Any] | PredictionJobInput",
    *,
    name: str = "assembly",
    resolve_file: FileResolver = file_path,
    resolved_chains: Sequence[Mapping[str, Any]] | None = None,
    resolved_options: Mapping[str, Any] | None = None,
    resolved_soft_inputs: Mapping[str, Any] | None = None,
) -> PreparedPrediction:
    """Build the mufold job for a ``PredictionJobInput``.

    The fold service resolves chain IDs, options, and soft inputs when it accepts a job and passes them as
    ``resolved_*``. Without them, chain IDs come from the input or mufold's defaults, and options from the input.
    """
    if not isinstance(job_input, Mapping):
        job_input = job_input.document()
    doc = _without_nulls(job_input)
    if doc.get("kind", "prediction") != "prediction":
        raise ValueError("prepare_prediction requires a prediction input")
    assembly = prepare_assembly(doc["assembly"], name=name, resolve_file=resolve_file, resolved_chains=resolved_chains)
    options = _without_nulls(resolved_options) if resolved_options is not None else doc.get("options", {})
    topology = _without_nulls(resolved_soft_inputs or {}).get("atom_topology") or options.get("atom_topology")
    soft_sequences = []
    for entry, ids in zip(assembly.components, resolved_chain_ids(assembly), strict=True):
        if not isinstance(entry, Protein) or entry.soft_sequence is None:
            continue
        soft = entry.soft_sequence
        probabilities = (
            _soft_probabilities(resolve_file(soft["probabilities_file"]))
            if "probabilities_file" in soft
            else soft["probabilities"]
        )
        soft_sequences.extend(SoftSequence(cid, probabilities, positions=soft.get("positions")) for cid in ids)
    return PreparedPrediction(
        model=str(doc["model"]),
        assembly=assembly,
        seed=int(options.get("seed", 0)),
        recycling_steps=_optional_int(options.get("recycling_steps")),
        sampling_steps=_optional_int(options.get("sampling_steps")),
        num_samples=_optional_int(options.get("num_samples")),
        soft_inputs=SoftInputs(soft_sequences, atom_topology=topology or "argmax") if soft_sequences else None,
    )


def prepare_assembly(
    assembly: "Mapping[str, Any] | AssemblyDocument",
    *,
    name: str = "assembly",
    resolve_file: FileResolver = file_path,
    resolved_chains: Sequence[Mapping[str, Any]] | None = None,
) -> Assembly:
    """Resolve the shared assembly of a prediction or trajectory."""
    if not isinstance(assembly, Mapping):
        assembly = assembly.document()
    components = assembly["components"]
    resolved_ids: dict[int, Any] | None = None
    if resolved_chains is not None:
        resolved_ids = {int(group["component_index"]): group["chain_ids"] for group in resolved_chains}
        if len(resolved_chains) != len(components) or set(resolved_ids) != set(range(len(components))):
            raise ValueError("resolved_chains must list each assembly component exactly once")

    custom_by_code: dict[str, Component] = {}
    for custom in assembly.get("custom_components", []):
        code = custom["ccd_code"]
        if code in custom_by_code:
            raise ValueError(f"duplicate custom component {code!r}")
        if custom.get("smiles") is not None:
            custom_by_code[code] = Component.from_smiles(custom["smiles"], code=code)
        else:
            custom_by_code[code] = Component.from_cif(resolve_file(custom["file"]), code=code)

    def read_text(ref: str | None) -> str | None:
        return None if ref is None else resolve_file(ref).read_text(encoding="utf-8")

    entries: list[Protein | DNA | RNA | Ligand] = []
    for index, comp in enumerate(components):
        if resolved_ids is not None:
            chains: dict[str, Any] = {"chain_ids": resolved_ids[index]}
        else:
            chains = {"chain_ids": comp.get("chain_ids"), "copies": comp.get("copies")}
        kind = comp["kind"]
        mods = [Modification(m["position"], ccd_code=m["ccd_code"]) for m in comp.get("modifications", [])]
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
                    soft_sequence=comp.get("soft_sequence"),
                    templates=[_template(tpl, resolve_file) for tpl in comp.get("templates", [])],
                )
            )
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
            entries.append(
                Ligand(
                    ccd_codes=comp.get("ccd_codes"),
                    smiles=comp.get("smiles"),
                    **chains,
                    branched=comp.get("branched", False),
                )
            )
        else:
            raise ValueError(f"unsupported component kind: {kind}")

    bonds = [Bond(AtomRef(**b["atom1"]), AtomRef(**b["atom2"])) for b in assembly.get("bonds", [])]
    return Assembly(name=name, components=entries, bonds=bonds, custom_components=tuple(custom_by_code.values()))


def predict(
    job_input: "PredictionJobInput",
    *,
    resolve_file: FileResolver = file_path,
    directory: str | Path | None = None,
    weights: str | Path | None = None,
    kernel: "TriangleKernel" = "auto",
    precision: "Precision | None" = None,
) -> StructurePrediction:
    """Run a prediction locally and optionally write ranked files using the request's output settings."""
    from mufold.cli.models import resolve_model, run_predict, start_load

    if job_input.model_revision is not None:
        raise ValueError("model_revision requires the hosted model catalog and cannot be verified locally")
    name = (job_input.metadata or {}).get("name", "assembly")
    prepared = prepare_prediction(job_input, name=name, resolve_file=resolve_file)
    with start_load(resolve_model(prepared.model), weights=weights, precision=precision) as loaded:
        prediction = run_predict(
            loaded,
            prepared.assembly,
            key=prepared.seed,
            recycling_steps=prepared.recycling_steps,
            sampling_steps=prepared.sampling_steps,
            num_samples=prepared.num_samples,
            soft_inputs=prepared.soft_inputs,
            kernel=kernel,
            precision=precision,
            unload_esmc=True,
        )
    if directory is not None:
        directory = Path(directory)
        directory.mkdir(exist_ok=True, parents=True)
        write_result(prediction, directory, name=name, output=job_input.output.document())
    return prediction


def write_result(
    prediction: StructurePrediction,
    directory: Path,
    *,
    name: str,
    output: Mapping[str, Any] | None = None,
    base: Path | None = None,
) -> dict[str, Any]:
    """Write ranked samples to ``directory`` and return the ``PredictionResult`` with ``file://`` URLs, or URLs
    relative to the folder ``base``.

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
        entry: dict[str, Any] = {"rank": rank, **sample_scores(sample, include_local=True)}
        entry["structure"] = {"url": file_uri(structure, base)}
        if include_confidence and any(a is not None for a in (sample.pae, sample.plddt_token, sample.plddt_atom)):
            confidence = directory / f"{prefix}_pae.npz"
            write_confidence(sample, confidence)
            entry["confidence"] = {"url": file_uri(confidence, base)}
        samples.append(entry)

    result: dict[str, Any] = {"samples": samples}
    if output.get("include_distogram", False) and (dist := prediction.distogram_distribution) is not None:
        path = directory / "distogram.npz"
        write_distogram(dist, path)
        result["distogram"] = {"url": file_uri(path, base)}
    return result


def sample_scores(sample: Sample, *, include_local: bool = False) -> dict[str, Any]:
    """Fold API scores, optionally including the additional metrics available in local runs."""
    scores: dict[str, Any] = {}
    for name, value, upper in (
        ("mean_plddt", sample_mean_plddt(sample), 100.0),
        ("ptm", sample.ptm, 1.0),
        ("iptm", sample.iptm, 1.0),
    ):
        if (bounded := _bounded(value, upper)) is not None:
            scores[name] = bounded
    chain_plddt = {
        str(k): value
        for k, raw in (sample.chain_plddt or {}).items()
        if (value := _bounded(100.0 * raw, 100.0)) is not None
    }
    if chain_plddt:
        scores["chain_plddt"] = chain_plddt
    if (min_pae := sample.chain_pair_min_pae) is not None:
        scores["chain_pair_min_pae"] = {
            str(a): {str(b): value for b, raw in row.items() if (value := _bounded(raw, math.inf)) is not None}
            for a, row in min_pae.items()
        }
    if not include_local:
        return scores
    if sample.ranking_score is not None and math.isfinite(sample.ranking_score):
        scores["ranking_score"] = sample.ranking_score
    if (min_ipsae := _bounded(sample.min_ipsae, 1.0)) is not None:
        scores["min_ipsae"] = min_ipsae
    chains = {
        str(k): {"ptm": value}
        for k, raw in (sample.chain_ptm or {}).items()
        if (value := _bounded(raw, 1.0)) is not None
    }
    if chains:
        scores["chains"] = chains
    pairs: dict[str, dict[str, dict[str, float]]] = {}
    for name, table in (("ipsae", sample.chain_pair_ipsae), ("iptm", sample.chain_pair_iptm)):
        for aligned, row in (table or {}).items():
            for scored, raw in row.items():
                if aligned != scored and (bounded := _bounded(raw, 1.0)) is not None:
                    pairs.setdefault(str(aligned), {}).setdefault(str(scored), {})[name] = bounded
    if pairs:
        scores["chain_pairs"] = pairs
    return scores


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
        template_chain_id=spec["template_chain_id"],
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
