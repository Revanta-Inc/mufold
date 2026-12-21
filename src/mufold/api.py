"""Prepare, run and write predictions for the Mu Jobs API and the CLI.

The worker and ``mufold predict`` share the same model registry and result format. A file reference can be
an artifact ID resolved by the caller, a relative URL or a ``file://`` URI.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote, unquote, urlsplit
from urllib.request import url2pathname

import numpy as np

from mufold.ccd import Component
from mufold.cif import write_bcif, write_cif
from mufold.job import DNA, RNA, Assembly, AtomRef, Bond, Ligand, Modification, Protein, resolved_chain_ids
from mufold.output import sample_scores, write_confidence, write_distogram
from mufold.prediction import StructurePrediction
from mufold.registry import DEFAULT_MODEL, MODELS, LoadedModel, ModelSpec, resolve_model, run_predict, start_load
from mufold.soft import SoftInputs, SoftSequence
from mufold.templates import Template

__all__ = [
    "DEFAULT_MODEL",
    "MODELS",
    "FileResolver",
    "LoadedModel",
    "ModelSpec",
    "PreparedPrediction",
    "file_path",
    "file_uri",
    "prepare_prediction",
    "resolve_model",
    "run_predict",
    "sample_prefix",
    "sample_scores",
    "start_load",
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
    job: Assembly
    seed: int
    recycling_steps: int | None
    sampling_steps: int | None
    num_samples: int | None
    soft_inputs: SoftInputs | None


def prepare_prediction(
    job_input: Mapping[str, Any],
    *,
    name: str = "prediction",
    resolve_file: FileResolver = file_path,
    resolved_chains: Sequence[Mapping[str, Any]] | None = None,
    resolved_options: Mapping[str, Any] | None = None,
    resolved_soft_inputs: Mapping[str, Any] | None = None,
) -> PreparedPrediction:
    """Resolve a ``PredictionJobInput`` into an assembly and prediction options.

    The fold service resolves chain IDs, options, and soft inputs when it accepts a job and passes them as
    ``resolved_*``. Without them, chain IDs come from the input or mufold's defaults, and options from the input.
    """
    job_input = _without_nulls(job_input)
    assembly = job_input["assembly"]
    components = assembly["components"]
    options = _without_nulls(resolved_options) if resolved_options is not None else job_input.get("options", {})
    resolved_ids: dict[int, Any] | None = None
    if resolved_chains is not None:
        resolved_ids = {int(group["component_index"]): group["ids"] for group in resolved_chains}
        if len(resolved_chains) != len(components) or set(resolved_ids) != set(range(len(components))):
            raise ValueError(f"{name}: resolved_chains must list each assembly component exactly once")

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
            chains = {"ids": comp.get("ids"), "copies": comp.get("copies")}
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

    def atom(ref: Mapping[str, Any]) -> AtomRef:
        if ("atom_name" in ref) == ("atom_map" in ref):
            raise ValueError("supply exactly one of atom_name or atom_map")
        return ref["chain_id"], int(ref["residue"]), ref["atom_name"] if "atom_name" in ref else int(ref["atom_map"])

    bonds = [Bond(atom(b["atom1"]), atom(b["atom2"])) for b in assembly.get("bonds", [])]
    job = Assembly(components=entries, bonds=bonds)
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
    base: Path | None = None,
) -> dict[str, Any]:
    """Write ranked samples to ``directory`` and return the ``PredictionResult`` with ``file://`` URLs, or URLs
    relative to the folder ``base``.

    Structures default to BinaryCIF (``a0001.bcif``), with ``a0001_pae.npz`` for confidence arrays.
    The optional ``distogram.npz`` stores distance-bin probabilities.
    """
    output = _without_nulls(output or {})
    binary = output.get("structure_format", "bcif") == "bcif"
    write_structure = write_bcif if binary else write_cif
    include_confidence = output.get("include_confidence_arrays", True)

    all_samples = prediction.samples()
    samples: list[dict[str, Any]] = []
    for rank, position in enumerate(np.asarray(prediction.ranking)):
        sample = all_samples[int(position)]
        prefix = sample_prefix(rank)
        structure = directory / f"{prefix}{'.bcif' if binary else '.cif'}"
        write_structure(sample.atoms, structure, name=f"{name}_{prefix}", components=sample.components or None)
        entry: dict[str, Any] = {"rank": rank, **sample_scores(sample)}
        entry["structure"] = {"url": file_uri(structure, base)}
        if include_confidence and any(a is not None for a in (sample.pae, sample.plddt_token, sample.plddt_atom)):
            confidence = directory / f"{prefix}_pae.npz"
            write_confidence(sample, confidence)
            entry["confidence"] = {"url": file_uri(confidence, base)}
        samples.append(entry)

    result: dict[str, Any] = {"samples": samples}
    if output.get("include_distogram", False) and (dist := prediction.distogram_distribution) is not None:
        path = directory / "distogram.npz"
        write_distogram(dist, path, probabilities=True)
        result["distogram"] = {"url": file_uri(path, base)}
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
    raw_map = spec.get("residue_map")
    residue_map: dict[int, int] | None = None
    if raw_map:
        residue_map = {int(r["template_residue"]): int(r["position"]) for r in raw_map}
        if len(residue_map) != len(raw_map):
            raise ValueError("template residue_map lists the same template_residue more than once")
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
