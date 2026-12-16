"""Portable Mu Fold documents. File references can also be local URLs in a run folder."""

import os
import uuid
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from mufold.job import Assembly as LocalAssembly

    type AssemblyInput = Assembly | LocalAssembly | Mapping[str, Any]


ChainId = Annotated[str, Field(min_length=1, max_length=16, pattern=r"^[A-Za-z0-9]+$")]
MAX_METADATA_ENTRIES = 16
JobMetadata = Annotated[
    dict[Annotated[str, Field(min_length=1, max_length=64)], Annotated[str, Field(max_length=256)]],
    Field(max_length=MAX_METADATA_ENTRIES),
]


def write_document(document: Mapping[str, Any], path: Path) -> None:
    """Write a JSON document as YAML, keeping its field order.

    The YAML is written beside ``path`` and renamed over it, so a reader sees the previous document or the new one,
    never part of one.
    """
    import yaml

    text = yaml.safe_dump(dict(document), sort_keys=False, allow_unicode=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        # Created with the permissions write_text would give it; tempfile's files are readable by the owner only.
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666), "w", encoding="utf-8") as file:
            file.write(text)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    def document(self) -> dict[str, Any]:
        """The JSON document, as the API sends and receives it."""
        return self.model_dump(mode="json", exclude_none=True)

    def write_yaml(self, path: Path) -> None:
        write_document(self.document(), path)


class _Response(_Schema):
    model_config = ConfigDict(extra="ignore", strict=False)


class ProteinMsa(_Schema):
    unpaired: str | None = Field(default=None, min_length=1)
    paired: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _require_one(self) -> "ProteinMsa":
        if self.unpaired is None and self.paired is None:
            raise ValueError("msa must specify at least one of 'unpaired' or 'paired'")
        return self


CcdCode = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,15}$")]
Printable = Annotated[str, Field(pattern=r"^[!-~]{1,16}$")]
Position = Annotated[int, Field(ge=1, le=4096)]
FileRef = Annotated[str, Field(min_length=1)]
Smiles = Annotated[str, Field(min_length=1, max_length=4096)]
Topology = Literal["argmax", "base_sequence"]


class Modification(_Schema):
    position: Position
    ccd_code: CcdCode


class ResidueMapping(_Schema):
    template_residue: int
    position: Position


class Template(_Schema):
    file: FileRef
    template_chain_id: Printable
    residue_map: list[ResidueMapping] | None = Field(default=None, min_length=1, max_length=4096)
    numbering: Literal["author", "label"] = "author"


AminoAcid = Annotated[str, Field(pattern=r"^[ARNDCQEGHILKMFPSTWYV]$")]
ProbabilityRow = Annotated[dict[AminoAcid, Annotated[float, Field(ge=0, le=1)]], Field(min_length=1)]


class SoftSequence(_Schema):
    positions: list[Position] | None = Field(default=None, min_length=1, max_length=4096)
    probabilities: list[ProbabilityRow] | None = Field(default=None, min_length=1, max_length=4096)
    probabilities_file: FileRef | None = None

    @model_validator(mode="after")
    def _validate_rows(self) -> "SoftSequence":
        if (self.probabilities is None) == (self.probabilities_file is None):
            raise ValueError("supply exactly one of probabilities or probabilities_file")
        if self.positions and len(set(self.positions)) != len(self.positions):
            raise ValueError("soft positions must be distinct")
        if self.positions and self.probabilities and len(self.positions) != len(self.probabilities):
            raise ValueError("supply one probability row per position")
        if self.probabilities and any(abs(sum(row.values()) - 1) > 1e-3 for row in self.probabilities):
            raise ValueError("probability rows must sum to 1")
        return self


class _Component(_Schema):
    chain_ids: list[ChainId] | None = Field(default=None, min_length=1, max_length=64)
    copies: int | None = Field(default=None, ge=1, le=64)

    @model_validator(mode="after")
    def _validate_chains(self) -> "_Component":
        if self.chain_ids is not None:
            if len(set(self.chain_ids)) != len(self.chain_ids):
                raise ValueError("chain_ids must be unique")
            if self.copies is not None and self.copies != len(self.chain_ids):
                raise ValueError("copies must equal the number of chain_ids when both are set")
        return self


class _Polymer(_Component):
    modifications: list[Modification] = Field(default_factory=list, max_length=4096)
    cyclic: bool = False


class ProteinComponent(_Polymer):
    templates: list[Template] = Field(default_factory=list, max_length=16)
    soft_sequence: SoftSequence | None = None
    kind: Literal["protein"] = "protein"
    sequence: str = Field(max_length=4096, pattern=r"^[ARNDCQEGHILKMFPSTWYVX]+$")
    msa: ProteinMsa | None = None

    @model_validator(mode="after")
    def _soft_length(self) -> "ProteinComponent":
        if soft := self.soft_sequence:
            if soft.positions and max(soft.positions) > len(self.sequence):
                raise ValueError("soft position is outside the sequence")
            if not soft.positions and soft.probabilities and len(soft.probabilities) != len(self.sequence):
                raise ValueError("supply one probability row per residue")
        return self


class DnaComponent(_Polymer):
    kind: Literal["dna"] = "dna"
    sequence: str = Field(max_length=4096, pattern=r"^[ATCGN]+$")


class RnaMsa(_Schema):
    unpaired: FileRef


class RnaComponent(_Polymer):
    kind: Literal["rna"] = "rna"
    sequence: str = Field(max_length=4096, pattern=r"^[AUCGN]+$")
    msa: RnaMsa | None = None


class LigandComponent(_Component):
    kind: Literal["ligand"] = "ligand"
    smiles: Smiles | None = None
    ccd_codes: list[CcdCode] | None = Field(default=None, min_length=1, max_length=256)
    branched: bool = False

    @model_validator(mode="after")
    def _validate_ligand(self) -> "LigandComponent":
        if (self.smiles is None) == (self.ccd_codes is None):
            raise ValueError("ligand must specify exactly one of 'smiles' or 'ccd_codes'")
        if self.branched and len(self.ccd_codes or ()) < 2:
            raise ValueError("branched ligands require at least two ccd_codes")
        return self


type AssemblyComponent = Annotated[
    ProteinComponent | DnaComponent | RnaComponent | LigandComponent,
    Field(discriminator="kind"),
]


class CustomComponent(_Schema):
    ccd_code: CcdCode
    file: FileRef | None = None
    smiles: Smiles | None = None

    @model_validator(mode="after")
    def _source(self) -> "CustomComponent":
        if (self.file is None) == (self.smiles is None):
            raise ValueError("supply exactly one of file or smiles")
        return self


class AtomRef(_Schema):
    chain_id: ChainId
    residue: Position
    atom_name: Printable | None = None
    atom_map: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _selector(self) -> "AtomRef":
        if (self.atom_name is None) == (self.atom_map is None):
            raise ValueError("supply exactly one of atom_name or atom_map")
        if self.atom_map is not None and self.residue != 1:
            raise ValueError("atom_map requires residue 1")
        return self


class Bond(_Schema):
    atom1: AtomRef
    atom2: AtomRef


class Assembly(_Schema):
    components: list[AssemblyComponent] = Field(min_length=1, max_length=64)
    bonds: list[Bond] = Field(default_factory=list, max_length=1024)
    custom_components: list[CustomComponent] = Field(default_factory=list, max_length=64)

    @model_validator(mode="before")
    @classmethod
    def _from_memory(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return value
        from mufold.job import Assembly as LocalAssembly

        return value.document() if isinstance(value, LocalAssembly) else value

    @model_validator(mode="after")
    def _unique(self) -> "Assembly":
        chains = [cid for component in self.components for cid in component.chain_ids or ()]
        if len(chains) != len(set(chains)):
            raise ValueError("duplicate chain_id across components")
        if len({c.ccd_code for c in self.custom_components}) != len(self.custom_components):
            raise ValueError("duplicate custom component code")
        return self


class _Options(_Schema):
    seed: int = Field(default=0, ge=0, le=4_294_967_295)
    recycling_steps: int | None = Field(default=None, ge=0)
    sampling_steps: int | None = Field(default=None, ge=1)


class PredictionOptions(_Options):
    num_samples: int | None = Field(default=None, ge=1)
    atom_topology: Topology | None = None


class TrajectoryOptions(_Options):
    frame_interval_ps: int | None = Field(default=None, ge=1)
    num_frames: int | None = Field(default=None, ge=2)
    num_trajectories: int | None = Field(default=None, ge=1)


class TrajectoryOutputOptions(_Schema):
    structure_format: Literal["mmcif", "bcif"] = "mmcif"


class PredictionOutputOptions(TrajectoryOutputOptions):
    include_confidence_arrays: bool | None = None
    include_distogram: bool = False


class _JobInput(_Schema):
    model: str = Field(max_length=64, pattern=r"^[a-z0-9][a-z0-9._-]*(?::[a-z0-9][a-z0-9._-]*)?$")
    model_revision: str | None = Field(default=None, min_length=1, max_length=128)
    assembly: Assembly
    metadata: JobMetadata | None = None


class PredictionJobInput(_JobInput):
    kind: Literal["prediction"] = "prediction"
    options: PredictionOptions = Field(default_factory=PredictionOptions)
    output: PredictionOutputOptions = Field(default_factory=PredictionOutputOptions)

    if TYPE_CHECKING:
        # Pydantic infers the parsed field types, while callers can also supply an in-memory assembly.
        def __init__(
            self,
            *,
            model: str,
            assembly: AssemblyInput,
            kind: Literal["prediction"] = ...,
            model_revision: str | None = ...,
            options: PredictionOptions | Mapping[str, Any] = ...,
            output: PredictionOutputOptions | Mapping[str, Any] = ...,
            metadata: JobMetadata | None = ...,
        ) -> None: ...


class TrajectoryFileStart(_Schema):
    file: FileRef


class TrajectorySampleStart(_Schema):
    job: str = Field(pattern=r"^job-[0-9a-z]{26}$")
    sample: int = Field(default=0, ge=0)


class TrajectoryJobInput(_JobInput):
    kind: Literal["trajectory"] = "trajectory"
    start: TrajectoryFileStart | TrajectorySampleStart
    options: TrajectoryOptions = Field(default_factory=TrajectoryOptions)
    output: TrajectoryOutputOptions = Field(default_factory=TrajectoryOutputOptions)

    if TYPE_CHECKING:
        # Pydantic infers the parsed field types, while callers can also supply an in-memory assembly.
        def __init__(
            self,
            *,
            model: str,
            assembly: AssemblyInput,
            start: TrajectoryFileStart | TrajectorySampleStart | Mapping[str, Any],
            kind: Literal["trajectory"] = ...,
            model_revision: str | None = ...,
            options: TrajectoryOptions | Mapping[str, Any] = ...,
            output: TrajectoryOutputOptions | Mapping[str, Any] = ...,
            metadata: JobMetadata | None = ...,
        ) -> None: ...


type JobInput = Annotated[PredictionJobInput | TrajectoryJobInput, Field(discriminator="kind")]


class JobError(_Response):
    code: Literal["out_of_memory", "timeout", "numerical_instability", "execution_error", "internal_error"]
    message: str
    retryable: bool = False


class ResolvedOptions(_Response):
    seed: int = Field(ge=0, le=4_294_967_295)
    recycling_steps: int | None = Field(default=None, ge=0)
    sampling_steps: int | None = Field(default=None, ge=1)
    num_samples: int | None = Field(default=None, ge=1)


class ResolvedChainGroup(_Response):
    component_index: int = Field(ge=0)
    kind: Literal["protein", "dna", "rna", "ligand"]
    chain_ids: list[ChainId] = Field(min_length=1)


class JobFile(_Response):
    id: str | None = Field(default=None, description="Artifact file ID; absent for local files.")
    url: str = Field(min_length=1, description="Artifact URL, or a URL relative to the run folder for local files.")


class ChainScores(_Response):
    plddt: float | None = Field(default=None, ge=0.0, le=100.0)
    ptm: float | None = Field(default=None, ge=0.0, le=1.0)


class ChainPairScores(_Response):
    ipsae: float | None = Field(default=None, ge=0.0, le=1.0)
    iptm: float | None = Field(default=None, ge=0.0, le=1.0)
    min_pae: float | None = Field(default=None, ge=0.0)


class PredictionSample(_Response):
    rank: int = Field(ge=0)
    ranking_score: float | None = None
    mean_plddt: float | None = Field(default=None, ge=0, le=100, validation_alias=AliasChoices("mean_plddt", "plddt"))
    chain_plddt: dict[ChainId, Annotated[float, Field(ge=0, le=100)]] | None = None
    chain_pair_min_pae: dict[ChainId, dict[ChainId, Annotated[float, Field(ge=0)]]] | None = None
    ptm: float | None = Field(default=None, ge=0.0, le=1.0)
    iptm: float | None = Field(default=None, ge=0.0, le=1.0)
    min_ipsae: float | None = Field(default=None, ge=0.0, le=1.0)
    chains: dict[str, ChainScores] | None = None
    chain_pairs: dict[str, dict[str, ChainPairScores]] | None = None
    structure: JobFile
    confidence: JobFile | None = None

    @property
    def plddt(self) -> float | None:
        return self.mean_plddt

    @model_validator(mode="after")
    def _legacy_scores(self) -> "PredictionSample":
        if self.chain_plddt is None and self.chains:
            self.chain_plddt = {k: v.plddt for k, v in self.chains.items() if v.plddt is not None} or None
        if self.chain_pair_min_pae is None and self.chain_pairs:
            pairs = {
                a: {b: v.min_pae for b, v in row.items() if v.min_pae is not None}
                for a, row in self.chain_pairs.items()
            }
            self.chain_pair_min_pae = {a: row for a, row in pairs.items() if row} or None
        return self


class PredictionResult(_Response):
    samples: list[PredictionSample]
    distogram: JobFile | None = None


class _Job(_Response):
    """Run status and outputs serialized to ``result.yaml``."""

    id: str = Field(min_length=1, description="The job ID, or the run folder name for local runs.")
    created_by: str | None = None
    batch_id: str | None = None
    model_revision: str | None = None
    scores: dict[str, float] | None = None
    status: Literal["queued", "running", "succeeded", "failed", "canceled"]
    model: str = Field(min_length=1)
    metadata: JobMetadata | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error: JobError | None = None
    resolved_chains: list[ResolvedChainGroup]


class RoundedResidue(_Response):
    chain_id: ChainId
    position: Position
    amino_acid: AminoAcid


class ResolvedSoftInputs(_Response):
    atom_topology: Topology
    rounded_residues: list[RoundedResidue]


class PredictionJob(_Job):
    kind: Literal["prediction"] = "prediction"
    input: PredictionJobInput | None = None
    resolved_soft_inputs: ResolvedSoftInputs | None = None
    resolved_options: ResolvedOptions
    result: PredictionResult | None = None


class ResolvedTrajectoryOptions(_Response):
    seed: int
    recycling_steps: int | None = None
    sampling_steps: int | None = None
    frame_interval_ps: int = Field(ge=1)
    num_frames: int = Field(ge=2)
    num_trajectories: int = Field(ge=1)


class Frame(_Response):
    time_ps: float = Field(ge=0)
    physical: bool | None = None


class Trajectory(_Response):
    structure: JobFile
    frames: list[Frame] = Field(min_length=1)


class TrajectoryResult(_Response):
    trajectories: list[Trajectory]


class TrajectoryJob(_Job):
    kind: Literal["trajectory"] = "trajectory"
    input: TrajectoryJobInput
    resolved_options: ResolvedTrajectoryOptions
    result: TrajectoryResult | None = None


type Job = Annotated[PredictionJob | TrajectoryJob, Field(discriminator="kind")]
