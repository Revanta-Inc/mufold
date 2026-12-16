"""Pydantic v2 schemas for CLI ``run.yaml`` and ``result.yaml``: the fold API's ``PredictionJobInput`` and
``PredictionJob`` (the subset the CLI uses), so either document is valid as the API's request or response.

Local files are referenced by URLs relative to the run folder (``a0001.cif``) where the API uses artifact file
IDs and URLs. Job inputs are strict;
job documents ignore fields the CLI does not know, so a newer API keeps working with this CLI.
"""

import os
import uuid
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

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
    model_config = ConfigDict(extra="forbid")

    def document(self) -> dict[str, Any]:
        """The JSON document, as the API sends and receives it."""
        return self.model_dump(mode="json", exclude_none=True)

    def write_yaml(self, path: Path) -> None:
        write_document(self.document(), path)


class _Response(_Schema):
    model_config = ConfigDict(extra="ignore")


class ProteinMsa(_Schema):
    unpaired: str | None = Field(default=None, min_length=1)
    paired: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _require_one(self) -> "ProteinMsa":
        if self.unpaired is None and self.paired is None:
            raise ValueError("msa must specify at least one of 'unpaired' or 'paired'")
        return self


class _Component(_Schema):
    ids: list[ChainId] | None = Field(default=None, min_length=1, validation_alias=AliasChoices("ids", "chain_ids"))
    copies: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validate_chains(self) -> "_Component":
        if self.ids is not None:
            if len(set(self.ids)) != len(self.ids):
                raise ValueError("ids must be unique")
            if self.copies is not None and self.copies != len(self.ids):
                raise ValueError("copies must equal the number of ids when both are set")
        return self


class ProteinComponent(_Component):
    kind: Literal["protein"] = "protein"
    sequence: str = Field(pattern=r"^[ARNDCQEGHILKMFPSTWYVX]+$")
    msa: ProteinMsa | None = None


class DnaComponent(_Component):
    kind: Literal["dna"] = "dna"
    sequence: str = Field(pattern=r"^[ATCGN]+$")


class RnaComponent(_Component):
    kind: Literal["rna"] = "rna"
    sequence: str = Field(pattern=r"^[AUCGN]+$")
    msa: ProteinMsa | None = None


class LigandComponent(_Component):
    kind: Literal["ligand"] = "ligand"
    smiles: str | None = Field(default=None, min_length=1)
    ccd_codes: list[str] | None = Field(default=None, min_length=1)
    branched: bool | None = None

    @model_validator(mode="after")
    def _validate_ligand(self) -> "LigandComponent":
        if (self.smiles is None) == (self.ccd_codes is None):
            raise ValueError("ligand must specify exactly one of 'smiles' or 'ccd_codes'")
        if self.branched and self.smiles is not None:
            raise ValueError("branched ligands require ccd_codes, not smiles")
        return self


type AssemblyComponent = Annotated[
    ProteinComponent | DnaComponent | RnaComponent | LigandComponent,
    Field(discriminator="kind"),
]


class Assembly(_Schema):
    components: list[AssemblyComponent] = Field(min_length=1)


class PredictionOptions(_Schema):
    seed: int = Field(default=0, ge=0, le=4_294_967_295)
    recycling_steps: int | None = Field(default=None, ge=0)
    sampling_steps: int | None = Field(default=None, ge=1)
    num_samples: int = Field(default=1, ge=1)


class PredictionOutputOptions(_Schema):
    structure_format: Literal["mmcif", "bcif"] = "bcif"
    include_confidence_arrays: bool = True


class PredictionJobInput(_Schema):
    """Run configuration serialized to ``run.yaml``."""

    kind: Literal["prediction"] = "prediction"
    model: str = Field(min_length=1)
    assembly: Assembly
    options: PredictionOptions = Field(default_factory=PredictionOptions)
    output: PredictionOutputOptions = Field(default_factory=PredictionOutputOptions)
    metadata: JobMetadata | None = None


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
    ids: list[ChainId] = Field(min_length=1, validation_alias=AliasChoices("ids", "chain_ids"))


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
    plddt: float | None = Field(default=None, ge=0.0, le=100.0, validation_alias=AliasChoices("mean_plddt", "plddt"))
    chain_plddt: dict[ChainId, float] | None = None
    chain_pair_min_pae: dict[ChainId, dict[ChainId, float]] | None = None
    ptm: float | None = Field(default=None, ge=0.0, le=1.0)
    iptm: float | None = Field(default=None, ge=0.0, le=1.0)
    min_ipsae: float | None = Field(default=None, ge=0.0, le=1.0)
    chains: dict[str, ChainScores] | None = None
    chain_pairs: dict[str, dict[str, ChainPairScores]] | None = None
    structure: JobFile
    confidence: JobFile | None = None


class PredictionResult(_Response):
    samples: list[PredictionSample]
    distogram: JobFile | None = None


class PredictionJob(_Response):
    """Run status and outputs serialized to ``result.yaml``."""

    id: str = Field(min_length=1, description="The job ID, or the run folder name for local runs.")
    kind: Literal["prediction"] = "prediction"
    status: Literal["queued", "running", "succeeded", "failed", "canceled"]
    model: str = Field(min_length=1)
    metadata: JobMetadata | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error: JobError | None = None
    resolved_chains: list[ResolvedChainGroup]
    resolved_options: ResolvedOptions
    result: PredictionResult | None = None
