"""Pydantic v2 schemas for CLI ``run.yaml`` and ``result.yaml``: the fold API's ``PredictionJobInput`` and
``PredictionJob`` (the subset the CLI writes), so either document is valid as the API's request or response.

Local files are referenced by ``file://`` URIs where the API uses artifact file IDs and URLs.
"""

from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ChainId = Annotated[str, Field(min_length=1, max_length=16, pattern=r"^[A-Za-z0-9]+$")]
MAX_METADATA_ENTRIES = 16
JobMetadata = Annotated[
    dict[Annotated[str, Field(min_length=1, max_length=64)], Annotated[str, Field(max_length=256)]],
    Field(max_length=MAX_METADATA_ENTRIES),
]


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    def document(self) -> dict[str, Any]:
        """The JSON document, as the API sends and receives it."""
        return self.model_dump(mode="json", exclude_none=True)

    def write_yaml(self, path: Path) -> None:
        path.write_text(yaml.safe_dump(self.document(), sort_keys=False, allow_unicode=True), encoding="utf-8")


class ProteinMsa(_Schema):
    unpaired: str | None = Field(default=None, min_length=1)
    paired: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _require_one(self) -> "ProteinMsa":
        if self.unpaired is None and self.paired is None:
            raise ValueError("msa must specify at least one of 'unpaired' or 'paired'")
        return self


class ProteinComponent(_Schema):
    kind: Literal["protein"] = "protein"
    sequence: str = Field(pattern=r"^[ARNDCQEGHILKMFPSTWYVX]+$")
    chain_ids: list[ChainId] | None = Field(default=None, min_length=1)
    copies: int | None = Field(default=None, ge=1)
    msa: ProteinMsa | None = None

    @model_validator(mode="after")
    def _validate_chains(self) -> "ProteinComponent":
        if self.chain_ids is not None:
            if len(set(self.chain_ids)) != len(self.chain_ids):
                raise ValueError("chain_ids must be unique")
            if self.copies is not None and self.copies != len(self.chain_ids):
                raise ValueError("copies must equal the number of chain_ids when both are set")
        return self


class Assembly(_Schema):
    components: list[ProteinComponent] = Field(min_length=1)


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


class JobError(_Schema):
    code: Literal["out_of_memory", "timeout", "numerical_instability", "execution_error", "internal_error"]
    message: str
    retryable: bool = False


class ResolvedChainGroup(_Schema):
    component_index: int = Field(ge=0)
    kind: Literal["protein", "dna", "rna", "ligand"]
    chain_ids: list[ChainId] = Field(min_length=1)


class JobFile(_Schema):
    id: str | None = Field(default=None, description="Artifact file ID; absent for local files.")
    url: str = Field(min_length=1, description="Artifact URL, or a file:// URI for local files.")


class PredictionSample(_Schema):
    rank: int = Field(ge=0)
    mean_plddt: float | None = Field(default=None, ge=0.0, le=100.0)
    chain_plddt: dict[str, float] | None = None
    ptm: float | None = Field(default=None, ge=0.0, le=1.0)
    iptm: float | None = Field(default=None, ge=0.0, le=1.0)
    chain_pair_min_pae: dict[str, dict[str, float]] | None = None
    structure: JobFile
    confidence: JobFile | None = None


class PredictionResult(_Schema):
    samples: list[PredictionSample]
    distogram: JobFile | None = None


class PredictionJob(_Schema):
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
    resolved_options: PredictionOptions
    result: PredictionResult | None = None
