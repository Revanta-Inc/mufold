"""Pydantic v2 schemas for CLI ``run.yaml`` and ``result.yaml`` (subset of ``fold.openapi.yaml``)."""

import json
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mufold.job import Job, Protein

ChainId = Annotated[str, Field(min_length=1, max_length=16, pattern=r"^[A-Za-z0-9]+$")]


def to_plain_json(value: Any) -> Any:
    """Convert NumPy scalars/arrays into plain YAML-safe Python objects."""
    return json.loads(json.dumps(value, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    def write_yaml(self, path: Path) -> None:
        data = self.model_dump(mode="json", exclude_none=True)
        path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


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
    source: str | None = None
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

    def to_mufold_job(self, *, name: str) -> Job:
        entries = tuple(Protein(c.sequence, ids=c.chain_ids, copies=c.copies) for c in self.assembly.components)
        return Job(name=name, sequences=entries)


class JobError(_Schema):
    code: Literal["out_of_memory", "timeout", "numerical_instability", "execution_error", "internal_error"]
    message: str
    retryable: bool = False


class ResolvedChainGroup(_Schema):
    component_index: int = Field(ge=0)
    kind: Literal["protein", "dna", "rna", "ligand"]
    chain_ids: list[ChainId] = Field(min_length=1)


class PredictionSample(_Schema):
    rank: int = Field(ge=0)
    mean_plddt: float | None = Field(default=None, ge=0.0, le=100.0)
    chain_plddt: dict[str, float] | None = None
    ptm: float | None = Field(default=None, ge=0.0, le=1.0)
    iptm: float | None = Field(default=None, ge=0.0, le=1.0)
    chain_pair_min_pae: dict[str, dict[str, float]] | None = None
    native: dict[str, Any] | None = None
    structure: str = Field(min_length=1)
    confidence: str | None = None


class PredictionJob(_Schema):
    """Run status and outputs serialized to ``result.yaml``."""

    id: str = Field(min_length=1)
    kind: Literal["prediction"] = "prediction"
    status: Literal["queued", "running", "succeeded", "failed", "canceled"]
    model: str = Field(min_length=1)
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error: JobError | None = None
    resolved_chains: list[ResolvedChainGroup]
    resolved_options: PredictionOptions
    samples: list[PredictionSample] = Field(default_factory=list)
