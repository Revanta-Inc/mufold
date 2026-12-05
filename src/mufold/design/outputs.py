from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Literal

import numpy as np

from mufold.alphabet import AMINO_ACIDS

if TYPE_CHECKING:
    from .structure import StructureOutput


@dataclass(frozen=True)
class OutputRequirements:
    """Required products, independent of a model's native head names."""

    distogram: bool = False
    backbone: bool = False
    coordinates: bool = False
    plddt: bool = False
    plddt_ca: bool = False
    plddt_contact_rep: bool = False
    pae: bool = False
    pae_logits: bool = False
    coordinate_gradients: bool = False
    ligand_context: bool = False
    sidechain_context: bool = False

    def __or__(self, other: "OutputRequirements") -> "OutputRequirements":
        return OutputRequirements(**{f.name: getattr(self, f.name) or getattr(other, f.name) for f in fields(self)})

    @property
    def confidence(self) -> bool:
        return self.plddt or self.plddt_ca or self.plddt_contact_rep or self.pae or self.pae_logits

    @property
    def structure(self) -> bool:
        return self.backbone or self.coordinates or self.ligand_context or self.sidechain_context or self.confidence


@dataclass(frozen=True)
class OutputConventions:
    """Meaning of shared outputs; adapters convert native units before export."""

    distogram_bins: Literal["centers", "representatives", "upper_edges"] = "representatives"
    plddt: Literal["token", "ca", "contact_rep", "unspecified"] = "unspecified"
    distance_unit: str = "angstrom"
    plddt_unit: str = "fraction"
    alphabet: str = AMINO_ACIDS
    backbone_atoms: tuple[str, ...] = ("N", "CA", "C", "O")

    def validate(self) -> None:
        if self.distance_unit != "angstrom" or self.plddt_unit != "fraction":
            raise ValueError("shared outputs require Angstrom distances and [0,1] pLDDT")
        if self.alphabet != AMINO_ACIDS or self.backbone_atoms != ("N", "CA", "C", "O"):
            raise ValueError("shared outputs require the canonical alphabet and N/CA/C/O backbone order")
        if self.distogram_bins not in ("centers", "representatives", "upper_edges"):
            raise ValueError("unknown distogram bin convention")
        if self.plddt not in ("token", "ca", "contact_rep", "unspecified"):
            raise ValueError("unknown pLDDT representative")


@dataclass(frozen=True)
class OutputCapabilities:
    outputs: OutputRequirements
    conventions: OutputConventions = OutputConventions()

    def validate(self, required: OutputRequirements) -> None:
        """Run at adapter construction, before compiling or evaluating a model."""
        self.conventions.validate()
        missing = [
            f.name
            for f in fields(required)
            if f.name != "coordinate_gradients" and getattr(required, f.name) and not getattr(self.outputs, f.name)
        ]
        if missing:
            raise ValueError(f"adapter does not support required outputs: {', '.join(missing)}")
        if self.outputs.plddt and self.conventions.plddt == "unspecified":
            raise ValueError("adapters providing pLDDT must declare its representative")


def validate_output(output: "StructureOutput", required: OutputRequirements, *, check_values: bool = False) -> None:
    """Trace-safe shape checks; optional host checks for adapter validation."""
    output.conventions.validate()
    n = output.full_sequence.shape[0]

    def shape(name: str, expected: tuple[int, ...]) -> None:
        value = getattr(output, name)
        if value is None or value.shape != expected:
            raise ValueError(f"{name} must have shape {expected}")

    shape("full_sequence", (n, 20))
    for name in ("residue_idx", "asym_id", "token_mask"):
        shape(name, (n,))
    for name in ("binder_rows", "target_rows"):
        rows = getattr(output, name)
        # An unbound binder has no target chain. Binder rows stay nonempty.
        if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer) or (name == "binder_rows" and rows.size == 0):
            raise ValueError(f"{name} must be a nonempty integer vector")
    for requested, logits_name, bins_name in (
        (required.distogram, "distogram_logits", "distogram_bins"),
        (required.pae_logits, "pae_logits", "pae_bins"),
    ):
        if requested:
            logits = getattr(output, logits_name)
            if logits is None or logits.ndim != 3 or logits.shape[:2] != (n, n) or logits.shape[-1] < 1:
                raise ValueError(f"{logits_name} must have shape [N,N,K]")
            shape(bins_name, (logits.shape[-1],))
    if output.distogram_boundaries is not None and output.distogram_logits is not None:
        shape("distogram_boundaries", (output.distogram_logits.shape[-1] - 1,))
    if required.backbone:
        shape("backbone_coordinates", (n, 4, 3))
        shape("backbone_mask", (n, 4))
    if required.coordinates:
        xyz = output.structure_coordinates
        if xyz is None or xyz.ndim != 2 or xyz.shape[-1] != 3:
            raise ValueError("structure_coordinates must have shape [A,3]")
        shape("structure_mask", (xyz.shape[0],))
    if required.ligand_context and output.ligand_context is None:
        raise ValueError("ligand_context is required (use an empty context for protein-only structures)")
    if output.ligand_context is not None:
        output.ligand_context.validate(check_values=check_values)
    if required.sidechain_context and output.sidechain_context is None:
        raise ValueError("sidechain_context is required (provide an explicitly masked context when absent)")
    if output.sidechain_context is not None:
        output.sidechain_context.validate(n_tokens=n, check_values=check_values)
    for name in ("plddt", "plddt_ca", "plddt_contact_rep"):
        if getattr(required, name):
            shape(name, (n,))
    if required.pae:
        shape("pae", (n, n))
    if not check_values:
        return

    valid = np.asarray(output.token_mask)
    if not np.isin(valid, (0, 1)).all():
        raise ValueError("token_mask must be binary")
    valid = valid.astype(bool)
    binder, target = np.asarray(output.binder_rows), np.asarray(output.target_rows)
    for rows in (binder, target):
        if np.any(rows < 0) or np.any(rows >= n) or np.unique(rows).size != rows.size:
            raise ValueError("residue rows must be unique and in range")
        if not valid[rows].all():
            raise ValueError("residue rows must exclude padding")
    if np.intersect1d(binder, target).size:
        raise ValueError("binder and target rows must be disjoint")
    sequence = np.asarray(output.full_sequence)[valid]
    if not np.isfinite(sequence).all() or (sequence < 0).any() or (sequence.sum(-1) > 1 + 1e-5).any():
        raise ValueError("invalid canonical sequence probabilities")
    for name in ("distogram_bins", "distogram_boundaries", "pae_bins"):
        bins = getattr(output, name)
        if bins is not None and (not np.isfinite(bins).all() or np.any(np.diff(bins) <= 0)):
            raise ValueError(f"{name} must be finite and increasing")
    for name in ("distogram_logits", "pae_logits", "pae", "plddt", "plddt_ca", "plddt_contact_rep"):
        values = getattr(output, name)
        if values is None:
            continue
        values = np.asarray(values)
        selected = values[valid][:, valid] if name in ("distogram_logits", "pae_logits", "pae") else values[valid]
        if not np.isfinite(selected).all():
            raise ValueError(f"nonfinite {name}")
        if name.startswith("plddt") and ((selected < 0).any() or (selected > 1).any()):
            raise ValueError("pLDDT must use [0,1] units")
        if name == "pae" and (selected < 0).any():
            raise ValueError("PAE must be nonnegative")
    for name, mask_name in (("backbone_coordinates", "backbone_mask"), ("structure_coordinates", "structure_mask")):
        xyz, mask = getattr(output, name), getattr(output, mask_name)
        if xyz is not None:
            if mask is None or mask.shape != xyz.shape[:-1] or not np.isin(mask, (0, 1)).all():
                raise ValueError(f"invalid {mask_name}")
            if not np.isfinite(np.asarray(xyz)[np.asarray(mask, bool)]).all():
                raise ValueError(f"nonfinite real {name}")
