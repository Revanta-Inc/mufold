import io
import json
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path
from typing import Any

import jax
import numpy as np

from mufold import AtomArray
from mufold.cif import CIFFile, get_structure
from mufold.models.mpnn import MPNN, DesignSettings, from_atom_array

__all__ = ["Criteria", "DesignResult", "fold_local", "redesign_sequences", "score_prediction"]

ROOT = Path(__file__).resolve().parents[4]


@lru_cache(maxsize=2)
def _mpnn(kind: str) -> MPNN:
    return MPNN.from_checkpoint(kind)


@dataclass(frozen=True)
class Criteria:
    min_binder_ptm: float = 0.8
    max_interface_pae: float = 1.5
    max_complex_rmsd: float = 2.5
    interface_cutoff: float = 5.0

    def required_coverage(self, n_hotspots: int) -> float:
        return 1.0 if n_hotspots <= 3 else 0.8


@dataclass
class DesignResult:
    sequence: str
    binder_ptm: float
    ptm: float
    iptm: float
    plddt: float
    min_interface_pae: float
    complex_rmsd: float
    binder_rmsd: float
    interface_fraction: float
    n_hotspots: int = 0
    structure: str = field(repr=False, default="")

    def passes(self, criteria: Criteria) -> bool:
        return (
            self.binder_ptm > criteria.min_binder_ptm
            and self.min_interface_pae < criteria.max_interface_pae
            and self.complex_rmsd < criteria.max_complex_rmsd
            and self.interface_fraction >= criteria.required_coverage(self.n_hotspots)
        )


def redesign_sequences(
    atoms: AtomArray,
    design_chain: str,
    *,
    num_sequences: int = 8,
    temperature: float = 0.1,
    seed: int = 0,
    ca_only: bool = True,
) -> list[str]:
    kind = "ca_protein_mpnn" if ca_only else "protein_mpnn"
    model = _mpnn(kind)
    settings = DesignSettings((design_chain,), num_sequences, temperature, seed)
    inp = from_atom_array(atoms, settings, ca_only=ca_only)
    output = model.sample(inp, jax.random.PRNGKey(seed), num_sequences=num_sequences)
    return [
        "".join(letter for letter, design in zip(s, inp.designed_mask, strict=True) if design)
        for s in output.strings(model.alphabet)
    ]


def fold_many(
    complexes: Sequence[Sequence[str]],
    *,
    msas: Sequence[str | None] | None = None,
    work_dir: Path,
    boltz: Path | None = None,
    names: Sequence[str] | None = None,
) -> list[dict]:
    """Folds all supplied complexes in one invocation and returns the full PAE matrices."""
    names = list(names or [f"complex_{i}" for i in range(len(complexes))])
    inputs = work_dir / "input"
    inputs.mkdir(parents=True, exist_ok=True)
    for name, sequences in zip(names, complexes, strict=True):
        per_chain = list(msas or [None] * len(sequences))
        entries = []
        for i, (sequence, msa) in enumerate(zip(sequences, per_chain, strict=True)):
            entries.append(
                f"  - protein:\n      id: {chr(ord('A') + i)}\n"
                f"      sequence: {sequence}\n      msa: {msa if msa else 'empty'}\n"
            )
        (inputs / f"{name}.yaml").write_text("version: 1\nsequences:\n" + "".join(entries))

    result = subprocess.run(
        [
            str(boltz or "boltz"),
            "predict",
            str(inputs),
            "--out_dir",
            str(work_dir),
            "--output_format",
            "mmcif",
            "--write_full_pae",
            "--override",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    predictions = work_dir / "boltz_results_input" / "predictions"
    folded = []
    for name in names:
        directory = predictions / name
        structure = next(directory.glob("*_model_0.cif"), None) if directory.is_dir() else None
        if structure is None:
            raise RuntimeError(
                f"boltz produced no structure for {name}:\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
            )
        confidence = json.loads(next(directory.glob("confidence_*_model_0.json")).read_text())
        folded.append(
            {
                "structure": structure.read_text(),
                "pae": np.load(next(directory.glob("pae_*_model_0.npz")))["pae"],
                "plddt": np.load(next(directory.glob("plddt_*_model_0.npz")))["plddt"],
                "ptm": float(confidence["ptm"]),
                "iptm": float(confidence.get("iptm", 0.0)),
                # boltz keys chains_ptm by chain index; genie3 maps them to letters.
                "chains_ptm": {chr(ord("A") + int(k)): float(v) for k, v in confidence["chains_ptm"].items()},
            }
        )
    return folded


def fold_local(sequences: Sequence[str], **kwargs: Any) -> dict:
    name = kwargs.pop("name", "complex_0")
    return fold_many([sequences], names=[name], **kwargs)[0]


def min_interface_pae(pae: np.ndarray, binder_length: int, target_length: int) -> float:
    """Minimum PAE across both off-diagonal chain blocks."""
    return float(
        min(
            pae[:binder_length, -target_length:].min(),
            pae[-target_length:, :binder_length].min(),
        )
    )


def _parse(structure_cif: str) -> AtomArray:
    atoms = get_structure(CIFFile.read(io.StringIO(structure_cif)), model=1)
    assert isinstance(atoms, AtomArray)
    return atoms


def _ca_coords(atoms: AtomArray, chain: str) -> np.ndarray:
    selected = atoms[(atoms.chain_id == chain) & (atoms.atom_name == "CA")]
    return np.asarray(selected.coord, dtype=np.float64)


def _heavy_atoms(atoms: AtomArray, chain: str) -> tuple[np.ndarray, np.ndarray]:
    selected = atoms[(atoms.chain_id == chain) & (atoms.element != "H")]
    res_ids = selected.res_id
    _, ordinal = np.unique(res_ids, return_inverse=True)
    return np.asarray(selected.coord, dtype=np.float64), ordinal


def _kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """RMSD after optimal superposition, on equal-length point sets."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    correction = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(u @ vt)))])
    rotated = a @ (u @ correction @ vt)
    return float(np.sqrt(((rotated - b) ** 2).sum(-1).mean()))


def _match_target_chains(
    binder_ca: np.ndarray,
    target_cas: Sequence[np.ndarray],
    predicted_binder: np.ndarray,
    predicted_chains: Sequence[np.ndarray],
    target_sequences: Sequence[str] | None,
) -> tuple[float, tuple[int, ...]]:
    identity = tuple(range(len(target_cas)))
    groups = [[i] for i in identity]
    if target_sequences is not None:
        if len(target_sequences) != len(target_cas):
            raise ValueError("target_sequences must contain one sequence per target chain")
        by_sequence: dict[str, list[int]] = {}
        for i, (sequence, coords) in enumerate(zip(target_sequences, target_cas, strict=True)):
            if len(sequence) != len(coords):
                raise ValueError(f"target sequence {i} does not match its C-alpha count")
            by_sequence.setdefault(sequence, []).append(i)
        groups = list(by_sequence.values())

    best_rmsd, best_order = float("inf"), identity
    if len(predicted_binder) != len(binder_ca):
        return best_rmsd, best_order
    generated = np.concatenate([binder_ca, *target_cas])
    for assignments in product(*(permutations(group) for group in groups)):
        order = list(identity)
        for group, assignment in zip(groups, assignments, strict=True):
            for i, j in zip(group, assignment, strict=True):
                order[i] = j
        if any(len(predicted_chains[j]) != len(target_cas[i]) for i, j in enumerate(order)):
            continue
        predicted = np.concatenate([predicted_binder, *(predicted_chains[j] for j in order)])
        rmsd = _kabsch_rmsd(predicted, generated)
        if rmsd < best_rmsd:
            best_rmsd, best_order = rmsd, tuple(order)
    return best_rmsd, best_order


def score_prediction(
    prediction: Mapping,
    binder_ca: np.ndarray,
    target_cas: Sequence[np.ndarray],
    designed_sequence: str,
    *,
    target_sequences: Sequence[str] | None = None,
    interface_residues: Mapping[int, Sequence[int]] | None = None,
    criteria: Criteria | None = None,
) -> DesignResult:
    criteria = criteria or Criteria()
    interface_residues = dict(interface_residues or {})
    structure = prediction["structure"]
    atoms = _parse(structure)

    def chain_of(target_index: int) -> str:
        return chr(ord("A") + 1 + target_index)

    binder_length = len(binder_ca)
    target_length = sum(len(c) for c in target_cas)
    predicted_binder = _ca_coords(atoms, "A")

    # Self-consistency: generated vs folded, C-alpha only. genie3 reports the
    # binder alone and the whole complex; the v0 filter uses the complex.
    predicted_chains = [_ca_coords(atoms, chain_of(i)) for i in range(len(target_cas))]
    complex_rmsd, target_order = _match_target_chains(
        binder_ca, target_cas, predicted_binder, predicted_chains, target_sequences
    )
    binder_rmsd = _kabsch_rmsd(predicted_binder, binder_ca) if len(predicted_binder) == len(binder_ca) else float("inf")

    # Contact is heavy-atom to heavy-atom at 5 A, matching genie3's
    # check_binding_interface. C-alpha to C-alpha at the same cutoff would
    # report no contacts for any design -- across an interface C-alphas sit
    # 6-12 A apart. Near-hits (6.5 A) are excluded, as they are there.
    fraction, n_hotspots = 1.0, 0
    if interface_residues:
        binder_heavy, _ = _heavy_atoms(atoms, "A")
        contacted = 0
        for index, ordinals in interface_residues.items():
            predicted_chain = chain_of(target_order[index])
            target_heavy, residue_of = _heavy_atoms(atoms, predicted_chain)
            n_residues = int(residue_of.max()) + 1 if len(residue_of) else 0
            if n_residues != len(target_cas[index]):
                raise ValueError(
                    f"predicted chain {predicted_chain} has {n_residues} residues, design has {len(target_cas[index])}"
                )
            for ordinal in ordinals:
                n_hotspots += 1
                selected = target_heavy[residue_of == ordinal]
                if len(selected) and (
                    np.linalg.norm(selected[:, None] - binder_heavy[None], axis=-1).min() < criteria.interface_cutoff
                ):
                    contacted += 1
        if n_hotspots == 0:
            raise ValueError("interface_residues names no residues")
        fraction = contacted / n_hotspots

    pae = np.asarray(prediction["pae"])
    chains_ptm = prediction["chains_ptm"]
    return DesignResult(
        sequence=designed_sequence,
        binder_ptm=float(chains_ptm["A"]),
        ptm=float(prediction["ptm"]),
        iptm=float(prediction.get("iptm", 0.0)),
        plddt=float(np.mean(prediction["plddt"])),
        min_interface_pae=min_interface_pae(pae, binder_length, target_length),
        complex_rmsd=complex_rmsd,
        binder_rmsd=binder_rmsd,
        interface_fraction=fraction,
        n_hotspots=n_hotspots,
        structure=structure,
    )
