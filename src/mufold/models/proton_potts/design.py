from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NotRequired, TypedDict

import jax
import jax.numpy as jnp
import numpy as np
from biotite.structure import AtomArray
from jax import Array
from tensorferry import Pending

from mufold.models.proton_potts.alphabet import (
    CANONICAL,
    DEP_MAP,
    FORBIDDEN,
    TOKEN_TO_IDX,
    TOKENS,
    decode,
    encode,
    valid_tokens,
)
from mufold.models.proton_potts.input import ProtonInput, from_atom_array
from mufold.models.proton_potts.model import PottsContext, ProtonPottsMPNN, candidate_energies, energy
from mufold.models.proton_potts.potts import (
    PlacementPin,
    block_potentials,
    joint_table,
    reweighted,
    selective_energy,
    selective_unary,
)
from mufold.weights import resolve_model


class ExplicitCenter(TypedDict):
    res_id: int
    protonation_type: str
    insertion_code: NotRequired[str]


@dataclass(frozen=True)
class PHDesignCriteria:
    method: str = "block_descent"
    backend: str = "potts"
    combined_lambda: float = 0.3
    temperature: float = 0.05
    block_size: int = 3
    block_max_rounds: int = 10
    center_types: Sequence[str] = ("HIS-P", "ASP-P", "GLU-P")
    # Binder residue IDs may include insertion codes.
    explicit_centers: Sequence[ExplicitCenter] = ()
    dep_map: Mapping[str, Sequence[str]] = field(default_factory=lambda: dict(DEP_MAP))
    placement_by: str = "scan_potts"
    placement_region: Sequence[str] = ("all",)
    infill_scope: str = "neighbourhood"
    neighbour_k: int = 16
    max_mutations: int = 20  # redesigned neighbors; pins are additional changes
    sweep_order: str = "position"
    zscale_mode: str = "block"
    self_weight: float = 1.0
    forbidden_tokens: Sequence[str] = FORBIDDEN
    samples_per_site: int = 1
    record_trajectory: bool = False

    def __post_init__(self) -> None:
        if self.method != "block_descent" or self.backend != "potts":
            raise ValueError("This engine supports method='block_descent', backend='potts'")
        if not 0 <= self.combined_lambda <= 1 or not np.isfinite(self.combined_lambda):
            raise ValueError("combined_lambda must be in [0,1]")
        if self.temperature < 0 or not np.isfinite(self.temperature):
            raise ValueError("temperature must be finite and nonnegative")
        if self.self_weight < 0 or not np.isfinite(self.self_weight):
            raise ValueError("self_weight must be finite and nonnegative")
        if self.block_size not in (1, 2, 3, 4):
            raise ValueError("block_size must be 1, 2, 3, or 4 (exact enumeration)")
        if self.block_max_rounds < 1 or self.samples_per_site < 1 or self.neighbour_k < 0 or self.max_mutations < 0:
            raise ValueError("Invalid round, sample, neighbor, or mutation count")
        for name, allowed in (
            ("placement_by", ("scan_potts", "scan_mpnn", "random")),
            ("infill_scope", ("neighbourhood", "chain")),
            ("sweep_order", ("position", "knn", "energy")),
            ("zscale_mode", ("block", "single_mutation")),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}")
        types = [str(c["protonation_type"]) for c in self.explicit_centers] or list(self.center_types)
        if not types:
            raise ValueError("Specify center_types or explicit_centers")
        for token in types:
            if token not in DEP_MAP or token not in self.dep_map or not self.dep_map[token]:
                raise ValueError(f"Invalid protonated center or missing contrast states: {token}")
            encode(self.dep_map[token])
            if any(t.split("-")[0] != token.split("-")[0] or t == token for t in self.dep_map[token]):
                raise ValueError(f"Contrast states must have the same parent and differ from {token}")
        valid_tokens(self.forbidden_tokens)


@dataclass(frozen=True)
class PHDesignOutput:
    sequence: Array  # full complex, EV6 indices
    binder_sequence: str
    binder_tokens: tuple[str, ...]
    pins: tuple[PlacementPin, ...]
    designable: tuple[int, ...]
    potts_energy: float
    selective_energy: float
    objective: float
    stability_scale: float
    selectivity_scale: float
    rounds: int
    converged: bool
    criteria_index: int
    seed_index: int
    sample_index: int
    energy_trajectory: tuple[dict, ...]


class PHDesignSet(list[PHDesignOutput]):
    def sorted_by_energy(self) -> "PHDesignSet":
        return PHDesignSet(sorted(self, key=lambda x: x.potts_energy))

    def top(self, n: int) -> "PHDesignSet":
        return PHDesignSet(self.sorted_by_energy()[:n])


def block_partners(idx: np.ndarray, position: int, neighbors: set[int], size: int) -> tuple[int, ...]:
    block = [position]
    for j in idx[position, 1:]:
        if len(block) >= size:
            break
        if int(j) in neighbors and int(j) not in block:
            block.append(int(j))
    return tuple(block)


def _knn_rank(idx: np.ndarray, pins: tuple[PlacementPin, ...], neighbors: Sequence[int]) -> list[int]:
    best = dict.fromkeys(neighbors, 10**6)
    for pin in pins:
        for rank, j in enumerate(idx[pin.position, 1:]):
            if int(j) in best:
                best[int(j)] = min(best[int(j)], rank)
    return sorted(best, key=lambda j: (best[j], j))


def _scales(
    context: PottsContext,
    sequence: Array,
    blocks: Sequence[tuple[int, ...]],
    selection: Array,
    valid: np.ndarray,
    mode: str,
) -> tuple[float, float]:
    rows = np.asarray([block[0] for block in blocks], dtype=np.int32)
    ds = np.asarray(selection - selection[jnp.arange(len(sequence)), sequence][:, None])
    ds = np.where(valid[None], ds, 0)
    if mode == "single_mutation":
        candidates = candidate_energies(context, sequence)
        deltas = np.asarray(candidates - candidates[jnp.arange(len(sequence)), sequence][:, None])

        def scale(values: np.ndarray) -> float:
            values = values[:, valid].reshape(-1)
            return max(float(values.std()), 1e-6) if len(values) else 1.0

        nonzero = np.abs(ds[rows]).sum(1) > 0
        return scale(deltas[rows]), scale(ds[rows[nonzero]] if nonzero.any() else ds[rows])
    stab_variances, sel_variances = [], []
    allowed = np.flatnonzero(valid)
    for block in blocks:
        b = jnp.asarray(block)
        unary, pairs = block_potentials(context, sequence, b)
        take = np.ix_(*([allowed] * len(block)))
        values = np.asarray(joint_table(unary, pairs))[take]
        if values.size > 1:
            stab_variances.append(float(values.var()))
        if np.any(np.abs(ds[list(block)]).sum(1) > 0):
            values = np.asarray(joint_table(jnp.asarray(ds[list(block)]), jnp.zeros_like(pairs)))[take]
            if values.size > 1:
                sel_variances.append(float(values.var()))

    def pool(values: list[float]) -> float:
        return max(float(np.sqrt(np.mean(values))), 1e-6) if values else 1.0

    return pool(stab_variances), pool(sel_variances)


def block_descent(
    context: PottsContext,
    initial_sequence: Array,
    pins: tuple[PlacementPin, ...],
    neighbors: Sequence[int],
    criteria: PHDesignCriteria,
    key: Array,
    *,
    compiled: bool = True,
) -> dict:
    """Optimize a fixed placement with compiled sweeps by default."""
    s = jnp.asarray(initial_sequence, dtype=jnp.int32)
    for pin in pins:
        s = s.at[pin.position].set(pin.prot_idx)
    idx = np.asarray(context.E_idx)
    neighbors = list(neighbors)
    if len(neighbors) != len(set(neighbors)) or any(p.position in neighbors for p in pins):
        raise ValueError("Designable positions must be distinct and exclude pinned centers")
    if any(p < 0 or p >= len(s) for p in neighbors):
        raise ValueError("Designable position outside the sequence")
    if criteria.sweep_order == "knn":
        neighbors = _knn_rank(idx, pins, neighbors)
    elif criteria.sweep_order == "energy":
        importance = np.zeros(len(s))
        for pin in pins:
            term = np.asarray(selective_unary(context, (pin,)))
            importance += np.abs(term[np.arange(len(s)), np.asarray(s)])
        neighbors.sort(key=lambda p: (-importance[p], p))
    blocks = [block_partners(idx, p, set(neighbors), criteria.block_size) for p in neighbors]
    selection = selective_unary(context, pins)
    valid = valid_tokens(criteria.forbidden_tokens)
    if blocks and compiled:
        from mufold.models.proton_potts.compiled_design import descend, prepare_tables, readouts

        tables = prepare_tables(context, blocks)
        final_s, rounds, converged, sd_h, sd_sel, history, count = descend(
            context,
            tables,
            s,
            selection,
            jnp.asarray(np.flatnonzero(valid)),
            key,
            criteria.self_weight,
            criteria.combined_lambda,
            criteria.temperature,
            mode=criteria.zscale_mode,
            max_rounds=criteria.block_max_rounds,
            record=criteria.record_trajectory,
            greedy=criteria.temperature == 0,
        )
        sequences = history[: int(count)] if criteria.record_trajectory else final_s[None]
        offset = selective_energy(context, s, pins) - selection[jnp.arange(len(s)), s].sum()
        h, sel, objective = (
            np.asarray(x)
            for x in readouts(
                context,
                sequences,
                selection,
                offset,
                criteria.self_weight,
                criteria.combined_lambda,
                sd_h,
                sd_sel,
            )
        )
        trajectory = (
            tuple(
                {
                    "sequence": tuple(int(x) for x in row),
                    "potts_energy": float(h[i]),
                    "selective_energy": float(sel[i]),
                    "objective": float(objective[i]),
                }
                for i, row in enumerate(np.asarray(sequences))
            )
            if criteria.record_trajectory
            else ()
        )
        return {
            "sequence": final_s,
            "potts_energy": float(h[-1]),
            "selective_energy": float(sel[-1]),
            "objective": float(objective[-1]),
            "stability_scale": float(sd_h),
            "selectivity_scale": float(sd_sel),
            "rounds": int(rounds),
            "converged": bool(converged),
            "energy_trajectory": trajectory,
        }
    stability = reweighted(context, criteria.self_weight)
    # Single mutations use unweighted H. Block updates apply self_weight.
    scale_context = context if criteria.zscale_mode == "single_mutation" else stability
    sd_h, sd_sel = _scales(scale_context, s, blocks, selection, valid, criteria.zscale_mode) if blocks else (1.0, 1.0)
    wh, ws = (1 - criteria.combined_lambda) / sd_h, criteria.combined_lambda / sd_sel
    trajectory: list[dict] = []

    def snapshot() -> dict:
        h = float(energy(context, s))
        sel = float(selective_energy(context, s, pins))
        return {
            "sequence": tuple(int(x) for x in s),
            "potts_energy": h,
            "selective_energy": sel,
            "objective": wh * float(energy(stability, s)) + ws * sel,
        }

    if criteria.record_trajectory:
        trajectory.append(snapshot())
    converged = not blocks
    rounds = 0
    allowed = np.flatnonzero(valid)
    for round_idx in range(criteria.block_max_rounds if blocks else 0):
        changed = False
        rounds = round_idx + 1
        for block in blocks:
            b = jnp.asarray(block)
            unary, pairs = block_potentials(stability, s, b)
            values = joint_table(wh * unary + ws * selection[b], wh * pairs)
            # Enumerate valid assignments in EV6 order.
            choices = jnp.asarray(allowed)
            values = values[jnp.ix_(*([choices] * len(block)))].reshape(-1)
            key, draw_key = jax.random.split(key)
            if criteria.temperature == 0:
                choice = int(jnp.argmin(values))
            else:
                choice = int(jax.random.categorical(draw_key, -(values - values.min()) / criteria.temperature))
            assignment = allowed[np.asarray(np.unravel_index(choice, (len(allowed),) * len(block)))]
            if np.any(np.asarray(s)[list(block)] != assignment):
                s = s.at[b].set(jnp.asarray(assignment))
                changed = True
                if criteria.record_trajectory:
                    trajectory.append(snapshot())
        if not changed:
            converged = True
            break
    final = snapshot()
    return {
        "sequence": s,
        "potts_energy": final["potts_energy"],
        "selective_energy": final["selective_energy"],
        "objective": final["objective"],
        "stability_scale": sd_h,
        "selectivity_scale": sd_sel,
        "rounds": rounds,
        "converged": converged,
        "energy_trajectory": tuple(trajectory),
    }


class PottsMPNNPHEngine:
    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        model: ProtonPottsMPNN | Pending[ProtonPottsMPNN] | None = None,
    ) -> None:
        if checkpoint_path is not None and model is not None:
            raise ValueError("Pass checkpoint_path or model, not both")
        self.model = resolve_model(model) if model is not None else ProtonPottsMPNN.from_checkpoint(checkpoint_path)

    def run_ph_redesign(
        self,
        inp: ProtonInput | None = None,
        *,
        atom_array: AtomArray | None = None,
        binder_chain: str = "A",
        tokens: Sequence[str] | None = None,
        criteria_list: Sequence[PHDesignCriteria] | None = None,
        seed: int = 0,
        initial_sequences: Sequence[str] | None = None,
        region_masks: Mapping[str, np.ndarray] | None = None,
    ) -> PHDesignSet:
        if inp is None:
            if atom_array is None:
                raise ValueError("Pass a ProtonInput or atom_array")
            inp = from_atom_array(atom_array, (binder_chain,), tokens=tokens)
        elif atom_array is not None or tokens is not None:
            raise ValueError("tokens/atom_array cannot be combined with a prepared ProtonInput")
        binder = np.asarray(inp.chain_ids) == binder_chain
        if not binder.any():
            raise ValueError(f"Binder chain {binder_chain!r} is absent")
        free = binder & np.asarray(inp.features.designed_mask) & np.asarray(inp.features.residue_mask)
        if not free.any():
            raise ValueError("No designable binder positions")
        context = self.model.encode(inp)
        seeds = [jnp.asarray(inp.features.sequence)]
        if initial_sequences is not None:
            seeds = []
            one_to_token = {letter: TOKENS[i] for i, letter in enumerate(CANONICAL[:21])}
            for seq in initial_sequences:
                if len(seq) != int(binder.sum()) or any(letter not in one_to_token for letter in seq):
                    raise ValueError(
                        "Each initial sequence must cover the binder with canonical one-letter amino acids"
                    )
                proposed = encode([one_to_token[letter] for letter in seq])
                s = np.asarray(inp.features.sequence).copy()
                # Input-fixed binder positions keep their explicit states.
                s[free] = proposed[free[binder]]
                seeds.append(jnp.asarray(s))
        output = PHDesignSet()
        key = jax.random.key(seed)
        criteria_list = [PHDesignCriteria()] if criteria_list is None else criteria_list
        for criteria_index, criteria in enumerate(criteria_list):
            for seed_index, sequence in enumerate(seeds):
                key, plan_key = jax.random.split(key)
                pins, designable = self._placement(inp, context, sequence, free, criteria, plan_key, region_masks or {})
                for sample_index in range(criteria.samples_per_site):
                    key, draw_key = jax.random.split(key)
                    result = block_descent(context, sequence, pins, designable, criteria, draw_key)
                    binder_indices = np.asarray(result["sequence"])[binder]
                    output.append(
                        PHDesignOutput(
                            **result,
                            binder_sequence=decode(binder_indices),
                            binder_tokens=tuple(TOKENS[int(i)] for i in binder_indices),
                            pins=pins,
                            designable=tuple(designable),
                            criteria_index=criteria_index,
                            seed_index=seed_index,
                            sample_index=sample_index,
                        )
                    )
        return output

    def _placement(
        self,
        inp: ProtonInput,
        context: PottsContext,
        sequence: Array,
        free: np.ndarray,
        criteria: PHDesignCriteria,
        key: Array,
        region_masks: Mapping[str, np.ndarray],
    ) -> tuple[tuple[PlacementPin, ...], list[int]]:
        idx = np.asarray(context.E_idx)
        region = free.copy()
        if criteria.placement_region and "all" not in criteria.placement_region:
            region = np.zeros_like(free)
            for name in criteria.placement_region:
                if name not in region_masks or np.shape(region_masks[name]) != free.shape:
                    raise ValueError(f"Supply a region_masks[{name!r}] boolean array in protein-row order")
                region |= np.asarray(region_masks[name], bool)
            region &= free
        positions = np.flatnonzero(region)
        pins: list[PlacementPin] = []

        def pin(position: int, token: str) -> PlacementPin:
            if not free[position]:
                raise ValueError(f"Center at protein row {position} is not designable on the binder")
            return PlacementPin(
                position,
                token,
                TOKEN_TO_IDX[token],
                tuple(int(x) for x in encode(criteria.dep_map[token])),
                inp.residue_ids[position],
            )

        if criteria.explicit_centers:
            for center in criteria.explicit_centers:
                matches = [
                    i
                    for i in np.flatnonzero(free)
                    if inp.residue_ids[i] == int(center["res_id"])
                    and ("insertion_code" not in center or inp.insertion_codes[i] == center["insertion_code"])
                ]
                if len(matches) != 1:
                    raise ValueError(f"Center {center} must identify exactly one free binder residue")
                pins.append(pin(int(matches[0]), str(center["protonation_type"])))
        else:
            if len(positions) < len(criteria.center_types):
                raise ValueError("Not enough eligible binder positions for the requested centers")
            if criteria.placement_by == "scan_mpnn":
                masked = sequence.at[jnp.asarray(np.flatnonzero(free))].set(TOKEN_TO_IDX["UNK"])
                fields = np.asarray(-jax.nn.log_softmax(self.model.logits(context, masked)))
            else:
                fields = np.asarray(candidate_energies(context, sequence))
            used: set[int] = set()
            for token in criteria.center_types:
                if criteria.placement_by == "random":
                    key, draw_key = jax.random.split(key)
                    ordered = np.asarray(jax.random.permutation(draw_key, positions))
                else:
                    score = fields[positions, TOKEN_TO_IDX[token]] - fields[
                        np.ix_(positions, encode(criteria.dep_map[token]))
                    ].min(1)
                    ordered = positions[np.argsort(score, kind="stable")]
                position = next(int(p) for p in ordered if int(p) not in used)
                used.add(position)
                pins.append(pin(position, token))
        pins_tuple = tuple(sorted(pins, key=lambda p: p.position))
        pinned = {p.position for p in pins}
        if len(pinned) != len(pins):
            raise ValueError("Pinned centers must occupy distinct residues")
        if criteria.infill_scope == "chain":
            neighbors = {int(x) for x in np.flatnonzero(free)}
        else:
            k = idx.shape[1] if criteria.neighbour_k == 0 else min(idx.shape[1], criteria.neighbour_k + 1)
            neighbors = set()
            for p in pins:
                neighbors.update(int(x) for x in idx[p.position, 1:k] if free[x])
                neighbors.update(int(x) for x in np.flatnonzero((idx[:, 1:k] == p.position).any(1) & free))
        designable = sorted(neighbors - pinned)
        if criteria.max_mutations and len(designable) > criteria.max_mutations:
            designable = sorted(_knn_rank(idx, pins_tuple, designable)[: criteria.max_mutations])
        return pins_tuple, designable
