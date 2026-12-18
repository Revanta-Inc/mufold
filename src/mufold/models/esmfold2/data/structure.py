from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mufold.atom_array import AtomArray, BondList
from mufold.ccd import Component
from mufold.job import Assembly, Entry, Ligand, MolType, Protein, has_chain_break
from mufold.models.esmfold2.data.constants import DNA_1TO3, PROTEIN_1TO3, RES_TYPE_TO_CCD, RNA_1TO3
from mufold.requests import (
    InputCapabilities,
    auto_ligand_code,
    collect_components,
    expand_chain_ids,
    used_component_codes,
)

if TYPE_CHECKING:
    from mufold.models.esmfold2.data.ccd import Ccd
    from mufold.models.esmfold2.data.tokens import Tokenization

__all__ = [
    "CAPABILITIES",
    "MOL_TYPE_NAMES",
    "Chain",
    "MolType",
    "build_atom_array",
    "chains_for_job",
    "residues_for_sequence",
    "resolve_components",
]

CAPABILITIES = InputCapabilities(smiles=True, templates=False, cyclic=True, chain_breaks=True, rna_msa=False)

MOL_TYPE_NAMES: tuple[MolType, ...] = ("protein", "dna", "rna", "ligand")

_SEQUENCE_TABLES: dict[str, dict[str, str]] = {"protein": PROTEIN_1TO3, "dna": DNA_1TO3, "rna": RNA_1TO3}
# The atom on residue i that bonds forward, and the atom on residue i+1 that bonds back.
_LINKAGE: dict[str, tuple[str, str]] = {"protein": ("C", "N"), "dna": ("O3'", "P"), "rna": ("O3'", "P")}


@dataclass(frozen=True, slots=True)
class Chain:
    """One copy of one entity."""

    chain_id: str
    entity_id: int
    mol_type: MolType
    residues: tuple[str, ...]
    copy_index: int = 0
    modified: frozenset[int] = frozenset()
    entry_index: int = 0
    span: tuple[int, int] | None = None
    cyclic: bool = False


def residues_for_sequence(sequence: str, mol_type: MolType) -> tuple[str, ...]:
    try:
        table = _SEQUENCE_TABLES[mol_type]
    except KeyError:
        raise ValueError(f"{mol_type!r} has no one-letter sequence alphabet") from None
    return tuple(table.get(letter, "UNK") for letter in sequence)


def _link_bonds(tokenization: "Tokenization", rows: dict[tuple[int, int], dict[str, int]]) -> list[tuple[int, int]]:
    """Backbone bonds between consecutive residues of a polymer chain (C-N, or O3'-P), plus head-to-tail if cyclic."""
    links = []
    for asym_id, chain in enumerate(tokenization.chains):
        forward_back = _LINKAGE.get(chain.mol_type)
        if forward_back is None:
            continue
        forward, back = forward_back
        for residue in range(len(chain.residues) - 1):
            here, there = rows.get((asym_id, residue)), rows.get((asym_id, residue + 1))
            if here and there and forward in here and back in there:
                links.append((here[forward], there[back]))
        if chain.cyclic and len(chain.residues) >= 3:
            last, first = rows.get((asym_id, len(chain.residues) - 1)), rows.get((asym_id, 0))
            if last and first and forward in last and back in first:
                links.append((last[forward], first[back]))
    return links


def build_atom_array(tokenization: "Tokenization", ccd: "Ccd", user_bonds: Sequence[tuple[int, int]] = ()) -> AtomArray:
    atoms, chains = tokenization.atoms, tokenization.chains
    owners = [tokenization.tokens[atom.token_index] for atom in atoms]
    # An unknown nucleotide's token is called UNK; its residue is the generic nucleotide component.
    res_names = [
        RES_TYPE_TO_CCD[token.res_type]
        if token.mol_type in (1, 2) and token.residue_name == "UNK"
        else token.residue_name
        for token in owners
    ]
    mol_types = [MOL_TYPE_NAMES[token.mol_type] for token in owners]

    array = AtomArray(len(atoms))
    array.coord = np.zeros((len(atoms), 3), np.float32)
    for key, values, dtype in (
        ("chain_id", [chains[token.asym_id].chain_id for token in owners], str),
        ("res_id", [token.residue_index + 1 for token in owners], np.int64),
        ("res_name", res_names, str),
        ("atom_name", [atom.name for atom in atoms], str),
        ("element", [atom.element for atom in atoms], str),
        ("mol_type", mol_types, str),
        ("hetero", [m == "ligand" for m in mol_types], bool),
        ("entity_id", [str(chains[token.asym_id].entity_id + 1) for token in owners], str),
        ("token_index", [atom.token_index for atom in atoms], np.int64),
    ):
        array.set_annotation(key, np.array(values, dtype=dtype))

    # Atom indices by name, and the CCD component named for it, per residue.
    rows: dict[tuple[int, int], dict[str, int]] = defaultdict(dict)
    residue_code: dict[tuple[int, int], str] = {}
    for atom, token, name in zip(atoms, owners, res_names, strict=True):
        rows[token.asym_id, token.residue_index][atom.name] = atom.atom_index
        residue_code[token.asym_id, token.residue_index] = name

    pairs: list[tuple[int, int]] = []
    for key, by_name in rows.items():
        # The bonds of the component the residue is named for; only those among kept atoms count.
        for a, b in ccd.bonds(residue_code[key]) or ():
            if a in by_name and b in by_name:
                pairs.append((by_name[a], by_name[b]))
    pairs += _link_bonds(tokenization, rows)
    pairs += [(int(i), int(j)) for i, j in user_bonds]
    unique = sorted({(min(i, j), max(i, j)) for i, j in pairs if i != j})
    array.bonds = BondList(len(atoms), np.array([(i, j, 1) for i, j in unique], np.uint32).reshape(-1, 3))
    return array


@dataclass(slots=True)
class _Group:
    entry_index: int
    mol_type: MolType
    key: tuple
    residues: tuple[str, ...]
    modified: frozenset[int]
    ids: tuple[str, ...] | None
    count: int
    span: tuple[int, int] | None = None
    cyclic: bool = False


def _polymer_group(
    entry_index: int,
    mol_type: MolType,
    sequence: str,
    mods: Sequence[tuple[int, str]],
    ids: tuple[str, ...] | None,
    count: int,
    span: tuple[int, int] | None = None,
    *,
    cyclic: bool = False,
) -> _Group:
    """A polymer group; `mods` are ``(0-based position, CCD code)``, the last one at a position wins."""
    residues = list(residues_for_sequence(sequence, mol_type))
    for position, code in mods:
        residues[position] = code
    key = (mol_type, sequence, frozenset(mods), cyclic)
    return _Group(
        entry_index, mol_type, key, tuple(residues), frozenset(p for p, _ in mods), ids, count, span, cyclic=cyclic
    )


def _smiles_codes(job: Assembly) -> dict[tuple[str, int], str]:
    """Map each distinct ``(smiles, seed)`` in `job` to a collision-free residue code (``LIG1``, ...)."""
    used = used_component_codes(job.components)
    assigned: dict[tuple[str, int], str] = {}
    for entry in job.components:
        if isinstance(entry, Ligand) and entry.smiles is not None:
            key = (entry.smiles, entry.seed)
            if key not in assigned:
                code = auto_ligand_code(used, prefix="LIG")
                used.add(code)
                assigned[key] = code
    return assigned


def resolve_components(job: Assembly) -> dict[str, Component]:
    components = collect_components(job.components)
    for (smiles, seed), code in _smiles_codes(job).items():
        components[code] = Component.from_smiles(smiles, code=code, seed=seed)
    return components


def _group(entry: Entry, entry_index: int, smiles_codes: dict[tuple[str, int], str]) -> _Group:
    if isinstance(entry, Ligand):
        if entry.smiles is not None:
            code = smiles_codes[entry.smiles, entry.seed]
            return _Group(
                entry_index,
                "ligand",
                ("ligand_smiles", entry.smiles, entry.seed),
                (code,),
                frozenset(),
                entry.chain_ids,
                entry.copy_count,
            )
        codes = entry.ccd_codes
        return _Group(entry_index, "ligand", ("ligand", codes), codes, frozenset(), entry.chain_ids, entry.copy_count)
    mods = [(m.position - 1, m.code) for m in entry.modifications]
    return _polymer_group(
        entry_index, entry.mol_type, entry.sequence, mods, entry.chain_ids, entry.copy_count, cyclic=entry.cyclic
    )


def _split_chain_breaks(entry: Protein, entry_index: int) -> list[_Group]:
    pieces = ":".join(entry.sequence.split("|")).split(":")
    if not all(pieces):
        raise ValueError(f"protein sequence {entry.sequence!r} has an empty chain between breaks")
    if entry.copies is not None and entry.copies != 1:
        raise ValueError("copies is not supported for a protein with chain breaks; list the chains instead")
    base = entry.chain_ids[0] if entry.chain_ids else None
    starts = [0]
    for piece in pieces[:-1]:
        starts.append(starts[-1] + len(piece) + 1)

    # Identical pieces are one group: their ids in order, the first one's span, all their modifications.
    where: dict[str, list[int]] = {}
    mods: dict[str, list[tuple[int, str]]] = {}
    for index, piece in enumerate(pieces):
        where.setdefault(piece, []).append(index)
        start, end = starts[index], starts[index] + len(piece)
        # A modification landing on a separator belongs to no piece and is dropped.
        mods.setdefault(piece, []).extend(
            (m.position - 1 - start, m.code) for m in entry.modifications if start <= m.position - 1 < end
        )
    return [
        _polymer_group(
            entry_index,
            "protein",
            piece,
            mods[piece],
            tuple(f"{base}_{i}" for i in indices) if base is not None else None,
            len(indices),
            (starts[indices[0]], starts[indices[0]] + len(piece)),
        )
        for piece, indices in where.items()
    ]


def _groups(job: Assembly) -> list[_Group]:
    CAPABILITIES.validate(job.components, bonds=job.bonds)
    breaking = [i for i, entry in enumerate(job.components) if has_chain_break(entry)]
    if breaking and job.bonds:
        raise ValueError(
            "Covalent bonds are not supported when using chainbreaks. "
            "Chains must be separated into multiple Protein entries."
        )
    if len(breaking) > 1:
        raise ValueError(
            "at most one protein entry per job may use chain breaks (':' or '|'): the reference reuses the last "
            "such entry's chain table for all of them; split the others into separate Protein entries"
        )
    smiles_codes = _smiles_codes(job)
    groups: list[_Group] = []
    for index, entry in enumerate(job.components):
        if index in breaking:
            assert isinstance(entry, Protein)
            groups.extend(_split_chain_breaks(entry, index))
        else:
            groups.append(_group(entry, index, smiles_codes))
    return groups


def chains_for_job(job: Assembly) -> list[Chain]:
    groups = _groups(job)
    ids = expand_chain_ids((group.ids, group.count) for group in groups)
    entity_of: dict[tuple, int] = {}
    copies: dict[int, int] = {}
    chains: list[Chain] = []
    for group, chain_ids in zip(groups, ids, strict=True):
        entity_id = entity_of.setdefault(group.key, len(entity_of))
        for chain_id in chain_ids:
            sym_id = copies.get(entity_id, 0)
            copies[entity_id] = sym_id + 1
            chains.append(
                Chain(
                    chain_id,
                    entity_id,
                    group.mol_type,
                    group.residues,
                    sym_id,
                    group.modified,
                    group.entry_index,
                    group.span,
                    group.cyclic,
                )
            )
    return chains
