from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mufold.models.esmfold2.data.ccd import Ccd
from mufold.models.esmfold2.data.constants import (
    CHARGED_ATOMS,
    DNA_BACKBONE_ATOMS,
    DNA_HEAVY_ATOMS,
    DNA_RESIDUE_TO_RES_TYPE,
    DNA_RNA_LIGAND_INPUT_ID,
    DNA_UNK_RES_TYPE,
    ESM_PROTEIN_VOCAB,
    MOL_TYPE_DNA,
    MOL_TYPE_NONPOLYMER,
    MOL_TYPE_PROTEIN,
    PROTEIN_3TO1,
    PROTEIN_HEAVY_ATOMS,
    PROTEIN_RESIDUE_TO_RES_TYPE,
    PROTEIN_UNK_RES_TYPE,
    RNA_BACKBONE_ATOMS,
    RNA_HEAVY_ATOMS,
    RNA_RESIDUE_TO_RES_TYPE,
    RNA_UNK_RES_TYPE,
)
from mufold.models.esmfold2.data.structure import MOL_TYPE_NAMES, Chain
from mufold.requests import NamedBond

__all__ = [
    "Atom",
    "Token",
    "Tokenization",
    "representative_atoms",
    "resolve_bonds",
    "token_bonds",
    "tokenize_chains",
]

_ZERO_POS = np.zeros(3, np.float32)
_ZERO_POS.flags.writeable = False

type _AtomSpec = tuple[str, str, int, np.ndarray | None]
"""Name, element, formal charge, and position. None places the atom at the origin."""


@dataclass(frozen=True, slots=True)
class Atom:
    name: str
    element: str
    charge: int
    ref_pos: np.ndarray  # [3] float32 (zeros where the CCD gives none)
    token_index: int
    atom_index: int
    space_uid: int


@dataclass(frozen=True, slots=True)
class Token:
    """One token. ``residue_index`` is 0-based within its chain; ``mol_type`` and ``res_type`` are the features."""

    token_index: int
    residue_index: int
    residue_name: str
    mol_type: int
    res_type: int
    input_id: int
    asym_id: int
    sym_id: int
    entity_id: int
    atom_start: int
    atom_count: int


@dataclass(frozen=True, slots=True)
class Tokenization:
    """Tokens and atoms for a job, in order; ``chain_tokens[asym_id]`` is that chain's token range."""

    chains: tuple[Chain, ...]
    tokens: tuple[Token, ...]
    atoms: tuple[Atom, ...]
    chain_tokens: tuple[tuple[int, int], ...]


class _ChainTokens:
    """The tokens and atoms of one chain, numbered on from the chains before it."""

    def __init__(self, chain: Chain, asym_id: int, token_offset: int, atom_offset: int, space_uid: int) -> None:
        self.chain, self.asym_id = chain, asym_id
        self.mol_type = MOL_TYPE_NAMES.index(chain.mol_type)
        self.token_offset, self.atom_offset, self.space_uid = token_offset, atom_offset, space_uid
        self.tokens: list[Token] = []
        self.atoms: list[Atom] = []

    def _token(self, residue_index: int, name: str, res_type: int, input_id: int, atoms: Sequence[_AtomSpec]) -> None:
        token_index, atom_start = self.token_offset + len(self.tokens), self.atom_offset + len(self.atoms)
        for i, (atom_name, element, charge, position) in enumerate(atoms):
            ref_pos = _ZERO_POS if position is None else position
            self.atoms.append(Atom(atom_name, element, charge, ref_pos, token_index, atom_start + i, self.space_uid))
        self.tokens.append(
            Token(
                token_index,
                residue_index,
                name,
                self.mol_type,
                res_type,
                input_id,
                self.asym_id,
                self.chain.copy_index,
                self.chain.entity_id,
                atom_start,
                len(atoms),
            )
        )

    def residue(self, residue_index: int, name: str, res_type: int, input_id: int, atoms: Sequence[_AtomSpec]) -> None:
        self._token(residue_index, name, res_type, input_id, atoms)
        self.space_uid += 1

    def residue_per_atom(self, residue_index: int, name: str, res_type: int, atoms: Sequence[_AtomSpec]) -> None:
        """A residue with one token per atom, none if all were dropped; it still takes a ``space_uid``."""
        for atom in atoms:
            self._token(residue_index, name, res_type, DNA_RNA_LIGAND_INPUT_ID, [atom])
        self.space_uid += 1


def _esm_input_id(name: str) -> int:
    letter = PROTEIN_3TO1.get(name)
    return DNA_RNA_LIGAND_INPUT_ID if letter is None else ESM_PROTEIN_VOCAB[letter]


def _standard_atoms(ccd: Ccd, names: Sequence[str], res_type: int, charge_key: str) -> list[_AtomSpec]:
    return [
        (name, name[0], CHARGED_ATOMS.get((charge_key, name), 0), ccd.idealized_atom_pos(res_type, name))
        for name in names
    ]


def _modified_atoms(ccd: Ccd, code: str, backbone: Sequence[str], *, terminal: bool) -> list[_AtomSpec]:
    atoms = ccd.atoms(code)
    if atoms is None:
        return [(name[0], name[0], 0, None) for name in backbone]
    leaving = set() if terminal else ccd.leaving_atoms(code)
    return [
        (name, element, charge, ccd.ligand_atom_pos(code, name))
        for name, element, charge in atoms
        if name not in leaving
    ]


def _tokenize_protein(out: _ChainTokens, ccd: Ccd) -> None:
    """Standard residues are one token, modified or unknown-code ones one per atom."""
    residues = out.chain.residues
    for res_idx, res_name in enumerate(residues):
        if res_idx not in out.chain.modified and res_name in PROTEIN_HEAVY_ATOMS:
            res_type = PROTEIN_RESIDUE_TO_RES_TYPE.get(res_name, PROTEIN_UNK_RES_TYPE)
            atoms = _standard_atoms(ccd, PROTEIN_HEAVY_ATOMS[res_name], res_type, res_name)
            out.residue(res_idx, res_name, res_type, _esm_input_id(res_name), atoms)
            continue
        atoms = _modified_atoms(
            ccd, res_name, PROTEIN_HEAVY_ATOMS["UNK"], terminal=res_idx == len(residues) - 1 and not out.chain.cyclic
        )
        if len(atoms) == 1:  # a one-atom residue (an NH2 cap) has no local frame: it sits at the origin
            atoms = [(*atoms[0][:3], None)]
        out.residue_per_atom(res_idx, res_name, PROTEIN_UNK_RES_TYPE, atoms)


def _tokenize_nucleotide(out: _ChainTokens, ccd: Ccd) -> None:
    """Standard bases one token, unknown ones backbone-only, modified per atom."""
    dna = out.mol_type == MOL_TYPE_DNA
    heavy_atoms, res_types = (
        (DNA_HEAVY_ATOMS, DNA_RESIDUE_TO_RES_TYPE) if dna else (RNA_HEAVY_ATOMS, RNA_RESIDUE_TO_RES_TYPE)
    )
    backbone = DNA_BACKBONE_ATOMS if dna else RNA_BACKBONE_ATOMS
    residues = out.chain.residues
    for res_idx, res_name in enumerate(residues):
        modified = res_idx in out.chain.modified
        if not modified and res_name in heavy_atoms:
            res_type = res_types[res_name]
            atoms = _standard_atoms(ccd, heavy_atoms[res_name], res_type, res_name)
            out.residue(res_idx, res_name, res_type, DNA_RNA_LIGAND_INPUT_ID, atoms)
        elif not modified and res_name == "UNK":
            # Unknown nucleotide: backbone only, no idealized positions.
            unknown = [(name, name[0], 0, None) for name in backbone]
            out.residue(
                res_idx, res_name, DNA_UNK_RES_TYPE if dna else RNA_UNK_RES_TYPE, DNA_RNA_LIGAND_INPUT_ID, unknown
            )
        else:
            # A modified nucleotide's atom tokens take the *protein* unknown res_type.
            atoms = _modified_atoms(
                ccd, res_name, backbone, terminal=res_idx == len(residues) - 1 and not out.chain.cyclic
            )
            out.residue_per_atom(res_idx, res_name, PROTEIN_UNK_RES_TYPE, atoms)


def _tokenize_ligand(out: _ChainTokens, ccd: Ccd, *, covalent: bool) -> None:
    """One token per atom of each CCD component; leaving atoms only if covalent."""
    for res_idx, code in enumerate(out.chain.residues):
        atoms = ccd.atoms(code)
        if atoms is None:
            raise ValueError(
                f"CCD component {code!r} not found (ligands are CCD codes; the CCD store has no such component)"
            )
        leaving = ccd.leaving_atoms(code) if covalent else set()
        kept = [
            (name, element, charge, ccd.ligand_atom_pos(code, name))
            for name, element, charge in atoms
            if name not in leaving
        ]
        out.residue_per_atom(res_idx, code, PROTEIN_UNK_RES_TYPE, kept)


def tokenize_chains(chains: Sequence[Chain], ccd: Ccd, bonds: Sequence[NamedBond] = ()) -> Tokenization:
    """Tokenize every chain in order, numbering tokens, atoms and residues."""
    covalent_chains = {ref[0] for bond in bonds for ref in bond}
    tokens: list[Token] = []
    atoms: list[Atom] = []
    ranges: list[tuple[int, int]] = []
    space_uid_offset = 0
    for asym_id, chain in enumerate(chains):
        out = _ChainTokens(chain, asym_id, len(tokens), len(atoms), space_uid_offset)
        if chain.mol_type == "protein":
            _tokenize_protein(out, ccd)
        elif chain.mol_type == "ligand":
            _tokenize_ligand(out, ccd, covalent=chain.chain_id in covalent_chains)
        else:
            _tokenize_nucleotide(out, ccd)
        ranges.append((len(tokens), len(tokens) + len(out.tokens)))
        tokens.extend(out.tokens)
        atoms.extend(out.atoms)
        # Residues without a kept atom advance `space_uid` inside a chain but not between chains.
        space_uid_offset += len({a.space_uid for a in out.atoms})
    return Tokenization(tuple(chains), tuple(tokens), tuple(atoms), tuple(ranges))


def _atom_tokenized(token: Token) -> bool:
    return token.mol_type == MOL_TYPE_NONPOLYMER or token.res_type == PROTEIN_UNK_RES_TYPE


def _ccd_bonds(tokenization: Tokenization, ccd: Ccd) -> list[tuple[int, int]]:
    """Token pairs bonded within each atom-tokenized residue: its CCD bonds, all pairs if the CCD lists none."""
    tokens = tokenization.tokens
    residues: dict[tuple[int, int], list[tuple[str, int]]] = defaultdict(list)
    for atom in tokenization.atoms:
        token = tokens[atom.token_index]
        if _atom_tokenized(token):
            residues[token.asym_id, token.residue_index].append((atom.name, atom.token_index))
    pairs = []
    for atom_list in residues.values():
        by_name = dict(atom_list)
        listed = ccd.bonds(tokens[atom_list[0][1]].residue_name)
        if listed:
            pairs += [(by_name[a], by_name[b]) for a, b in listed if a in by_name and b in by_name]
        else:
            indices = [token_index for _, token_index in atom_list]
            pairs += [(i, j) for i in indices for j in indices]
    return pairs


def _peptide_bonds(tokenization: Tokenization) -> list[tuple[int, int]]:
    atoms = tokenization.atoms
    residues: dict[tuple[int, int], list[Token]] = defaultdict(list)
    for token in tokenization.tokens:
        if token.mol_type == MOL_TYPE_PROTEIN:
            residues[token.asym_id, token.residue_index].append(token)

    def backbone_token(res_tokens: list[Token], atom_name: str) -> int:
        for token in res_tokens:
            if any(a.name == atom_name for a in atoms[token.atom_start : token.atom_start + token.atom_count]):
                return token.token_index
        # An atom-tokenized residue with no atom of that name (ACE has no N, NH2 no C): its first token.
        return res_tokens[0].token_index

    pairs = []
    for (asym_id, res_idx), res_tokens in residues.items():
        if not any(t.res_type == PROTEIN_UNK_RES_TYPE for t in res_tokens):
            continue
        if previous := residues.get((asym_id, res_idx - 1)):
            pairs.append((backbone_token(previous, "C"), backbone_token(res_tokens, "N")))
        if following := residues.get((asym_id, res_idx + 1)):
            pairs.append((backbone_token(res_tokens, "C"), backbone_token(following, "N")))
    return pairs


def token_bonds(tokenization: Tokenization, bonds: Sequence[NamedBond], ccd: Ccd) -> np.ndarray:
    """The dense `[L, L, 1]` bond matrix."""
    atoms = tokenization.atoms
    pairs = _ccd_bonds(tokenization, ccd)
    pairs += [(atoms[i].token_index, atoms[j].token_index) for i, j in resolve_bonds(tokenization, bonds)]
    pairs += _peptide_bonds(tokenization)
    n_tokens = len(tokenization.tokens)
    matrix = np.zeros((n_tokens, n_tokens, 1), np.float32)
    for i, j in pairs:
        if i != j:
            matrix[i, j, 0] = matrix[j, i, 0] = 1.0
    return matrix


def resolve_bonds(tokenization: Tokenization, bonds: Sequence[NamedBond]) -> list[tuple[int, int]]:
    """The job's covalent bonds as pairs of atom indices (`resolve_bond_atom` in `compute_token_bonds`)."""
    tokens, atoms, chains = tokenization.tokens, tokenization.atoms, tokenization.chains
    chain_by_id = {c.chain_id: asym for asym, c in enumerate(chains)}
    chain_res_atoms: dict[tuple[int, int], list[int]] = defaultdict(list)
    for atom in atoms:
        t = tokens[atom.token_index]
        chain_res_atoms[(t.asym_id, t.residue_index)].append(atom.atom_index)
    residues_in_chain: dict[int, set[int]] = defaultdict(set)
    for t in tokens:
        residues_in_chain[t.asym_id].add(t.residue_index)

    def resolve(ref: tuple[str, int, str]) -> int:
        chain_id, residue, atom = ref
        asym_id = chain_by_id.get(chain_id)
        if asym_id is None:
            raise ValueError(
                f"Invalid covalent bond: chain_id '{chain_id}' does not exist. Available chain IDs: {list(chain_by_id)}"
            )
        res_atoms = chain_res_atoms.get((asym_id, residue - 1), [])
        if not res_atoms:
            n_res = len(residues_in_chain[asym_id])
            raise ValueError(
                f"Invalid covalent bond: residue {residue} does not exist in chain '{chain_id}'. "
                f"Chain '{chain_id}' has {n_res} residues (numbered 1-{n_res})."
            )
        names = [atoms[i].name for i in res_atoms]
        if atom not in names:
            raise ValueError(
                f"Invalid covalent bond: residue {residue} of chain '{chain_id}' has no atom {atom!r}. "
                f"Its atoms are {names} (leaving atoms of a bonded ligand are dropped)."
            )
        return res_atoms[names.index(atom)]

    return [(resolve(atom1), resolve(atom2)) for atom1, atom2 in bonds]


def _representative_names(token: Token) -> tuple[str, ...]:
    """Atom names ``compute_representative_atoms`` tries, in order, before the token's first atom."""
    if token.mol_type == MOL_TYPE_PROTEIN:
        return ("CB", "CA")
    if token.mol_type == MOL_TYPE_NONPOLYMER:
        return ()
    if token.res_type in (RNA_UNK_RES_TYPE, DNA_UNK_RES_TYPE):
        return ("C1'",)
    if token.res_type in (23, 24, 28, 29):  # the purines: A and G, RNA and DNA
        return ("C4", "C1'")
    return ("C2", "C1'")


def representative_atoms(tokenization: Tokenization) -> np.ndarray:
    """The `distogram_atom_idx` feature, one atom index per token."""
    atoms = tokenization.atoms
    out = np.zeros(len(tokenization.tokens), np.int64)
    for token in tokenization.tokens:
        by_name = {a.name: a.atom_index for a in atoms[token.atom_start : token.atom_start + token.atom_count]}
        out[token.token_index] = next(
            (by_name[n] for n in _representative_names(token) if n in by_name), token.atom_start
        )
    return out
