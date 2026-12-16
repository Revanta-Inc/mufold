from dataclasses import dataclass
from pathlib import Path

from mufold.ccd import ConformerStore
from mufold.job import Assembly, Ligand
from mufold.models.esmfold2.data.ccd import Ccd, default_ccd
from mufold.models.esmfold2.data.features import build_features
from mufold.models.esmfold2.data.lm import lm_inputs
from mufold.models.esmfold2.data.msa import MAX_ROWS, msa_features
from mufold.models.esmfold2.data.structure import _LINKAGE, Chain, build_atom_array, chains_for_job, resolve_components
from mufold.models.esmfold2.data.tokens import Token, resolve_bonds, token_bonds, tokenize_chains
from mufold.prepared import PreparedJob
from mufold.requests import NamedBond

__all__ = ["JobFeatures", "features_for_job"]

_LM_BUCKET = 64


def _cyclic_bonds(chains: list[Chain], existing: tuple[NamedBond, ...]) -> tuple[NamedBond, ...]:
    """Head-to-tail covalent bonds for ``cyclic=True`` polymer chains (bond-only closure for ESMFold2)."""
    seen = {frozenset(bond) for bond in existing}
    extra: list[NamedBond] = []
    for chain in chains:
        if not chain.cyclic:
            continue
        linkage = _LINKAGE.get(chain.mol_type)
        if linkage is None:
            continue
        forward, back = linkage
        bond = ((chain.chain_id, len(chain.residues), forward), (chain.chain_id, 1, back))
        pair = frozenset(bond)
        if pair not in seen:
            seen.add(pair)
            extra.append(bond)
    return (*existing, *extra)


@dataclass(frozen=True, slots=True)
class JobFeatures(PreparedJob):
    chains: tuple[Chain, ...]
    tokens: tuple[Token, ...]

    _atom_mask_key = "atom_attention_mask"
    _token_mask_key = "token_attention_mask"

    @property
    def lm_pad_length(self) -> int:
        length = lm_inputs(self.features).length
        return -(-length // _LM_BUCKET) * _LM_BUCKET


def features_for_job(
    job: Assembly,
    *,
    ccd: Ccd | ConformerStore | Path | str | None = None,
    msa_max_rows: int = MAX_ROWS,
) -> JobFeatures:
    chains = chains_for_job(job)
    components = resolve_components(job)
    needed_codes = {code for chain in chains for code in chain.residues}
    if isinstance(ccd, Ccd):
        lookup = ccd.with_components(components)
    elif isinstance(ccd, ConformerStore):
        lookup = Ccd(ccd, overrides=components)
    elif ccd is None and components and needed_codes <= components.keys():
        lookup = Ccd(None, overrides=components)
    else:
        lookup = default_ccd(ccd).with_components(components)
    smiles_atom_names = {
        chain.chain_id: components[chain.residues[0]].atom_name.tolist()
        for chain in chains
        if isinstance(entry := job.components[chain.entry_index], Ligand) and entry.smiles is not None
    }
    all_bonds = _cyclic_bonds(chains, job.named_bonds(smiles_atom_names))
    tokenization = tokenize_chains(chains, lookup, all_bonds)
    bonds = token_bonds(tokenization, all_bonds, lookup)
    features = build_features(tokenization, bonds)
    features |= msa_features(job, chains, features, max_seqs=msa_max_rows)
    atom_array = build_atom_array(tokenization, lookup, resolve_bonds(tokenization, all_bonds))
    return JobFeatures(job.name, features, atom_array, tuple(chains), tokenization.tokens, components=components)
