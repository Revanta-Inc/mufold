from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mufold.job import DNA, RNA, Assembly, Ligand, Protein
from mufold.models.opendde.data.constants import STD_RESIDUES
from mufold.models.opendde.data.constraints import DistanceConstraintLike, resolve_distance_constraint
from mufold.models.opendde.data.design import sanitize_masked_external_features, sanitize_unknown_residue_atoms
from mufold.models.opendde.data.features import build_features
from mufold.models.opendde.data.msa import ChainMsa, assemble_msa, token_columns
from mufold.models.opendde.data.structure import (
    CAPABILITIES,
    Chain,
    apply_covalent_bonds,
    build_atom_array,
    chains_for_job,
    resolve_components,
)
from mufold.models.opendde.data.template import ChainTemplates, EncodedTemplate, encode_template, template_slots
from mufold.prepared import PreparedJob

__all__ = ["JobFeatures", "features_for_job"]


@dataclass(frozen=True, slots=True)
class JobFeatures(PreparedJob):
    _atom_token_key = "atom_to_token_idx"
    _atom_mask_key = "atom_mask"
    _token_mask_key = "token_mask"

    @property
    def n_structural_token(self) -> int:
        if "structural_token_mask" in self.features:
            return int(np.count_nonzero(self.features["structural_token_mask"]))
        return len(self.features["structural_token_index"])

    @property
    def has_msa(self) -> bool:
        return "msa" in self.features

    @property
    def has_templates(self) -> bool:
        return "template_distogram" in self.features

    @property
    def has_distance_constraint(self) -> bool:
        return "distance_constraint" in self.features


def _chain_msas(
    job: Assembly,
    chains: Sequence[Chain],
    asym_id: np.ndarray,
    *,
    use_rna_msa: bool,
) -> list[ChainMsa]:
    """One alignment input per chain copy, in asym order."""
    out: list[ChainMsa] = []
    for index, chain in enumerate(chains):
        entity = job.components[chain.entity_id]
        if isinstance(entity, Ligand):
            out.append(ChainMsa("ligand", "X" * int(np.count_nonzero(asym_id == index))))
            continue
        if isinstance(entity, Protein):
            unpaired = entity.unpaired_msa or ""
            paired = entity.paired_msa or ""
        elif isinstance(entity, RNA):
            unpaired = (entity.unpaired_msa or "") if use_rna_msa else ""
            paired = ""
        else:
            assert isinstance(entity, DNA)
            unpaired = paired = ""
        out.append(ChainMsa(chain.mol_type, entity.sequence, unpaired=unpaired, paired=paired))
    return out


def _chain_templates(job: Assembly, chains: Sequence[Chain], chain_msas: Sequence[ChainMsa]) -> list[ChainTemplates]:
    encoded: dict[int, tuple[EncodedTemplate, ...]] = {}
    out: list[ChainTemplates] = []
    for chain, msa in zip(chains, chain_msas, strict=True):
        entity = job.components[chain.entity_id]
        if isinstance(entity, Protein) and entity.templates:
            if chain.entity_id not in encoded:
                encoded[chain.entity_id] = tuple(encode_template(t, entity.sequence) for t in entity.templates)
            templates = encoded[chain.entity_id]
        else:
            templates = ()
        out.append(ChainTemplates(len(msa.sequence), templates))
    return out


def features_for_job(
    job: Assembly,
    *,
    n_queries: int = 32,
    n_keys: int = 128,
    rng: np.random.Generator | None = None,
    msa_depth: int | None = None,
    msa_pair_as_unpair: bool = True,
    use_rna_msa: bool | None = None,
    distance_constraint: DistanceConstraintLike | None = None,
    sanitize_unknown: bool = True,
) -> JobFeatures:
    """Chains without alignments use their query sequence alone."""
    if use_rna_msa is None:
        use_rna_msa = any(
            isinstance(e, RNA) and bool(e.unpaired_msa and e.unpaired_msa.strip()) for e in job.components
        )
    CAPABILITIES.validate(job.components, bonds=job.bonds)
    chains = chains_for_job(job)
    components = resolve_components(job)
    smiles_atom_names = {
        chain.chain_id: components[chain.residues[0]].atom_name.tolist()
        for chain in chains
        if isinstance(entity := job.components[chain.entity_id], Ligand) and entity.smiles is not None
    }
    atom_array = apply_covalent_bonds(
        build_atom_array(chains, components=components),
        job.named_bonds(smiles_atom_names),
        components=components,
    )
    if sanitize_unknown:
        atom_array = sanitize_unknown_residue_atoms(atom_array)
    features = build_features(atom_array, n_queries=n_queries, n_keys=n_keys, rng=rng)

    chain_msas = _chain_msas(job, chains, features["asym_id"], use_rna_msa=use_rna_msa)
    columns = token_columns(features["asym_id"], features["residue_index"], [c.sequence for c in chain_msas])
    # `profile` and `deletion_mean` replace the no-alignment placeholders.
    features |= assemble_msa(chain_msas, columns, msa_pair_as_unpair=msa_pair_as_unpair, depth_limit=msa_depth)

    # Always: the model reads template slots even with no templates at all.
    features |= template_slots(_chain_templates(job, chains, chain_msas), columns)

    if sanitize_unknown:
        centers = np.flatnonzero(atom_array.get_annotation("center_atom_mask"))
        center_res = atom_array.res_name[centers].astype(str)
        center_mol = atom_array.get_annotation("mol_type")[centers].astype(str)
        masked = np.isin(center_res, ("UNK", "N", "DN")) & np.isin(center_mol, ("protein", "rna", "dna"))
        if masked.any():
            unknown_id = np.zeros(len(masked), dtype=np.int64)
            unknown_id[masked] = np.asarray([STD_RESIDUES[name] for name in center_res[masked]], dtype=np.int64)
            sanitize_masked_external_features(features, masked, unknown_id)

    if distance_constraint is not None:
        features["distance_constraint"] = resolve_distance_constraint(
            distance_constraint,
            atom_array,
            features["atom_to_token_idx"],
            len(features["token_index"]),
        )

    return JobFeatures(name=job.name, features=features, atom_array=atom_array, components=components)
