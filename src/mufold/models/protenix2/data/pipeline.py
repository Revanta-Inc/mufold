from dataclasses import dataclass

import numpy as np
from biotite.structure import AtomArray

from mufold.job import DNA, RNA, Assembly, Entry, Protein
from mufold.models.protenix2.data.features import Rng, build_features
from mufold.models.protenix2.data.msa import ChainMsa, assemble_msa, chain_msa, map_to_standard
from mufold.models.protenix2.data.structure import build_atom_array_and_components
from mufold.models.protenix2.data.template import ChainTemplates, assemble_templates
from mufold.models.protenix2.data.tokens import tokenize
from mufold.prepared import PreparedJob
from mufold.templates import Template

__all__ = ["JobFeatures", "features_for_job"]


@dataclass(frozen=True, slots=True)
class JobFeatures(PreparedJob):
    # Keep the source with the job: sequence-design templates must use the same CCD.
    conformer_namespace: str = "protenix2"

    _atom_token_key = "atom_to_token_idx"
    _atom_mask_key = "atom_mask"
    _token_mask_key = "token_mask"
    _mol_type_key = "entity_mol_type"  # A free amino acid belongs to a ligand entity.

    @property
    def n_msa(self) -> int:
        return len(self.features["msa"])


@dataclass(frozen=True, slots=True)
class _Slot:
    entity_id: int
    entity: Entry
    sequence: str
    chain_id: str


def _metadata(job: Assembly, array: AtomArray) -> list[_Slot]:
    asym, chain_ids = array.get_annotation("asym_id_int"), array.chain_id
    slots: list[_Slot] = []
    current = 0
    for entity_id, entity in enumerate(job.components):
        if isinstance(entity, Protein | DNA | RNA):
            sequence = entity.sequence
        else:
            sequence = "X" * int(np.count_nonzero(asym == current))
        for copy in range(entity.copy_count):
            chain_id = str(chain_ids[asym == current + copy][0])
            slots.append(_Slot(entity_id, entity, sequence, chain_id))
        current += entity.copy_count
    return slots


def _chain_msas(slots: list[_Slot], *, msa_pair_as_unpair: bool, use_rna_msa: bool) -> list[ChainMsa]:
    out = []
    for slot in slots:
        entity = slot.entity
        if isinstance(entity, Protein):
            out.append(
                chain_msa(
                    "protein",
                    slot.sequence,
                    slot.chain_id,
                    unpaired=entity.unpaired_msa,
                    paired=entity.paired_msa,
                    pair_as_unpair=msa_pair_as_unpair,
                )
            )
        elif isinstance(entity, RNA):
            out.append(
                chain_msa("rna", slot.sequence, slot.chain_id, unpaired=entity.unpaired_msa if use_rna_msa else None)
            )
        elif isinstance(entity, DNA):
            out.append(chain_msa("dna", slot.sequence, slot.chain_id))
        else:
            out.append(ChainMsa("ligand", slot.sequence, slot.chain_id))
    return out


def _chain_templates(slots: list[_Slot], *, use_templates: bool) -> list[ChainTemplates]:
    parsed: dict[int, tuple[Template, ...]] = {}
    out = []
    for slot in slots:
        entity = slot.entity
        if not isinstance(entity, Protein):
            out.append(ChainTemplates(slot.entity_id, slot.sequence, protein=False))
            continue
        if slot.entity_id not in parsed:
            parsed[slot.entity_id] = tuple(entity.templates) if use_templates else ()
        out.append(ChainTemplates(slot.entity_id, slot.sequence, protein=True, templates=parsed[slot.entity_id]))
    return out


def features_for_job(
    job: Assembly,
    *,
    rng: Rng | None = None,
    msa_pair_as_unpair: bool = True,
    use_rna_msa: bool | None = None,
    use_templates: bool = True,
    ref_pos_augment: bool = True,
    conformer_namespace: str = "protenix2",
) -> JobFeatures:
    """Missing alignments use the query alone. The RNG controls per-residue conformer rotation and translation."""
    if use_rna_msa is None:
        use_rna_msa = any(
            isinstance(e, RNA) and bool(e.unpaired_msa and e.unpaired_msa.strip()) for e in job.components
        )
    array, components = build_atom_array_and_components(job, conformer_namespace=conformer_namespace)
    tokens = tokenize(array)
    features = build_features(array, tokens, ref_pos_augment=ref_pos_augment, rng=rng)

    centers = np.flatnonzero(array.get_annotation("center_atom_mask"))
    asym, residue = array.get_annotation("asym_id_int")[centers], array.res_id[centers]
    slots = _metadata(job, array)
    columns = map_to_standard(asym, residue, [slot.sequence for slot in slots])

    chains = _chain_msas(slots, msa_pair_as_unpair=msa_pair_as_unpair, use_rna_msa=use_rna_msa)
    features |= assemble_msa(chains, columns)
    features |= assemble_templates(_chain_templates(slots, use_templates=use_templates), columns)

    features["token_mask"] = np.ones(len(tokens), bool)
    features["atom_mask"] = np.ones(len(array), bool)
    features["msa_row_mask"] = np.ones(len(features["msa"]), bool)
    return JobFeatures(
        name=job.name,
        features=features,
        atom_array=array,
        conformer_namespace=conformer_namespace,
        components=components,
    )
