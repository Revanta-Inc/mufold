from mufold.alphabet import AMINO_ACIDS_WITH_X
from mufold.job import Assembly, Protein, resolved_chain_ids
from mufold.requests import InputCapabilities

CAPABILITIES = InputCapabilities(
    molecule_types=frozenset(("protein",)),
    smiles=False,
    templates=False,
    conditioning=False,
    cyclic=False,
    modifications=False,
    bonds=False,
    chain_breaks=False,
)


def chains_for_job(job: Assembly) -> tuple[tuple[Protein, str, int, int], ...]:
    if not isinstance(job, Assembly):
        raise TypeError(f"expected mufold.Assembly, not {type(job).__name__}")
    CAPABILITIES.validate(job.components, bonds=job.bonds)
    ids = resolved_chain_ids(job)
    groups: dict[str, tuple[Protein, list[str]]] = {}
    for entry, names in zip(job.components, ids, strict=True):
        assert isinstance(entry, Protein)
        if not entry.sequence or any(letter not in AMINO_ACIDS_WITH_X for letter in entry.sequence):
            raise ValueError("BioEmu2 protein preparation requires canonical uppercase amino acids or 'X'")
        if entry.sequence not in groups:
            groups[entry.sequence] = entry, []
        previous, copies = groups[entry.sequence]
        if (previous.unpaired_msa, previous.paired_msa) != (entry.unpaired_msa, entry.paired_msa):
            raise ValueError("identical protein entities must supply identical MSAs")
        copies.extend(names)
    return tuple(
        (p, chain, entity, sym) for entity, (p, names) in enumerate(groups.values()) for sym, chain in enumerate(names)
    )
