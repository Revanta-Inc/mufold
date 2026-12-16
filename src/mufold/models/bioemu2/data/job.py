from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import ClassVar, Unpack, overload

from mufold.alphabet import AMINO_ACIDS_WITH_X
from mufold.job import Assembly as MuFoldJob
from mufold.job import Protein as MuFoldProtein
from mufold.requests import ChainOptions, Entity, InputCapabilities, expand_chain_ids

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


@dataclass(frozen=True, slots=True, init=False)
class Protein(Entity):
    sequence: str
    unpaired_msa: str | None = None
    paired_msa: str | None = None
    mol_type: ClassVar[str] = "protein"

    def __init__(
        self,
        sequence: str,
        unpaired_msa: str | None = None,
        paired_msa: str | None = None,
        **chains: Unpack[ChainOptions],
    ) -> None:
        super(Protein, self).__init__(**chains)
        object.__setattr__(self, "sequence", sequence)
        object.__setattr__(self, "unpaired_msa", unpaired_msa)
        object.__setattr__(self, "paired_msa", paired_msa)
        if not self.sequence or any(letter not in AMINO_ACIDS_WITH_X for letter in self.sequence):
            raise ValueError("BioEmu2 protein preparation requires canonical uppercase amino acids or 'X'")


@dataclass(frozen=True, slots=True)
class Job:
    name: str
    sequences: Sequence[Protein]
    capabilities: ClassVar[InputCapabilities] = CAPABILITIES

    def __post_init__(self) -> None:
        object.__setattr__(self, "sequences", tuple(self.sequences))
        self.capabilities.validate(self.sequences)


def coerce_job(job: Job | MuFoldJob) -> Job:
    """Validate and convert a shared :class:`mufold.Assembly` (or native BioEmu2 ``Job``) to BioEmu2's ``Job``."""
    if isinstance(job, Job):
        return job
    if not isinstance(job, MuFoldJob):
        raise TypeError(f"expected mufold.models.bioemu2.data.Job or mufold.Assembly, not {type(job).__name__}")
    CAPABILITIES.validate(job.components, bonds=job.bonds)
    proteins = tuple(
        Protein(
            entry.sequence,
            unpaired_msa=entry.unpaired_msa,
            paired_msa=entry.paired_msa,
            chain_ids=entry.chain_ids,
            copies=entry.copies,
        )
        for entry in job.components
        if isinstance(entry, MuFoldProtein)
    )
    return Job(job.name, proteins)


def to_mufold_job(job: Job | MuFoldJob) -> MuFoldJob:
    """Convert a native BioEmu2 ``Job`` (or shared :class:`mufold.Assembly`) into a :class:`mufold.Assembly`."""
    if isinstance(job, MuFoldJob):
        return job
    return MuFoldJob(
        name=job.name,
        components=tuple(
            MuFoldProtein(
                p.sequence,
                chain_ids=p.chain_ids,
                copies=p.copies,
                unpaired_msa=p.unpaired_msa,
                paired_msa=p.paired_msa,
            )
            for p in job.sequences
        ),
    )


def chains_for_job(job: Job | MuFoldJob) -> tuple[tuple[Protein, str, int, int], ...]:
    native = coerce_job(job)
    ids = expand_chain_ids((p.chain_ids, p.copy_count) for p in native.sequences)
    groups: dict[str, tuple[Protein, list[str]]] = {}
    for protein, names in zip(native.sequences, ids, strict=True):
        if protein.sequence not in groups:
            groups[protein.sequence] = protein, []
        previous, copies = groups[protein.sequence]
        if (previous.unpaired_msa, previous.paired_msa) != (protein.unpaired_msa, protein.paired_msa):
            raise ValueError("identical protein entities must supply identical MSAs")
        copies.extend(names)
    return tuple(
        (p, chain, entity, sym) for entity, (p, names) in enumerate(groups.values()) for sym, chain in enumerate(names)
    )


@overload
def fetch_msas(job: Job, *, pairing: bool = True, host_url: str | None = None) -> Job: ...


@overload
def fetch_msas(job: MuFoldJob, *, pairing: bool = True, host_url: str | None = None) -> MuFoldJob: ...


def fetch_msas(job: Job | MuFoldJob, *, pairing: bool = True, host_url: str | None = None) -> Job | MuFoldJob:
    """Fetch only entities with both MSAs absent; supplied alignments, including empty ones, are retained."""
    from mufold.msa_server import DEFAULT_HOST_URL, fetch_alignments
    from mufold.msa_server import fetch_msas as mufold_fetch_msas

    if isinstance(job, MuFoldJob):
        return mufold_fetch_msas(job, pairing=pairing, host_url=DEFAULT_HOST_URL if host_url is None else host_url)
    todo = [p.sequence for p in job.sequences if p.unpaired_msa is None and p.paired_msa is None]
    if not todo:
        return job
    found = fetch_alignments(todo, pairing=pairing, host_url=DEFAULT_HOST_URL if host_url is None else host_url)
    return replace(
        job,
        sequences=tuple(
            replace(p, unpaired_msa=found[p.sequence].unpaired, paired_msa=found[p.sequence].paired)
            if p.unpaired_msa is None and p.paired_msa is None and p.sequence in found
            else p
            for p in job.sequences
        ),
    )
