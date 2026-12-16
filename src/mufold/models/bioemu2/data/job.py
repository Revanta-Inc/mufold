from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import ClassVar, overload

from mufold.alphabet import AMINO_ACIDS_WITH_X
from mufold.job import Assembly as MuFoldAssembly
from mufold.job import Protein as MuFoldProtein
from mufold.requests import Entity, InputCapabilities, expand_chain_ids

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


@dataclass(frozen=True, slots=True)
class Protein(Entity):
    sequence: str
    unpaired_msa: str | None = None
    paired_msa: str | None = None
    mol_type: ClassVar[str] = "protein"

    def __post_init__(self) -> None:
        super(Protein, self).__post_init__()
        if not self.sequence or any(letter not in AMINO_ACIDS_WITH_X for letter in self.sequence):
            raise ValueError("BioEmu2 protein preparation requires canonical uppercase amino acids or 'X'")


@dataclass(frozen=True, slots=True)
class Assembly:
    components: Sequence[Protein]
    name: str = "assembly"
    capabilities: ClassVar[InputCapabilities] = CAPABILITIES

    def __post_init__(self) -> None:
        object.__setattr__(self, "components", tuple(self.components))
        self.capabilities.validate(self.components)


def coerce_job(job: Assembly | MuFoldAssembly) -> Assembly:
    """Validate and convert a shared or native assembly for BioEmu2."""
    if isinstance(job, Assembly):
        return job
    if not isinstance(job, MuFoldAssembly):
        raise TypeError(f"expected mufold.models.bioemu2.data.Assembly or mufold.Assembly, not {type(job).__name__}")
    CAPABILITIES.validate(job.components, bonds=job.bonds)
    proteins = tuple(
        Protein(
            entry.sequence,
            unpaired_msa=entry.unpaired_msa,
            paired_msa=entry.paired_msa,
            ids=entry.ids,
            copies=entry.copies,
        )
        for entry in job.components
        if isinstance(entry, MuFoldProtein)
    )
    return Assembly(proteins, name=job.name)


def to_mufold_job(job: Assembly | MuFoldAssembly) -> MuFoldAssembly:
    """Convert a native BioEmu2 ``Assembly`` (or shared :class:`mufold.Assembly`) into a :class:`mufold.Assembly`."""
    if isinstance(job, MuFoldAssembly):
        return job
    return MuFoldAssembly(
        tuple(
            MuFoldProtein(
                p.sequence,
                ids=p.ids,
                copies=p.copies,
                unpaired_msa=p.unpaired_msa,
                paired_msa=p.paired_msa,
            )
            for p in job.components
        ),
        name=job.name,
    )


def chains_for_job(job: Assembly | MuFoldAssembly) -> tuple[tuple[Protein, str, int, int], ...]:
    native = coerce_job(job)
    ids = expand_chain_ids((p.chain_ids, p.copy_count) for p in native.components)
    groups: dict[str, tuple[Protein, list[str]]] = {}
    for protein, names in zip(native.components, ids, strict=True):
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
def fetch_msas(job: Assembly, *, pairing: bool = True, host_url: str | None = None) -> Assembly: ...


@overload
def fetch_msas(job: MuFoldAssembly, *, pairing: bool = True, host_url: str | None = None) -> MuFoldAssembly: ...


def fetch_msas(
    job: Assembly | MuFoldAssembly, *, pairing: bool = True, host_url: str | None = None
) -> Assembly | MuFoldAssembly:
    """Fetch only entities with both MSAs absent; supplied alignments, including empty ones, are retained."""
    from mufold.msa_server import DEFAULT_HOST_URL, fetch_alignments
    from mufold.msa_server import fetch_msas as mufold_fetch_msas

    if isinstance(job, MuFoldAssembly):
        return mufold_fetch_msas(job, pairing=pairing, host_url=DEFAULT_HOST_URL if host_url is None else host_url)
    todo = [p.sequence for p in job.components if p.unpaired_msa is None and p.paired_msa is None]
    if not todo:
        return job
    found = fetch_alignments(todo, pairing=pairing, host_url=DEFAULT_HOST_URL if host_url is None else host_url)
    return replace(
        job,
        components=tuple(
            replace(p, unpaired_msa=found[p.sequence].unpaired, paired_msa=found[p.sequence].paired)
            if p.unpaired_msa is None and p.paired_msa is None and p.sequence in found
            else p
            for p in job.components
        ),
    )
