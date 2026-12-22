"""Fetch and slice canonical protein sequences from UniProt and RCSB PDB."""

import re
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal

import httpx

from mufold import __version__
from mufold.alphabet import AMINO_ACIDS_WITH_X

__all__ = [
    "RCSB_GRAPHQL_URL",
    "UNIPROT_URL",
    "ResiduesLike",
    "ResolvedInput",
    "fetch_pdb",
    "fetch_uniprot",
    "resolve_component",
    "resolve_sequence",
    "slice_sequence",
]

UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/{}.fasta"
RCSB_GRAPHQL_URL = "https://data.rcsb.org/graphql"

type ResiduesLike = str | tuple[int | None, int | None]

_VALID_AA = frozenset(AMINO_ACIDS_WITH_X)
_VALID_DNA = frozenset("ATCGN")
_VALID_RNA = frozenset("AUCGN")
_SPAN_RE = re.compile(r"^(\d+)?-(\d+)?$")
_RCSB_QUERY = """
query($id: String!) {
  entry(entry_id: $id) {
    polymer_entities {
      rcsb_polymer_entity_container_identifiers { asym_ids auth_asym_ids }
      entity_poly { type pdbx_seq_one_letter_code_can }
    }
  }
}
"""


def _clean_nucleic(seq: str, valid: frozenset[str], kind: str, label: str) -> str:
    cleaned = "".join(seq.split()).upper()
    if not cleaned:
        raise ValueError(f"{label} is empty")
    if bad := sorted(set(cleaned) - valid):
        allowed = "".join(sorted(valid))
        raise ValueError(f"{label} contains unsupported {kind} characters {''.join(bad)!r}; use {allowed}")
    return cleaned


@dataclass(frozen=True, slots=True)
class ResolvedInput:
    kind: Literal["protein", "dna", "rna", "ligand"]
    sequence: str | None = None
    smiles: str | None = None
    ccd_codes: tuple[str, ...] = ()
    source: str | None = None


def slice_sequence(sequence: str, residues: ResiduesLike, *, label: str = "sequence") -> str:
    """Slice a sequence with 1-based inclusive bounds ('1-76', '25-', '-120', '1-50,80-150', or (start, end))."""
    spans = [residues] if isinstance(residues, tuple) else []
    if not isinstance(residues, tuple):
        for part in (p.strip() for p in residues.split(",")):
            if m := _SPAN_RE.match(part):
                spans.append((int(m[1]) if m[1] else None, int(m[2]) if m[2] else None))
            elif part.isdigit():
                spans.append((int(part), int(part)))
            else:
                raise ValueError(f"invalid residue range {part!r}; expected e.g. '1-76', '25-', or '-120'")

    n = len(sequence)
    chunks: list[str] = []
    for start, end in spans:
        if start is None and end is None:
            raise ValueError("residue range must specify a start or an end")
        lo = 1 if start is None else start
        hi = n if end is None else end
        if lo < 1 or hi < 1 or lo > hi or hi > n:
            raise ValueError(f"residue range {lo}-{hi} is out of bounds for {label} of length {n}")
        chunks.append(sequence[lo - 1 : hi])
    return "".join(chunks)


def _client_ctx(client: httpx.Client | None) -> nullcontext[httpx.Client] | httpx.Client:
    if client is not None:
        return nullcontext(client)
    return httpx.Client(timeout=30.0, follow_redirects=True, headers={"User-Agent": f"mufold/{__version__}"})


def fetch_uniprot(accession: str, *, residues: ResiduesLike | None = None, client: httpx.Client | None = None) -> str:
    """Fetch a canonical UniProt sequence and optionally slice it (1-based inclusive)."""
    acc = accession.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", acc):
        raise ValueError(f"invalid UniProt accession {accession!r}")

    with _client_ctx(client) as http:
        resp = http.get(UNIPROT_URL.format(acc))
        if resp.status_code == 404:
            raise ValueError(f"UniProt entry {acc!r} not found")
        resp.raise_for_status()

    seq_lines: list[str] = []
    seen = False
    for line in (l.strip() for l in resp.text.splitlines() if l.strip()):
        if line.startswith(">"):
            if seen:
                break
            seen = True
        else:
            seq_lines.append(line)
    seq = _clean_aa("".join(seq_lines), f"uniprot:{acc}")
    return slice_sequence(seq, residues, label=f"uniprot:{acc}") if residues is not None else seq


def fetch_pdb(
    pdb_id: str,
    *,
    chains: str | Sequence[str] | None = None,
    residues: ResiduesLike | None = None,
    client: httpx.Client | None = None,
) -> dict[str, str]:
    """Fetch canonical protein chains from RCSB PDB as ``{chain_id: sequence}`` (1-based inclusive slicing)."""
    code = pdb_id.strip().upper()
    if not re.fullmatch(r"[A-Za-z0-9_]{4,}", code):
        raise ValueError(f"invalid PDB ID {pdb_id!r}")

    with _client_ctx(client) as http:
        resp = http.post(RCSB_GRAPHQL_URL, json={"query": _RCSB_QUERY, "variables": {"id": code}})
        resp.raise_for_status()
        entry = (resp.json().get("data") or {}).get("entry")
    if entry is None:
        raise ValueError(f"PDB entry {code!r} not found")

    proteins: dict[str, str] = {}
    aliases: dict[str, tuple[str, str]] = {}
    label_aliases: dict[str, tuple[str, str]] = {}
    for entity in entry.get("polymer_entities") or ():
        ids = entity.get("rcsb_polymer_entity_container_identifiers") or {}
        poly = entity.get("entity_poly") or {}
        ptype = str(poly.get("type") or "")
        seq = str(poly.get("pdbx_seq_one_letter_code_can") or "")
        auths = ids.get("auth_asym_ids") or ids.get("asym_ids") or ()
        labels = ids.get("asym_ids") or auths
        for i, auth in enumerate(auths):
            label = labels[i] if i < len(labels) else auth
            aliases[auth] = label_aliases[label] = (auth, ptype)
            if ptype.lower().startswith("polypeptide"):
                proteins[auth] = seq
    aliases = label_aliases | aliases

    if chains is None:
        if not proteins:
            raise ValueError(f"PDB entry {code!r} contains no protein chains")
        if residues is not None and len(proteins) > 1:
            raise ValueError(f"PDB {code!r} has multiple protein chains ({', '.join(proteins)}); specify a chain")
        selected = list(proteins.items())
    else:
        wanted = [c.strip() for c in (chains.split(",") if isinstance(chains, str) else chains)]
        selected = []
        for cid in wanted:
            if cid not in aliases:
                raise ValueError(f"chain {cid!r} not found in PDB {code!r} (protein chains: {', '.join(proteins)})")
            auth, ptype = aliases[cid]
            if auth not in proteins:
                raise ValueError(f"chain {cid!r} in PDB {code!r} is {ptype!r}, not a protein")
            selected.append((auth, proteins[auth]))

    out: dict[str, str] = {}
    for auth, raw_seq in selected:
        seq = _clean_aa(raw_seq, f"pdb:{code}:{auth}")
        out[auth] = slice_sequence(seq, residues, label=f"pdb:{code}:{auth}") if residues is not None else seq
    return out


def _clean_aa(seq: str, label: str) -> str:
    cleaned = "".join(seq.split()).upper()
    if not cleaned:
        raise ValueError(f"{label} is empty")
    if bad := sorted(set(cleaned) - _VALID_AA):
        raise ValueError(f"{label} contains unsupported amino-acid characters {''.join(bad)!r}; use A-Y or X")
    return cleaned


def resolve_component(spec: str, *, client: httpx.Client | None = None) -> list[ResolvedInput]:
    """Resolve a protein, DNA, RNA, SMILES, or CCD CLI specifier into ``ResolvedInput`` items."""
    raw = spec.strip()
    if not raw:
        raise ValueError("input specifier must not be empty")
    if ":" not in raw:
        return [ResolvedInput(kind="protein", sequence=_clean_aa(raw, "sequence"))]

    scheme_raw, rest = raw.split(":", 1)
    scheme = scheme_raw.strip().lower()
    value = rest.strip()

    if scheme == "protein":
        return [ResolvedInput(kind="protein", sequence=_clean_aa(value, "protein"))]
    if scheme == "dna":
        return [ResolvedInput(kind="dna", sequence=_clean_nucleic(value, _VALID_DNA, "DNA", "dna"))]
    if scheme == "rna":
        return [ResolvedInput(kind="rna", sequence=_clean_nucleic(value, _VALID_RNA, "RNA", "rna"))]
    if scheme == "smiles":
        if not value:
            raise ValueError("smiles: specifier must not be empty")
        return [ResolvedInput(kind="ligand", smiles=value)]
    if scheme == "ccd":
        codes = tuple(part.strip().upper() for part in value.split(",") if part.strip())
        if not codes:
            raise ValueError("ccd: specifier must include at least one CCD code")
        return [ResolvedInput(kind="ligand", ccd_codes=codes)]

    return [
        ResolvedInput(kind="protein", sequence=seq, source=source)
        for seq, source in resolve_sequence(raw, client=client)
    ]


def resolve_sequence(spec: str, *, client: httpx.Client | None = None) -> list[tuple[str, str | None]]:
    """Resolve a raw amino-acid sequence or ``uniprot:`` / ``pdb:`` spec into ``(sequence, source)`` pairs."""
    raw = spec.strip()
    if not raw:
        raise ValueError("sequence must not be empty")
    if ":" not in raw:
        return [(_clean_aa(raw, "sequence"), None)]

    parts = [p.strip() for p in raw.split(":")]
    scheme = parts[0].lower()

    if scheme == "uniprot" and len(parts) in (2, 3):
        residues = parts[2] if len(parts) == 3 else None
        seq = fetch_uniprot(parts[1], residues=residues, client=client)
        return [(seq, f"uniprot:{parts[1]}:{residues}" if residues else f"uniprot:{parts[1]}")]

    if scheme == "pdb" and len(parts) in (2, 3, 4):
        chains = parts[2] if (len(parts) == 4 or (len(parts) == 3 and "-" not in parts[2])) else None
        residues = parts[3] if len(parts) == 4 else (parts[2] if len(parts) == 3 and "-" in parts[2] else None)
        code = parts[1].upper()
        suffix = f":{residues}" if residues else ""
        return [
            (seq, f"pdb:{code}:{cid}{suffix}")
            for cid, seq in fetch_pdb(code, chains=chains, residues=residues, client=client).items()
        ]

    raise ValueError(
        f"unsupported sequence specifier {spec!r}; use raw amino acids, "
        "'uniprot:<id>[:<range>]', or 'pdb:<id>[:<chains>][:<range>]'"
    )
