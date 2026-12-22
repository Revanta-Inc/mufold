import json

import httpx
import pytest

from mufold import Assembly, Protein
from mufold.sequences import (
    RCSB_GRAPHQL_URL,
    ResolvedInput,
    fetch_pdb,
    fetch_uniprot,
    resolve_component,
    resolve_sequence,
    slice_sequence,
)

UBQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"

_PDB = {
    "1UBQ": {
        "polymer_entities": [
            {
                "rcsb_polymer_entity_container_identifiers": {"asym_ids": ["A"], "auth_asym_ids": ["A"]},
                "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code_can": UBQ},
            }
        ]
    },
    "4HHB": {
        "polymer_entities": [
            {
                "rcsb_polymer_entity_container_identifiers": {"asym_ids": ["A", "C"], "auth_asym_ids": ["A", "C"]},
                "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code_can": "VLSPADKTNVKAAWGKVGAH"},
            },
            {
                "rcsb_polymer_entity_container_identifiers": {"asym_ids": ["B", "D"], "auth_asym_ids": ["B", "D"]},
                "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code_can": "VHLTPEEKSAVTALWGKVNV"},
            },
        ]
    },
    "6MJJ": {
        "polymer_entities": [
            {
                "rcsb_polymer_entity_container_identifiers": {"asym_ids": ["C"], "auth_asym_ids": ["A"]},
                "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code_can": "AAAA"},
            },
            {
                "rcsb_polymer_entity_container_identifiers": {"asym_ids": ["A"], "auth_asym_ids": ["C"]},
                "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code_can": "GGGG"},
            },
        ]
    },
    "8HNI": {
        "polymer_entities": [
            {
                "rcsb_polymer_entity_container_identifiers": {"asym_ids": ["A"], "auth_asym_ids": ["H"]},
                "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code_can": "MKTAYIAKQRQISFVKSHFSRQ"},
            },
            {
                "rcsb_polymer_entity_container_identifiers": {"asym_ids": ["B"], "auth_asym_ids": ["D"]},
                "entity_poly": {"type": "polydeoxyribonucleotide", "pdbx_seq_one_letter_code_can": "ACGTACGTACGT"},
            },
        ]
    },
}

_UNIPROT = {
    "P0CG48": f">sp|P0CG48|UBC_HUMAN\n{UBQ[:40]}\n{UBQ[40:]}\n",
    "P04637-2": ">sp|P04637-2|P53_HUMAN\nMEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAM\n",
}


def _mock_client() -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == RCSB_GRAPHQL_URL:
            pid = json.loads(request.content.decode())["variables"]["id"]
            return httpx.Response(200, json={"data": {"entry": _PDB.get(pid)}})
        acc = request.url.path.rsplit("/", 1)[-1].removesuffix(".fasta")
        return httpx.Response(200, text=_UNIPROT[acc]) if acc in _UNIPROT else httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_slice_sequence():
    seq = "ACDEFGHIKL"
    assert slice_sequence(seq, "1-4") == "ACDE"
    assert slice_sequence(seq, "8-") == "IKL"
    assert slice_sequence(seq, "-3") == "ACD"
    assert slice_sequence(seq, "1-3,8-10") == "ACDIKL"
    assert slice_sequence(seq, (2, 4)) == "CDE"

    for bad in ("", "-", "0-5", "5-2", "1-11", "11-", "abc"):
        with pytest.raises(ValueError, match="range"):
            slice_sequence(seq, bad)


def test_uniprot_and_pdb_fetching():
    client = _mock_client()

    assert fetch_uniprot("P0CG48", residues="1-10", client=client) == UBQ[:10]
    assert fetch_uniprot("P04637-2", residues=(1, 6), client=client) == "MEEPQS"

    assert list(fetch_pdb("4hhb", client=client)) == ["A", "C", "B", "D"]
    assert fetch_pdb("4HHB", chains="B,A", residues="1-5", client=client) == {"B": "VHLTP", "A": "VLSPA"}
    assert fetch_pdb("8HNI", client=client) == {"H": "MKTAYIAKQRQISFVKSHFSRQ"}
    assert fetch_pdb("8HNI", chains="A", client=client) == {"H": "MKTAYIAKQRQISFVKSHFSRQ"}
    assert fetch_pdb("6MJJ", chains="A,C", client=client) == {"A": "AAAA", "C": "GGGG"}

    with pytest.raises(ValueError, match="not a protein"):
        fetch_pdb("8HNI", chains="D", client=client)
    with pytest.raises(ValueError, match="multiple protein chains"):
        fetch_pdb("4HHB", residues="1-10", client=client)
    with pytest.raises(ValueError, match="not found"):
        fetch_uniprot("NOPE999", client=client)
    with pytest.raises(ValueError, match="not found"):
        fetch_pdb("9ZZZ", client=client)


def test_resolve_sequence_and_constructors():
    client = _mock_client()

    assert resolve_sequence(" acde ", client=client) == [("ACDE", None)]
    assert resolve_sequence("uniprot:P0CG48:1-5,72-", client=client) == [(UBQ[:5] + UBQ[71:], "uniprot:P0CG48:1-5,72-")]
    assert resolve_sequence("pdb:1UBQ:1-6", client=client) == [(UBQ[:6], "pdb:1UBQ:A:1-6")]
    assert resolve_sequence("pdb:4HHB:A,B:2-4", client=client) == [
        ("LSP", "pdb:4HHB:A:2-4"),
        ("HLT", "pdb:4HHB:B:2-4"),
    ]
    with pytest.raises(ValueError, match="unsupported sequence specifier"):
        resolve_sequence("AAA:GGG", client=client)

    assert Protein.from_uniprot("P0CG48", residues="1-10", ids="U", client=client).sequence == UBQ[:10]
    assert Protein.from_pdb("1UBQ", residues=(1, 8), client=client).sequence == UBQ[:8]
    assert Protein.from_pdb("4HHB", chain="B", residues="1-6", client=client).sequence == "VHLTPE"
    with pytest.raises(ValueError, match="multiple protein chains"):
        Protein.from_pdb("4HHB", client=client)

    job = Assembly.from_pdb("4HHB", chains=("A", "B"), residues="1-5", client=client)
    assert [(p.ids, p.sequence) for p in job.components if isinstance(p, Protein)] == [
        (("A",), "VLSPA"),
        (("B",), "VHLTP"),
    ]


def test_resolve_component():
    client = _mock_client()

    assert resolve_component(" acde ", client=client) == [ResolvedInput(kind="protein", sequence="ACDE")]
    assert resolve_component("protein:acde", client=client) == [ResolvedInput(kind="protein", sequence="ACDE")]
    assert resolve_component("dna: atcg ", client=client) == [ResolvedInput(kind="dna", sequence="ATCG")]
    assert resolve_component("rna: aucg ", client=client) == [ResolvedInput(kind="rna", sequence="AUCG")]
    assert resolve_component("smiles: CC(=O)O ", client=client) == [ResolvedInput(kind="ligand", smiles="CC(=O)O")]
    assert resolve_component("ccd: atp, mg ", client=client) == [ResolvedInput(kind="ligand", ccd_codes=("ATP", "MG"))]
    assert resolve_component("pdb:1UBQ:1-4", client=client) == [
        ResolvedInput(kind="protein", sequence=UBQ[:4], source="pdb:1UBQ:A:1-4")
    ]
    with pytest.raises(ValueError, match="unsupported DNA characters"):
        resolve_component("dna:AUCG", client=client)
    with pytest.raises(ValueError, match="unsupported RNA characters"):
        resolve_component("rna:ATCG", client=client)
    with pytest.raises(ValueError, match="smiles: specifier must not be empty"):
        resolve_component("smiles:", client=client)
    with pytest.raises(ValueError, match="ccd: specifier must include at least one CCD code"):
        resolve_component("ccd: , ", client=client)
