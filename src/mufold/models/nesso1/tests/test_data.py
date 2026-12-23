import json
import re

import numpy as np
import pytest
from tensorferry import exists

from mufold import DNA, Assembly, Bond, Ligand, Modification, Protein
from mufold.models.nesso1.data import const
from mufold.models.nesso1.data.ccd import CCDStore, ccd_store, default_store_path
from mufold.models.nesso1.data.featurizer import features_for_job, random_rotations
from mufold.models.nesso1.data.structure import build_structure
from mufold.models.nesso1.inference import predict
from mufold.models.nesso1.tests._fixtures import load_fixture
from mufold.weights import repo_path

STORE = repo_path("nesso", "nesso_ccd.npz")

needs_store = pytest.mark.skipif(
    not exists(STORE) and not exists(default_store_path()),
    reason=(
        "no Nesso CCD store: run python -m mufold.models.nesso1.data.ccd "
        "~/.cache/nesso/ccd.pkl weights/nesso/nesso_ccd.npz"
    ),
)


def store() -> CCDStore:
    return ccd_store(STORE if exists(STORE) else None)


def job_from_schema(schema: dict, esm: dict[str, np.ndarray]) -> tuple[Assembly, dict[str, np.ndarray], str | None]:
    entries: list[Protein | Ligand] = []
    esm_by_seq: dict[str, np.ndarray] = {}
    for item in schema["sequences"]:
        ((kind, block),) = item.items()
        ids = block["id"]
        if kind == "protein":
            sequence = re.sub("[BZ]", "X", block["sequence"])  # unknown residues in the reference too
            entries.append(Protein(sequence, ids=ids))
            esm_by_seq[sequence] = esm[ids if isinstance(ids, str) else ids[0]]
        else:
            entries.append(Ligand(block.get("ccd"), smiles=block.get("smiles"), ids=ids))
    binder = next((p["affinity"]["binder"] for p in schema.get("properties", ())), None)
    return Assembly(components=entries), esm_by_seq, binder


def load_case(case: str) -> tuple[Assembly, dict[str, np.ndarray], str | None, dict[str, np.ndarray]]:
    if case == "chiral_smiles":
        fixture = load_fixture("end_to_end", "smiles")
        schema = json.loads(str(fixture["meta"]))["yaml"]
        reference = {k.removeprefix("feat:"): v for k, v in fixture.items() if k.startswith("feat:")}
        residues = reference["s_esm"][reference["mol_type"] == const.chain_type_ids["PROTEIN"]]
        esm = {schema["sequences"][0]["protein"]["id"]: np.pad(residues, ((1, 1), (0, 0)))}
    else:
        fixture = load_fixture("pipeline", f"pipeline_{case}")
        schema = json.loads(str(fixture["meta"]))["schema"]
        reference = {k.removeprefix("out."): v for k, v in fixture.items() if k.startswith("out.")}
        esm = {k.removeprefix("in.esm."): v for k, v in fixture.items() if k.startswith("in.esm.")}
    return *job_from_schema(schema, esm), reference


@needs_store
@pytest.mark.parametrize("case", ["prot_smiles", "prot_ccd", "multi_chain", "chiral_smiles"])
def test_features_match_the_reference(case: str) -> None:
    job, esm, binder, reference = load_case(case)
    got = features_for_job(job, esm=esm, ccd=store(), augment=False, affinity_binder=binder)
    assert set(got) == set(reference)
    for key, want in reference.items():
        assert (got[key].shape, got[key].dtype) == (want.shape, want.dtype), key
        if key != "ref_pos":
            np.testing.assert_array_equal(got[key], want, err_msg=key)

    # RDKit releases embed different conformers from one seed, so a SMILES ligand is compared by bond length.
    smiles = case.endswith("smiles")
    ligand = got["mol_type"] == const.chain_type_ids["NONPOLYMER"]
    embedded = (got["atom_to_token"][:, ligand].any(axis=1) & smiles).nonzero()[0]
    i, j = got["type_bonds"][np.ix_(ligand, ligand)].nonzero()
    value, want = got["ref_pos"], reference["ref_pos"]
    if smiles:
        lengths = [np.linalg.norm(x[embedded[i]] - x[embedded[j]], axis=-1) for x in (value, want)]
        np.testing.assert_allclose(*lengths, atol=0.1, rtol=0)
    if case != "chiral_smiles":
        np.testing.assert_allclose(np.delete(value, embedded, 0), np.delete(want, embedded, 0), atol=1e-4, rtol=0)


@needs_store
@pytest.mark.parametrize("ids", [("target", "ligand_R", "ligand_S"), ("A", "GLY", "ALA")])
def test_chain_ids_do_not_change_the_features(ids: tuple[str, str, str]) -> None:
    esm = {"MADQL": np.random.default_rng(0).standard_normal((7, 1280))}

    def features(protein: str, first: str, second: str) -> dict[str, np.ndarray]:
        ligands = [Ligand(smiles="C[C@H](N)C(=O)O", ids=first), Ligand(smiles="C[C@@H](N)C(=O)O", ids=second)]
        job = Assembly([Protein("MADQL", ids=protein), *ligands])
        return features_for_job(job, esm=esm, ccd=store(), affinity_binder=second)

    want, got = features("P", "R", "S"), features(*ids)
    for key in want:
        np.testing.assert_array_equal(got[key], want[key], err_msg=key)


def test_random_rotations_are_rotations() -> None:
    matrices = random_rotations(256, np.random.default_rng(0))
    identity = np.einsum("nij,nkj->nik", matrices, matrices)
    np.testing.assert_allclose(identity, np.broadcast_to(np.eye(3), identity.shape), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(matrices), 1.0, atol=1e-12)


@needs_store
def test_augmentation_moves_each_residue_as_its_own_rigid_body() -> None:
    job, esm, binder, _ = load_case("prot_ccd")
    plain, moved = (
        features_for_job(job, esm=esm, ccd=store(), augment=augment, affinity_binder=binder)
        for augment in (False, True)
    )
    uid, pad = plain["ref_space_uid"], plain["atom_pad_mask"] > 0
    offsets = []
    for i in np.unique(uid[pad]):
        a, b = (x["ref_pos"][(uid == i) & pad] for x in (plain, moved))
        np.testing.assert_allclose(*(np.linalg.norm(x[:, None] - x[None], axis=-1) for x in (a, b)), atol=1e-4)
        offsets.append(b.mean(0) - a.mean(0))
    assert np.std(offsets, axis=0).min() > 0.1


@needs_store
def test_chains_are_ordered_entity_by_entity() -> None:
    job = Assembly([Protein("MADQL", ids="A"), Ligand("ATP", ids="B"), Protein("MADQL", ids="C")])
    chains = build_structure(job, ccd=store()).structure.chains
    ids = [(c["name"], int(c["asym_id"]), int(c["entity_id"]), int(c["sym_id"])) for c in chains]
    assert ids == [("A", 0, 0, 0), ("C", 1, 0, 1), ("B", 2, 1, 0)]


@pytest.mark.parametrize(
    ("job", "binder", "message"),
    [
        (Assembly([Protein("MADQL")]), None, "no Ligand"),
        (Assembly([Ligand("ATP")]), None, "no Protein"),
        (Assembly([Protein("MADQL", ids="A"), Ligand("ATP", ids="B")]), "Z", "does not match any chain id"),
        (Assembly([Protein("MADQL", ids="A"), Ligand("ATP", ids="B")]), "A", "refers to a protein chain"),
        (Assembly([DNA("ACGT")]), None, "molecule type 'dna'"),
        (Assembly([Protein("MADQL", modifications=[Modification(1, "MSE")])]), None, "modifications"),
        (
            Assembly([Protein("MADQL", ids="A"), Ligand("ATP", ids="B")], bonds=[Bond(("A", 1, "CA"), ("B", 1, "C1"))]),
            None,
            "covalent bonds",
        ),
        (Assembly([Ligand(["NAG", "NAG"])]), None, "single-residue CCD"),
    ],
)
def test_unsupported_jobs_are_rejected(job: Assembly, binder: str | None, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        features_for_job(job, affinity_binder=binder)


@needs_store
def test_wrongly_shaped_embedding_is_rejected() -> None:
    job = Assembly([Protein("MADQL"), Ligand("ATP")])
    with pytest.raises(ValueError, match=r"sequence \+ BOS \+ EOS"):
        features_for_job(job, esm={"MADQL": np.zeros((5, 1280))}, ccd=store())


def test_binder_cannot_accompany_prebuilt_features() -> None:
    with pytest.raises(TypeError, match="prebuilt feats"):
        predict(None, None, feats={}, affinity_binder="B")  # type: ignore[arg-type]
