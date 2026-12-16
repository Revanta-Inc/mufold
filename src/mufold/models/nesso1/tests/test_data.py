import json
from pathlib import Path

import numpy as np
import pytest
from tensorferry import exists

from mufold.models.nesso1.data import const
from mufold.models.nesso1.data.ccd import CCDMol, ccd_store, default_store_path
from mufold.models.nesso1.data.crop import select_pocket_token_indices
from mufold.models.nesso1.data.featurizer import features_for_job, random_rotations
from mufold.models.nesso1.data.job import Assembly, Ligand, Protein
from mufold.models.nesso1.data.structure import build_structure
from mufold.models.nesso1.data.tokenize import tokenize_structure
from mufold.models.nesso1.tests import _fixtures as fx
from mufold.weights import repo_path

STORE = repo_path("nesso", "nesso_ccd.npz")
CCD_PICKLE = Path.home() / ".cache" / "nesso" / "ccd.pkl"

needs_store = pytest.mark.skipif(
    not exists(STORE) and not exists(default_store_path()),
    reason=(
        "no Nesso CCD store: run python -m mufold.models.nesso1.data.ccd "
        "~/.cache/nesso/ccd.pkl weights/nesso/nesso_ccd.npz"
    ),
)

CASES = ("prot_smiles", "prot_ccd", "multi_chain")

REF_POS_ATOL = 0.02


def store():
    return ccd_store(STORE if exists(STORE) else None)


def job_from_schema(schema: dict, esm: dict[str, np.ndarray], name: str) -> Assembly:
    entries: list[Protein | Ligand] = []
    for item in schema["sequences"]:
        kind = next(iter(item))
        block = item[kind]
        ids = block["id"]
        first = ids if isinstance(ids, str) else ids[0]
        if kind == "protein":
            entries.append(Protein(ids, block["sequence"], esm=esm[first]))
        else:
            entries.append(Ligand(ids, smiles=block.get("smiles"), ccd=block.get("ccd"), sdf=block.get("sdf")))
    binder = None
    for prop in schema.get("properties") or []:
        affinity = prop.get("affinity")
        if isinstance(affinity, dict) and "binder" in affinity:
            binder = affinity["binder"]
    return Assembly(name=name, components=entries, affinity_binder=binder)


def load_case(case: str) -> tuple[Assembly, dict[str, np.ndarray]]:
    fixture = fx.load_fixture("pipeline", f"pipeline_{case}")
    meta = json.loads(str(fixture["meta"]))
    esm = {k.removeprefix("in.esm."): v for k, v in fixture.items() if k.startswith("in.esm.")}
    job = job_from_schema(meta["schema"], esm, meta["case"])
    reference = {k.removeprefix("out."): v for k, v in fixture.items() if k.startswith("out.")}
    return job, reference


def load_end_to_end_case() -> tuple[Assembly, dict[str, np.ndarray]]:
    fixture = fx.load_fixture("end_to_end", "smiles")
    schema = json.loads(str(fixture["meta"]))["yaml"]
    reference = {k.removeprefix("feat:"): v for k, v in fixture.items() if k.startswith("feat:")}
    if "s_esm" not in reference:
        pytest.skip("end_to_end fixture has no feature dict")
    sequence = next(e["protein"]["sequence"] for e in schema["sequences"] if "protein" in e)
    protein = (reference["mol_type"] == const.chain_type_ids["PROTEIN"]) & (reference["token_pad_mask"] > 0)
    embedding = np.zeros((len(sequence) + 2, reference["s_esm"].shape[-1]), np.float32)
    embedding[1:-1][reference["residue_index"][protein]] = reference["s_esm"][protein]
    esm = {e["protein"]["id"]: embedding for e in schema["sequences"] if "protein" in e}
    return job_from_schema(schema, esm, "end_to_end"), reference


@needs_store
@pytest.mark.parametrize("case", [*CASES, "end_to_end"])
def test_features_match_the_reference(case: str) -> None:
    job, reference = load_end_to_end_case() if case == "end_to_end" else load_case(case)
    got = features_for_job(job, ccd=store(), augment=False, conformer_seed=0)

    assert set(got) == set(reference), (
        f"keys differ: only in port {sorted(set(got) - set(reference))}, "
        f"only in reference {sorted(set(reference) - set(got))}"
    )
    for key in sorted(reference):
        want, value = reference[key], np.asarray(got[key])
        assert (value.shape, value.dtype) == (want.shape, want.dtype), key
        if key != "ref_pos":
            np.testing.assert_array_equal(value, want, err_msg=key)
        elif case != "end_to_end":
            np.testing.assert_allclose(value, want, atol=REF_POS_ATOL, rtol=0, err_msg=key)


def test_random_rotations_are_rotations() -> None:
    matrices = random_rotations(256, np.random.default_rng(0))
    identity = np.einsum("nij,nkj->nik", matrices, matrices)
    np.testing.assert_allclose(identity, np.broadcast_to(np.eye(3), identity.shape), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(matrices), 1.0, atol=1e-12)


@needs_store
def test_augmentation_moves_each_residue_as_its_own_rigid_body() -> None:
    job, _ = load_case("prot_smiles")
    plain = features_for_job(job, ccd=store(), augment=False)
    moved = features_for_job(job, ccd=store(), augment=True, augment_rng=np.random.default_rng(0))
    uid, pad = plain["ref_space_uid"], plain["atom_pad_mask"] > 0
    offsets = []
    for i in np.unique(uid[pad]):
        a, b = plain["ref_pos"][(uid == i) & pad], moved["ref_pos"][(uid == i) & pad]
        distances = [np.linalg.norm(x[:, None] - x[None], axis=-1) for x in (a, b)]
        np.testing.assert_allclose(distances[0], distances[1], atol=1e-4)
        offsets.append(b.mean(0) - a.mean(0))
    assert np.std(np.asarray(offsets), axis=0).min() > 0.1


@fx.needs("pipeline")
def test_pocket_crop_matches_the_reference() -> None:
    fixture = fx.load_fixture("pipeline", "pipeline_crop")
    kept, offsets = fixture["out.kept"], fixture["out.offsets"]
    for case in range(len(offsets) - 1):
        args = {
            name: fixture[f"in.{case}.{name}"]
            for name in (
                "protein_token_indices",
                "protein_asym_ids",
                "protein_res_idxs",
                "dists_to_ligand",
                "ligand_token_indices",
            )
        }
        got = select_pocket_token_indices(
            **args,
            max_tokens=int(fixture[f"in.{case}.max_tokens"]),
            threshold_distance=float(fixture[f"in.{case}.threshold_distance"]),
        )
        want = kept[offsets[case] : offsets[case + 1]]
        np.testing.assert_array_equal(np.asarray(got, np.int64), want, err_msg=f"case {case}")


def test_pocket_crop_always_keeps_every_ligand_token() -> None:
    protein = np.arange(50, dtype=np.int64)
    kept = select_pocket_token_indices(
        protein_token_indices=protein,
        protein_asym_ids=np.zeros(50, np.int64),
        protein_res_idxs=protein,
        dists_to_ligand=np.full(50, 1.0, np.float32),
        ligand_token_indices=np.arange(50, 70, dtype=np.int64),
        max_tokens=5,
        threshold_distance=22.0,
    )
    assert kept == list(range(50, 70))


@needs_store
def test_chains_are_ordered_entity_by_entity() -> None:
    job = Assembly(
        components=(
            Protein("A", "MADQL"),
            Ligand("B", ccd="ATP"),
            Protein("C", "MADQL"),
        )
    )
    target = build_structure(job, ccd=store())
    names = [str(c["name"]) for c in target.structure.chains]
    assert names == ["A", "C", "B"]
    assert [int(c["asym_id"]) for c in target.structure.chains] == [0, 1, 2]
    assert [int(c["entity_id"]) for c in target.structure.chains] == [0, 0, 1]
    assert [int(c["sym_id"]) for c in target.structure.chains] == [0, 1, 0]


@needs_store
def test_gap_character_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported or unknown residue token"):
        build_structure(Assembly(components=(Protein("A", "MA-D"),)), ccd=store())


@needs_store
def test_s_esm_rejects_a_length_mismatch() -> None:
    job = Assembly(components=(Protein("A", "MADQL"),))
    target = build_structure(job, ccd=store())
    tokens, _ = tokenize_structure(target.structure)
    from mufold.models.nesso1.data.featurizer import esm_features
    from mufold.models.nesso1.data.tokenize import Tokenized

    data = Tokenized(
        tokens,
        np.zeros(0, dtype=[("token_1", "i4"), ("token_2", "i4"), ("type", "i1")]),
        target.structure,
    )
    with pytest.raises(ValueError, match="does not match chain length"):
        esm_features(data, {"A": np.zeros((5, 4), np.float32)}, esm_emb_dim=4)


def test_protein_rejects_a_wrongly_shaped_embedding() -> None:
    with pytest.raises(ValueError, match="sequence \\+ BOS \\+ EOS"):
        Protein("A", "MADQL", esm=np.zeros((5, 1280), np.float32))


@needs_store
@pytest.mark.skipif(not CCD_PICKLE.is_file(), reason="no ~/.cache/nesso/ccd.pkl")
def test_store_matches_the_reference_pickle() -> None:
    from mufold.models.nesso1.data.ccd import verify

    verify(store(), CCD_PICKLE, sample=50, seed=1)


@needs_store
def test_ccd_mol_from_rdkit_round_trips_a_smiles_ligand() -> None:
    from mufold.models.nesso1.data.structure import ligand_mol

    mol = ligand_mol(Ligand("B", smiles="CC(=O)Oc1ccccc1C(=O)O"), ccd=store(), seed=42)
    assert isinstance(mol, CCDMol)
    assert mol.num_atoms == 13
    assert mol.num_conformers == 1
    assert (mol.element != 1).all()
    again = ligand_mol(Ligand("B", smiles="CC(=O)Oc1ccccc1C(=O)O"), ccd=store(), seed=42)
    np.testing.assert_array_equal(mol.conformers, again.conformers)
