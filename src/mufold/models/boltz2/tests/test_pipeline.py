import json
import platform
from pathlib import Path

import numpy as np
import pytest
from tensorferry import exists

from mufold import DNA, RNA, Assembly, Bond, Ligand, Modification, Protein
from mufold.models.boltz2.data import Affinity, Contact, Pocket, const
from mufold.models.boltz2.data.features import (
    CONFORMER_SEED,
    affinity_features,
    augment_ref_pos,
    features_for_job,
    featurize,
)
from mufold.models.boltz2.data.mols import default_store_path, mol_store
from mufold.models.boltz2.data.structure import build_target, to_atom_array
from mufold.models.boltz2.data.tokenize import tokenize_structure
from mufold.models.boltz2.tests._fixtures import fixture_path

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "pipeline"
CASES = sorted(p.stem for p in FIXTURES.glob("*.npz") if not p.stem.endswith("_affinity"))
AFFINITY_CASES = sorted(p.stem for p in FIXTURES.glob("*_affinity.npz"))
MOLS_DIR = Path("~/.boltz/mols").expanduser()

needs_store = pytest.mark.skipif(
    not exists(default_store_path()),
    reason="no converted molecule store (python -m mufold.models.boltz2.data.mols ~/.boltz/mols ...)",
)
pytestmark = needs_store


def _has(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


def job_from_schema(schema: dict) -> tuple[Assembly, dict]:
    sequences = []
    for item in schema["sequences"]:
        kind, e = next(iter(item.items()))
        if kind == "ligand":
            sequences.append(Ligand(ccd=e.get("ccd"), smiles=e.get("smiles"), ids=e["id"]))
            continue
        mods = tuple(Modification(m["position"], m["ccd"]) for m in e.get("modifications", []))
        cyclic = e.get("cyclic", False)
        if kind == "protein":
            a3m = schema.get("a3m", {}).get(e["id"])
            sequences.append(Protein(e["sequence"], ids=e["id"], modifications=mods, cyclic=cyclic, unpaired_msa=a3m))
        else:
            polymer = {"dna": DNA, "rna": RNA}[kind]
            sequences.append(polymer(e["sequence"], ids=e["id"], modifications=mods, cyclic=cyclic))
    bonds = []
    constraints = []
    for item in schema.get("constraints", []):
        kind, e = next(iter(item.items()))
        if kind == "bond":
            bonds.append(Bond(tuple(e["atom1"]), tuple(e["atom2"])))
        elif kind == "pocket":
            constraints.append(
                Pocket(
                    e["binder"],
                    tuple(tuple(c) for c in e["contacts"]),
                    e.get("max_distance", 6.0),
                    e.get("force", False),
                )
            )
        else:
            constraints.append(
                Contact(
                    tuple(e["token1"]),
                    tuple(e["token2"]),
                    e.get("max_distance", 6.0),
                    e.get("force", False),
                )
            )
    affinity = None
    for prop in schema.get("properties", []):
        affinity = Affinity(prop["affinity"]["binder"])
    templates = []
    for t in schema.get("templates", []):
        from mufold.models.boltz2.data.templates import Template

        templates.append(
            Template(
                FIXTURES.parent / t["cif"],
                chain_id=t.get("chain_id"),
                template_id=t.get("template_id"),
                force=t.get("force", False),
                threshold=t.get("threshold"),
            )
        )
    job = Assembly(tuple(sequences), tuple(bonds), name=schema["name"])
    extras = {"constraints": tuple(constraints), "templates": tuple(templates), "affinity": affinity}
    return job, extras


def load(name: str) -> tuple[dict[str, np.ndarray], Assembly, dict]:
    with np.load(fixture_path("pipeline", f"{name}.npz")) as fx:
        arrays = dict(fx)
    job, extras = job_from_schema(json.loads(str(arrays["meta.schema"])))
    return arrays, job, extras


def reference_features(fx: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k.removeprefix("feat."): v for k, v in fx.items() if k.startswith("feat.")}


def compare_features(
    mine: dict, ref: dict[str, np.ndarray], *, float_atol: dict[str, float] | None = None
) -> dict[str, float]:
    float_atol = float_atol or {}
    extra = {"template_force", "template_force_threshold"} - set(ref)
    assert set(mine) - extra == set(ref), (
        sorted(set(ref) - set(mine)),
        sorted(set(mine) - set(ref) - extra),
    )
    worst = {}
    for key, want in ref.items():
        got = np.asarray(mine[key])
        assert got.shape == want.shape, f"{key}: {got.shape} != {want.shape}"
        assert got.dtype == want.dtype, f"{key}: {got.dtype} != {want.dtype}"
        if want.dtype.kind == "f":
            with np.errstate(invalid="ignore"):
                diff = np.where(got == want, 0.0, np.abs(got - want))
            worst[key] = float(np.max(diff, initial=0.0))
            np.testing.assert_allclose(got, want, rtol=0, atol=float_atol.get(key, 1e-6), err_msg=key)
        elif key == "frames_idx" and platform.machine() not in ("arm64", "aarch64"):
            # Tied nonpolymer frame ordering varies by platform.
            polymer = np.asarray(ref["mol_type"]) != const.chain_type_ids["NONPOLYMER"]
            np.testing.assert_array_equal(got[:, polymer], want[:, polymer], err_msg=key)
        else:
            np.testing.assert_array_equal(got, want, err_msg=key)
    return worst


def _featurize(
    job: Assembly,
    extras: dict | None = None,
    *,
    augment: bool = False,
    seed: int = 0,
    include_msa: bool = True,
    include_templates: bool = True,
) -> dict:
    target = build_target(job, seed=42, **(extras or {}))
    tokens, bonds = tokenize_structure(target.structure, target.affinity)
    return featurize(
        target,
        tokens,
        bonds,
        augment=augment,
        seed=seed,
        disto_target=True,
        zero_deletions=True,
        include_msa=include_msa,
        include_templates=include_templates,
    )


@pytest.mark.parametrize("case", CASES)
def test_structure_and_tokens_match_reference(case):
    fx, job, extras = load(case)
    target = build_target(job, seed=42, **extras)
    for key in ("atoms", "bonds", "residues", "chains"):
        want, got = fx[f"struct.{key}"], getattr(target.structure, key)
        assert got.shape == want.shape, key
        for field in want.dtype.names or ():
            np.testing.assert_array_equal(got[field], want[field], err_msg=f"{key}.{field}")
    tokens, bonds = tokenize_structure(target.structure, target.affinity)
    for table, want in ((tokens, fx["tokens"]), (bonds, fx["token_bonds"])):
        assert table.shape == want.shape
        for field in want.dtype.names or ():
            np.testing.assert_array_equal(table[field], want[field], err_msg=field)


@pytest.mark.parametrize("case", CASES)
def test_features_match_reference(case):
    fx, job, extras = load(case)
    feats = _featurize(job, extras)
    ref = reference_features(fx)
    atol = {}
    if case == "protein_smiles" and platform.machine() not in ("arm64", "aarch64"):
        # Seeded RDKit conformers vary by platform.
        atol["ref_pos"] = 1e-2
    compare_features(feats, ref, float_atol=atol)


@pytest.mark.parametrize("case", AFFINITY_CASES)
def test_affinity_features_match_reference(case):
    pytest.importorskip("mufold.models.boltz2.data.affinity")
    pytest.importorskip("mufold.models.boltz2.data.templates")
    fx, job, extras = load(case)
    target = build_target(job, seed=42, **extras)
    feats = affinity_features(target, fx["meta.coords"], augment=False, zero_deletions=True, disto_target=True)
    worst = compare_features(feats, reference_features(fx), float_atol={"coords": 1e-4})
    assert worst["coords"] < 1e-4


@pytest.mark.parametrize("case", CASES)
def test_ref_pos_augmentation_skips_last_uid(case):
    fx, job, extras = load(case)
    raw = _featurize(job, extras, include_msa=False, include_templates=False)
    augmented = _featurize(job, extras, include_msa=False, include_templates=False, augment=True, seed=3)
    real = raw["atom_pad_mask"] > 0
    uid = raw["ref_space_uid"]
    moved = np.any(augmented["ref_pos"] != raw["ref_pos"], axis=-1)
    np.testing.assert_array_equal(moved, fx["aug.changed"])
    np.testing.assert_array_equal(uid, fx["aug.uid"])
    last = real & (uid == uid[real].max())
    assert last.any()
    assert not moved[last].any()
    assert moved[real & ~last].all()


def test_ref_pos_augmentation_is_a_rigid_motion():
    rng = np.random.default_rng(0)
    ref_pos = rng.standard_normal((12, 3)).astype(np.float32) * 3
    uid = np.repeat(np.arange(3), 4)
    out = augment_ref_pos(ref_pos, uid, np.ones(12, bool), np.random.default_rng(1))
    for i in range(2):
        a, b = ref_pos[uid == i], out[uid == i]
        da = np.linalg.norm(a[:, None] - a[None], axis=-1)
        db = np.linalg.norm(b[:, None] - b[None], axis=-1)
        np.testing.assert_allclose(db, da, atol=1e-5)
        assert not np.allclose(a, b)
    np.testing.assert_array_equal(out[uid == 2], ref_pos[uid == 2])


def test_conformers_are_drawn_with_the_references_fixed_generator():
    fx, job, extras = load("protein_monomer")
    target = build_target(job, **extras)
    rng = np.random.default_rng(CONFORMER_SEED)
    store = mol_store()
    expected, drawn = [], []
    for res in target.structure.residues:
        mol = store[str(res["name"])]
        conf = int(rng.choice(list(range(len(mol.conformers)))))
        drawn.append(conf)
        names = target.structure.atoms["name"][res["atom_idx"] : res["atom_idx"] + res["atom_num"]]
        expected.append(mol.conformers[conf][[mol.name_to_index[str(n)] for n in names]])
    assert len(set(drawn)) > 1
    ref_pos = fx["feat.ref_pos"][: sum(len(e) for e in expected)]
    np.testing.assert_array_equal(ref_pos, np.concatenate(expected))


def test_head_to_tail_bond_only_detected_on_the_first_chain():
    seq = "GRCTKSIPPICFPD"

    def cyclic(first: str) -> np.ndarray:
        job = Assembly(
            (
                Protein(seq if first == "A" else "MKT", ids="A"),
                Protein("MKT" if first == "A" else seq, ids="B"),
            ),
            (Bond((first, 1, "N"), (first, len(seq), "C")),),
            name="c",
        )
        feats = _featurize(job, include_msa=False, include_templates=False)
        return feats["cyclic_period"]

    assert cyclic("A").max() == len(seq)
    assert cyclic("B").max() == 0


def test_smiles_conformer_is_seeded():
    job = Assembly((Ligand(smiles="CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O", ids="A"),), name="lig")
    first = build_target(job, seed=5).extra_mols["LIG1"].conformers
    again = build_target(job, seed=5).extra_mols["LIG1"].conformers
    other = build_target(job, seed=6).extra_mols["LIG1"].conformers
    np.testing.assert_array_equal(first, again)
    assert not np.allclose(first, other)


def test_provided_alignments_override_query_only_default():
    job = Assembly((Protein("MKTAYIAK", ids="A"),), name="p")
    assert features_for_job(job).features["msa"].shape == (1, 8)
    from mufold.models.boltz2.data.msa import ChainMSA

    feats = features_for_job(job, msas={"A": ChainMSA.from_a3m(">q\nMKTAYIAK\n>h\nMKTAFIAK\n")}).features
    assert feats["msa"].shape == (2, 8)


@pytest.mark.parametrize(
    ("job", "kwargs", "message"),
    [
        (
            Assembly((Protein("MK", ids="A"),), name="x"),
            {"affinity": Affinity("A")},
            "not a ligand",
        ),
        (
            Assembly((Ligand("ATP", ids=("A", "B")),), name="x"),
            {"affinity": Affinity("A")},
            "multiple copies",
        ),
        (Assembly((Ligand("NOTACODE", ids="A"),), name="x"), {}, "not found"),
        (Assembly((Protein("MK", ids="A"),), name="x"), {"method": "cryo"}, "not supported"),
    ],
)
def test_build_target_errors(job, kwargs, message):
    with pytest.raises(ValueError, match=message):
        build_target(job, **kwargs)


def test_to_atom_array_carries_elements_and_entities():
    _, job, extras = load("protein_ccd_ligands")
    atoms = to_atom_array(build_target(job, **extras))
    assert atoms.element[atoms.res_name == "MG"].tolist() == ["MG"]
    assert set(atoms.element[atoms.res_name == "ATP"]) == {"C", "N", "O", "P"}
    assert atoms.get_annotation("mol_type").tolist().count("protein") == int((atoms.chain_id == "A").sum())
    assert atoms.hetero[atoms.chain_id == "B"].all()


@pytest.mark.skipif(not MOLS_DIR.exists(), reason="no reference mols at ~/.boltz/mols")
def test_mol_store_matches_the_reference_pickles():
    from mufold.models.boltz2.data.mols import verify

    store = mol_store()
    tricky = ["ATP", "NAG", "HEM", "SEP", "PSU", "5CM", "MG", "HOH", "SAH", "ALA", "DA", "UNK"]
    assert verify(MOLS_DIR, store, tricky) == []
    assert verify(MOLS_DIR, store, sample=40) == []


@pytest.mark.skipif(not MOLS_DIR.exists(), reason="no reference mols at ~/.boltz/mols")
def test_store_molecule_weight_matches_the_pickle():
    import pickle

    from rdkit.Chem import Descriptors

    for code in ("SAH", "ATP", "NAG"):
        with (MOLS_DIR / f"{code}.pkl").open("rb") as f:
            ref = pickle.load(f)
        mol_wt = Descriptors.MolWt  # ty: ignore[unresolved-attribute]
        assert mol_wt(mol_store()[code].rdkit()) == mol_wt(ref)
