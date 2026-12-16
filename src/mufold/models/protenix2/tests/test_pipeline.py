import json
from typing import Any

import numpy as np
import pytest

from mufold import Assembly, Ligand, Protein
from mufold.models.protenix2.data import features_for_job
from mufold.models.protenix2.data.constants import GAP, STD_RESIDUES_WITH_GAP
from mufold.models.protenix2.data.template import ChainTemplates, assemble_templates
from mufold.models.protenix2.tests._fixtures import load_fixture, names, needs
from mufold.models.protenix2.tests._jobs import needs_store
from mufold.models.protenix2.tests._pipeline_jobs import (
    JOBS,
    SMILES_SEED,
    TEMPLATE_QUERY,
    nanobody_templates,
)

pytestmark = [needs("pipeline"), needs_store]

CASES = [name for name in names("pipeline") if name in JOBS and name != "json_template"]

DROPPED_KEYS = frozenset(
    {
        "mol_id",
        "mol_atom_index",
        "entity_mol_id",
        "bond_mask",
        "resolution",
        "msa_mask",
        "deletion_matrix",
        "template_atom_positions",
        "template_atom_mask",
        "prot_pair_num_alignments",
        "prot_paired_num_alignments",
        "prot_unpair_num_alignments",
        "prot_unpaired_num_alignments",
        "rna_pair_num_alignments",
        "rna_unpair_num_alignments",
        "rna_unpaired_num_alignments",
    }
)
PORT_ONLY_KEYS = frozenset({"token_mask", "atom_mask", "msa_row_mask"})
SMILES_ATOL = 1e-6
BOND_ATOL = 0.05  # RDKit releases embed different ligand bond lengths.
UNIT_VECTOR_ATOL = 1e-6


def _featurize(case: str, fx: dict[str, np.ndarray], **overrides):
    options = json.loads(str(fx["options"]))
    assert options["smiles_seed"] == SMILES_SEED
    job = JOBS[case]
    seed = options["augment_seed"]
    kwargs: dict[str, Any] = {
        "msa_pair_as_unpair": options["msa_pair_as_unpair"],
        "use_rna_msa": options["use_rna_msa"],
        "use_templates": options["use_template"],
        "ref_pos_augment": seed is not None,
        "rng": np.random.RandomState(seed) if seed is not None else None,
    }
    return features_for_job(job, **(kwargs | overrides))


def _reference(fx: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k.removeprefix("f."): v for k, v in fx.items() if k.startswith("f.")}


def _diverged_smiles(fx: dict[str, np.ndarray], ref_pos: np.ndarray) -> np.ndarray:
    res_name = fx["atoms.res_name"].astype(str)
    residue = np.char.add(np.char.add(fx["atoms.chain_id"].astype(str), "/"), res_name)
    diverged = np.zeros(len(res_name), bool)
    for key in np.unique(residue[np.char.startswith(res_name, "l")]):
        atoms = residue == key
        if np.abs(ref_pos[atoms] - fx["f.ref_pos"][atoms]).max() > SMILES_ATOL:
            diverged |= atoms
    return diverged


@pytest.mark.parametrize("case", CASES)
def test_every_feature_matches_the_reference(case):
    fx = load_fixture("pipeline", case)
    got = _featurize(case, fx)
    ref = _reference(fx)

    assert set(got.features) - PORT_ONLY_KEYS == set(ref) - DROPPED_KEYS
    for column in ("chain_id", "res_id", "res_name", "atom_name", "element", "label_entity_id", "mol_type"):
        np.testing.assert_array_equal(
            np.asarray(got.atom_array.get_annotation(column)).astype(str), fx[f"atoms.{column}"].astype(str), column
        )
    bonds = np.unique(np.sort(got.atom_array.bonds.as_array()[:, :2].astype(np.int64), axis=-1), axis=0)
    np.testing.assert_array_equal(bonds, fx["atoms.bonds"])

    diverged = _diverged_smiles(fx, got.features["ref_pos"])
    diverged_tokens = np.unique(fx["f.atom_to_token_idx"][diverged])
    for key in sorted(set(ref) - DROPPED_KEYS):
        ours, theirs = got.features[key], ref[key]
        assert ours.shape == theirs.shape, key
        assert ours.dtype == theirs.dtype, key
        if key == "ref_pos":
            np.testing.assert_allclose(ours[~diverged], theirs[~diverged], rtol=0, atol=SMILES_ATOL, err_msg=key)
        elif key in ("frame_atom_index", "has_frame"):
            keep = ~np.isin(np.arange(len(theirs)), diverged_tokens)
            np.testing.assert_array_equal(ours[keep], theirs[keep], key)
        else:
            np.testing.assert_array_equal(ours, theirs, key)

    if diverged.any():
        i, j = fx["atoms.bonds"][diverged[fx["atoms.bonds"][:, 0]] & diverged[fx["atoms.bonds"][:, 1]]].T
        ours, theirs = got.features["ref_pos"], fx["f.ref_pos"]
        np.testing.assert_allclose(
            np.linalg.norm(ours[i] - ours[j], axis=-1), np.linalg.norm(theirs[i] - theirs[j], axis=-1), atol=BOND_ATOL
        )


def test_templates_from_atoms_give_the_reference_features():
    fx = load_fixture("pipeline", "json_template")
    job = JOBS["json_template"]
    prepared = features_for_job(job, ref_pos_augment=False)
    got = prepared.features
    ref = _reference(fx)

    assert set(got) - PORT_ONLY_KEYS == set(ref) - DROPPED_KEYS
    for key in sorted(set(ref) - DROPPED_KEYS):
        if not key.startswith("template_"):
            np.testing.assert_array_equal(got[key], ref[key], key)

    n = len(TEMPLATE_QUERY)
    dimer_b = job.components[1].sequence
    n_atp = got["token_index"].size - 2 * n - len(dimer_b)
    exact_tpl = assemble_templates(
        [
            ChainTemplates(0, TEMPLATE_QUERY, True, nanobody_templates()),
            ChainTemplates(0, TEMPLATE_QUERY, True, nanobody_templates()),
            ChainTemplates(1, dimer_b, True, ()),
            ChainTemplates(2, "X" * n_atp, False, ()),
        ],
        np.arange(got["token_index"].size),
    )
    for key, value in exact_tpl.items():
        np.testing.assert_array_equal(value, ref[key], key)

    mse, water = [31, n + 31], [39, n + 39]
    aatype = ref["template_aatype"].copy()
    aatype[0, mse], aatype[1, water] = STD_RESIDUES_WITH_GAP["MET"], GAP
    np.testing.assert_array_equal(got["template_aatype"], aatype)
    keep = ~np.isin(np.arange(aatype.shape[1]), mse)
    for key in (
        "template_distogram",
        "template_pseudo_beta_mask",
        "template_unit_vector",
        "template_backbone_frame_mask",
    ):
        ours, theirs = got[key][:, keep][:, :, keep], ref[key][:, keep][:, :, keep]
        atol = UNIT_VECTOR_ATOL if key == "template_unit_vector" else 0
        np.testing.assert_allclose(ours, theirs, rtol=0, atol=atol, err_msg=key)


def test_augmentation_is_a_rigid_motion_per_conformer():
    fx = load_fixture("pipeline", "augment")
    still = _featurize("augment", fx, ref_pos_augment=False).features
    moved = _featurize("augment", fx, rng=np.random.default_rng(1)).features
    uid = still["ref_space_uid"]
    assert not np.allclose(still["ref_pos"], moved["ref_pos"])
    for value in np.unique(uid):
        block = uid == value
        a, b = still["ref_pos"][block], moved["ref_pos"][block]
        da = np.linalg.norm(a[:, None] - a[None], axis=-1)
        db = np.linalg.norm(b[:, None] - b[None], axis=-1)
        np.testing.assert_allclose(da, db, atol=1e-5)
        assert np.linalg.norm(b.mean(axis=0)) <= np.sqrt(3) + 1e-5


@needs("pipeline")
def test_ccd_store_matches_the_reference():
    from mufold.models.protenix2.data import ccd

    fx = load_fixture("pipeline", "ccd")
    meta = json.loads(str(fx["meta"]))
    for code in fx["codes"].astype(str):
        comp = ccd.component(code)
        if meta[code] is None:
            assert comp is None, code
            continue
        assert comp is not None, code
        np.testing.assert_array_equal(comp.atom_name, fx[f"{code}.atom_name"].astype(str), code)
        np.testing.assert_array_equal(comp.element, fx[f"{code}.element"].astype(str), code)
        np.testing.assert_array_equal(comp.leaving, fx[f"{code}.leaving"], code)
        np.testing.assert_array_equal(comp.coord, fx[f"{code}.ref_pos"].astype(np.float32), code)
        np.testing.assert_array_equal(comp.charge, fx[f"{code}.ref_charge"], code)
        np.testing.assert_array_equal(comp.mask, fx[f"{code}.ref_mask"], code)
        assert ccd.mol_type(code) == meta[code]["mol_type"], code
        assert ccd.one_letter_code(code) == meta[code]["one_letter_code"], code
        assert ccd.leaving_groups(code) == meta[code]["leaving_groups"], code
    for code in [*fx["missing_ideal_all"].astype(str), *fx["missing_ideal_some"].astype(str)]:
        comp = ccd.component(code)
        assert comp is not None, code
        assert comp.has_conformer, code


def test_components_without_ideal_coordinates_featurize():
    fx = load_fixture("pipeline", "ccd")
    for code in (str(fx["missing_ideal_all"][0]), str(fx["missing_ideal_some"][0])):
        features = features_for_job(
            Assembly([Protein(sequence="GSHMSLF"), Ligand(ccd=code)], name="j"), ref_pos_augment=False
        ).features
        assert np.isfinite(features["ref_pos"]).all()
