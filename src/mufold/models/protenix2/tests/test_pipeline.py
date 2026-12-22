import json

import numpy as np
import pytest

from mufold.models.protenix2.data import ccd, features_for_job
from mufold.models.protenix2.tests._fixtures import FIXTURES
from mufold.models.protenix2.tests._jobs import reference_job
from mufold.models.protenix2.tests._tiny import OWN_CONFORMERS, needs_store

pytestmark = [FIXTURES.needs("pipeline"), needs_store]

CASES = [name for name in FIXTURES.names("pipeline") if name != "ccd"]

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
PORT_ONLY_KEYS = frozenset({"token_mask", "atom_mask", "msa_row_mask", "cyclic_period"})
SMILES_ATOL = 1e-6
BOND_ATOL = 0.05  # RDKit releases embed different ligand bond lengths.


@pytest.mark.parametrize("case", CASES)
def test_every_feature_matches_the_reference(case):
    fx = FIXTURES.load_fixture("pipeline", case)
    options = json.loads(str(fx["options"]))
    seed = options["augment_seed"]
    got = features_for_job(
        reference_job(fx),
        msa_pair_as_unpair=options["msa_pair_as_unpair"],
        use_rna_msa=options["use_rna_msa"],
        use_templates=options["use_template"],
        ref_pos_augment=seed is not None,
        rng=np.random.RandomState(seed),
    )
    ref = {k.removeprefix("f."): v for k, v in fx.items() if k.startswith("f.")}

    assert set(got.features) - PORT_ONLY_KEYS == set(ref) - DROPPED_KEYS
    for column in ("chain_id", "res_id", "res_name", "atom_name", "element", "label_entity_id", "mol_type"):
        np.testing.assert_array_equal(
            np.asarray(got.atom_array.get_annotation(column)).astype(str), fx[f"atoms.{column}"].astype(str), column
        )
    bonds = np.unique(np.sort(got.atom_array.bonds.as_array()[:, :2].astype(np.int64), axis=-1), axis=0)
    np.testing.assert_array_equal(bonds, fx["atoms.bonds"])

    uid = ref["ref_space_uid"]
    moved = np.isin(uid, uid[np.abs(got.features["ref_pos"] - ref["ref_pos"]).max(axis=-1) > SMILES_ATOL])
    smiles = np.char.startswith(fx["atoms.res_name"].astype(str), "l")
    diverged = moved & smiles if OWN_CONFORMERS else moved
    diverged_tokens = np.unique(ref["atom_to_token_idx"][diverged])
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

    i, j = bonds[(diverged & smiles)[bonds].all(axis=-1)].T
    ours, theirs = got.features["ref_pos"], ref["ref_pos"]
    np.testing.assert_allclose(
        np.linalg.norm(ours[i] - ours[j], axis=-1), np.linalg.norm(theirs[i] - theirs[j], axis=-1), atol=BOND_ATOL
    )


@pytest.mark.skipif(not OWN_CONFORMERS, reason="no Protenix conformer store")
def test_ccd_store_matches_the_reference():
    fx = FIXTURES.load_fixture("pipeline", "ccd")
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
        assert np.isfinite(comp.coord).all(), code
