from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from biotite.structure import Atom, AtomArray, array

from mufold import DNA, RNA, Job, Ligand, Protein, Template
from mufold.convert import load_weights, tree_keys
from mufold.design import BinderTargetContact
from mufold.models.opendde import (
    CATALOG,
    DistanceConstraint,
    ModelConfig,
    PadTo,
    PairDistanceConstraint,
    SiteDistanceConstraint,
    TokenSelector,
    features_for_job,
    load_model,
    opendde_v1,
    opendde_v2,
    precompile,
    predict,
)
from mufold.models.opendde.config import StageConfig
from mufold.models.opendde.data.ccd import get_component
from mufold.models.opendde.data.constraints import ConstraintInputError, build_distance_constraint_tensor
from mufold.models.opendde.data.design import sanitize_masked_external_features, sanitize_unknown_residue_atoms
from mufold.models.opendde.design import OpenDDEDesignLoss
from mufold.models.opendde.design_features import OpenDDEDesignFeatures, build_atom_templates
from mufold.models.opendde.inference import compilation_cache
from mufold.models.opendde.model.opendde import ConstraintEmbedder, OpenDDE
from mufold.models.opendde.tfg import (
    EpitopeConstraint,
    EpitopeResidue,
    GuidanceConfig,
    RigidConfig,
    RigidPlan,
    TFGConstraint,
    build_tfg_constraint_features,
    guided_sample_diffusion,
    refine_epitope,
    refine_rigid_contact,
    search_epitope,
    search_rigid_contact,
)
from mufold.models.opendde.tfg.clash import clash_terms
from mufold.models.opendde.tfg.potentials import user_distance_restraint_energy
from mufold.models.opendde.tfg.rigid import GroupMinTerm

FIXTURES = Path(__file__).parent / "fixtures" / "reference_v2"
WEIGHTS_DIR = Path(__file__).resolve().parents[5] / "weights" / "opendde"


def _fixture(name: str) -> dict[str, np.ndarray]:
    path = FIXTURES / f"{name}.npz"
    if not path.is_file():
        pytest.skip(
            f"missing {path.name}; capture with .venv-reference/bin/python scripts/opendde/capture_v2_reference.py"
        )
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def _store_available() -> bool:
    try:
        return get_component("ALA") is not None
    except Exception:
        return False


def _tiny_v2_model(*, constraint_embedder: bool = True, seed: int = 11) -> OpenDDE:
    cfg = ModelConfig(
        name="tiny_v2" if constraint_embedder else "tiny_v1",
        c_s=32,
        c_z=32,
        constraint_embedder=constraint_embedder,
        c_s_inputs=73,
        c_atom=8,
        c_atompair=4,
        c_token=8,
        n_blocks=2,
        n_heads=4,
        n_cycle=2,
        c_m=8,
        msa_n_blocks=1,
        template_c=32,
        template_n_blocks=1,
        refiner_n_blocks=1,
        refiner_n_heads=4,
        confidence_n_blocks=1,
        diffusion_c_token=32,
        c_z_pair_diffusion=16,
        atom_encoder=StageConfig(1, 2),
        diffusion_transformer=StageConfig(1, 4),
        atom_decoder=StageConfig(1, 2),
    )
    shape = eqx.filter_eval_shape(OpenDDE, cfg, key=jax.random.key(0))
    rng = np.random.default_rng(seed)
    weights = {name: rng.normal(scale=0.1, size=leaf.shape).astype(np.float32) for name, leaf in tree_keys(shape)}
    return load_weights(shape, weights)


def _run_constraint_embedder(fx: dict[str, np.ndarray]) -> None:
    shape = eqx.filter_eval_shape(ConstraintEmbedder, 32, key=jax.random.key(0))
    mod = load_weights(shape, {"distance_z_embedder.weight": fx["w__distance_z_embedder.weight"]})
    got = np.asarray(mod(jnp.asarray(fx["distance"])))
    want = fx["out"]
    assert np.abs(want).max() > 1e-2  # non-vacuous
    np.testing.assert_allclose(got, want, atol=1e-5, rtol=1e-5)

    built = build_distance_constraint_tensor(
        8,
        pair_constraints=[([0, 1], [5, 6], 2.0, 10.0), ([1], [5], 4.0, 8.0)],
        site_constraints=[([4, 5, 6, 7], [2, 3], 7.5)],
    )
    np.testing.assert_array_equal(built, fx["distance"])


def _run_masked_backbone(fx: dict[str, np.ndarray]) -> None:
    n = len(fx["in_res_name"])
    aa = AtomArray(n)
    aa.coord = np.zeros((n, 3), dtype=np.float32)
    aa.chain_id = fx["in_chain_id"]
    aa.res_id = fx["in_res_id"]
    aa.res_name = fx["in_res_name"]
    aa.atom_name = fx["in_atom_name"]
    aa.element = fx["in_element"]
    aa.hetero = np.ones(n, dtype=bool)
    aa.set_annotation("mol_type", fx["in_mol_type"])
    aa.set_annotation("cano_seq_resname", fx["in_res_name"].copy())
    aa.set_annotation("ref_pos", fx["in_ref_pos"].copy())
    aa.set_annotation("ref_mask", np.zeros(n, dtype=np.int64))
    aa.set_annotation("ref_charge", np.ones(n, dtype=np.int64))
    aa.set_annotation("tokatom_idx", np.arange(n, dtype=np.int64))
    aa.set_annotation("modified_res_mask", np.ones(n, dtype=np.int64))
    for k in ("center_atom_mask", "distogram_rep_atom_mask", "plddt_m_rep_atom_mask", "pae_rep_atom_mask"):
        aa.set_annotation(k, np.zeros(n, dtype=np.int64))

    sanitized = sanitize_unknown_residue_atoms(aa)
    np.testing.assert_array_equal(sanitized.res_name.astype("U8"), fx["out_res_name"])
    np.testing.assert_array_equal(sanitized.atom_name.astype("U8"), fx["out_atom_name"])
    np.testing.assert_array_equal(sanitized.element.astype("U8"), fx["out_element"])
    np.testing.assert_allclose(sanitized.get_annotation("ref_pos"), fx["out_ref_pos"], atol=1e-7)
    np.testing.assert_array_equal(sanitized.get_annotation("tokatom_idx"), fx["out_tokatom_idx"])
    np.testing.assert_array_equal(sanitized.get_annotation("center_atom_mask"), fx["out_center_mask"])
    np.testing.assert_array_equal(sanitized.get_annotation("distogram_rep_atom_mask"), fx["out_distogram_mask"])

    # External feature clearing: test BOTH 2D int MSA and 3D one-hot MSA (our pipeline's format)
    for one_hot in (False, True):
        msa_in = np.eye(32, dtype=np.float32)[fx["in_msa"]] if one_hot else fx["in_msa"].copy()
        feats = {
            "msa": msa_in,
            "msa_mask": fx["in_msa_mask"].copy(),
            "profile": fx["in_profile"].copy(),
            "has_deletion": fx["in_has_deletion"].copy(),
            "deletion_value": fx["in_deletion_value"].copy(),
            "deletion_mean": fx["in_deletion_mean"].copy(),
            "template_aatype": fx["in_template_aatype"].copy(),
            "template_pseudo_beta_mask": fx["in_template_pseudo_beta_mask"].copy(),
            "template_backbone_frame_mask": fx["in_template_backbone_frame_mask"].copy(),
            "template_distogram": fx["in_template_distogram"].copy(),
            "template_unit_vector": fx["in_template_unit_vector"].copy(),
        }
        sanitize_masked_external_features(feats, fx["masked"], fx["unknown_id"])
        got_msa = feats["msa"].argmax(-1) if one_hot else feats["msa"]
        np.testing.assert_array_equal(got_msa, fx["out_msa"])
        np.testing.assert_allclose(feats["profile"], fx["out_profile"], atol=1e-6)
        for key in (
            "has_deletion",
            "deletion_value",
            "deletion_mean",
            "template_aatype",
            "template_pseudo_beta_mask",
            "template_backbone_frame_mask",
            "template_distogram",
            "template_unit_vector",
        ):
            np.testing.assert_allclose(feats[key], fx[f"out_{key}"], atol=1e-7)


def _run_tfg_user_distance(fx: dict[str, np.ndarray]) -> None:
    coords = jnp.asarray(fx["coords"])
    feats = {
        "user_distance_restraint_index": jnp.asarray(fx["index"]),
        "user_distance_restraint_lower_bound": jnp.asarray(fx["lower"]),
        "user_distance_restraint_upper_bound": jnp.asarray(fx["upper"]),
    }
    energy = user_distance_restraint_energy(coords, feats)
    grad = jax.grad(lambda c: user_distance_restraint_energy(c, feats).sum())(coords)
    assert np.abs(fx["energy"]).max() > 1e-2
    assert np.abs(fx["grad"]).max() > 1e-2
    np.testing.assert_allclose(np.asarray(energy), fx["energy"], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(grad), fx["grad"], atol=1e-5, rtol=1e-5)


def _run_tfg_clash_grid(fx: dict[str, np.ndarray]) -> None:
    s = fx["x"].shape[0]
    clash, depth, new_sev, grad = clash_terms(
        jnp.asarray(fx["x"]),
        jnp.asarray(fx["ra"]),
        jnp.asarray(fx["b"]),
        jnp.asarray(fx["rb"]),
        jnp.arange(s, dtype=jnp.int32),
        x_old=jnp.asarray(fx["x_old"]),
        with_grad=True,
    )
    assert np.abs(fx["clash"]).max() > 1e-2
    np.testing.assert_allclose(np.asarray(clash), fx["clash"], atol=1e-4, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(depth), fx["depth"], atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(np.asarray(new_sev), fx["new_severe"])
    np.testing.assert_allclose(np.asarray(grad), fx["grad"], atol=1e-4, rtol=1e-5)


def _run_tfg_rigid_contact(fx: dict[str, np.ndarray]) -> None:
    coords = jnp.asarray(fx["coords"])
    feats = {
        k: fx[k]
        for k in (
            "ref_element",
            "asym_id",
            "atom_to_token_idx",
            "user_rigid_movable_atom",
            "user_distance_restraint_index",
            "user_distance_restraint_lower_bound",
            "user_distance_restraint_upper_bound",
        )
    }
    refined = np.asarray(refine_rigid_contact(coords, feats, iterations=15))
    searched = np.asarray(search_rigid_contact(coords, feats))
    assert np.abs(fx["refined"] - fx["coords"]).max() > 1.0  # non-vacuous move
    assert np.abs(fx["searched"] - fx["coords"]).max() > 1.0
    np.testing.assert_allclose(refined, fx["refined"], atol=1e-3, rtol=1e-4)
    np.testing.assert_allclose(searched, fx["searched"], atol=1e-3, rtol=1e-4)


def _run_tfg_epitope(fx: dict[str, np.ndarray]) -> None:
    coords = jnp.asarray(fx["coords"])
    feats = {
        k: fx[k]
        for k in (
            "ref_element",
            "asym_id",
            "atom_to_token_idx",
            "user_rigid_movable_atom",
            "user_epitope_atom_index",
            "user_epitope_paratope_atom",
            "user_epitope_k",
        )
    }
    n_fix = int(np.count_nonzero(~fx["user_rigid_movable_atom"]))
    term = GroupMinTerm(
        coords[:, :n_fix],
        jnp.asarray(fx["user_epitope_atom_index"]),
        jnp.arange(10, dtype=jnp.int32),
        k=2,
    )
    e, g, d = term.energy_grad(coords[:, n_fix:])
    np.testing.assert_allclose(np.asarray(e), fx["term_energy"], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(g), fx["term_grad"], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(d), fx["term_dist"], atol=1e-5, rtol=1e-5)

    refined = np.asarray(refine_epitope(coords, feats, iterations=15))
    searched = np.asarray(search_epitope(coords, feats))
    searched_all = np.asarray(
        search_epitope(coords, {**feats, "user_epitope_paratope_atom": fx["user_rigid_movable_atom"]})
    )
    assert np.abs(fx["refined"] - fx["coords"]).max() > 0.1
    assert np.abs(fx["searched"] - fx["coords"]).max() > 0.5
    np.testing.assert_allclose(refined, fx["refined"], atol=1e-3, rtol=1e-4)
    np.testing.assert_allclose(searched, fx["searched"], atol=1e-3, rtol=1e-4)
    np.testing.assert_allclose(searched_all, fx["searched_all"], atol=1e-3, rtol=1e-4)


def _run_v2_pipeline(fx: dict[str, np.ndarray]) -> None:
    if not _store_available():
        pytest.skip("no converted conformer store")
    job = Job("v2_pipe", (Protein("ACXXGH", ids="A"), RNA("AN", ids="B"), DNA("CN", ids="C")))
    dc = DistanceConstraint.from_dict(
        {
            "pair": [
                {
                    "left": [{"entity": 1, "positions": [1]}],
                    "right": [{"entity": 2, "positions": [1]}],
                    "min_distance": 3.0,
                    "max_distance": 8.0,
                }
            ],
            "site": [
                {
                    "source": [{"entity": 1}],
                    "site": [{"entity": 3, "positions": [2]}],
                    "max_distance": 7.5,
                }
            ],
        }
    )
    prepared = features_for_job(job, distance_constraint=dc)
    f = prepared.features
    np.testing.assert_array_equal(prepared.atom_array.atom_name.astype("U8"), fx["atom_name"])
    np.testing.assert_array_equal(prepared.atom_array.res_name.astype("U8"), fx["res_name"])
    for key in (
        "restype",
        "atom_to_token_idx",
        "atom_to_tokatom_idx",
        "ref_mask",
        "ref_charge",
        "ref_element",
        "ref_atom_name_chars",
        "distogram_rep_atom_mask",
        "token_index",
        "residue_index",
        "asym_id",
        "entity_id",
        "sym_id",
        "distance_constraint",
    ):
        np.testing.assert_array_equal(f[key], fx[key], err_msg=f"mismatch in feature {key!r}")

    epi_spec = TFGConstraint.from_dict(
        {
            "movable_chains": ["B", "C"],
            "epitope": {
                "residues": [
                    {"entity": 1, "copy": 1, "position": 2, "residue": "C"},
                    {"entity": 1, "copy": 1, "position": 5, "residue": "G"},
                ],
                "paratope": {"windows": {"B": [[1, 2]]}},
                "min_fraction": 0.5,
            },
        }
    )
    epi_feats = build_tfg_constraint_features(prepared.atom_array, epi_spec)
    for key in (
        "user_rigid_movable_atom",
        "user_epitope_atom_index",
        "user_epitope_paratope_atom",
        "user_epitope_k",
    ):
        np.testing.assert_array_equal(epi_feats[key], fx[f"epi_{key}"], err_msg=f"mismatch in epitope {key!r}")

    contact_spec = TFGConstraint.from_dict(
        {
            "movable_chains": ["B"],
            "contact": [
                {
                    "entity1": 1,
                    "copy1": 1,
                    "position1": 1,
                    "atom1": "CA",
                    "entity2": 2,
                    "copy2": 1,
                    "position2": 1,
                    "atom2": "C1'",
                    "min_distance": 2.5,
                    "max_distance": 6.5,
                }
            ],
        }
    )
    contact_feats = build_tfg_constraint_features(prepared.atom_array, contact_spec)
    for key in (
        "user_rigid_movable_atom",
        "user_distance_restraint_index",
        "user_distance_restraint_lower_bound",
        "user_distance_restraint_upper_bound",
    ):
        np.testing.assert_array_equal(contact_feats[key], fx[f"contact_{key}"], err_msg=f"mismatch in contact {key!r}")


RUNNERS = {
    "constraint_embedder": _run_constraint_embedder,
    "masked_backbone": _run_masked_backbone,
    "tfg_user_distance": _run_tfg_user_distance,
    "tfg_clash_grid": _run_tfg_clash_grid,
    "tfg_rigid_contact": _run_tfg_rigid_contact,
    "tfg_epitope": _run_tfg_epitope,
    "v2_pipeline": _run_v2_pipeline,
}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_v2_reference_parity(name: str) -> None:
    RUNNERS[name](_fixture(name))


# --------------------------------------------------------------------------------------
# Config, catalog, constraints, masked design, PadTo, OpenDDEDesignLoss
# --------------------------------------------------------------------------------------
def test_distance_constraint_validation_errors() -> None:
    with pytest.raises(ConstraintInputError, match="empty distance intersection"):
        build_distance_constraint_tensor(
            4,
            pair_constraints=[([0], [2], 1.0, 4.0), ([0], [2], 5.0, 8.0)],
        )
    with pytest.raises(ConstraintInputError, match="disjoint"):
        build_distance_constraint_tensor(4, site_constraints=[([0, 1], [1, 2], 8.0)])
    with pytest.raises(ConstraintInputError, match="multiple independent"):
        build_distance_constraint_tensor(4, site_constraints=[([0], [2], 6.0), ([1], [2], 8.0)])
    with pytest.raises(ValueError, match="target a token itself"):
        build_distance_constraint_tensor(4, pair_constraints=[([1], [1], 1.0, 6.0)])


@pytest.mark.skipif(not _store_available(), reason="no converted conformer store")
def test_distance_constraint_pad_to_invariance_and_v1_rejection() -> None:
    job = Job(
        "constrained",
        (Protein("ACDEF", ids="A"), Protein("GHIK", ids="B")),
    )
    dc = DistanceConstraint(
        pair=(
            PairDistanceConstraint(
                TokenSelector(chain="A", positions=[2]),
                TokenSelector(chain="B", positions=[3]),
                8.0,
                3.0,
            ),
        ),
        site=(SiteDistanceConstraint(TokenSelector(chain="B"), TokenSelector(chain="A", positions=[4, 5]), 7.5),),
    )
    # Chain selectors and 1-based entity selectors produce identical tensors.
    dc_json = DistanceConstraint.from_dict(
        {
            "pair": [
                {
                    "left": [{"entity": 1, "positions": [2]}],
                    "right": [{"entity": 2, "positions": [3]}],
                    "min_distance": 3.0,
                    "max_distance": 8.0,
                }
            ],
            "site": [
                {
                    "source": [{"entity": 2}],
                    "site": [{"entity": 1, "positions": [4, 5]}],
                    "max_distance": 7.5,
                }
            ],
        }
    )
    f_chain = features_for_job(job, distance_constraint=dc)
    f_entity = features_for_job(job, distance_constraint=dc_json)
    np.testing.assert_array_equal(f_chain.features["distance_constraint"], f_entity.features["distance_constraint"])
    assert f_chain.has_distance_constraint

    v1 = _tiny_v2_model(constraint_embedder=False)
    with pytest.raises(ValueError, match="constraint embedder"):
        predict(v1, f_chain, key=0, recycling_steps=0, sampling_steps=2, num_samples=1, kernel="xla")

    v2 = _tiny_v2_model(constraint_embedder=True)
    plain = predict(v2, features_for_job(job), key=0, recycling_steps=0, sampling_steps=2, num_samples=1, kernel="xla")
    constrained = predict(v2, f_chain, key=0, recycling_steps=0, sampling_steps=2, num_samples=1, kernel="xla")
    padded = predict(
        v2,
        f_chain,
        key=0,
        recycling_steps=0,
        sampling_steps=2,
        num_samples=1,
        kernel="xla",
        pad_to=PadTo(tokens=16, atoms=128),
    )
    assert np.abs(np.asarray(constrained.distogram_logits) - np.asarray(plain.distogram_logits)).max() > 1e-3
    np.testing.assert_allclose(
        np.asarray(padded.distogram_logits), np.asarray(constrained.distogram_logits), atol=1e-4, rtol=1e-4
    )
    np.testing.assert_allclose(np.asarray(padded.coords), np.asarray(constrained.coords), atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not _store_available(), reason="no converted conformer store")
def test_precompile_is_shape_only_and_reused_by_predict_with_distance_constraint() -> None:
    from mufold.models.opendde.inference import FoldOptions, _prepare

    job = Job("precomp_v2", (Protein("ACDE", ids="A"), Protein("FGHI", ids="B")))
    dc = DistanceConstraint(
        site=(SiteDistanceConstraint(TokenSelector(chain="B"), TokenSelector(chain="A", positions=[2, 3]), 8.0),)
    )
    prepared = features_for_job(job, distance_constraint=dc)
    v2 = _tiny_v2_model(constraint_embedder=True)
    opts: FoldOptions = {
        "recycling_steps": 0,
        "sampling_steps": 2,
        "num_samples": 1,
        "kernel": "xla",
        "pad_to": PadTo(tokens=16, atoms=128),
    }
    arrays, _ = _prepare(v2, prepared, jax.random.key(0), abstract=True, **opts)
    for leaf in jax.tree.leaves(arrays):
        assert isinstance(leaf, jax.ShapeDtypeStruct)

    compilation_cache.clear()
    precompile(v2, prepared, key=0, **opts)
    n_after_precompile = len(compilation_cache)
    assert n_after_precompile == 1
    result = predict(v2, prepared, key=1, **opts)
    assert len(compilation_cache) == n_after_precompile
    assert np.all(np.isfinite(np.asarray(result.coords)))


@pytest.mark.skipif(not _store_available(), reason="no converted conformer store")
def test_masked_backbone_design_pipeline_and_predict() -> None:
    tmpl_atoms = array(
        [
            Atom([3.8 * i, 0.0, 0.0], chain_id="A", res_id=i + 1, res_name="ALA", atom_name=name, element=name[0])
            for i in range(6)
            for name in ("N", "CA", "C", "O", "CB")
        ]
    )
    msa = ">q\nACXXGH\n>h1\nACDEGH\n"
    job = Job(
        "masked_vhh",
        (
            Protein("ACXXGH", ids="A", unpaired_msa=msa, templates=[Template(tmpl_atoms, "A")]),
            RNA("AN", ids="R"),
            DNA("CN", ids="D"),
            Ligand("ATP", ids="L"),
        ),
    )
    prepared = features_for_job(job)
    # UNK residues (res_id 3, 4 on chain A) have exactly 4 backbone atoms N, CA, C, O
    unk_mask = (prepared.atom_array.chain_id == "A") & np.isin(prepared.atom_array.res_id, [3, 4])
    assert list(prepared.atom_array.atom_name[unk_mask]) == ["N", "CA", "C", "O"] * 2
    # MSA homolog row cleared to gap at masked positions 2, 3
    assert list(prepared.features["msa"][1, [2, 3]].argmax(-1)) == [31, 31]
    # Template pair masks zeroed for masked rows & columns
    assert not prepared.features["template_pseudo_beta_mask"][:, [2, 3], :].any()
    assert not prepared.features["template_pseudo_beta_mask"][:, :, [2, 3]].any()
    # Runs cleanly through predict on v2
    v2 = _tiny_v2_model(constraint_embedder=True)
    result = predict(v2, prepared, key=0, recycling_steps=0, sampling_steps=2, num_samples=1, kernel="xla")
    assert result.coords.shape == (1, prepared.n_atom, 3)
    assert np.all(np.isfinite(np.asarray(result.coords)))


@pytest.mark.skipif(not _store_available(), reason="no converted conformer store")
def test_design_loss_carries_v2_distance_constraint_and_gradients() -> None:
    spec = Job("design_v2", (Protein("DCAA", ids="T"), Protein("AGW", ids="B")))
    dc = DistanceConstraint(
        site=(SiteDistanceConstraint(TokenSelector(chain="B"), TokenSelector(chain="T", positions=[2, 3]), 8.0),)
    )
    f_plain = OpenDDEDesignFeatures(features_for_job(spec), np.arange(4, 7), templates=build_atom_templates())
    f_cond = OpenDDEDesignFeatures(
        features_for_job(spec, distance_constraint=dc), np.arange(4, 7), templates=build_atom_templates()
    )
    v2 = _tiny_v2_model(constraint_embedder=True)
    loss_plain = OpenDDEDesignLoss(
        v2, f_plain, output_loss=BinderTargetContact(), augment_geometry=False, trunk_precision="fp32", kernel="xla"
    )
    loss_cond = OpenDDEDesignLoss(
        v2, f_cond, output_loss=BinderTargetContact(), augment_geometry=False, trunk_precision="fp32", kernel="xla"
    )
    probs = jnp.full((1, 3, 20), 1.0 / 20.0, dtype=jnp.float32)
    keys = jax.random.split(jax.random.key(0), 1)
    val_plain, grad_plain = jax.value_and_grad(lambda p: loss_plain(p, key=keys)[0].sum())(probs)
    val_cond, grad_cond = jax.value_and_grad(lambda p: loss_cond(p, key=keys)[0].sum())(probs)
    assert np.isfinite(float(val_cond))
    assert np.all(np.isfinite(np.asarray(grad_cond)))
    assert abs(float(val_cond) - float(val_plain)) > 1e-4
    assert np.abs(np.asarray(grad_cond) - np.asarray(grad_plain)).max() > 1e-5


@pytest.mark.skipif(not _store_available(), reason="no converted conformer store")
def test_tfg_constraint_builder_and_guided_rollout() -> None:
    spec = Job("abag", (Protein("ACDEFGH", ids="A"), Protein("IKLMNPQ", ids="H"), Protein("RSTVWYA", ids="L")))
    prepared = features_for_job(spec)
    tfg_spec = TFGConstraint(
        movable_chains=("H", "L"),
        epitope=EpitopeConstraint(
            residues=(
                EpitopeResidue(position=2, chain="A", residue="C"),
                EpitopeResidue(position=5, chain="A", residue="F"),
            ),
            paratope={"H": [(1, 4)]},
            min_fraction=0.5,
        ),
    )
    tfg_feats = build_tfg_constraint_features(prepared.atom_array, tfg_spec)
    feats = {**prepared.features, **tfg_feats}
    plan = RigidPlan.build(feats, RigidConfig(), tfg_enabled=True, n_atom=prepared.n_atom, num_steps=4)
    assert plan.mode == "on"
    assert plan.epitope

    cfg = GuidanceConfig(rigid=RigidConfig(early_start=1, early_every=2, early_last=3, late_start=2, late_every=1))
    coords = guided_sample_diffusion(
        lambda x, t: x * 0.5,
        jax.random.key(0),
        (1, prepared.n_atom, 3),
        feats=feats,
        config=cfg,
        num_steps=4,
    )
    assert coords.shape == (1, prepared.n_atom, 3)
    assert np.all(np.isfinite(np.asarray(coords)))


@pytest.mark.parametrize("name", ["opendde-v2", "opendde-v2-co"])
def test_real_v2_checkpoint_loads_key_for_key(name: str) -> None:
    index = WEIGHTS_DIR / CATALOG[name].file
    if not index.is_file():
        pytest.skip(f"missing converted checkpoint {index}")
    model = load_model(index, config=CATALOG[name].config(), stacked=True).result()
    assert model.constraint_embedder is not None
    w = model.constraint_embedder.distance_z_embedder.weight
    assert w.shape == (512, 5)
    assert w.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(w)))
    assert float(jnp.abs(w).max()) > 0.0


@pytest.mark.parametrize("factory", [opendde_v1, opendde_v2], ids=["v1_c384", "v2_c512"])
def test_opendde_trunk_mlx_jaxpr_dispatch_and_compile_audit(factory) -> None:
    """Shape-only trace audit: verify MLX fused kernels, scan compilability, and liveness at production widths."""
    from highpairformer.jax import _mlx as hpf_mlx

    from mufold.models.opendde.inference import _bind_stages, prepare
    from mufold.nn.kernels import mlx_available
    from mufold.nn.stages import partition_params

    if not mlx_available():
        pytest.skip("requires Apple Silicon MLX backend")

    cfg = factory().evolve(n_blocks=2, n_cycle=2, msa_n_blocks=2, template_n_blocks=1)
    shape = eqx.filter_eval_shape(OpenDDE, cfg, key=jax.random.key(0))
    model = prepare(
        jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype) if isinstance(s, jax.ShapeDtypeStruct) else s, shape)
    )
    params, static = partition_params(model)

    n_tok, n_atom, n_msa, n_templ = 500, 1024, 64, 2
    n_win = (n_atom + cfg.n_queries - 1) // cfg.n_queries
    residue_batch = {
        "ref_pos": jax.ShapeDtypeStruct((n_atom, 3), jnp.float32),
        "ref_charge": jax.ShapeDtypeStruct((n_atom,), jnp.int32),
        "ref_mask": jax.ShapeDtypeStruct((n_atom,), jnp.int32),
        "ref_element": jax.ShapeDtypeStruct((n_atom, 128), jnp.int32),
        "ref_atom_name_chars": jax.ShapeDtypeStruct((n_atom, 4, 64), jnp.int32),
        "d_lm": jax.ShapeDtypeStruct((n_win, cfg.n_queries, cfg.n_keys, 3), jnp.float32),
        "v_lm": jax.ShapeDtypeStruct((n_win, cfg.n_queries, cfg.n_keys, 1), jnp.float32),
        "atom_to_token_idx": jax.ShapeDtypeStruct((n_atom,), jnp.int32),
        "restype": jax.ShapeDtypeStruct((n_tok, 32), jnp.float32),
        "profile": jax.ShapeDtypeStruct((n_tok, 32), jnp.float32),
        "deletion_mean": jax.ShapeDtypeStruct((n_tok, 1), jnp.float32),
        "token_bonds": jax.ShapeDtypeStruct((n_tok, n_tok), jnp.float32),
        "asym_id": jax.ShapeDtypeStruct((n_tok,), jnp.int32),
        "residue_index": jax.ShapeDtypeStruct((n_tok,), jnp.int32),
        "entity_id": jax.ShapeDtypeStruct((n_tok,), jnp.int32),
        "token_index": jax.ShapeDtypeStruct((n_tok,), jnp.int32),
        "sym_id": jax.ShapeDtypeStruct((n_tok,), jnp.int32),
    }
    msa = {
        "msa": jax.ShapeDtypeStruct((n_msa, n_tok), jnp.int8),
        "has_deletion": jax.ShapeDtypeStruct((n_msa, n_tok, 1), jnp.float32),
        "deletion_value": jax.ShapeDtypeStruct((n_msa, n_tok, 1), jnp.float32),
    }
    raw_templ = {
        "template_distogram": jax.ShapeDtypeStruct((n_templ, n_tok, n_tok, 39), jnp.uint8),
        "template_pseudo_beta_mask": jax.ShapeDtypeStruct((n_templ, n_tok, n_tok), jnp.float32),
        "template_aatype": jax.ShapeDtypeStruct((n_templ, n_tok), jnp.int32),
        "template_unit_vector": jax.ShapeDtypeStruct((n_templ, n_tok, n_tok, 3), jnp.float32),
        "template_backbone_frame_mask": jax.ShapeDtypeStruct((n_templ, n_tok, n_tok), jnp.float32),
    }
    templates = (
        (raw_templ, jax.ShapeDtypeStruct((n_templ, n_tok, n_tok), jnp.float32)),
        jax.ShapeDtypeStruct((n_templ,), jnp.float32),
    )
    key = jax.ShapeDtypeStruct((), jax.random.key(0).dtype)
    statics = {
        "n_token": n_tok,
        "n_cycle": cfg.n_cycle,
        "sampler": None,
        "role_pairs": (),
        "trimul_kernel": "auto",
        "triattn_kernel": "auto",
        "precision": "bf16",
        "msa_sampling": False,
        "msa_depth": None,
    }
    trunk_fn, *_ = _bind_stages(static, statics)
    exe = hpf_mlx.compile_stage(trunk_fn, (params, residue_batch, msa, templates, key))

    def collect_scans(jaxpr):
        found = []
        for eqn in jaxpr.eqns:
            name = eqn.primitive.name
            if name == "scan":
                sub = eqn.params["jaxpr"].jaxpr
                plan = hpf_mlx._get_jaxpr_plan(sub, exe._cache)
                handlers = [n for n, _, _ in plan.overrides.values()]
                for idx, e in enumerate(sub.eqns):
                    if idx not in plan.skip and idx not in plan.overrides:
                        m = hpf_mlx._matches_custom(e)
                        if m is not None:
                            handlers.append(m)
                found.append((eqn.params["length"], hpf_mlx._compilable_scan_cost(sub), handlers, plan))
                found.extend(collect_scans(sub))
            elif name in ("jit", "custom_jvp_call", "custom_vjp_call", "remat2", "eval_jaxpr", "closed_call"):
                if name == "jit" and hpf_mlx._matches_custom(eqn) is not None:
                    continue
                sub = eqn.params.get("call_jaxpr") or eqn.params.get("jaxpr")
                inner = sub.jaxpr if hasattr(sub, "jaxpr") else sub
                if inner is not None:
                    found.extend(collect_scans(inner))
        return found

    scans = collect_scans(exe._closed.jaxpr)
    # PairformerStack scan: compilable, emits 2 residual-fused trimul + 2 triattn + 1 swiglu + 1 biased_attn.
    pairformer_scans = [
        (length, cost, hs, plan)
        for length, cost, hs, plan in scans
        if length == cfg.n_blocks and any(h.startswith("hpf_mlx_biased_attn_") for h in hs)
    ]
    assert len(pairformer_scans) == 1
    _, pf_cost, pf_handlers, pf_plan = pairformer_scans[0]
    assert pf_cost is not None
    assert sum(h.startswith("hpf_mlx_trimul_") and h.endswith("_res") for h in pf_handlers) == 2
    assert sum(h.startswith("hpf_mlx_triattn_") for h in pf_handlers) == 2
    assert sum(h.startswith("hpf_mlx_swiglu_") for h in pf_handlers) == 1
    assert sum(h.startswith("hpf_mlx_biased_attn_") for h in pf_handlers) == 1
    if hasattr(pf_plan, "release_after"):
        assert pf_plan.release_after
        assert sum(h.startswith("hpf_mlx_ln_") for h in pf_handlers) >= 3

    # OuterProductMean i-chunk scan (at N=500, length=7): must remain mx.compile-able (no dynamic_slice de-opt).
    opm_scans = [(length, cost) for length, cost, _, _ in scans if length == 7]
    assert opm_scans
    assert all(cost is not None for _, cost in opm_scans)
