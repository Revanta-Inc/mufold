from typing import Any

import jax
import numpy as np
import pytest

from mufold import DNA, Assembly, Ligand, Protein
from mufold.convert import load_weights
from mufold.models.opendde.model.structural import StructuralTokenExpander
from mufold.models.opendde.tests._fixtures import fixture_path
from mufold.models.opendde.tests._tiny import needs_store
from mufold.models.opendde.tfg import POTENTIALS
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "reference"

# Match A3M_TEXT in scripts/opendde/capture_reference.py.
A3M_TEXT = (
    ">query\nACDEFGHIK\n"
    ">exact repeat\nACDEFGHIK\n"
    ">with insertions\nAC-EFghGHIK\n"
    ">gapped ends\n--DEFGHI-\n"
    ">insertions only differ\nAC-EFqqqGHIK\n"
)
KEY = jax.random.key(0)

TOLERANCE: dict[str, Any] = {"atol": 1e-6, "rtol": 1e-5}


type Arrays = dict[str, np.ndarray]


def load_fixture(name: str) -> tuple[Arrays, Arrays, Arrays]:
    with np.load(fixture_path(AREA, f"{name}.npz")) as data:

        def section(prefix: str) -> Arrays:
            return {k.removeprefix(prefix): data[k] for k in data if k.startswith(prefix)}

        return section("weight::"), section("input::"), section("output::")


def build(module, weights):
    return load_weights(module, weights)


def run_structural_token_expander(w, x):
    module = StructuralTokenExpander(
        key=KEY,
        c_s=x["s_res"].shape[-1],
        c_z=x["z_res"].shape[-1],
        c_s_inputs=x["s_inputs_res"].shape[-1],
        n_roles=7,
    )
    batch = {k.removeprefix("input_feature_dict."): v for k, v in x.items() if "." in k}
    s_inputs, s, z, bias = build(module, w)(x["s_inputs_res"], x["s_res"], x["z_res"], batch)
    from mufold.models.opendde.model.structural import build_pair_features

    parent = batch["parent_residue_idx"]
    features = build_pair_features(
        role=batch["subtoken_role_id"],
        parent=parent,
        asym_id=batch["asym_id"][parent],
        polymer_type=batch["structural_polymer_type"],
        prev_parent=batch["prev_parent_residue_idx"],
        next_parent=batch["next_parent_residue_idx"],
    )
    return {
        "0": s_inputs,
        "1": s,
        "2": z,
        "3.structural_pair_attn_bias": bias,
        "3.same_parent_residue": features.same_parent_residue,
        "3.same_residue_twin": features.same_residue_twin,
        "3.prev_bb_chain": features.prev_bb_chain,
        "3.next_bb_chain": features.next_bb_chain,
        "3.role_pair_type": features.role_pair_type,
        "3.same_chain": features.same_chain,
        "3.same_polymer_type": features.same_polymer_type,
    }


FEATURE_JOBS = {
    "features_peptide": Assembly((Protein("ACDEFGHIK"),)),
    "features_dimer": Assembly((Protein("GAVLIP", copies=2),)),
    "features_complex": Assembly((Protein("MKTAYIAK"), DNA("ACGT"), Ligand("ATP"))),
}


def _feature_runner(job_spec):
    def run(w, x):
        from mufold.models.opendde.data import features_for_job

        built = features_for_job(job_spec).features
        # Compare internal geometry to remove the effect of random rotation.
        skip = {"d_lm", "v_lm", "profile", "deletion_mean", "ref_pos"}
        skip |= {"cyclic_period"}  # Upstream has no cyclic polymers.
        skip |= {"msa", "msa_mask", "has_deletion", "deletion_value", "deletion_matrix"}
        skip |= {k for k in built if k.startswith("template_")}
        return {k: v for k, v in built.items() if k not in skip}

    return run


def run_msa_encoding(w, x):
    from mufold.models.opendde.data.msa import encode_alignment
    from mufold.msa import parse_fasta

    sequences, _ = parse_fasta(A3M_TEXT)
    assert len(sequences) == int(x["n_sequences"])
    out = {}
    for mol_type in ("protein", "dna", "rna"):
        msa, deletions = encode_alignment(sequences, mol_type)
        out[f"{mol_type}_msa"] = msa
        out[f"{mol_type}_deletions"] = deletions
    return out


def run_templates(w, x):
    from mufold.models.opendde.data.template import EncodedTemplate, template_features

    templates = [
        EncodedTemplate(x["aatype"][i], x["atom_positions"][i], x["atom_mask"][i]) for i in range(len(x["aatype"]))
    ]
    built = template_features(templates)
    return {k: v for k, v in built.items() if k != "template_aatype"}


def _tfg_runner(energy_fn):
    def run(w, x):
        coords = x["coords"]
        feats = {k: v for k, v in x.items() if k != "coords"}
        energy, grad = jax.value_and_grad(lambda c: energy_fn(c, feats))(coords)
        return {"energy": energy, "grad": grad}

    return run


RUNNERS = {name.removeprefix("run_"): fn for name, fn in list(globals().items()) if name.startswith("run_")}
RUNNERS |= {f"tfg_{name}": _tfg_runner(fn) for name, fn in POTENTIALS.items()}
del RUNNERS["tfg_UserDistanceRestraintPotential"]  # Captured in reference_v2.
RUNNERS |= {name: _feature_runner(spec) for name, spec in FEATURE_JOBS.items()}


@pytest.mark.parametrize(
    "name", [pytest.param(name, marks=needs_store if name in FEATURE_JOBS else ()) for name in sorted(RUNNERS)]
)
def test_matches_torch_reference(name):
    weights, inputs, expected = load_fixture(name)
    got = RUNNERS[name](weights, inputs)

    unknown = set(got) - set(expected)
    assert not unknown, f"{name}: produced outputs the reference did not record: {sorted(unknown)}"
    assert got, f"{name}: runner produced nothing"

    for key, actual in got.items():
        actual, want = np.asarray(actual), expected[key]
        assert actual.shape == want.shape, f"{name}[{key}]: {actual.shape} != {want.shape}"
        if want.dtype == bool:
            np.testing.assert_array_equal(actual.astype(bool), want, err_msg=f"{name}[{key}]")
            continue
        np.testing.assert_allclose(
            actual.astype(np.float64),
            want.astype(np.float64),
            **TOLERANCE,
            err_msg=f"{name}[{key}] max|diff| = {np.abs(actual - want).max():.3e}",
        )


@needs_store
@pytest.mark.parametrize("name", sorted(FEATURE_JOBS))
def test_reference_conformer_geometry_matches(name):
    from mufold.models.opendde.data import features_for_job

    with np.load(fixture_path(AREA, f"{name}.npz")) as data:
        want = data["geometry::ref_pos"]
        uid = data["geometry::ref_space_uid"]

    got = features_for_job(FEATURE_JOBS[name]).features["ref_pos"]
    assert got.shape == want.shape
    for conformer in np.unique(uid):
        block = uid == conformer
        a, b = np.asarray(got)[block], want[block]
        distances = lambda x: np.linalg.norm(x[:, None] - x[None], axis=-1)  # noqa: E731
        np.testing.assert_allclose(distances(a), distances(b), atol=1e-4)
