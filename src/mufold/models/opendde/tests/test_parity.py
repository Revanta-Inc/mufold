from typing import Any

import jax
import numpy as np
import pytest

from mufold import DNA, Assembly, Ligand, Protein
from mufold.convert import load_weights
from mufold.models.opendde.model.structural import StructuralTokenExpander
from mufold.models.opendde.tests._fixtures import fixture_path
from mufold.models.opendde.tfg import POTENTIALS
from mufold.nn.alphafold3.atom import AtomAttentionDecoder, AtomAttentionEncoder
from mufold.nn.alphafold3.diffusion import DiffusionConditioning
from mufold.nn.alphafold3.heads import ConfidenceHead
from mufold.nn.alphafold3.msa import MSAPairWeightedAveraging, OuterProductMean
from mufold.nn.alphafold3.norm import AdaptiveLayerNorm
from mufold.nn.alphafold3.pairformer import PairformerBlock
from mufold.nn.alphafold3.transformer import AttentionPairBias, ConditionedTransitionBlock
from mufold.nn.alphafold3.transition import Transition
from mufold.nn.attention import Attention
from mufold.nn.norm import LayerNorm
from mufold.nn.triangle import TriangleAttention
from mufold.nn.trimul import TriangleMultiplicativeUpdate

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
XLA: dict[str, Any] = {"kernel": "xla"}

TOLERANCE: dict[str, Any] = {"atol": 1e-6, "rtol": 1e-5}


type Arrays = dict[str, np.ndarray]


def load_fixture(name: str) -> tuple[Arrays, Arrays, Arrays]:
    with np.load(fixture_path(AREA, f"{name}.npz")) as data:

        def section(prefix: str) -> Arrays:
            return {k.removeprefix(prefix): data[k] for k in data if k.startswith(prefix)}

        return section("weight::"), section("input::"), section("output::")


def build(module, weights):
    return load_weights(module, weights)


def run_layer_norm(w, x):
    return {"0": build(LayerNorm(x["x"].shape[-1]), w)(x["x"])}


def run_transition(w, x):
    return {"0": build(Transition(x["x"].shape[-1], 2, key=KEY), w)(x["x"])}


def run_adaptive_layer_norm(w, x):
    module = AdaptiveLayerNorm(c_a=x["a"].shape[-1], c_s=x["s"].shape[-1], key=KEY)
    return {"0": build(module, w)(x["a"], x["s"])}


def _attention(w, x, **call):
    c = x["q_x"].shape[-1]
    module = Attention(c, c, c, c_hidden=4, num_heads=2, key=KEY)
    return {"0": build(module, w)(x["q_x"], x["kv_x"], **call)}


def run_attention(w, x):
    return _attention(w, x)


def run_attention_bias(w, x):
    return _attention(w, x, attn_bias=x["attn_bias"])


def run_attention_local(w, x):
    return _attention(w, x, n_queries=int(x["n_queries"]), n_keys=int(x["n_keys"]))


def _trimul(w, x, outgoing):
    c = x["z"].shape[-1]
    module = TriangleMultiplicativeUpdate(c, c, outgoing=outgoing, key=KEY)
    return {"0": build(module, w)(x["z"], x["mask"], **XLA)}


def run_trimul_outgoing(w, x):
    return _trimul(w, x, outgoing=True)


def run_trimul_incoming(w, x):
    return _trimul(w, x, outgoing=False)


def run_triangle_attention(w, x):
    module = TriangleAttention(x["x"].shape[-1], 4, 2, key=KEY)
    return {"0": build(module, w)(x["x"], x["mask"], **XLA)}


def run_attention_pair_bias_no_s(w, x):
    c = x["a"].shape[-1]
    module = AttentionPairBias(has_s=False, create_offset_ln_z=True, n_heads=2, c_a=c, c_z=c, key=KEY)
    return {"0": build(module, w)(x["a"], None, x["z"])}


def run_attention_pair_bias_with_s(w, x):
    c, c_s = x["a"].shape[-1], x["s"].shape[-1]
    module = AttentionPairBias(has_s=True, n_heads=2, c_a=c, c_s=c_s, c_z=c, key=KEY)
    return {"0": build(module, w)(x["a"], x["s"], x["z"])}


def run_conditioned_transition(w, x):
    module = ConditionedTransitionBlock(x["a"].shape[-1], x["s"].shape[-1], key=KEY)
    return {"0": build(module, w)(x["a"], x["s"])}


def _pairformer_block(w, x, c_s):
    c = x["z"].shape[-1]
    module = PairformerBlock(key=KEY, n_heads=2, c_z=c, c_s=c_s, c_hidden_mul=c, c_hidden_pair_att=4, no_heads_pair=2)
    s = x.get("s")
    out_s, out_z = build(module, w)(
        None if s is None else s, x["z"], x["pair_mask"], trimul_kernel="xla", triattn_kernel="xla"
    )
    return {"0": out_s, "1": out_z} if out_s is not None else {"1": out_z}


def run_pairformer_block(w, x):
    return _pairformer_block(w, x, c_s=x["s"].shape[-1])


def run_pairformer_block_pair_only(w, x):
    return _pairformer_block(w, x, c_s=0)


def run_outer_product_mean(w, x):
    c = x["m"].shape[-1]
    return {"0": build(OuterProductMean(c, c, 4, key=KEY), w)(x["m"])}


def run_msa_pair_weighted_averaging(w, x):
    c = x["m"].shape[-1]
    module = MSAPairWeightedAveraging(key=KEY, c_m=c, c=4, c_z=x["z"].shape[-1], n_heads=2)
    return {"0": build(module, w)(x["m"], x["z"])}


def run_fourier_embedding(w, x):
    from mufold.nn.alphafold3.embedders import FourierEmbedding

    module = FourierEmbedding(w["w"].shape[0], key=KEY)
    return {"0": build(module, w)(x["t_hat_noise_level"])}


def run_noise_schedule(w, x):
    from mufold.nn.alphafold3.sampler import noise_schedule

    return {f"n{n}": noise_schedule(n, sigma_max=160.0, sigma_min=4e-4, rho=7.0, sigma_data=16.0) for n in (5, 200)}


def _atom_encoder(w, x, *, has_coords, **call):
    n_atom, c_atom = x["ref_pos"].shape[0], w["linear_no_bias_ref_pos.weight"].shape[0]
    module = AtomAttentionEncoder(
        key=KEY,
        has_coords=has_coords,
        c_token=w["linear_no_bias_q.weight"].shape[0],
        c_atom=c_atom,
        c_atompair=w["linear_no_bias_d.weight"].shape[0],
        c_s=c_atom,
        c_z=w["linear_no_bias_d.weight"].shape[0],
        n_blocks=2,
        n_heads=2,
        n_queries=4,
        n_keys=8,
    )
    assert n_atom == 14
    a, q_l, c_l, p_lm = build(module, w)(
        x["ref_pos"],
        x["ref_charge"],
        x["ref_mask"],
        x["ref_element"],
        x["ref_atom_name_chars"],
        x["d_lm"],
        x["v_lm"],
        x["atom_to_token_idx"],
        n_token=4,
        **call,
    )
    return {"0": a, "1": q_l, "2": c_l, "3": p_lm}


def run_atom_attention_encoder(w, x):
    return _atom_encoder(w, x, has_coords=False)


def run_atom_attention_encoder_coords(w, x):
    return _atom_encoder(w, x, has_coords=True, r_l=x["r_l"], s=x["s"], z=x["z"])


def run_atom_attention_decoder(w, x):
    module = AtomAttentionDecoder(
        key=KEY,
        c_token=x["a"].shape[-1],
        c_atom=x["q_skip"].shape[-1],
        c_atompair=x["p_skip"].shape[-1],
        n_blocks=2,
        n_heads=2,
        n_queries=4,
        n_keys=8,
    )
    out = build(module, w)(x["a"], x["q_skip"], x["c_skip"], x["p_skip"], x["atom_to_token_idx"])
    return {"0": out}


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


def run_diffusion_conditioning(w, x):
    module = DiffusionConditioning(
        key=KEY,
        sigma_data=16.0,
        c_z=x["z_trunk"].shape[-1],
        c_z_pair_diffusion=w["linear_no_bias_z.weight"].shape[0],
        c_s=x["s_trunk"].shape[-1],
        c_s_inputs=x["s_inputs"].shape[-1],
    )
    module = build(module, w)
    pair_z = module.prepare_pair(x["relp_feature"], x["z_trunk"])
    single_s = module(x["t_hat_noise_level"], x["s_inputs"], x["s_trunk"], pair_z)
    return {"0": single_s, "1": pair_z}


def run_confidence_head(w, x):
    module = ConfidenceHead(
        key=KEY,
        n_blocks=1,
        c_s=x["s_trunk"].shape[-1],
        c_z=x["z_pair"].shape[-1],
        c_s_inputs=w["linear_no_bias_s1.weight"].shape[-1],
        b_pae=w["linear_no_bias_pae.weight"].shape[0],
        b_pde=w["linear_no_bias_pde.weight"].shape[0],
        b_plddt=w["plddt_weight"].shape[-1],
        max_atoms_per_token=w["plddt_weight"].shape[0],
        distance_bin_start=3.25,
        distance_bin_end=10.0,
        distance_bin_step=1.25,
    )
    preds = build(module, w).score(
        x["s_trunk"],
        x["z_pair"],
        x["x_pred_rep_coords"],
        x["input_feature_dict.atom_to_token_idx"],
        x["input_feature_dict.atom_to_tokatom_idx"],
        x["pair_mask"],
        trimul_kernel="xla",
        triattn_kernel="xla",
    )
    return {"0": preds.plddt, "1": preds.pae, "2": preds.pde, "3": preds.resolved}


FEATURE_JOBS = {
    "features_peptide": Assembly((Protein("ACDEFGHIK"),), name="peptide"),
    "features_dimer": Assembly((Protein("GAVLIP", copies=2),), name="dimer"),
    "features_complex": Assembly((Protein("MKTAYIAK"), DNA("ACGT"), Ligand("ATP")), name="complex"),
}


def _feature_runner(job_spec):
    def run(w, x):
        from mufold.models.opendde.data import features_for_job

        built = features_for_job(job_spec).features
        # Compare internal geometry to remove the effect of random rotation.
        skip = {"d_lm", "v_lm", "profile", "deletion_mean", "ref_pos"}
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
RUNNERS |= {name: _feature_runner(spec) for name, spec in FEATURE_JOBS.items()}


@pytest.mark.parametrize("name", sorted(RUNNERS))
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
