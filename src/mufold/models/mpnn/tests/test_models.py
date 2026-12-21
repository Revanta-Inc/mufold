import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.models.mpnn.graph import backbone_graph, ca_graph
from mufold.models.mpnn.ligand import ligand_features
from mufold.models.mpnn.model import DEFAULT_WEIGHTS, MPNN, MPNNInput, _encode
from mufold.models.mpnn.tests._fixtures import load_fixture
from mufold.weights import repo_path

EDGE_ATOL = 5e-5 if jax.default_backend() == "mps" else 2e-5


def _model(kind: str) -> MPNN:
    if not exists(repo_path("mpnn", DEFAULT_WEIGHTS[kind])):
        pytest.skip("converted MPNN checkpoint not present")
    return MPNN.from_checkpoint(kind)


@pytest.mark.parametrize(
    ("kind", "fixture"),
    [
        ("protein_mpnn", "protein"),
        ("ca_protein_mpnn", "ca"),
    ],
)
def test_checkpoint_graph_and_encoder(kind, fixture):
    model = _model(kind)
    f = load_fixture("models", fixture)
    n = len(f["ca"])
    mask = jnp.ones(n, bool)
    idx = jnp.arange(n)
    chain = jnp.zeros(n, jnp.int32)
    if fixture == "ca":
        xyz, atom_mask = jnp.asarray(f["ca"]), mask
        e, edge_idx = ca_graph(xyz[None], mask[None], idx[None], chain[None], model.params)
    else:
        xyz, atom_mask = jnp.asarray(f["xyz"]), jnp.ones((n, 4), bool)
        e, edge_idx = backbone_graph(xyz[None], atom_mask[None], mask[None], idx[None], chain[None], model.params)
    np.testing.assert_array_equal(np.asarray(edge_idx[0]), f["E_idx"])
    np.testing.assert_allclose(np.asarray(e[0]), f["E"], atol=EDGE_ATOL, rtol=2e-5)
    h_v, h_e, _ = _encode(model.params, xyz, atom_mask, mask, idx, chain, kind)
    np.testing.assert_allclose(np.asarray(h_v), f["h_V"], atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(np.asarray(h_e), f["h_E"], atol=2e-5, rtol=2e-5)


def test_foundry_autoregressive_forced_replay(fp32_reference):
    f = load_fixture("models", "protein")
    n = len(f["ca"])
    model = _model("protein_mpnn")
    inp = MPNNInput(
        f["xyz"],
        np.ones((n, 4), bool),
        np.zeros(n, np.int32),
        np.arange(n),
        np.zeros(n, np.int32),
        np.ones(n, bool),
        np.ones(n, bool),
    )
    output = model.sample(inp, jax.random.PRNGKey(0), decoding_order=f["decoding_order"], replay_sequence=f["sampled"])
    np.testing.assert_array_equal(np.asarray(output.sequence[0]), f["sampled"])
    np.testing.assert_allclose(np.asarray(output.logits[0]), f["logits"], atol=3e-5, rtol=3e-5)
    np.testing.assert_allclose(np.asarray(output.log_probs[0]), f["log_probs"], atol=3e-4, rtol=3e-4)


def test_ca_only_autoregressive_forced_replay(fp32_reference):
    f = load_fixture("models", "ca")
    n = len(f["ca"])
    model = _model("ca_protein_mpnn")
    inp = MPNNInput(
        f["ca"],
        np.ones(n, bool),
        np.zeros(n, np.int32),
        np.arange(n),
        np.zeros(n, np.int32),
        np.ones(n, bool),
        np.ones(n, bool),
    )
    output = model.sample(inp, jax.random.PRNGKey(0), decoding_order=f["decoding_order"], replay_sequence=f["sampled"])
    np.testing.assert_array_equal(np.asarray(output.sequence[0]), f["sampled"])
    np.testing.assert_allclose(np.asarray(output.probs[0]), f["probs"], atol=5e-5, rtol=5e-5)


def test_symmetry_decoding_sums_weighted_logits(fp32_reference):
    f = load_fixture("models", "protein_symmetry")
    n = len(f["ca"])
    model = _model("protein_mpnn")
    inp = MPNNInput(
        f["xyz"],
        np.ones((n, 4), bool),
        np.zeros(n, np.int32),
        np.arange(n),
        np.zeros(n, np.int32),
        np.ones(n, bool),
        np.ones(n, bool),
        symmetry_group=f["symmetry_group"],
        symmetry_weight=f["symmetry_weight"],
    )
    output = model.sample(inp, jax.random.PRNGKey(0), decoding_order=f["decoding_order"], replay_sequence=f["sampled"])
    np.testing.assert_array_equal(np.asarray(output.sequence[0]), f["sampled"])
    np.testing.assert_allclose(np.asarray(output.logits[0]), f["logits"], atol=5e-5, rtol=5e-5)
    np.testing.assert_allclose(np.asarray(output.log_probs[0]), f["log_probs"], atol=5e-4, rtol=5e-4)


@pytest.mark.parametrize("fixture", ["ligand", "ligand_empty"])
def test_ligand_context_and_empty_ligand(fixture):
    f = load_fixture("models", fixture)
    model = _model("ligand_mpnn")
    n = len(f["ca"])
    xyz = jnp.asarray(f["xyz"])
    mask = jnp.ones((n, 4), bool)
    residue_mask = jnp.ones(n, bool)
    y = jnp.asarray(f["ligand"])
    y_type = jnp.asarray(f["ligand_type"])
    y_mask = jnp.ones(len(y), bool)
    protein_edges, ligand_nodes, ligand_edges, selected_mask = ligand_features(
        xyz, mask, residue_mask, y, y_type, y_mask, model.params
    )
    for actual, expected in (
        (protein_edges, f["protein_edges"]),
        (ligand_nodes, f["ligand_nodes"]),
        (ligand_edges, f["ligand_edges"]),
    ):
        np.testing.assert_allclose(np.asarray(actual), expected, atol=2e-5, rtol=2e-5)
    assert selected_mask.shape[1] == min(25, len(y))
    h_v, h_e, _ = _encode(
        model.params,
        xyz,
        mask,
        residue_mask,
        jnp.arange(n),
        jnp.zeros(n, jnp.int32),
        model.kind,
        y,
        y_type,
        y_mask,
    )
    np.testing.assert_allclose(np.asarray(h_v), f["h_V"], atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(np.asarray(h_e), f["h_E"], atol=2e-5, rtol=2e-5)


def test_mpnn_output_sequences_uses_model_alphabet_and_handles_ev6():
    from mufold.models.mpnn.alphabet import LEGACY_ALPHABET, RESTYPE_ALPHABET
    from mufold.models.mpnn.model import MPNNOutput
    from mufold.models.proton_potts.alphabet import CANONICAL, TOKEN_TO_IDX

    z, order = jnp.zeros((1, 3, 21)), jnp.array([[0, 1, 2]])
    idx = jnp.array([[0, 1, 2]])
    assert MPNNOutput(idx, z, z, z, order, alphabet=RESTYPE_ALPHABET).sequences == ["ARN"]
    assert MPNNOutput(idx, z, z, z, order, alphabet=LEGACY_ALPHABET).sequences == ["ACD"]
    ev6 = jnp.array([[TOKEN_TO_IDX["ALA"], TOKEN_TO_IDX["HIS-P"], TOKEN_TO_IDX["GLU-D"]]])
    assert MPNNOutput(ev6, z, z, z, order, alphabet=CANONICAL).sequences == ["AHE"]
