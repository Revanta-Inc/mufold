import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.models.mpnn import model
from mufold.models.mpnn.alphabet import LEGACY_ALPHABET, RESTYPE_ALPHABET
from mufold.models.mpnn.graph import backbone_graph, ca_graph
from mufold.models.mpnn.ligand import ligand_features
from mufold.models.mpnn.model import DEFAULT_WEIGHTS, MPNN, MPNNInput, MPNNOutput, _encode
from mufold.models.mpnn.tests._fixtures import load_fixture
from mufold.models.proton_potts.alphabet import CANONICAL, TOKEN_TO_IDX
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
    params = _model(kind).params
    f = load_fixture("models", fixture)
    n = len(f["ca"])
    mask = jnp.ones(n, bool)
    idx = jnp.arange(n)
    chain = jnp.zeros(n, jnp.int32)
    if fixture == "ca":
        xyz, atom_mask = jnp.asarray(f["ca"]), mask
        e, edge_idx = ca_graph(xyz[None], mask[None], idx[None], chain[None], params)
    else:
        xyz, atom_mask = jnp.asarray(f["xyz"]), jnp.ones((n, 4), bool)
        e, edge_idx = backbone_graph(xyz[None], atom_mask[None], mask[None], idx[None], chain[None], params)
    np.testing.assert_array_equal(np.asarray(edge_idx[0]), f["E_idx"])
    np.testing.assert_allclose(np.asarray(e[0]), f["E"], atol=EDGE_ATOL, rtol=2e-5)
    h_v, h_e, _ = _encode(params, xyz, atom_mask, mask, idx, chain, kind)
    np.testing.assert_allclose(np.asarray(h_v), f["h_V"], atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(np.asarray(h_e), f["h_E"], atol=2e-5, rtol=2e-5)


def _input(xyz: np.ndarray, **settings: np.ndarray | float | None) -> MPNNInput:
    n = len(xyz)
    every = np.ones(n, bool)
    zeros = np.zeros(n, np.int32)
    return MPNNInput(xyz, np.ones(xyz.shape[:-1], bool), zeros, np.arange(n), zeros, every, every, **settings)


@pytest.mark.parametrize(
    ("kind", "fixture", "tolerances"),
    [
        ("protein_mpnn", "protein", {"logits": 3e-5, "log_probs": 3e-4}),
        ("protein_mpnn", "protein_symmetry", {"logits": 5e-5, "log_probs": 5e-4}),
        ("ca_protein_mpnn", "ca", {"probs": 5e-5}),
    ],
)
def test_autoregressive_forced_replay(fp32_reference, kind, fixture, tolerances):
    f = load_fixture("models", fixture)
    inp = _input(
        f["ca" if kind == "ca_protein_mpnn" else "xyz"],
        symmetry_group=f.get("symmetry_group"),
        symmetry_weight=f.get("symmetry_weight"),
    )
    output = _model(kind).sample(
        inp, jax.random.PRNGKey(0), decoding_order=f["decoding_order"], replay_sequence=f["sampled"]
    )
    np.testing.assert_array_equal(np.asarray(output.sequence[0]), f["sampled"])
    for name, tolerance in tolerances.items():
        np.testing.assert_allclose(np.asarray(getattr(output, name)[0]), f[name], atol=tolerance, rtol=tolerance)


def test_symmetry_order_pairs_partners_for_any_group_numbering(monkeypatch):
    monkeypatch.setattr(model, "_infer_jit", lambda *args, **kwargs: (None,) * 4)
    n = 20
    pairs = np.tile(np.arange(n), 2)
    orders = [
        MPNN("protein_mpnn", {})
        .sample(_input(np.zeros((2 * n, 4, 3)), symmetry_group=group), jax.random.key(0), num_sequences=3)
        .decoding_order
        for group in (pairs, pairs + 100, n - pairs)
    ]
    np.testing.assert_array_equal(orders[0], orders[1])
    np.testing.assert_array_equal(orders[0], orders[2])
    rank = np.argsort(orders[0], axis=-1)
    np.testing.assert_array_equal(np.abs(rank[:, :n] - rank[:, n:]), 1)
    assert (np.diff(rank[:, :n], axis=-1) < 0).any()


@pytest.mark.parametrize(
    "setting",
    [{"temperature": 0.0}, {"temperature": np.array([0.1, np.nan])}, {"symmetry_group": np.array([0, -1])}],
)
def test_unusable_sampling_settings_are_rejected(setting):
    with pytest.raises(ValueError, match=next(iter(setting))):
        MPNN("protein_mpnn", {}).sample(_input(np.zeros((2, 4, 3)), **setting), jax.random.key(0))


@pytest.mark.parametrize("fixture", ["ligand", "ligand_empty"])
def test_ligand_context_and_empty_ligand(fixture):
    f = load_fixture("models", fixture)
    params = _model("ligand_mpnn").params
    n = len(f["ca"])
    xyz = jnp.asarray(f["xyz"])
    mask = jnp.ones((n, 4), bool)
    residue_mask = jnp.ones(n, bool)
    y = jnp.asarray(f["ligand"])
    y_type = jnp.asarray(f["ligand_type"])
    y_mask = jnp.ones(len(y), bool)
    protein_edges, ligand_nodes, ligand_edges, selected_mask = ligand_features(
        xyz, mask, residue_mask, y, y_type, y_mask, params
    )
    for actual, expected in (
        (protein_edges, f["protein_edges"]),
        (ligand_nodes, f["ligand_nodes"]),
        (ligand_edges, f["ligand_edges"]),
    ):
        np.testing.assert_allclose(np.asarray(actual), expected, atol=2e-5, rtol=2e-5)
    assert selected_mask.shape[1] == min(25, len(y))
    h_v, h_e, _ = _encode(
        params,
        xyz,
        mask,
        residue_mask,
        jnp.arange(n),
        jnp.zeros(n, jnp.int32),
        "ligand_mpnn",
        y,
        y_type,
        y_mask,
    )
    np.testing.assert_allclose(np.asarray(h_v), f["h_V"], atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(np.asarray(h_e), f["h_E"], atol=2e-5, rtol=2e-5)


def test_mpnn_output_sequences_use_the_model_alphabet():
    z, order = jnp.zeros((1, 3, 21)), jnp.array([[0, 1, 2]])
    ev6 = jnp.array([[TOKEN_TO_IDX["ALA"], TOKEN_TO_IDX["HIS-P"], TOKEN_TO_IDX["GLU-D"]]])
    for indices, alphabet, expected in (
        (order, RESTYPE_ALPHABET, "ARN"),
        (order, LEGACY_ALPHABET, "ACD"),
        (ev6, CANONICAL, "AHE"),
    ):
        assert MPNNOutput(indices, z, z, z, order, alphabet=alphabet).sequences == [expected]
