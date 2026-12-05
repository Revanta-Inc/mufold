import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.model import all_atom
from mufold.models.mpnn import packer
from mufold.models.mpnn.alphabet import RESTYPE_ALPHABET
from mufold.models.mpnn.packer import (
    PackerInput,
    PackerNetwork,
    _atom14_from_torsions,
    _backbone_torsions,
    _network_atom14,
)
from mufold.models.mpnn.tests._fixtures import load_fixture
from mufold.weights import repo_path

pytestmark = pytest.mark.skipif(
    not exists(repo_path("mpnn", "ligandmpnn_sc_v_32_002_16.safetensors")),
    reason="converted packer checkpoint not present",
)


def test_packer_network():
    f = load_fixture("models", "packer")
    n = len(f["sequence"])
    inp = PackerInput(
        jnp.asarray(f["xyz14"]),
        jnp.asarray(f["atom14_mask"]),
        jnp.asarray(f["sequence"]),
        jnp.ones(n, bool),
        jnp.arange(n),
        jnp.zeros(n, jnp.int32),
        jnp.asarray(f["y"]),
        jnp.asarray(f["y_type"]),
        jnp.asarray(f["y_mask"]),
    )
    model = PackerNetwork.from_checkpoint()
    h_v, h_e, idx = model.encode(inp)
    np.testing.assert_array_equal(np.asarray(idx), f["E_idx"])
    np.testing.assert_allclose(np.asarray(h_v), f["h_V"], atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(np.asarray(h_e), f["h_E"], atol=2e-5, rtol=2e-5)
    mean, concentration, mix_logits = model.decode(inp, (h_v, h_e, idx))
    np.testing.assert_allclose(np.asarray(mean), f["mean"], atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(np.asarray(concentration), f["concentration"], atol=3e-4, rtol=3e-5)
    np.testing.assert_allclose(np.asarray(mix_logits), f["mix_logits"], atol=2e-5, rtol=2e-5)


def test_packer_reconstructs_finite_atom14_coordinates():
    f = load_fixture("models", "packer")
    model = PackerNetwork.from_checkpoint()
    n = len(f["sequence"])
    output = model.pack(
        f["xyz14"][:, :4],
        f["sequence"],
        jnp.arange(n),
        jnp.zeros(n, jnp.int32),
        f["y"],
        f["y_type"],
        f["y_mask"],
        jax.random.PRNGKey(8),
        num_steps=2,
        num_samples=2,
        alphabet="ACDEFGHIKLMNPQRSTVWYX",
    )
    assert output.xyz14.shape == (n, 14, 3)
    assert output.atom14_mask.shape == (n, 14)
    assert output.torsion_angles.shape == (n, 4)
    assert np.isfinite(np.asarray(output.xyz14)).all()
    np.testing.assert_array_equal(np.asarray(output.xyz14)[np.asarray(output.atom14_mask) == 0], 0)


def test_packer_backbone_torsions_match_openfold_geometry():
    backbone = load_fixture("models", "packer")["xyz14"][:, :4]
    n = len(backbone)
    atom37 = np.zeros((1, n, 37, 3), np.float32)
    atom37[0, :, :3] = backbone[:, :3]
    atom37[0, :, 4] = backbone[:, 3]
    mask = np.ones((1, n, 37), np.float32)
    reference_output = all_atom.atom37_to_torsion_angles(
        jnp.zeros((1, n), jnp.int32), jnp.asarray(atom37), jnp.asarray(mask)
    )
    reference = reference_output["torsion_angles_sin_cos"][0, :, :3]
    valid = np.asarray(reference_output["torsion_angles_mask"][0, :, :3], bool)
    actual = _backbone_torsions(jnp.asarray(backbone))
    np.testing.assert_allclose(np.asarray(actual)[valid], np.asarray(reference)[valid], atol=2e-5, rtol=2e-5)


def test_packer_preserve_backbone_restores_input_backbone_only():
    f = load_fixture("models", "packer")
    model = PackerNetwork.from_checkpoint()
    n = len(f["sequence"])
    backbone = np.array(f["xyz14"][:, :4], np.float32)
    noise = np.random.default_rng(0).normal(0, 0.05, backbone.shape).astype(np.float32)
    noise[:, 1] = 0
    backbone += noise

    def pack(**kwargs):
        return model.pack(
            backbone,
            f["sequence"],
            jnp.arange(n),
            jnp.zeros(n, jnp.int32),
            f["y"],
            f["y_type"],
            f["y_mask"],
            jax.random.PRNGKey(8),
            num_steps=2,
            num_samples=2,
            alphabet="ACDEFGHIKLMNPQRSTVWYX",
            **kwargs,
        )

    default, preserved = pack(), pack(preserve_backbone=True)
    np.testing.assert_array_equal(np.asarray(preserved.xyz14)[:, :4], backbone)
    assert np.abs(np.asarray(default.xyz14)[:, [0, 2, 3]] - backbone[:, [0, 2, 3]]).max() > 1e-2
    np.testing.assert_array_equal(np.asarray(default.xyz14)[:, 1], backbone[:, 1])
    np.testing.assert_array_equal(np.asarray(preserved.xyz14)[:, 4:], np.asarray(default.xyz14)[:, 4:])
    for name in ("atom14_mask", "torsion_angles", "log_prob", "b_factors"):
        np.testing.assert_array_equal(np.asarray(getattr(preserved, name)), np.asarray(getattr(default, name)))


def test_packer_atom14_reconstruction_matches_upstream_openfold():
    f = load_fixture("models", "packer_reconstruction")
    aatype, mask = jnp.asarray(f["aatype"]), jnp.asarray(f["atom14_mask"])
    assert (f["aatype"] == residue_constants.restype_order["W"]).any()
    ours = _atom14_from_torsions(aatype, jnp.asarray(f["backbone"]), jnp.asarray(f["torsions"])) * mask[..., None]
    # In this atom order, TRP slots 8-10 are CE2, CE3, NE1.
    np.testing.assert_allclose(np.asarray(_network_atom14(ours, aatype)), f["xyz14"], atol=1e-5)
    assert np.abs(np.asarray(ours) - f["xyz14"]).max() > 1.0


def test_packer_network_receives_upstream_trp_atom_order(monkeypatch):
    f = load_fixture("models", "packer")
    model = PackerNetwork.from_checkpoint()
    n = len(f["sequence"])
    seen = []
    for name in ("_encode", "_decode"):
        original = getattr(packer, name)

        def spy(params, inp, *args, original=original):
            seen.append(np.asarray(inp.xyz14))
            return original(params, inp, *args)

        monkeypatch.setattr(packer, name, spy)
    with jax.disable_jit():
        model.pack(
            f["xyz14"][:, :4],
            np.full(n, RESTYPE_ALPHABET.index("W")),
            jnp.arange(n),
            jnp.zeros(n, jnp.int32),
            f["y"],
            f["y_type"],
            f["y_mask"],
            jax.random.PRNGKey(0),
            num_steps=2,
            num_samples=1,
        )
    assert len(seen) == 3
    bond = lambda x, a, b: np.linalg.norm(x[:, a] - x[:, b], axis=-1)  # noqa: E731
    for xyz14 in seen:
        np.testing.assert_allclose(bond(xyz14, 10, 6), 1.37, atol=0.05)
        np.testing.assert_allclose(bond(xyz14, 10, 8), 1.37, atol=0.05)
        np.testing.assert_allclose(bond(xyz14, 9, 7), 1.40, atol=0.05)


def test_packer_checkpoint_preserves_fixed_torsions_across_steps():
    from mufold.models.mpnn.tests.test_fixed_packer import _complex

    sequence, xyz14, xyz37, mask37, _ = _complex()
    model = PackerNetwork.from_checkpoint()
    arguments = (
        xyz14[:, :4],
        np.array([RESTYPE_ALPHABET.index(aa) for aa in sequence]),
        np.arange(2),
        np.arange(2),
        np.zeros((2, 16, 3)),
        np.zeros((2, 16), np.int32),
        np.zeros((2, 16), bool),
    )
    results = [
        model.pack(
            *arguments,
            jax.random.PRNGKey(10 + steps),
            num_steps=steps,
            num_samples=1,
            fixed_mask=np.array([True, False]),
            fixed_xyz37=xyz37,
            fixed_atom37_mask=mask37,
        )
        for steps in (1, 3)
    ]
    for result in results:
        np.testing.assert_allclose(np.asarray(result.xyz14)[0, :9], xyz14[0, :9], atol=2e-4)
        np.testing.assert_array_equal(np.asarray(result.log_prob)[0], 2.0)
        assert np.isfinite(np.asarray(result.xyz14)).all()
    np.testing.assert_allclose(results[0].torsion_angles[0], results[1].torsion_angles[0], atol=1e-6)
